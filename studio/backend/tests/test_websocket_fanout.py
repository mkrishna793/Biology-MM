import asyncio
import json
import threading
import time

import numpy as np
from fastapi.testclient import TestClient

from biology_mm import AtomicSystem
from trium_studio.app import create_app
from trium_studio.engine_core import SimulationSession
from trium_studio.protocol import (
    FLAG_REVERSED,
    MSG_FRAME_FULL,
    MSG_FRAME_TILE_PATCH,
    MSG_TOPOLOGY_INIT,
    unpack_frame,
    unpack_header,
)


def make_session():
    positions = (np.indices((4, 4, 6)).reshape(3, -1).T + 1.0) * 0.6
    atoms = AtomicSystem(positions, np.full(len(positions), 39.948), np.zeros(len(positions)),
                         (8.0, 8.0, 8.0), ["Ar"] * len(positions), [], units="md")
    return SimulationSession(atoms, temperature=0.0)


def handshake(ws):
    for _ in range(3):
        ws.receive_bytes()
    assert ws.receive_json()["type"] == "metrics"
    assert ws.receive_json()["type"] == "state"


def collect_until_state(ws):
    frames = []
    for _ in range(80):
        message = ws.receive()
        if message.get("type") == "websocket.close":
            raise AssertionError(f"unexpected close: {message}")
        if "bytes" in message:
            parsed = unpack_frame(message["bytes"])
            if parsed["header"].msg_type in (MSG_FRAME_FULL, MSG_FRAME_TILE_PATCH):
                frames.append(parsed)
        elif json.loads(message["text"])["type"] == "state":
            return frames
    raise AssertionError("missing state reply")


def receive_publication(ws):
    binaries = []
    for _ in range(12):
        message = ws.receive()
        if message.get("type") == "websocket.close":
            raise AssertionError(f"unexpected close: {message}")
        if "bytes" in message:
            binaries.append(unpack_frame(message["bytes"]))
        else:
            data = json.loads(message["text"])
            if data["type"] == "metrics":
                return binaries, data["metrics"]
    raise AssertionError("missing published metrics")


def test_two_playing_clients_receive_the_same_published_frame():
    app = create_app()
    manager = app.state.session_manager
    session = make_session()
    with TestClient(app) as client:
        record = manager.register_session(session)
        path = f"/ws/stream/{record.session_id}"
        with client.websocket_connect(path) as a, client.websocket_connect(path) as b:
            handshake(a)
            handshake(b)
            a.send_json({"type": "play"})
            collect_until_state(a)
            time.sleep(0.2)
            with record.lock:
                assert record.playing and session.step_count > 0
                producer_frame_id = session.step_count
                record.playing = False
            time.sleep(0.08)
            a.send_json({"type": "pause"})
            b.send_json({"type": "pause"})
            assert producer_frame_id in [f["header"].frame_id for f in collect_until_state(a)]
            assert producer_frame_id in [f["header"].frame_id for f in collect_until_state(b)]


def test_slow_client_gets_keyframe_after_missing_sparse_patch():
    app = create_app()
    manager = app.state.session_manager
    session = make_session()
    session.set_delta_threshold(0.02, True)
    blocked, release = threading.Event(), threading.Event()

    async def delayed_send(scope, receive, send):
        async def delay(message):
            binary = message.get("bytes")
            if scope.get("query_string") == b"slow=1" and binary:
                header = unpack_header(binary)
                if header.msg_type in (MSG_FRAME_FULL, MSG_FRAME_TILE_PATCH) and header.frame_id == 1:
                    blocked.set()
                    if not await asyncio.to_thread(release.wait, 5):
                        raise TimeoutError("test did not release the slow connection")
            await send(message)

        await app(scope, receive, delay)

    with TestClient(delayed_send) as client:
        record = manager.register_session(session)
        path = f"/ws/stream/{record.session_id}"
        with client.websocket_connect(f"{path}?slow=1") as slow, client.websocket_connect(path) as fast:
            handshake(slow)
            handshake(fast)
            try:
                for index in range(3):
                    with record.lock, session._lock:
                        session.positions[index * 32, 0] += 0.02
                        session.step_count += 1
                        manager.push_current_frame(record)
                    if index == 0:
                        assert blocked.wait(2), "first frame did not reach the connection"
                    packets, metrics = receive_publication(fast)
                    assert packets[-1]["header"].frame_id == metrics["step"] == index + 1
                    assert metrics["dropped_frames"] == 0
                    if index > 0:
                        assert packets[-1]["header"].msg_type == MSG_FRAME_TILE_PATCH
            finally:
                release.set()
            packets, metrics = receive_publication(slow)
            assert packets[-1]["header"].frame_id == metrics["step"] == 1
            packets, metrics = receive_publication(slow)
            assert packets[-1]["header"].frame_id == metrics["step"] == 3
            assert packets[-1]["header"].msg_type == MSG_FRAME_FULL
            assert metrics["dropped_frames"] == 1
            np.testing.assert_allclose(packets[-1]["coords"], session.positions * 10, atol=3e-6)

            with record.lock, session._lock:
                session.positions[0, 1] += 0.02
                session.step_count += 1
                manager.push_current_frame(record)
            for ws, dropped in ((fast, 0), (slow, 1)):
                packets, metrics = receive_publication(ws)
                assert packets[-1]["header"].frame_id == metrics["step"] == 4
                assert packets[-1]["header"].msg_type == MSG_FRAME_FULL
                assert metrics["dropped_frames"] == dropped


def test_insertion_reconnect_and_scrub_keep_both_trajectory_viewers_coherent():
    app = create_app()
    manager = app.state.session_manager
    session = make_session()
    session.set_delta_threshold(0.02, True)
    with TestClient(app) as client:
        record = manager.register_session(session)
        path = f"/ws/stream/{record.session_id}"
        rest = f"/api/sessions/{record.session_id}"
        with client.websocket_connect(path) as a:
            handshake(a)
            with client.websocket_connect(path) as b:
                handshake(b)
                guest = {
                    "positions": [[6.0, 6.0, 6.0]], "velocities": [[0.5, 0.0, 0.0]],
                    "masses": [39.948], "atomic_numbers": [18], "sigma": [0.34],
                    "epsilon": [0.997], "bonds": [],
                }
                response = client.post(f"{rest}/molecules", json=guest)
                assert response.status_code == 200, response.text
                for ws in (a, b):
                    packets, metrics = receive_publication(ws)
                    assert [p["header"].msg_type for p in packets] == [MSG_TOPOLOGY_INIT, MSG_FRAME_FULL]
                    assert all(p["header"].n_atoms == 97 for p in packets)
                    assert metrics["step"] == 0
            assert client.post(f"{rest}/step", json={"n_steps": 2}).status_code == 200
            packets, metrics = receive_publication(a)
            assert packets[0]["header"].frame_id == metrics["step"] == 2

            with client.websocket_connect(path) as reconnected:
                topology = unpack_frame(reconnected.receive_bytes())["header"]
                assert (topology.msg_type, topology.n_atoms) == (MSG_TOPOLOGY_INIT, 97)
                frame = unpack_frame(reconnected.receive_bytes())["header"]
                assert (frame.msg_type, frame.n_atoms, frame.frame_id) == (MSG_FRAME_FULL, 97, 2)
                reconnected.receive_bytes()
                assert reconnected.receive_json()["metrics"]["step"] == 2
                reconnected.receive_json()
                reconnected.send_json({"type": "scrub", "target_step": 0})
                for ws in (a, reconnected):
                    packets, metrics = receive_publication(ws)
                    header = packets[0]["header"]
                    assert header.msg_type == MSG_FRAME_FULL and header.flags & FLAG_REVERSED
                    assert header.frame_id == metrics["step"] == 0

                assert client.post(f"{rest}/step", json={"n_steps": 1}).status_code == 200
                for ws in (a, reconnected):
                    packets, metrics = receive_publication(ws)
                    assert packets[0]["header"].frame_id == metrics["step"] == 1
                    assert not packets[0]["header"].flags & FLAG_REVERSED

                a.send_json({"type": "set_channel", "channel": "kinetic-temp"})
                for ws in (a, reconnected):
                    packets, metrics = receive_publication(ws)
                    header = packets[0]["header"]
                    assert header.msg_type == MSG_FRAME_FULL and header.n_atoms == 97
                    assert header.frame_id == metrics["step"] == 1
