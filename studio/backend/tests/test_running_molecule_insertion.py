from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from biology_mm import AtomicSystem
from trium_studio import engine_core
from trium_studio.app import create_app
from trium_studio.engine_core import SimulationSession
from trium_studio.protocol import MSG_FRAME_FULL, MSG_OVERLAY_VECTORS, MSG_TOPOLOGY_INIT, unpack_frame


BOX = np.full(3, 6.0)
CUTOFF = 1.1
DT = 0.0001
HOST = np.array([[0.20, 1.0, 1.0], [0.95, 1.3, 1.0], [3.4, 2.9, 2.5]])
HOST_MASSES = np.array([12.0, 16.0, 10.0])
HOST_SIGMA = np.array([0.33, 0.36, 0.34])
HOST_EPSILON = np.array([0.8, 1.2, 1.0])
GUEST = np.array([[5.68, 1.1, 1.0], [0.23, 1.6, 1.0]])
GUEST_MASSES = np.array([14.0, 20.0])
GUEST_SIGMA = np.array([0.34, 0.37])
GUEST_EPSILON = np.array([1.1, 0.7])
REST_LENGTH = 0.73


def _payload(velocities=None):
    result = {
        "positions": GUEST.tolist(),
        "masses": GUEST_MASSES.tolist(),
        "atomic_numbers": [7, 10],
        "sigma": GUEST_SIGMA.tolist(),
        "epsilon": GUEST_EPSILON.tolist(),
        "bonds": [[0, 1, REST_LENGTH]],
    }
    if velocities is not None:
        result["velocities"] = velocities.tolist()
    return result


def _make_session(monkeypatch, backend):
    if backend == "numpy":
        def no_native(**_):
            raise RuntimeError("native evaluator unavailable")

        monkeypatch.setattr(engine_core, "_build_spatial_gpu_verlet_plan", no_native)
    system = AtomicSystem(
        positions=HOST.copy(),
        masses=HOST_MASSES.copy(),
        charges=np.zeros(len(HOST)),
        box_lengths=tuple(BOX),
        names=["C", "O", "Ne"],
        units="md",
    )
    session = SimulationSession(
        system, mode="metal_verlet", dt=DT, temperature=0.0, gamma=0.0,
        sigma=HOST_SIGMA.copy(), epsilon=HOST_EPSILON.copy(), rcut=CUTOFF,
    )
    if backend == "native" and session._gpu_plan is None:
        session.close()
        pytest.skip("native Verlet evaluator unavailable")
    return session


def _reference(positions, sigma, epsilon, *, guest, force_shift):
    """Independent scalar pair calculation with orthorhombic periodic images."""
    energy = 0.0
    forces = np.zeros_like(positions)
    guest_pair = (len(HOST), len(HOST) + 1)
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            dr = positions[i] - positions[j]
            dr -= BOX * np.floor(dr / BOX + 0.5)
            r = np.linalg.norm(dr)
            if guest and (i, j) == guest_pair:
                stretch = r - REST_LENGTH
                energy += 6000.0 * stretch**2
                radial_derivative = 12000.0 * stretch
            elif r < CUTOFF:
                s = (sigma[i] + sigma[j]) / 2.0
                e = np.sqrt(epsilon[i] * epsilon[j])
                u = lambda d: 4.0 * e * ((s / d)**12 - (s / d)**6)
                du = lambda d: 24.0 * e / d * ((s / d)**6 - 2.0 * (s / d)**12)
                cutoff_derivative = du(CUTOFF) if force_shift else 0.0
                energy += u(r) - u(CUTOFF) - cutoff_derivative * (r - CUTOFF)
                radial_derivative = du(r) - cutoff_derivative
            else:
                continue
            force = -radial_derivative * dr / r
            forces[i] += force
            forces[j] -= force
    return energy, forces


def _kinetic(momentum, mass):
    return float(0.5 * np.sum(momentum**2 / mass[:, None]))


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_insert_molecule_updates_energy_forces_and_next_kick(monkeypatch, backend):
    session = _make_session(monkeypatch, backend)
    app = create_app()
    manager = app.state.session_manager
    with TestClient(app) as client:
        sid = manager.register_session(session).session_id
        url = f"/api/sessions/{sid}"
        assert client.post(f"{url}/step", json={"n_steps": 1}).status_code == 200
        before = client.get(f"{url}/metrics").json()
        pre_positions = session.positions[:len(HOST)].copy()
        pre_momenta = session.momenta[:len(HOST)].copy()
        force_shift = backend == "native"
        pre_u, pre_f = _reference(
            pre_positions, HOST_SIGMA, HOST_EPSILON, guest=False, force_shift=force_shift,
        )
        assert before["potential_energy"] == pytest.approx(pre_u, abs=2e-6)
        np.testing.assert_allclose(session.forces[:len(HOST)], pre_f, atol=2e-5)

        velocities = np.array([[0.15, -0.10, 0.02], [-0.06, 0.04, -0.05]]) if force_shift else None
        response = client.post(f"{url}/molecules", json=_payload(velocities))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["inserted_atom_indices"] == [3, 4]
        metrics = result["metrics"]

        q = np.concatenate((pre_positions, GUEST))
        guest_momenta = np.zeros_like(GUEST) if velocities is None else GUEST_MASSES[:, None] * velocities
        p = np.concatenate((pre_momenta, guest_momenta))
        m = np.concatenate((HOST_MASSES, GUEST_MASSES))
        sigma = np.concatenate((HOST_SIGMA, GUEST_SIGMA))
        epsilon = np.concatenate((HOST_EPSILON, GUEST_EPSILON))
        energy, force = _reference(q, sigma, epsilon, guest=True, force_shift=force_shift)
        assert session.n_real == len(q)
        assert session.step_count == 1
        assert session.sim_time_ps == pytest.approx(DT)
        np.testing.assert_allclose(session.positions[:len(q)], q, atol=1e-12)
        np.testing.assert_allclose(session.momenta[:len(q)], p, atol=1e-12)
        np.testing.assert_allclose(session.forces[:len(q)], force, atol=2e-5)
        assert metrics["potential_energy"] == pytest.approx(energy, abs=2e-6)
        assert metrics["kinetic_energy"] == pytest.approx(_kinetic(p, m), abs=2e-9)
        assert result["energy_jump"] == pytest.approx(
            energy + _kinetic(p, m) - before["total_energy"], abs=2e-6,
        )
        assert np.linalg.norm(force[0] - pre_f[0]) > 0.2
        np.testing.assert_array_equal(force[2], np.zeros(3))

        p_half = p + 0.5 * DT * force
        q_next = (q + DT * p_half / m[:, None]) % BOX
        u_next, f_next = _reference(q_next, sigma, epsilon, guest=True, force_shift=force_shift)
        p_next = p_half + 0.5 * DT * f_next
        next_response = client.post(f"{url}/step", json={"n_steps": 1})
        assert next_response.status_code == 200, next_response.text
        assert session.step_count == 2
        np.testing.assert_allclose(session.positions[:len(q)], q_next, atol=2e-10)
        np.testing.assert_allclose(session.momenta[:len(q)], p_next, atol=4e-9)
        np.testing.assert_allclose(session.forces[:len(q)], f_next, atol=2e-5)
        assert next_response.json()["potential_energy"] == pytest.approx(u_next, abs=2e-6)
        assert next_response.json()["kinetic_energy"] == pytest.approx(_kinetic(p_next, m), abs=2e-8)


@pytest.mark.parametrize(
    "invalid", ["nonpositive_mass", "duplicate_bond", "periodic_overlap", "unsupported_charges"],
)
def test_invalid_insertion_leaves_live_state_unchanged(monkeypatch, invalid):
    session = _make_session(monkeypatch, "numpy")
    app = create_app()
    manager = app.state.session_manager
    with TestClient(app) as client:
        sid = manager.register_session(session).session_id
        url = f"/api/sessions/{sid}"
        before = client.get(f"{url}/metrics").json()
        snapshot = [a.copy() for a in (session.positions, session.momenta, session.forces, session.active_mask)]
        payload = _payload()
        if invalid == "nonpositive_mass":
            payload["masses"][1] = 0.0
        elif invalid == "duplicate_bond":
            payload["bonds"].append([1, 0, REST_LENGTH])
        elif invalid == "unsupported_charges":
            payload["charges"] = [0.1, -0.1]
        else:
            payload["positions"][0] = (HOST[0] + BOX).tolist()
        response = client.post(f"{url}/molecules", json=payload)
        assert response.status_code in (400, 422), response.text
        assert session.n_real == len(HOST)
        assert session.step_count == 0
        for old, current in zip(snapshot, (session.positions, session.momenta, session.forces, session.active_mask)):
            np.testing.assert_array_equal(old, current)
        after = client.get(f"{url}/metrics").json()
        assert after["total_energy"] == before["total_energy"]


def test_native_plan_rebuild_failure_leaves_session_usable(monkeypatch):
    session = _make_session(monkeypatch, "native")
    app = create_app()
    manager = app.state.session_manager
    with TestClient(app) as client:
        sid = manager.register_session(session).session_id
        url = f"/api/sessions/{sid}"
        before = client.get(f"{url}/metrics").json()
        original_plan = session._gpu_plan
        original_history = session._history
        original_arrays = tuple(array.copy() for array in (session.positions, session.momenta, session.forces))

        def fail_rebuild(**_):
            raise RuntimeError("injected rebuild failure")

        with monkeypatch.context() as patch:
            patch.setattr(engine_core, "_build_spatial_gpu_verlet_plan", fail_rebuild)
            response = client.post(f"{url}/molecules", json=_payload())
        assert response.status_code == 409, response.text
        assert session._gpu_plan is original_plan
        assert session._history is original_history
        for original, current in zip(original_arrays, (session.positions, session.momenta, session.forces)):
            np.testing.assert_array_equal(original, current)
        after = client.get(f"{url}/metrics").json()
        assert after["total_energy"] == before["total_energy"]
        assert after["n_atoms"] == before["n_atoms"]
        assert client.post(f"{url}/step", json={"n_steps": 1}).status_code == 200
        assert client.post(f"{url}/molecules", json=_payload()).status_code == 200


def test_connected_stream_refreshes_topology_before_resized_frame(monkeypatch):
    session = _make_session(monkeypatch, "numpy")
    app = create_app()
    manager = app.state.session_manager
    with TestClient(app) as client:
        sid = manager.register_session(session).session_id
        with client.websocket_connect(f"/ws/stream/{sid}") as ws:
            initial = unpack_frame(ws.receive_bytes())
            assert initial["header"].msg_type == MSG_TOPOLOGY_INIT
            assert initial["header"].n_atoms == len(HOST)
            assert unpack_frame(ws.receive_bytes())["header"].msg_type == MSG_FRAME_FULL
            assert unpack_frame(ws.receive_bytes())["header"].msg_type == MSG_OVERLAY_VECTORS
            assert ws.receive_json()["type"] == "metrics"
            assert ws.receive_json()["type"] == "state"

            response = client.post(f"/api/sessions/{sid}/molecules", json=_payload())
            assert response.status_code == 200, response.text
            topology = unpack_frame(ws.receive_bytes())
            assert topology["header"].msg_type == MSG_TOPOLOGY_INIT
            assert topology["header"].n_atoms == len(HOST) + len(GUEST)
            np.testing.assert_array_equal(topology["atomic_numbers"][-2:], [7, 10])
            assert [3, 4] in topology["bonds"].tolist()
            frame = unpack_frame(ws.receive_bytes())
            assert frame["header"].msg_type == MSG_FRAME_FULL
            assert frame["header"].n_atoms == topology["header"].n_atoms
            np.testing.assert_allclose(frame["coords"][-2:], GUEST * 10.0, atol=1e-5)


class _ObservedLock:
    def __init__(self, lock, attempted_while_held):
        self.lock = lock
        self.attempted_while_held = attempted_while_held

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            self.attempted_while_held.set()
            self.lock.acquire()

    def __exit__(self, *_):
        self.lock.release()


def test_insertion_serializes_with_in_flight_public_step(monkeypatch):
    session = _make_session(monkeypatch, "numpy")
    app = create_app()
    manager = app.state.session_manager
    record = manager.register_session(session)
    url = f"/api/sessions/{record.session_id}"
    original_evaluate = SimulationSession._evaluate_state
    stepping = Event()
    resume_step = Event()
    serialized = Event()
    monkeypatch.setattr(record, "lock", _ObservedLock(record.lock, serialized))
    monkeypatch.setattr(session, "_lock", _ObservedLock(session._lock, serialized))

    def hold_first_step(engine):
        if engine is session and not stepping.is_set():
            stepping.set()
            assert resume_step.wait(timeout=10)
        return original_evaluate(engine)

    monkeypatch.setattr(SimulationSession, "_evaluate_state", hold_first_step)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            step = pool.submit(TestClient(app).post, f"{url}/step", json={"n_steps": 1})
            try:
                assert stepping.wait(timeout=5)
                insertion = pool.submit(TestClient(app).post, f"{url}/molecules", json=_payload())
                assert serialized.wait(timeout=5), "insertion did not wait for the step boundary"
                assert session.n_real == len(HOST)
            finally:
                resume_step.set()
            step_response = step.result(timeout=5)
            insertion_response = insertion.result(timeout=5)
        assert step_response.status_code == 200, step_response.text
        assert insertion_response.status_code == 200, insertion_response.text
        assert step_response.json()["potential_energy"] == pytest.approx(
            _reference(session.positions[:len(HOST)], HOST_SIGMA, HOST_EPSILON,
                       guest=False, force_shift=False)[0], abs=1e-12,
        )
        assert session.step_count == 1
        assert session.n_real == len(HOST) + len(GUEST)
    finally:
        manager.close_all()
