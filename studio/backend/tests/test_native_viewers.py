from io import BytesIO
import importlib
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from zipfile import ZipFile
import shlex
import sys
import urllib.request

import pytest
from fastapi.testclient import TestClient

from trium_studio.app import create_app
from trium_studio import native_viewers


@pytest.fixture
def local_client():
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        client=("127.0.0.1", 61234),
    ) as client:
        response = client.post(
            "/api/sessions/upload?filename=argon.xyz",
            content=b"2\nArgon\nAr 0 0 0\nAr 4 0 0\n",
        )
        assert response.status_code == 200
        yield client, response.json()["session_id"]


def test_local_viewer_contract(local_client):
    client, sid = local_client
    status = client.get("/api/native-viewers")
    assert status.status_code == 200
    assert set(status.json()) == {"pymol", "chimerax"}

    response = client.get(f"/api/sessions/{sid}/native-viewers/pymol/script?mode=trajectory")
    assert response.status_code == 200
    assert f"http://127.0.0.1:8765/api/sessions/{sid}/native-viewers/snapshot?mode=trajectory" in response.text
    assert 'filename="biology-mm-pymol.py"' in response.headers["content-disposition"]

    snapshot = client.get(f"/api/sessions/{sid}/native-viewers/snapshot?mode=trajectory")
    assert snapshot.status_code == 200
    with ZipFile(BytesIO(snapshot.content)) as archive:
        assert set(archive.namelist()) == {"topology.pdb", "trajectory.dcd"}
        assert archive.read("topology.pdb").count(b"HETATM") + archive.read("topology.pdb").count(b"ATOM  ") == 2
        assert archive.read("trajectory.dcd")[4:8] == b"CORD"


def test_snapshot_keeps_topology_and_trajectory_under_one_lock(local_client, monkeypatch):
    client, sid = local_client
    module = importlib.import_module("trium_studio.app")
    session = client.app.state.session_manager.get_session(sid).session
    original_topology = module.write_pdb_topology
    original_trajectory = module.write_dcd
    opposing_thread_ready = Event()
    opposing_thread_acquired = Event()

    def compete_for_lock():
        opposing_thread_ready.set()
        with session._lock:
            opposing_thread_acquired.set()

    competing_writer = Thread(target=compete_for_lock)

    def write_pdb(*args, **kwargs):
        competing_writer.start()
        assert opposing_thread_ready.wait(2.0)
        return original_topology(*args, **kwargs)

    def write_dcd(*args, **kwargs):
        assert not opposing_thread_acquired.is_set()
        return original_trajectory(*args, **kwargs)

    monkeypatch.setattr(module, "write_pdb_topology", write_pdb)
    monkeypatch.setattr(module, "write_dcd", write_dcd)
    response = client.get(f"/api/sessions/{sid}/native-viewers/snapshot?mode=trajectory")
    competing_writer.join(timeout=2.0)
    assert response.status_code == 200
    assert opposing_thread_acquired.is_set()


def test_remote_and_cross_origin_requests_are_rejected(local_client):
    client, sid = local_client
    path = f"/api/sessions/{sid}/native-viewers/pymol"
    assert client.post(path, json={"mode": "structure"}, headers={"Origin": "https://example.invalid"}).status_code == 403
    assert client.post(path, json={"mode": "structure"}, headers={"Host": "example.invalid"}).status_code == 403
    assert client.post(path, json={"mode": "structure"}, headers={"X-Forwarded-For": "10.2.3.4"}).status_code == 403
    assert client.post(
        path, json={"mode": "structure"},
        headers={"Origin": "http://localhost:4444", "Sec-Fetch-Site": "same-site"},
    ).status_code == 403
    with TestClient(create_app(), base_url="http://127.0.0.1:8765", client=("192.0.2.1", 61234)) as remote:
        assert remote.get("/api/native-viewers").status_code == 403


def test_unavailable_viewers_and_launch_payload_validation(local_client, monkeypatch):
    client, sid = local_client
    monkeypatch.setattr(native_viewers, "find_viewer", lambda viewer: None)
    assert all(not entry["available"] for entry in client.get("/api/native-viewers").json().values())
    path = f"/api/sessions/{sid}/native-viewers"
    missing = client.post(f"{path}/pymol", json={"mode": "structure"})
    assert missing.status_code == 424
    assert "Download" in missing.json()["detail"]
    assert client.post(f"{path}/bash", json={"mode": "structure"}).status_code == 422
    assert client.post(f"{path}/pymol", json={"mode": "structure", "executable": "bash"}).status_code == 422
    assert client.post(f"{path}/pymol", json={"mode": "other"}).status_code == 422
    assert client.post("/api/sessions/missing/native-viewers/pymol", json={"mode": "structure"}).status_code == 404


@pytest.mark.parametrize("viewer,flags", [("pymol", ["-r"]), ("chimerax", [])])
def test_local_dev_proxy_starts_allowlisted_viewer_with_private_script(local_client, monkeypatch, viewer, flags):
    client, sid = local_client
    executable = Path(f"/Applications/{viewer}/bin/{viewer}")
    monkeypatch.setattr(native_viewers, "find_viewer", lambda target: executable if target == viewer else None)
    scripts = []
    cleanup_thread_done = Event()

    def start(argv, **kwargs):
        script = Path(argv[-1])
        scripts.append(script)
        assert argv == [str(executable), *flags, str(script)]
        assert not kwargs.get("shell")
        assert script.parent.stat().st_mode & 0o077 == 0
        assert f"http://127.0.0.1:8765/api/sessions/{sid}/" in script.read_text()
        return SimpleNamespace(wait=lambda: None)

    class TrackingThread(Thread):
        def run(self):
            super().run()
            cleanup_thread_done.set()

    monkeypatch.setattr(native_viewers.subprocess, "Popen", start)
    monkeypatch.setattr(native_viewers, "Thread", TrackingThread)
    result = client.post(
        f"/api/sessions/{sid}/native-viewers/{viewer}", json={"mode": "structure"},
        headers={"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-origin"},
    )
    assert result.status_code == 200
    assert result.json()["message"].startswith("Started ")
    assert len(scripts) == 1
    assert cleanup_thread_done.wait(2.0)
    assert not scripts[0].parent.exists()


@pytest.mark.parametrize("viewer", ["pymol", "chimerax"])
@pytest.mark.parametrize("mode", ["structure", "trajectory"])
def test_downloaded_viewer_script_loads_real_public_snapshot(local_client, monkeypatch, viewer, mode):
    client, sid = local_client
    endpoint = f"/api/sessions/{sid}/native-viewers"
    script = client.get(f"{endpoint}/{viewer}/script?mode={mode}").text
    loaded = []

    def open_snapshot(url, timeout):
        response = client.get(url)
        assert response.status_code == 200
        return BytesIO(response.content)

    def load_file(filename):
        file = Path(filename)
        data = file.read_bytes()
        assert data
        if file.suffix == ".dcd":
            assert data[4:8] == b"CORD"
        loaded.append(file)

    def run(_session, command):
        arguments = shlex.split(command, comments=False)
        if arguments[0] == "open":
            load_file(arguments[1])
            if arguments[1].endswith(".dcd"):
                assert arguments[2:] == ["structureModel", "#7"]
            return [SimpleNamespace(id_string="7")]

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_handlers: SimpleNamespace(open=open_snapshot))
    monkeypatch.setitem(sys.modules, "pymol", SimpleNamespace(cmd=SimpleNamespace(
        get_unused_name=lambda name: name,
        load=lambda path, _name: load_file(path),
        load_traj=lambda path, _name, state, image: load_file(path),
        orient=lambda _name: None,
        frame=lambda _frame: None,
    )))
    monkeypatch.setitem(sys.modules, "chimerax.core.commands", SimpleNamespace(run=run, StringArg=SimpleNamespace(unparse=shlex.quote)))
    exec(compile(script, "viewer_script.py", "exec"), {"session": object()})
    assert [file.name for file in loaded] == (["structure.cif"] if mode == "structure" else ["topology.pdb", "trajectory.dcd"])
    assert all(not file.parent.exists() for file in loaded)
