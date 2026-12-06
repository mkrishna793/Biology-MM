import sys
import threading

from fastapi.testclient import TestClient

from trium_studio.app import create_app


def test_public_python_timeout_releases_its_worker_and_output():
    with TestClient(create_app()) as client:
        workers = set(threading.enumerate())
        output = sys.stdout
        response = client.post("/api/code/run", json={
            "timeout_s": 0.2,
            "code": "print('started')\nwhile True:\n    pass",
        })
        assert response.status_code == 200
        report = response.json()
        assert not report["ok"] and "timed out" in report["error"]
        assert report["stdout"] == "started\n"
        lingering = [t.name for t in threading.enumerate() if t not in workers and
                     ("_runner" in t.name or t.name == "bmm-code-lab")]
        assert lingering == []
        assert sys.stdout is output

        followup = client.post("/api/code/run", json={"code": "print('ready')"})
        assert followup.json()["stdout"] == "ready\n"
