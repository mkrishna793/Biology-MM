import copy
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("openmm")
pytest.importorskip("parmed")

from test_authored_amber_model import amber_pair, reference
from trium_studio.app import create_app


def test_authored_positive_temperature_step_is_symmetric_baoab(tmp_path):
    velocities = np.array([[0.03, -0.01, 0.04], [0.06, 0.05, -0.07], [-0.09, 0.0, 0.02]])
    topology, restart, system = amber_pair(tmp_path, periodic=False, spring=9000, velocities=velocities)
    masses = np.array([[12.0], [1.0], [19.0]])
    temperature, dt = 285.0, 0.001
    app = create_app()
    with TestClient(app) as client:
        response = client.post(
            f"/api/sessions/upload?temperature={temperature}&dt={dt}",
            files=[("files", ("toy.prmtop", topology)), ("files", ("toy.rst7", restart))],
        )
        assert response.status_code == 200, response.text
        session_id = response.json()["session_id"]
        path = f"/api/sessions/{session_id}"

        def atoms():
            return [client.get(f"{path}/atom/{i}").json() for i in range(3)]

        current = atoms()
        q = np.array([atom["position_nm"] for atom in current])
        v = np.array([atom["velocity_nm_ps"] for atom in current])
        _, force = reference(system, q)
        simulation = app.state.session_manager.get_session(session_id).session
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(simulation._rng.bit_generator.state)
        c1 = math.exp(-simulation.gamma * dt)
        sigma = np.sqrt((1 - c1**2) * 0.00831446261815324 * temperature / masses)
        v_before_ou = v + (dt / 2) * force / masses
        v_after_ou = c1 * v_before_ou + sigma * rng.normal(size=q.shape)
        q_expected = q + (dt / 2) * (v_before_ou + v_after_ou)
        _, force_expected = reference(system, q_expected)
        v_expected = v_after_ou + (dt / 2) * force_expected / masses

        updated = client.post(f"{path}/step")
        assert updated.status_code == 200, updated.text
        current = atoms()
        np.testing.assert_allclose([atom["position_nm"] for atom in current], q_expected, atol=2e-10, rtol=0)
        np.testing.assert_allclose([atom["velocity_nm_ps"] for atom in current], v_expected, atol=2e-9, rtol=0)
        np.testing.assert_allclose([atom["force"] for atom in current], force_expected, atol=2e-6, rtol=0)


def test_authored_thermostat_replays_after_internal_scrub(tmp_path):
    topology, restart, _ = amber_pair(tmp_path, periodic=False, spring=9000)
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/sessions/upload?temperature=285&dt=0.001",
            files=[("files", ("toy.prmtop", topology)), ("files", ("toy.rst7", restart))],
        )
        assert response.status_code == 200, response.text
        path = f"/api/sessions/{response.json()['session_id']}"
        assert client.post(f"{path}/step").status_code == 200
        assert client.post(f"{path}/step").status_code == 200
        before = [client.get(f"{path}/atom/{i}").json() for i in range(3)]
        assert client.post(f"{path}/steer", json={"temperature": 450.0}).status_code == 200
        restored = client.post(f"{path}/scrub", json={"target_step": 1})
        assert restored.status_code == 200
        assert restored.json()["metrics"]["integration"]["target_temperature_K"] == 285.0
        assert client.post(f"{path}/step").status_code == 200
        after = [client.get(f"{path}/atom/{i}").json() for i in range(3)]
        for name in ("position_nm", "velocity_nm_ps", "force"):
            np.testing.assert_array_equal([x[name] for x in after], [x[name] for x in before])


def test_authored_upload_default_timestep_and_reproducible_seed(tmp_path):
    topology, restart, _ = amber_pair(tmp_path, periodic=False, spring=9000)
    app = create_app()
    with TestClient(app) as client:
        states = []
        for seed in (17, 17, 18):
            reply = client.post(
                f"/api/sessions/upload?temperature=300&seed={seed}",
                files=[("files", ("toy.prmtop", topology)), ("files", ("toy.rst7", restart))],
            )
            assert reply.status_code == 200, reply.text
            sid = reply.json()["session_id"]
            state = app.state.session_manager.get_session(sid).session
            assert state.dt == 0.0005
            metrics = client.post(f"/api/sessions/{sid}/step").json()
            assert metrics["integration"]["seed"] == seed
            assert metrics["integration"]["target_temperature_K"] == 300.0
            states.append(state.momenta.copy())
        np.testing.assert_array_equal(states[0], states[1])
        assert np.max(np.abs(states[0] - states[2])) > 1e-5
