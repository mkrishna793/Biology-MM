import numpy as np
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("openmm")
pytest.importorskip("parmed")

from test_authored_amber_model import amber_pair, reference
from trium_studio.app import create_app


def test_authored_minimize_keeps_time_and_velocities_then_steps_with_new_forces(tmp_path):
    initial_velocity = np.array([[0.01, 0.02, 0.0], [0.0, -0.03, 0.01], [0.01, 0.0, 0.01]])
    topology, restart, system = amber_pair(tmp_path, periodic=False, spring=9000, velocities=initial_velocity)
    with TestClient(create_app()) as client:
        upload = client.post(
            "/api/sessions/upload?temperature=0&dt=0.001",
            files=[("files", ("toy.prmtop", topology)), ("files", ("toy.rst7", restart))],
        )
        assert upload.status_code == 200, upload.text
        path = f"/api/sessions/{upload.json()['session_id']}"
        before = upload.json()["metrics"]
        before_velocities = [client.get(f"{path}/atom/{i}").json()["velocity_nm_ps"] for i in range(3)]
        invalid = client.post(f"{path}/minimize", json={"max_iterations": 0})
        assert invalid.status_code == 422, invalid.text
        assert client.get(f"{path}/metrics").json()["potential_energy"] == before["potential_energy"]

        result = client.post(f"{path}/minimize", json={"tolerance_kj_mol_nm": 1.0, "max_iterations": 100})
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["energy_after"] < body["energy_before"]
        assert body["converged"] == (body["rms_force_after"] <= 1.0)
        assert body["metrics"]["step"] == before["step"]
        assert body["metrics"]["time_ps"] == before["time_ps"]
        assert body["metrics"]["history_steps"] == [before["step"]]
        atoms = [client.get(f"{path}/atom/{i}").json() for i in range(3)]
        positions = np.array([atom["position_nm"] for atom in atoms])
        velocities = np.array([atom["velocity_nm_ps"] for atom in atoms])
        expected_energy, expected_force = reference(system, positions)
        assert body["energy_after"] == pytest.approx(expected_energy, abs=2e-6)
        assert body["rms_force_after"] == pytest.approx(np.sqrt(np.mean(expected_force**2)), abs=2e-6)
        np.testing.assert_allclose([atom["force"] for atom in atoms], expected_force, atol=2e-6)
        np.testing.assert_array_equal(velocities, before_velocities)

        step = client.post(f"{path}/step")
        assert step.status_code == 200, step.text
        atoms = [client.get(f"{path}/atom/{i}").json() for i in range(3)]
        expected_positions = positions + 0.001 * velocities + 0.5e-6 * expected_force / np.array([[12], [1], [19]])
        np.testing.assert_allclose([atom["position_nm"] for atom in atoms], expected_positions, atol=2e-9)
