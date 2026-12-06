import numpy as np
import pytest
from fastapi.testclient import TestClient

mm = pytest.importorskip("openmm")
parmed = pytest.importorskip("parmed")

from test_authored_amber_model import amber_pair, reference
from trium_studio.app import create_app


def test_periodic_authored_switch_is_explicit_and_matches_openmm(tmp_path):
    topology, _, source = amber_pair(tmp_path, periodic=True, spring=8500)
    parm = parmed.load_file(str(tmp_path / "toy.prmtop"), xyz=str(tmp_path / "toy.rst7"))
    parm.coordinates[2] = [8.3, 2.0, 3.0]
    parm.save(str(tmp_path / "toy.rst7"), format="rst7", overwrite=True)
    restart = (tmp_path / "toy.rst7").read_bytes()
    payload = [("files", ("toy.prmtop", topology)), ("files", ("toy.rst7", restart))]
    nonbonded = next(force for force in source.getForces() if isinstance(force, mm.NonbondedForce))
    nonbonded.setCutoffDistance(0.95)
    nonbonded.setSwitchingDistance(0.55)
    with TestClient(create_app()) as client:
        energies = []
        for switch in (False, True):
            nonbonded.setUseSwitchingFunction(switch)
            query = "&lj_switch_nm=0.55" if switch else ""
            response = client.post(f"/api/sessions/upload?temperature=0{query}", files=payload)
            assert response.status_code == 200, response.text
            data = response.json()
            mode = data["metrics"]["force_model"]
            assert mode.get("lj_switch_nm") == (0.55 if switch else None)
            atoms = [client.get(f"/api/sessions/{data['session_id']}/atom/{i}").json() for i in range(3)]
            positions = np.array([atom["position_nm"] for atom in atoms])
            expected_energy, expected_force = reference(source, positions)
            energies.append(data["metrics"]["potential_energy"])
            assert energies[-1] == pytest.approx(expected_energy, abs=2e-6)
            np.testing.assert_allclose([atom["force"] for atom in atoms], expected_force, atol=2e-6)
        assert abs(energies[0] - energies[1]) > 1e-4
        response = client.post("/api/sessions/upload?lj_switch_nm=0.97", files=payload)
        assert response.status_code == 400


def test_switch_rejects_nonperiodic_authored_input(tmp_path):
    topology, restart, _ = amber_pair(tmp_path, periodic=False, spring=8500)
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/sessions/upload?lj_switch_nm=0.55",
            files=[("files", ("toy.prmtop", topology)), ("files", ("toy.rst7", restart))],
        )
        assert response.status_code == 400, response.text
