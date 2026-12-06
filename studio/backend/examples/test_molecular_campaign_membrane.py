from collections import Counter

import numpy as np
import pytest

pytest.importorskip("openmm")
pytest.importorskip("parmed")

from openmm import Context, NonbondedForce, Platform, VerletIntegrator, unit

from molecular_campaign_membrane import make_fixture


@pytest.fixture(scope="module")
def membrane():
    return make_fixture()


def test_dppc_patch_is_hydrated_balanced_and_uses_lipid_terms(membrane):
    topology, system, parm, positions = membrane
    assert system.getNumParticles() == topology.getNumAtoms() == len(parm.atoms) == len(positions)
    residues = Counter(residue.name for residue in topology.residues())
    assert residues["DPP"] == 16 and residues["HOH"] == 480
    cell = np.asarray(topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    np.testing.assert_allclose(np.diag(cell), [5.5865 / np.sqrt(8), 5.6886 / np.sqrt(8), 8.0993])
    headgroups = [positions[atom.index, 2] for atom in topology.atoms() if atom.name == "P"]
    assert sum(z < 4.0 for z in headgroups) == 8
    assert sum(z > 4.0 for z in headgroups) == 8
    water_z = [positions[atom.index, 2] for atom in topology.atoms() if atom.name == "O" and atom.residue.name == "HOH"]
    assert min(water_z) < 0.2 and max(water_z) > 7.9
    by_name = {type(force).__name__: force for force in system.getForces()}
    nonbonded = by_name["NonbondedForce"]
    assert nonbonded.getNonbondedMethod() == NonbondedForce.PME
    charges = [nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(len(positions))]
    assert abs(sum(charges)) < 1e-6 and np.max(np.abs(charges)) > 0.5
    assert by_name["PeriodicTorsionForce"].getNumTorsions() > 1000
    assert nonbonded.getNumExceptions() > 5000
    assert system.getNumConstraints() == 0


def test_dppc_authored_public_pipeline_matches_its_independent_model(membrane, tmp_path):
    pytest.importorskip("trium_studio.app")
    from fastapi.testclient import TestClient
    from trium_studio.app import create_app

    _, system, parm, positions = membrane
    top_path = tmp_path / "membrane.prmtop"
    start_path = tmp_path / "membrane.rst7"
    parm.write_parm(str(top_path))
    parm.save(str(start_path), format="rst7", overwrite=True)
    reference_integrator = VerletIntegrator(0.001)
    reference = Context(system, reference_integrator, Platform.getPlatformByName("Reference"))
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(len(positions))])
    application = create_app()
    with TestClient(application) as client:
        response = client.post(
            "/api/sessions/upload?temperature=0&dt=0.001",
            files=[("files", (top_path.name, top_path.read_bytes())), ("files", (start_path.name, start_path.read_bytes()))],
        )
        assert response.status_code == 200, response.text
        sid = response.json()["session_id"]
        path = f"/api/sessions/{sid}"
        session = application.state.session_manager.get_session(sid).session
        assert session.mode == "authored_amber"

        def compare():
            with session._lock:
                q = session.positions.copy()
                observed = session.forces.copy()
                potential = session.potential_energy
            reference.setPositions(q)
            state = reference.getState(getEnergy=True, getForces=True)
            expected = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            difference = np.max(np.abs(observed - expected))
            assert difference <= 0.003 + 1e-5 * np.max(np.abs(expected))
            assert abs(potential - energy) <= 1e-4 * len(q)
            return q, expected, potential

        _, _, before = compare()
        minimized = client.post(f"{path}/minimize", json={"max_iterations": 25})
        assert minimized.status_code == 200, minimized.text
        q, f, after = compare()
        assert after < before
        stepped = client.post(f"{path}/step")
        assert stepped.status_code == 200, stepped.text
        advanced, _, _ = compare()
        np.testing.assert_allclose(advanced, q + 0.5e-6 * f / masses[:, None], atol=2e-8, rtol=0)
        assert stepped.json()["time_ps"] == pytest.approx(0.001)
