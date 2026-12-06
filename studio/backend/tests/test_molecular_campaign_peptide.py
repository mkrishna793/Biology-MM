from pathlib import Path
import sys

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
parmed = pytest.importorskip("parmed")
from openmm import unit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from authored_amber_experiment import evaluate, save_restart
from molecular_campaign_peptide import make_fixture
from trium_studio.authored_amber import AuthoredAmberModel


def test_capped_alanine_roundtrips_authored_parameters_and_forces(tmp_path):
    topology, source, parm, q = make_fixture()
    residues = [res.name for res in topology.residues()]
    assert residues[:3] == ["ACE", "ALA", "NME"]
    assert 200 <= len(q) <= 500
    assert source.getNumConstraints() == 0
    forces = {type(force).__name__: force for force in source.getForces()}
    assert forces["HarmonicBondForce"].getNumBonds() > 20
    assert forces["HarmonicAngleForce"].getNumAngles() > 20
    assert forces["PeriodicTorsionForce"].getNumTorsions() > 10
    nonbonded = forces["NonbondedForce"]
    charges = np.array([nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(len(q))])
    assert abs(charges.sum()) < 1e-12
    assert np.count_nonzero(charges) > 200
    exceptions = [nonbonded.getExceptionParameters(i) for i in range(nonbonded.getNumExceptions())]
    pair_strengths = [
        (charge_product.value_in_unit(unit.elementary_charge**2), epsilon.value_in_unit(unit.kilojoule_per_mole))
        for _, _, charge_product, _, epsilon in exceptions
    ]
    assert (0.0, 0.0) in pair_strengths
    assert any(charge_product != 0 and epsilon != 0 for charge_product, epsilon in pair_strengths)

    prmtop = tmp_path / "peptide.prmtop"
    restart = tmp_path / "peptide.rst7"
    parm.write_parm(str(prmtop))
    save_restart(parm, restart, q)
    amber = parmed.load_file(str(prmtop))
    source_solute = [(a.name, a.residue.name) for a in topology.atoms() if a.residue.index < 3]
    amber_solute = [(a.name, a.residue.name) for a in amber.atoms if a.residue.idx < 3]
    assert source_solute == amber_solute
    model = AuthoredAmberModel.from_bytes(prmtop.read_bytes(), restart.read_bytes())
    integrator = mm.VerletIntegrator(0.001 * unit.picosecond)
    reference = mm.Context(source, integrator, mm.Platform.getPlatformByName("Reference"))
    try:
        np.testing.assert_allclose(model.positions_nm, q, atol=5.1e-9, rtol=0)
        expected_masses = [source.getParticleMass(i).value_in_unit(unit.dalton) for i in range(len(q))]
        np.testing.assert_allclose(model.masses_dalton, expected_masses, atol=1e-7, rtol=0)
        actual_energy, actual_forces = model.evaluate(model.positions_nm)
        expected_energy, expected_forces = evaluate(reference, model.positions_nm)
        assert actual_energy == pytest.approx(expected_energy, abs=5e-4)
        np.testing.assert_allclose(actual_forces, expected_forces, atol=3e-3, rtol=0)
    finally:
        model.close()
