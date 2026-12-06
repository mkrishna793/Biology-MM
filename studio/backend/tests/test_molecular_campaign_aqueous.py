"""Check the two aqueous campaign inputs against their source force fields."""

from pathlib import Path

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
pytest.importorskip("parmed")
from openmm import unit as u

from trium_studio.authored_amber import AuthoredAmberModel


def nonbonded(system):
    return next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))


@pytest.mark.parametrize("factory_name", ["water_ions_fixture", "neutral_tracer_fixture"])
def test_aqueous_models_round_trip_with_exact_topology_and_force_parameters(tmp_path, monkeypatch, factory_name):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from authored_amber_experiment import save_restart
    import molecular_campaign_aqueous as fixtures

    topology, reference, parm, positions = getattr(fixtures, factory_name)()
    atom_count = topology.getNumAtoms()
    assert 150 <= atom_count <= 400
    assert atom_count == reference.getNumParticles() == len(positions)
    assert reference.getNumConstraints() == 0
    nbr = nonbonded(reference)
    charges = np.array([nbr.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(atom_count)])
    np.testing.assert_allclose(charges.sum(), 0, atol=1e-12)
    bonded = {type(force): force for force in reference.getForces()}
    assert bonded[mm.HarmonicBondForce].getNumBonds() == topology.getNumBonds()
    assert bonded[mm.HarmonicAngleForce].getNumAngles() > 0
    exceptions = [nbr.getExceptionParameters(i) for i in range(nbr.getNumExceptions())]
    excluded = [row for row in exceptions if row[2].value_in_unit(u.elementary_charge**2) == 0 and row[4].value_in_unit(u.kilojoules_per_mole) == 0]
    scaled = [row for row in exceptions if row not in excluded]
    assert excluded
    if factory_name == "water_ions_fixture":
        symbols = [atom.element.symbol for atom in topology.atoms()]
        assert symbols.count("Na") == symbols.count("Cl") == 1
        np.testing.assert_array_equal(charges[np.abs(charges) == 1], [1, -1])
        assert not scaled
    else:
        assert bonded[mm.PeriodicTorsionForce].getNumTorsions() == 1
        assert len(scaled) == 1
        _, _, q14, _, epsilon14 = scaled[0]
        assert q14.value_in_unit(u.elementary_charge**2) != 0
        assert epsilon14.value_in_unit(u.kilojoules_per_mole) > 0

    top_path, state_path = tmp_path / "system.prmtop", tmp_path / "system.rst7"
    parm.save(str(top_path))
    save_restart(parm, state_path, positions)
    model = AuthoredAmberModel.from_bytes(top_path.read_bytes(), state_path.read_bytes())
    try:
        masses = [reference.getParticleMass(i).value_in_unit(u.dalton) for i in range(atom_count)]
        np.testing.assert_allclose(model.masses_dalton, masses, rtol=0, atol=1e-7)
        np.testing.assert_allclose(model.positions_nm, positions, rtol=0, atol=1e-8)
        assert model.nonbonded_method == "PME"
        integrator = mm.VerletIntegrator(0.001)
        context = mm.Context(reference, integrator, mm.Platform.getPlatformByName("Reference"))
        perturbation = np.random.default_rng(1084).normal(scale=0.002, size=positions.shape)
        q = model.positions_nm + perturbation
        context.setPositions(q * u.nanometer)
        state = context.getState(getEnergy=True, getForces=True)
        observed_energy, observed_force = model.evaluate(q, model.box_nm)
        np.testing.assert_allclose(observed_energy, state.getPotentialEnergy().value_in_unit(u.kilojoules_per_mole), rtol=0, atol=1e-4)
        force_units = u.kilojoules_per_mole / u.nanometer
        expected_force = state.getForces(asNumpy=True).value_in_unit(force_units)
        np.testing.assert_allclose(observed_force, expected_force, rtol=0, atol=1e-3)
    finally:
        model.close()
