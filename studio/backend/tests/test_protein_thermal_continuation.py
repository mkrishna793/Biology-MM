import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))

from protein_thermal_continuation import (  # noqa: E402
    align_on_protein,
    baoab_integrator,
    diagnose_equilibration,
)


def test_stationarity_and_canonical_kinetic_checks_are_distinct():
    rng = np.random.default_rng(893)
    target, dof = 298.0, 46929
    data = rng.normal(size=(4, 800, 5)) * np.array([1.0, .01, .01, .03, .3])
    data[:, :, 0] = target * rng.chisquare(dof, size=(4, 800)) / dof
    assert diagnose_equilibration(data, target, dof, 80)['qualified']

    data[:, 400:, 2] += .25
    report = diagnose_equilibration(data, target, dof, 80)
    assert report['checks']['temperature_mean']['within_margin']
    assert report['checks']['temperature_variance_ratio']['within_margin']
    assert not report['checks']['protein_ca_rmsd_nm']['within_margin']
    assert not report['qualified']


def test_an_underpowered_campaign_is_not_labeled_equilibrated():
    data = np.ones((3, 30, 5))
    report = diagnose_equilibration(data, 298, 300, 15)
    assert not report['qualified']
    assert report['status'] == 'insufficient_samples'


def test_protein_alignment_removes_rigid_motion_for_ligand_too():
    rng = np.random.default_rng(97)
    reference = rng.normal(size=(10, 3))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    transformed = reference @ rotation + np.array([2, -5, 3])
    np.testing.assert_allclose(align_on_protein(transformed, reference, np.arange(6)), reference, atol=1e-14)


def test_baoab_one_step_formula_and_checkpoint():
    mm = pytest.importorskip('openmm')
    from openmm import unit as u

    system = mm.System()
    system.addParticle(2.0)
    force = mm.CustomExternalForce('0.5*k*x*x')
    force.addGlobalParameter('k', 10.0)
    force.addParticle(0, [])
    system.addForce(force)
    integrator = baoab_integrator(mm, .005, 0, .5, 13)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName('Reference'))
    context.setPositions([[.15, .3, .4]])
    context.setVelocities([[.02, .1, .2]])
    half = .005 / 2
    q0, v0 = .15, .02
    v_first = v0 - half * 10.0 * q0 / 2
    v_second = np.exp(-.5 * .005) * v_first
    q_expected = q0 + half * (v_first + v_second)
    v_expected = v_second - half * 10.0 * q_expected / 2
    integrator.step(1)
    state = context.getState(getPositions=True, getVelocities=True)
    assert state.getPositions(asNumpy=True).value_in_unit(u.nanometer)[0, 0] == pytest.approx(q_expected, abs=1e-15)
    assert state.getVelocities(asNumpy=True).value_in_unit(u.nanometer/u.picosecond)[0, 0] == pytest.approx(v_expected, abs=1e-15)

    stochastic = baoab_integrator(mm, .005, 298, .5, 42)
    continued = mm.Context(system, stochastic, mm.Platform.getPlatformByName('Reference'))
    continued.setPositions([[.15, .3, .4]])
    continued.setVelocities([[.02, .1, .2]])
    stochastic.step(3)
    checkpoint = continued.createCheckpoint()
    stochastic.step(7)
    expected = continued.getState(getPositions=True, getVelocities=True)
    continued.loadCheckpoint(checkpoint)
    assert continued.getStepCount() == 3
    stochastic.step(7)
    actual = continued.getState(getPositions=True, getVelocities=True)
    assert continued.getStepCount() == 10
    for accessor in ('getPositions', 'getVelocities'):
        np.testing.assert_array_equal(getattr(actual, accessor)(asNumpy=True), getattr(expected, accessor)(asNumpy=True))
