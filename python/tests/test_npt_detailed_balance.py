"""Detailed balance for Python relative-volume NPT trials."""

import math

import numpy as np
import pytest

from biology_mm.open_science import MolecularTopology, OpenScienceEngine, PhysicsParameters
from biology_mm.phase4_polarization_npt import MolecularMCBarostat


class _TrialRNG:
    def __init__(self, fractional_draw, acceptance_draw, path):
        self.fractional_draw = fractional_draw
        selections = {"xy": [0.25], "z": [0.75]}
        self.draws = iter([*selections.get(path, []), acceptance_draw])

    def uniform(self, low, high):
        return self.fractional_draw * high

    def random(self):
        return next(self.draws)

    def normal(self, loc, scale, size):
        return np.zeros(size)

    def integers(self, low, high):
        return 1


_POSITIONS = np.array([[0.2, 0.2, 0.2], [0.25, 0.2, 0.22],
                       [0.6, 0.4, 0.4], [0.63, 0.42, 0.49]])
_MASSES = np.array([12.0, 1.0, 16.0, 1.0])
_GROUPS = [np.array([0, 1]), np.array([2, 3])]
_PATHS = ("isotropic", "xy", "z", "anisotropic", "engine_step")


def _attempt(path, positions, box, delta, acceptance_draw, pressure=0.0, limit=0.1):
    rng = _TrialRNG(delta / limit, acceptance_draw, path)
    if path == "engine_step":
        topology = MolecularTopology(
            positions, _MASSES, np.zeros(4), np.zeros(4), np.zeros(4),
            ["C", "H", "O", "H"], box_nm=np.diag(box), molecule_groups=_GROUPS,
        )
        params = PhysicsParameters(
            integrator="baoab_npt", pair_style="none", dt_ps=0.0,
            pressure_bar=pressure, temperature_K=300.0, barostat_interval=1,
            barostat_max_dV_frac=limit,
        )
        engine = OpenScienceEngine(topology, params)
        engine.rng = rng
        engine.step()
        new_box = np.diag(engine.box)
        return not np.array_equal(box, new_box), engine.positions, new_box

    coupling = "semi_isotropic_xy" if path in ("xy", "z") else path
    barostat = MolecularMCBarostat(
        _GROUPS, pressure_bar=pressure, temperature_K=300.0,
        max_dv_frac=limit, coupling=coupling,
    )
    barostat._rng = rng
    q, new_box, _, accepted = barostat.attempt_move(
        positions, box, lambda q, cell: 0.0, current_energy_kj=0.0, masses=_MASSES,
    )
    assert barostat.attempts == 1
    assert barostat.accepted == int(accepted)
    return accepted, q, new_box


@pytest.mark.parametrize("path", _PATHS)
def test_reject_trial_outside_reverse_fractional_support(path):
    box = np.ones(3)
    # V'=0.905 is inside the forward proposal, but the reverse fractional
    # change of +0.10497 is outside the allowed interval [-0.1, 0.1].
    accepted, q, new_box = _attempt(path, _POSITIONS, box, -0.095, 0.0)
    assert not accepted
    np.testing.assert_array_equal(new_box, box)
    np.testing.assert_array_equal(q, _POSITIONS)


@pytest.mark.parametrize("path", _PATHS)
def test_ideal_gas_npt_detailed_balance(path):
    box = np.ones(3)
    volume = 1.0
    ratio = 1.08
    beta_pressure = 4.0
    pressure_bar = beta_pressure * 0.00831446261815324 * 300 / 0.0602214076
    # The volume density after integrating out the two molecular centers
    # is V^2 exp(-beta P V), and the conditional proposal density is 1/(2 f V).
    def outgoing_flux(v):
        return v ** 2 * math.exp(-beta_pressure * v) / (2 * 0.1 * v)

    forward_acceptance = outgoing_flux(ratio * volume) / outgoing_flux(volume)
    assert 0 < forward_acceptance < 1

    accepted, q, new_box = _attempt(
        path, _POSITIONS, box, ratio - 1, forward_acceptance - 1e-6, pressure_bar,
    )
    assert accepted
    assert float(np.prod(new_box)) == pytest.approx(ratio)
    np.testing.assert_allclose(q[[1, 3]] - q[[0, 2]], _POSITIONS[[1, 3]] - _POSITIONS[[0, 2]])

    accepted, _, _ = _attempt(
        path, _POSITIONS, box, ratio - 1, forward_acceptance + 1e-6, pressure_bar,
    )
    assert not accepted

    accepted, reversed_q, reversed_box = _attempt(
        path, q, new_box, 1 / ratio - 1, 0.999999, pressure_bar,
    )
    assert accepted
    np.testing.assert_allclose(reversed_box, box)
    np.testing.assert_allclose(reversed_q, _POSITIONS)


@pytest.mark.parametrize("path", _PATHS)
def test_npt_preserves_wrapped_molecular_shape_and_images(path):
    box = np.ones(3)
    positions = _POSITIONS.copy()
    positions[:2] = [[0.94, 0.92, 0.93], [0.06, 0.07, 0.08]]
    displacement = positions[1] - positions[0]
    image = np.rint(displacement / box)
    bond = displacement - image * box

    ratio = 1.08
    accepted, q, new_box = _attempt(path, positions, box, ratio - 1, 0.0)
    assert accepted
    new_displacement = q[1] - q[0]
    np.testing.assert_array_equal(np.rint(new_displacement / new_box), image)
    np.testing.assert_allclose(new_displacement - image * new_box, bond)
    old_center = positions[0] + bond * (_MASSES[1] / sum(_MASSES[:2]))
    new_center = q[0] + bond * (_MASSES[1] / sum(_MASSES[:2]))
    np.testing.assert_allclose(new_center, old_center * (new_box / box))

    accepted, reversed_q, reversed_box = _attempt(path, q, new_box, 1 / ratio - 1, 0.0)
    assert accepted
    np.testing.assert_allclose(reversed_box, box)
    np.testing.assert_allclose(reversed_q, positions)


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(("separation", "delta"), [(0.49, -0.08), (0.5, 0.08)])
def test_npt_rejects_ambiguous_molecular_images(path, separation, delta):
    box = np.ones(3)
    positions = _POSITIONS.copy()
    positions[0] = 0.125
    positions[1] = positions[0] + separation
    accepted, q, new_box = _attempt(path, positions, box, delta, 0.0)
    assert not accepted
    np.testing.assert_array_equal(new_box, box)
    np.testing.assert_array_equal(q, positions)
