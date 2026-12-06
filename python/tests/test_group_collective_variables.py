"""Regression tests for periodic group collective variables and their biases."""

import numpy as np
import pytest

from biology_mm import COMDistanceCV, PLUMEDParser, RadiusOfGyrationCV, UmbrellaBias


def _finite_difference(function, positions):
    step = 1e-6
    gradient = np.zeros_like(positions)
    for index in np.ndindex(positions.shape):
        forward = positions.copy()
        backward = positions.copy()
        forward[index] += step
        backward[index] -= step
        gradient[index] = (function(forward) - function(backward)) / (2 * step)
    return gradient


@pytest.mark.parametrize(
    ("cv", "expected"),
    [
        (COMDistanceCV([0, 1], [2]), 0.20),
        (RadiusOfGyrationCV([0, 1]), 0.05),
    ],
    ids=["com-distance", "radius-of-gyration"],
)
def test_group_cv_across_unit_box_boundary(cv, expected):
    wrapped = np.array([[0.95, 0, 0], [0.05, 0, 0], [0.20, 0, 0]])
    unwrapped = wrapped.copy()
    unwrapped[1, 0] += 1.0
    box = np.ones(3)

    wrapped_value, wrapped_gradient = cv.evaluate_with_grad(wrapped, box)
    unwrapped_value, unwrapped_gradient = cv.evaluate_with_grad(unwrapped, box)

    assert wrapped_value == pytest.approx(expected)
    assert unwrapped_value == pytest.approx(expected)
    np.testing.assert_allclose(wrapped_gradient, unwrapped_gradient, atol=1e-14)


@pytest.mark.parametrize("cell_shape", ["lengths", "triclinic"])
@pytest.mark.parametrize("cv_kind", ["com-distance", "radius-of-gyration"])
def test_weighted_group_cv_gradient_and_bias_forces_are_image_invariant(
    cv_kind, cell_shape
):
    if cell_shape == "lengths":
        box = np.array([2.0, 1.6, 2.2])
        cell = np.diag(box)
    else:
        box = cell = np.array([[2.0, 0, 0], [0.4, 1.6, 0], [0.2, -0.3, 2.2]])

    fractional = np.array([
        [0.91, 0.93, 0.31],
        [1.08, 0.98, 0.29],
        [0.98, 1.07, 0.39],
        [1.21, 1.16, 0.42],
        [1.26, 1.10, 0.48],
    ])
    whole = fractional @ cell
    shifts = np.array([[1, -2, 3], [-2, 0, -1], [0, -1, 2], [-1, -1, 1], [2, 1, -2]])
    shifted = whole + shifts @ cell
    masses = [2.0, 5.0, 3.0, 1.0, 4.0]
    if cv_kind == "com-distance":
        cv = COMDistanceCV([0, 1, 2], [3, 4], masses)
    else:
        cv = RadiusOfGyrationCV([0, 1, 2], masses)
    bias = UmbrellaBias(cv, center=0.12, kappa=9.0)
    reference_value, reference_gradient = cv.evaluate_with_grad(whole)
    reference_energy, reference_forces, _ = bias.apply(whole)

    for positions in (whole, shifted):
        value, gradient = cv.evaluate_with_grad(positions, box)
        energy, forces, observables = bias.apply(positions, box)

        assert value == pytest.approx(reference_value, abs=1e-12)
        assert energy == pytest.approx(reference_energy, abs=1e-12)
        assert observables[cv.name] == pytest.approx(reference_value, abs=1e-12)
        np.testing.assert_allclose(gradient, reference_gradient, atol=1e-12)
        np.testing.assert_allclose(forces, reference_forces, atol=1e-12)
        np.testing.assert_allclose(np.sum(forces, axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            gradient, _finite_difference(lambda p: cv.evaluate(p, box), positions),
            atol=1e-8, rtol=0,
        )
        np.testing.assert_allclose(
            forces, -_finite_difference(lambda p: bias.apply(p, box)[0], positions),
            atol=1e-8, rtol=0,
        )


def test_weighted_group_cvs_keep_nonperiodic_values_and_gradients():
    positions = np.array([[1.0, 0, 0], [5.0, 0, 0], [9.0, 0, 0]])
    masses = [1.0, 3.0, 2.0]

    distance, distance_gradient = COMDistanceCV(
        [0, 1], [2], masses
    ).evaluate_with_grad(positions)
    rg, rg_gradient = RadiusOfGyrationCV([0, 1], masses).evaluate_with_grad(positions)

    assert distance == pytest.approx(5.0)
    assert rg == pytest.approx(np.sqrt(3.0))
    np.testing.assert_allclose(distance_gradient[:, 0], [-0.25, -0.75, 1.0])
    np.testing.assert_allclose(rg_gradient[:, 0], [-0.75 / rg, 0.75 / rg, 0])
    np.testing.assert_array_equal(distance_gradient[:, 1:], 0)
    np.testing.assert_array_equal(rg_gradient[:, 1:], 0)


@pytest.mark.parametrize("skew", [False, True])
@pytest.mark.parametrize("kind", ["com", "gyration"])
def test_topology_reconstructs_extended_groups_and_bias_gradients(skew, kind):
    cell = np.array([[2.0, 0, 0], [0.6, 1.8, 0], [0.1, 0.3, 2.2]]) if skew else np.diag([2.0, 1.8, 2.2])
    whole = np.array([[.83, .2, .2], [1.14, .24, .22], [1.47, .22, .26], [1.77, .20, .23], [1.74, .32, .2]]) @ cell
    translated = whole + np.array([[1, 2, 0], [-2, 1, -3], [0, -1, 1], [3, 0, -1], [-1, 0, 2]]) @ cell
    masses = [2., 4., 1., 3., 5.]
    bonds = [(2, 1), (0, 1), (2, 3)]
    cv = (COMDistanceCV([0, 1, 2, 3], [4], masses, bonds=bonds) if kind == "com"
          else RadiusOfGyrationCV([0, 1, 2, 3], masses, bonds=bonds))
    bias = UmbrellaBias(cv, center=.12, kappa=9.)
    value, grad = cv.evaluate_with_grad(whole)
    energy, forces, _ = bias.apply(whole)
    for positions in (whole, translated):
        observed, observed_grad = cv.evaluate_with_grad(positions, cell)
        observed_energy, observed_forces, _ = bias.apply(positions, cell)
        assert observed == pytest.approx(value, abs=1e-12)
        assert observed_energy == pytest.approx(energy, abs=1e-12)
        np.testing.assert_allclose(observed_grad, grad, atol=1e-12)
        np.testing.assert_allclose(observed_forces, forces, atol=1e-12)
        np.testing.assert_allclose(observed_grad, _finite_difference(lambda q: cv.evaluate(q, cell), positions), atol=1e-8)
        np.testing.assert_allclose(observed_forces, -_finite_difference(lambda q: bias.apply(q, cell)[0], positions), atol=1e-8)


@pytest.mark.parametrize(
    ("x", "bonds", "message"),
    [([0., .2, .3], [(0, 1)], "connected"),
     ([0., .34, .67], [(0, 1), (1, 2), (2, 0)], "winding"),
     ([0., .5, .6], [(0, 1), (1, 2)], "ambiguous")],
)
def test_periodic_connected_group_rejects_ambiguous_images(x, bonds, message):
    positions = np.column_stack([x, np.zeros((3, 2))])
    cv = RadiusOfGyrationCV([0, 1, 2], bonds=bonds)
    with pytest.raises(ValueError, match=message):
        cv.evaluate(positions, np.ones(3))
    assert cv.evaluate(positions) > 0


def test_gyration_parser_wires_topology_and_masses_into_bias():
    wrapped = np.column_stack([[.8, .1, .4, .7], np.zeros((4, 2))])
    whole = np.column_stack([[.8, 1.1, 1.4, 1.7], np.zeros((4, 2))])
    masses = [1., 2., 3., 4.]
    suite = PLUMEDParser.from_text(
        "r: GYRATION ATOMS=1-4\nu: RESTRAINT ARG=r AT=0.1 KAPPA=5",
        masses=masses, bonds=[(0, 1), (1, 2), (2, 3)],
    )
    expected = UmbrellaBias(RadiusOfGyrationCV([0, 1, 2, 3], masses), center=.1, kappa=5.)
    energy, forces, _ = suite.evaluate(wrapped, box_nm=np.ones(3))
    reference_energy, reference_forces, _ = expected.apply(whole)
    assert energy == pytest.approx(reference_energy)
    np.testing.assert_allclose(forces, reference_forces, atol=1e-12)


def test_connected_groups_allow_consistent_cycles_regardless_of_root_or_bond_order():
    positions = np.column_stack([[.92, .08, .23], np.zeros((3, 2))])
    root_first = RadiusOfGyrationCV([0, 1, 2], bonds=[(0, 1), (1, 2), (0, 2)])
    root_last = RadiusOfGyrationCV([2, 1, 0], bonds=[(0, 2), (2, 1), (1, 0)])
    first = root_first.evaluate_with_grad(positions, np.ones(3))
    other = root_last.evaluate_with_grad(positions, np.ones(3))
    assert first[0] == pytest.approx(other[0])
    np.testing.assert_allclose(first[1], other[1], atol=1e-14)


def test_skew_connected_cvs_find_true_nearest_image_beyond_fractional_rounding():
    cell = np.array([[1.0, 0, 0], [.8, .6, 0], [0, 0, 1.3]])
    positions = np.array([[.03, .03, 0], [.52, .47, 0]]) @ cell
    nearest = positions[1] - positions[0] - cell[0]
    # This displacement has both fractional components below half a cell,
    # but its nearest image lies across the skewed a-face.
    rg = RadiusOfGyrationCV([0, 1], bonds=[(0, 1)])
    distance = COMDistanceCV([0], [1], bonds=[])
    assert rg.evaluate(positions, cell) == pytest.approx(np.linalg.norm(nearest) / 2)
    assert distance.evaluate(positions, cell) == pytest.approx(np.linalg.norm(nearest))
