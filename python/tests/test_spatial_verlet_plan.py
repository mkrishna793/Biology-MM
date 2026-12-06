import math

import numpy as np
import pytest

from biology_mm import GPUVerletPlan, probe_hardware
from biology_mm.native import get_bridge


BOX = np.full(3, 8.0)
START = np.array([[0.2, 0.2, 0.2], [3.2, 0.2, 0.2]])
CONTACT = np.array([[0.2, 0.2, 0.2], [0.95, 0.35, 0.25]])
SIGMA = np.full(2, 0.5)
EPSILON = np.ones(2)


def _compare(actual, expected, *, atol):
    for observed, reference in zip(actual, expected):
        np.testing.assert_allclose(observed, reference, atol=atol, rtol=0.0)


def _plan(positions, **options):
    return GPUVerletPlan(
        positions, SIGMA, EPSILON, box=BOX, rcut=1.0, skin=0.2, **options,
    )


def test_compact_candidates_refresh_after_motion_and_cell_change():
    if not get_bridge().has_cpu_bridge:
        pytest.skip("native CPU bridge unavailable")

    with _plan(START, backend="cpu", spatial=True) as cached:
        assert cached.uses_spatial_tiles
        assert cached.num_pairs == 0
        initial_ptr = cached._ptr
        with _plan(CONTACT, backend="cpu") as reference:
            expected = reference.eval()
            expected_changed_box = reference.eval(box=BOX + 1.0)
        assert expected[0] != 0.0
        _compare(cached.eval(CONTACT), expected, atol=1e-12)
        assert cached._ptr != initial_ptr
        valid_ptr = cached._ptr

        shifted = CONTACT.copy()
        shifted[1] += BOX
        _compare(cached.eval(shifted), expected, atol=1e-12)
        assert cached._ptr == valid_ptr
        _compare(cached.eval(CONTACT, box=BOX + 1.0), expected_changed_box, atol=1e-12)
        assert cached._ptr != valid_ptr


def test_spatial_metal_force_shift_and_full_cell_gradient():
    profile = probe_hardware()
    if profile.backend != "metal" or not profile.has_gpu or not get_bridge().has_cpu_bridge:
        pytest.skip("Metal and CPU bridges required")

    with _plan(CONTACT, backend="cpu") as reference, _plan(CONTACT, backend="metal", spatial=True) as gpu:
        assert gpu.uses_spatial_tiles and gpu.using_gpu and gpu.num_pairs == 0
        expected = reference.eval()
        assert expected[0] != 0.0
        assert np.count_nonzero(expected[2]) == 9
        _compare(gpu.eval(), expected, atol=5e-5)


def test_spatial_scope_rejects_charged_and_nonperiodic_inputs():
    with pytest.raises(ValueError, match="neutral"):
        _plan(CONTACT, backend="cpu", spatial=True, charges=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="orthorhombic"):
        GPUVerletPlan(CONTACT, SIGMA, EPSILON, spatial=True, backend="cpu")


@pytest.mark.parametrize("backend", ["cpu", "metal"])
@pytest.mark.parametrize("include_self", [False, True])
def test_spatial_dsf_matches_analytic_pair_and_cell_reference(backend, include_self):
    if not get_bridge().has_cpu_bridge or (backend == "metal" and not probe_hardware().has_gpu):
        pytest.skip("requested native device unavailable")
    charges = np.array([0.24, -0.16])
    options = dict(charges=charges, alpha_dsf=0.35, include_self=include_self)
    points = CONTACT.copy()
    points[1] += BOX
    displacement = CONTACT[0] - CONTACT[1]
    distance = float(np.linalg.norm(displacement))
    rc = 1.0
    alpha = options["alpha_dsf"]
    coulomb = 138.935456

    def coulomb_radial_force(r):
        return math.erfc(alpha * r) / r**2 + 2 * alpha * math.exp(-(alpha * r)**2) / (math.sqrt(math.pi) * r)

    qq = coulomb * float(np.prod(charges))
    expected_u = qq * (math.erfc(alpha * distance) / distance - math.erfc(alpha * rc) / rc
                       + coulomb_radial_force(rc) * (distance - rc))
    if include_self:
        expected_u -= coulomb * float(charges @ charges) * (math.erfc(alpha * rc) / (2 * rc) + alpha / math.sqrt(math.pi))
    expected_first_force = displacement * qq * (coulomb_radial_force(distance) - coulomb_radial_force(rc)) / distance
    expected_force = np.array([expected_first_force, -expected_first_force])
    with (
        GPUVerletPlan(points, SIGMA, np.zeros(2), box=BOX, rcut=rc, backend="cpu", **options) as reference,
        GPUVerletPlan(points, SIGMA, np.zeros(2), box=BOX, rcut=rc, backend=backend, spatial=True, **options) as plan,
    ):
        assert plan.using_gpu == (backend == "metal")
        assert plan.uses_spatial_tiles
        assert plan.num_pairs == (0 if backend == "metal" else 1)
        energy, forces, cell = plan.eval()
        atol = 3e-5 if backend == "metal" else 1e-12
        np.testing.assert_allclose(energy, expected_u, atol=atol, rtol=0)
        np.testing.assert_allclose(forces, expected_force, atol=atol, rtol=0)
        np.testing.assert_allclose(cell, reference.eval()[2], atol=atol, rtol=0)


def test_spatial_rebuild_retains_constructor_parameters():
    if not get_bridge().has_cpu_bridge:
        pytest.skip("native CPU bridge unavailable")
    sigma, epsilon = SIGMA.copy(), EPSILON.copy()
    with GPUVerletPlan(
        START, sigma, epsilon, box=BOX, rcut=1.0, skin=0.2, backend="cpu", spatial=True,
    ) as cached:
        sigma[:] = 0.7
        epsilon[:] = 4.0
        with _plan(CONTACT, backend="cpu") as reference:
            _compare(cached.eval(CONTACT), reference.eval(), atol=1e-12)


def test_implicit_spatial_allows_nonorthogonal_evaluation():
    if not get_bridge().has_cpu_bridge:
        pytest.skip("native CPU bridge unavailable")
    n = 4097
    positions = np.zeros((n, 3))
    positions[:, 0] = 2.0 * np.arange(n) + 0.2
    positions[:2] = CONTACT
    periodic = np.array([3.0 * n, 8.0, 8.0])
    tilted = np.diag(periodic)
    tilted[0, 1] = 0.2
    parameters = dict(sigma=np.full(n, 0.5), epsilon=np.ones(n), rcut=1.0, backend="cpu")
    with GPUVerletPlan(positions, box=periodic, **parameters) as cached:
        assert cached.uses_spatial_tiles
        original_ptr = cached._ptr
        with GPUVerletPlan(positions, box=tilted, spatial=False, **parameters) as reference:
            _compare(cached.eval(box=tilted), reference.eval(), atol=1e-12)
        assert cached._ptr == original_ptr and cached.uses_spatial_tiles


def test_implicit_spatial_preserves_bonded_native_batch():
    profile = probe_hardware()
    if profile.backend != "metal" or not profile.has_gpu:
        pytest.skip("Metal bridge required")
    n = 4097
    positions = np.zeros((n, 3))
    positions[:, 0] = 2.0 * np.arange(n) + 0.2
    positions[:2] = CONTACT
    box = np.array([3.0 * n, 8.0, 8.0])
    parameters = dict(sigma=np.full(n, 0.5), epsilon=np.ones(n), rcut=1.0, backend="metal")
    state = (positions, np.zeros_like(positions), np.ones(n), 0.001, 1)
    with GPUVerletPlan(positions, box=box, **parameters) as cached:
        assert cached.uses_streaming_tiles
        with GPUVerletPlan(positions, box=box, spatial=False, **parameters) as reference:
            expected = reference.run_batched_steps(*state, bonds=[(0, 1, 2.0, 0.6)])
        actual = cached.run_batched_steps(*state, bonds=[(0, 1, 2.0, 0.6)])
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-6, rtol=0.0)
        assert cached.uses_streaming_tiles
