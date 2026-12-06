import numpy as np
import pytest

from biology_mm import GPUVerletPlan, probe_hardware


def make_plan(positions, box, *, skin=0.2, charged=False):
    charges = np.array([0.12, -0.12]) if charged else None
    return GPUVerletPlan(
        positions, np.full(2, 0.34), np.full(2, 0.997), charges,
        box=box, skin=skin, rcut=1.0, alpha_dsf=0.35 if charged else 0.0,
        backend="metal", spatial=True,
    )


@pytest.mark.parametrize("charged", [False, True])
def test_spatial_resident_keeps_tiny_motion_at_large_absolute_coordinates(charged):
    if probe_hardware().backend != "metal":
        pytest.skip("Apple Metal required")
    box = np.full(3, 120.0)
    q = np.array([[111.125, 113.600, 117.6], [111.955, 113.720, 117.65]])
    p = np.array([[0.023, -0.036, 0.002], [-0.015, 0.006, 0.017]])
    masses = np.full(2, 39.948)
    with make_plan(q, box, charged=charged) as plan:
        assert plan.uses_streaming_tiles and plan.using_gpu
        expected = plan.run_batched_steps(q, p, masses, 0.001, 40, resident=False)
        result = plan.run_batched_steps(q, p, masses, 0.001, 40, resident=True)
        assert result["resident_steps"] == 40
        assert result["host_steps"] == 0
        np.testing.assert_allclose(result["positions"], expected["positions"], atol=5e-8, rtol=0)
        np.testing.assert_allclose(result["momenta"], expected["momenta"], atol=2e-7, rtol=0)
        np.testing.assert_allclose(result["forces"], expected["forces"], atol=5e-5, rtol=0)
        assert result["potential_energy"] == pytest.approx(expected["potential_energy"], abs=5e-5)
        u, force, cell = plan.eval(result["positions"], box=box)
        assert abs(cell[0, 0]) > 0
        np.testing.assert_allclose(result["forces"], force, atol=5e-5, rtol=0)
        assert result["potential_energy"] == pytest.approx(u, abs=5e-5)


def test_resident_spatial_crosses_skin_then_rebuilds_and_resumes():
    if probe_hardware().backend != "metal":
        pytest.skip("Apple Metal required")
    box = np.full(3, 8.0)
    positions = np.array([[0.05, 0.3, 0.4], [6.81, 0.31, 0.42]])
    momentum = np.array([[-0.2, 0, 0], [0.28, 0, 0]])
    masses = np.ones(2)
    with make_plan(positions, box, skin=0.14) as host_plan, make_plan(positions, box, skin=0.14) as resident_plan:
        expected = host_plan.run_batched_steps(positions, momentum, masses, 0.1, 11, resident=False)
        result = resident_plan.run_batched_steps(positions, momentum, masses, 0.1, 11, resident=True)
        assert result["resident_steps"] >= 2
        assert result["host_steps"] >= 1
        assert result["resident_steps"] + result["host_steps"] == 11
        np.testing.assert_allclose(result["positions"], expected["positions"], atol=5e-6, rtol=0)
        np.testing.assert_allclose(result["momenta"], expected["momenta"], atol=5e-6, rtol=0)
        np.testing.assert_allclose(result["forces"], expected["forces"], atol=5e-5, rtol=0)
        assert result["potential_energy"] == pytest.approx(expected["potential_energy"], abs=5e-5)


def test_resident_verlet_step_halving_converges_to_float64_trajectory():
    if probe_hardware().backend != "metal":
        pytest.skip("Apple Metal required")
    box = np.full(3, 120.0)
    q = np.array([[111.125, 113.6, 117.6], [111.49, 113.72, 117.65]])
    p = np.array([[1.25, -1.8, 0.2], [-1.2, 0.6, 0.4]])
    mass = 39.948

    def force(positions):
        displacement = positions[0] - positions[1]
        radius = np.linalg.norm(displacement)
        sr6 = (0.34 / radius) ** 6
        sc6 = 0.34**6
        radial = 24 * 0.997 * ((2 * sr6**2 - sr6) / radius + sc6 - 2 * sc6**2)
        first = radial * displacement / radius
        return np.array([first, -first])

    reference_q, reference_v = q.copy(), p / mass
    dt = 0.000025
    reference_f = force(reference_q)
    for _ in range(6400):
        reference_v += (0.5 * dt / mass) * reference_f
        reference_q += dt * reference_v
        reference_f = force(reference_q)
        reference_v += (0.5 * dt / mass) * reference_f

    with make_plan(q, box) as plan:
        coarse = plan.run_batched_steps(q, p, np.full(2, mass), 0.016, 10, resident=True)
        fine = plan.run_batched_steps(q, p, np.full(2, mass), 0.008, 20, resident=True)
        assert coarse["resident_steps"] == 10 and fine["resident_steps"] == 20
        coarse_q_error = np.max(np.abs(coarse["positions"] - reference_q))
        fine_q_error = np.max(np.abs(fine["positions"] - reference_q))
        coarse_v_error = np.max(np.abs(coarse["momenta"] / mass - reference_v))
        fine_v_error = np.max(np.abs(fine["momenta"] / mass - reference_v))
        assert fine_q_error < 0.4 * coarse_q_error
        assert fine_v_error < 0.4 * coarse_v_error
