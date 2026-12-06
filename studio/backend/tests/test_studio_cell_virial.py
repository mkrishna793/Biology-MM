import numpy as np
import pytest

from biology_mm import AtomicSystem, probe_hardware
from trium_studio.engine_core import SimulationSession


SIGMA = 0.34
EPSILON = 0.997
CUTOFF = 1.0


def potential_and_force(displacement):
    radius = np.linalg.norm(displacement)
    sr6 = (SIGMA / radius) ** 6
    sc6 = (SIGMA / CUTOFF) ** 6
    cutoff_slope = 24 * EPSILON * (sc6 - 2 * sc6**2) / CUTOFF
    potential = 4 * EPSILON * (sr6**2 - sr6 - sc6**2 + sc6) - (radius - CUTOFF) * cutoff_slope
    radial_force = 24 * EPSILON * (2 * sr6**2 - sr6) / radius + cutoff_slope
    return potential, radial_force * displacement / radius


def session_for_box(box):
    q = np.array([[1.0, 1.5, 1.8], [1.25, 1.68, 2.29]])
    system = AtomicSystem(q, np.full(2, 39.948), np.zeros(2), tuple(np.diag(box)), ["Ar", "Ar"], [], units="md")
    return SimulationSession(system, sigma=np.full(2, SIGMA), epsilon=np.full(2, EPSILON), rcut=CUTOFF, temperature=0)


def test_studio_native_cell_derivative_is_converted_to_virial_under_skew_cell():
    box = np.array([[5.0, 0.7, 0.5], [0.0, 6.0, 0.4], [0.0, 0.0, 7.0]])
    session = session_for_box(box)
    try:
        if session._gpu_plan is None:
            pytest.skip("native Verlet bridge required")
        q = session.positions.copy()
        fraction = np.linalg.solve(box, q[0] - q[1])
        cell_gradient = np.empty((3, 3))
        h = 1e-5
        for index in np.ndindex(box.shape):
            perturbation = np.zeros_like(box)
            perturbation[index] = h
            plus = potential_and_force((box + perturbation) @ fraction)[0]
            minus = potential_and_force((box - perturbation) @ fraction)[0]
            cell_gradient[index] = (plus - minus) / (2 * h)
        expected_energy, expected_force = potential_and_force(q[0] - q[1])
        expected_virial = np.outer(q[0] - q[1], expected_force)
        np.testing.assert_allclose(-box @ cell_gradient.T, expected_virial, atol=4e-10)

        session.box_H[:] = box
        session._evaluate_state()
        assert session.potential_energy == pytest.approx(expected_energy, abs=2e-5)
        np.testing.assert_allclose(session.forces, [expected_force, -expected_force], atol=2e-5)
        np.testing.assert_allclose(session.virial, expected_virial, atol=2e-5)
        volume = np.linalg.det(box)
        cell_plus, cell_minus = (1 + h) * box, (1 - h) * box
        u_plus = potential_and_force(cell_plus @ fraction)[0]
        u_minus = potential_and_force(cell_minus @ fraction)[0]
        pressure_from_energy = -(u_plus - u_minus) / (np.linalg.det(cell_plus) - np.linalg.det(cell_minus))
        assert np.trace(session.virial) / (3 * volume) == pytest.approx(pressure_from_energy, abs=1e-7)
        metrics = session.get_metrics()
        assert metrics["stress_zz"] == pytest.approx(expected_virial[2, 2] / volume, abs=1e-7)
        assert metrics["stress_unit"] == "kJ/mol/nm^3"
        assert metrics["volume_unit"] == "nm^3"
        session.efield_z = 0.1
        assert session.get_metrics()["stress_zz"] is None
    finally:
        session.close()


def test_studio_native_batched_step_updates_virial_after_position_change():
    if probe_hardware().backend != "metal":
        pytest.skip("Apple Metal required")
    box = np.diag([5.0, 6.0, 7.0])
    session = session_for_box(box)
    try:
        assert session._gpu_plan.using_gpu
        initial = session.virial.copy()
        session.momenta[1, 2] = 25.0
        metrics = session.step(10, apply_thermostat=False)
        d = session.positions[0] - session.positions[1]
        expected_energy, expected_force = potential_and_force(d)
        expected_virial = np.outer(d, expected_force)
        assert metrics["step"] == 10
        assert abs(expected_virial[2, 2] - initial[2, 2]) > 0.01
        assert metrics["potential_energy"] == pytest.approx(expected_energy, abs=2e-5)
        np.testing.assert_allclose(session.virial, expected_virial, atol=2e-5)
    finally:
        session.close()
