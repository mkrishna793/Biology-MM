import numpy as np
import pytest

mm = pytest.importorskip("openmm")
pytest.importorskip("parmed")

from test_authored_amber_model import amber_pair, reference
from trium_studio.authored_amber import AuthoredAmberError, AuthoredAmberModel


def test_tighter_periodic_pme_agrees_with_reference_and_improves_force_accuracy(tmp_path):
    topology, restart, source = amber_pair(tmp_path, periodic=True, spring=9000)
    nonbonded = next(force for force in source.getForces() if isinstance(force, mm.NonbondedForce))
    nonbonded.setCutoffDistance(0.95)
    default = AuthoredAmberModel.from_bytes(topology, restart)
    tighter = AuthoredAmberModel.from_bytes(topology, restart, ewald_error_tolerance=1e-6)
    try:
        assert default.rcut_nm == tighter.rcut_nm
        assert tighter.rcut_nm == pytest.approx(0.95)
        assert default.ewald_error_tolerance == pytest.approx(5e-4)
        assert tighter.ewald_error_tolerance == 1e-6
        coordinates = tighter.positions_nm.copy()
        coordinates[-1] = [0.91, 0.61, 0.56]
        energy, forces = tighter.evaluate(coordinates)
        nonbonded.setEwaldErrorTolerance(1e-6)
        expected_u, expected_f = reference(source, coordinates)
        assert energy == pytest.approx(expected_u, abs=2e-6)
        np.testing.assert_allclose(forces, expected_f, atol=2e-6, rtol=0)

        nonbonded.setEwaldErrorTolerance(1e-8)
        oracle_u, oracle_f = reference(source, coordinates)
        default_energy, default_forces = default.evaluate(coordinates)
        assert np.max(np.abs(forces - oracle_f)) < 0.1 * np.max(np.abs(default_forces - oracle_f))
        assert abs(energy - oracle_u) < 0.1 * abs(default_energy - oracle_u)
    finally:
        default.close()
        tighter.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -1e-6, 0.5])
def test_unsupported_pme_tolerances_fail_clearly(tmp_path, value):
    topology, restart, _ = amber_pair(tmp_path, periodic=True, spring=9000)
    with pytest.raises(AuthoredAmberError, match="PME error tolerance"):
        AuthoredAmberModel.from_bytes(topology, restart, ewald_error_tolerance=value)


def test_vacuum_has_no_pme_tolerance(tmp_path):
    topology, restart, _ = amber_pair(tmp_path, periodic=False, spring=9000)
    with pytest.raises(AuthoredAmberError, match="periodic PME"):
        AuthoredAmberModel.from_bytes(topology, restart, ewald_error_tolerance=1e-6)
