"""Exercise compact resident integration and diagnostics through the native ABI."""

import ctypes as ct

import numpy as np
import pytest

from biology_mm.native import GPUVerletPlan, probe_hardware


_DoublePtr = ct.POINTER(ct.c_double)


def _ptr(array):
    return array.ctypes.data_as(_DoublePtr)


@pytest.fixture
def compact_plan():
    profile = probe_hardware()
    if not profile.has_gpu or profile.backend != "metal":
        pytest.skip("Apple Metal required")

    def create(reference, lengths, epsilon=0.0):
        plan = GPUVerletPlan(
            reference, np.full(len(reference), 0.34), np.full(len(reference), epsilon),
            box=np.diag(lengths), rcut=1.0, skin=0.2, backend="metal", spatial=True,
        )
        assert plan.using_gpu and plan.uses_streaming_tiles
        return plan

    return create


def _native_step(plan, q, p, reference, lengths):
    run = plan._bridge.gpu.xbt_gpu_md_spatial_batch_run
    run.argtypes = [
        ct.c_void_p, _DoublePtr, _DoublePtr, _DoublePtr, _DoublePtr, _DoublePtr,
        _DoublePtr, ct.c_double, ct.c_double, ct.c_int, _DoublePtr,
        _DoublePtr, _DoublePtr, ct.POINTER(ct.c_int),
    ]
    run.restype = ct.c_int
    inv_mass = np.full(len(q), 0.5)
    matrix = np.diag(lengths)
    forces = np.full_like(q, -42)
    potential, kinetic = ct.c_double(-42), ct.c_double(-42)
    completed = ct.c_int(-1)
    status = run(
        plan._ptr, _ptr(q), _ptr(p), _ptr(inv_mass), _ptr(reference), _ptr(matrix), None,
        0.2, 0.01, 1, _ptr(forces), ct.byref(potential), ct.byref(kinetic), ct.byref(completed),
    )
    return status, completed.value, forces, potential.value, kinetic.value


@pytest.mark.parametrize("length", [8.3, 8.7])
@pytest.mark.parametrize("forward", [True, False])
def test_native_resident_wraps_sub_float32_displacement_at_box_seam(compact_plan, length, forward):
    lengths = np.array([length, 6.0, 7.0])
    reference = np.array([[length - 2e-8 if forward else 2e-9, 0.2, 0.2], [0.55, 0.2, 0.2]])
    q = reference.copy()
    p = np.zeros_like(q)
    p[0, 0] = 8e-6 if forward else -4e-6
    expected = np.remainder(q + 0.005 * p, lengths)

    with compact_plan(reference, lengths) as plan:
        status, completed, _, _, _ = _native_step(plan, q, p, reference, lengths)

    assert (status, completed) == (1, 1)
    assert np.all(q >= 0.0) and np.all(q < lengths)
    np.testing.assert_allclose(q, expected, rtol=0, atol=2e-12)


def test_native_invalid_cell_preserves_host_outputs(compact_plan):
    lengths = np.array([8.3, 6.0, 7.0])
    reference = np.array([[0.2, 0.2, 0.2], [0.55, 0.2, 0.2]])
    q, p = reference.copy(), np.full_like(reference, 0.03)
    with compact_plan(reference, lengths) as plan:
        changed = lengths + np.array([1.0, 0.0, 0.0])
        status, completed, forces, potential, kinetic = _native_step(plan, q, p, reference, changed)

    assert (status, completed, potential, kinetic) == (0, -1, -42, -42)
    np.testing.assert_array_equal(q, reference)
    np.testing.assert_array_equal(p, np.full_like(p, 0.03))
    np.testing.assert_array_equal(forces, np.full_like(forces, -42))


def test_native_split_diagnostic_preserves_energy_and_forces(compact_plan):
    lengths = np.array([8.3, 6.0, 7.0])
    reference = np.array([[0.2, 0.2, 0.2], [0.55, 0.2, 0.2]])
    with compact_plan(reference, lengths, epsilon=0.8) as plan:
        baseline, base_forces, _ = plan.eval(reference, lengths)
        lib = plan._bridge.gpu
        configure = lib.xbt_gpu_verlet_plan_set_profiling
        configure.argtypes = [ct.c_void_p, ct.c_int]
        configure.restype = None
        read = lib.xbt_gpu_verlet_plan_read_phase_times
        read.argtypes = [ct.c_void_p, _DoublePtr, ct.c_size_t]
        read.restype = ct.c_int
        seconds = np.zeros(7)
        assert read(plan._ptr, _ptr(seconds), len(seconds)) == 0
        configure(plan._ptr, 2)
        diagnostic, forces, _ = plan.eval(reference, lengths)
        assert read(plan._ptr, _ptr(seconds), len(seconds)) == 1

    # GPU timestamps may be unavailable at runtime on some Metal environments.
    host_phases = seconds[[0, 1, 4, 5, 6]]
    assert np.all(np.isfinite(host_phases) & (host_phases >= 0.0))
    assert seconds[4] > 0.0
    assert all(np.isnan(seconds[j]) or seconds[j] > 0.0 for j in (2, 3))
    np.testing.assert_allclose(diagnostic, baseline, rtol=0, atol=1e-6)
    np.testing.assert_allclose(forces, base_forces, rtol=0, atol=1e-6)
