"""Profile existing Metal and authored AMBER dynamics without changing the update paths.

Use PYTHONPATH=python to run the neutral and DSF modes. For authored AMBER,
also add studio/backend and install OpenMM and ParmEd in the environment.
Pass --memory-guard --allow-large for large Metal workloads.

Samples report a median and p95 for each interval independently. The native
wall interval includes CPU work and GPU waiting. GPU timestamps overlap the
wait, so these columns must not be added. Split mode adds a second command
buffer to isolate the diagnostic reduction interval. Use ordinary or combined
mode for step throughput, and treat file-close timings as buffered I/O.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import ctypes
from functools import wraps
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from biology_mm import _spatial_tiles, probe_hardware
from biology_mm.native import GPUVerletPlan, get_bridge
from biology_mm.trajectory_io import write_dcd
from laptop_spatial_lj import (
    DT, EPSILON, SIGMA, SKIN, checkerboard_charges, emit, guard_memory, lattice, mac_memory,
    make_plan, peak_rss_bytes, step,
)


class PhaseTimers:
    def __init__(self):
        self.total = defaultdict(float)

    def wrap(self, name, operation):
        @wraps(operation)
        def timed(*args, **kwargs):
            started = perf_counter()
            try:
                return operation(*args, **kwargs)
            finally:
                self.total[name] += perf_counter() - started
        return timed

    def pop(self):
        sample = self.total
        self.total = defaultdict(float)
        return sample


class TimedTileNumpy:
    """Replace only the tile module's NumPy binding in this offline benchmark."""

    def __init__(self, timers):
        self.argsort = timers.wrap("cpu_tile_sort", np.argsort)

    def __getattr__(self, name):
        return getattr(np, name)


class NativePhaseSampler:
    def __init__(self, gpu, mode):
        try:
            self.set_profiling = gpu.xbt_gpu_verlet_plan_set_profiling
            self.read_timing = gpu.xbt_gpu_verlet_plan_read_phase_times
        except AttributeError as exc:
            raise RuntimeError("Rebuild the Metal library to enable native phase profiling") from exc
        self.set_profiling.argtypes = (ctypes.c_void_p, ctypes.c_int)
        self.set_profiling.restype = None
        self.read_timing.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_size_t)
        self.read_timing.restype = ctypes.c_int
        self.mode = 2 if mode == "split" else 1
        self.labels = (
            "native_host_pack_to_metal",
            "native_host_encode_commands",
            "metal_pair_command" if mode == "split" else "metal_pair_and_reduction_command",
            "metal_reduction_command" if mode == "split" else None,
            "native_submit_and_wait_includes_gpu",
            "native_host_force_readback",
            "native_host_setup",
        )
        self.results = (ctypes.c_double * len(self.labels))()

    def enable_after_create(self, create):
        @wraps(create)
        def enabled(*args, **kwargs):
            ptr = create(*args, **kwargs)
            if ptr:
                self.set_profiling(ptr, self.mode)
            return ptr
        return enabled

    def read(self, plan):
        status = self.read_timing(plan._ptr, self.results, len(self.results))
        if status <= 0:
            raise RuntimeError(f"Native phase read failed (status {status})")
        return {
            phase: value for phase, value in zip(self.labels, self.results)
            if phase is not None and math.isfinite(value) and value > 0
        }


def summary(samples):
    return {
        key: {
            "median_ms": 1000 * float(np.median(values)),
            "p95_ms": 1000 * float(np.quantile(values, 0.95)),
            "samples": len(values),
        }
        for key, values in samples.items()
    }


def subtract(sample, parent, *children):
    return max(0.0, sample[parent] - sum(sample[child] for child in children))


def profile_export(positions, box, dt, count, samples):
    """Measure frame encoding and OS file close separately from dynamics."""
    if not count:
        return
    with TemporaryDirectory(prefix="biology-mm-phase-export-") as directory:
        trajectory = Path(directory) / "profile.dcd"
        for _ in range(count):
            started = perf_counter()
            write_dcd(trajectory, positions, boxes=box, dt_ps=dt)
            samples["dcd_encode_file_close"].append(perf_counter() - started)


def profile_metal(args):
    shape = tuple(args.shape)
    n = math.prod(shape)
    hardware = probe_hardware()
    if not (hardware.has_gpu and hardware.backend == "metal"):
        raise RuntimeError("This benchmark requires a real Metal device")
    memory = mac_memory()
    if n > 100_000 and (
        not args.allow_large or (memory["system_memory_free_pct"] or 0) < 40
    ):
        raise RuntimeError("Large runs require --allow-large and at least 40% free memory")

    positions, velocities, box = lattice(shape)
    sigma = np.full(n, SIGMA)
    epsilon = np.full(n, EPSILON)
    charges = checkerboard_charges(shape) if args.model == "dsf" else None
    timers = PhaseTimers()
    gpu = get_bridge().gpu
    native = NativePhaseSampler(gpu, args.native_profile) if args.native_profile else None
    eval_name = "xbt_gpu_verlet_plan_eval"
    create_name = "xbt_gpu_verlet_plan_create_streaming"
    hooks = (
        (GPUVerletPlan, "eval", "python_eval_inclusive"),
        (GPUVerletPlan, "_refresh_spatial_tiles", "python_skin_inclusive"),
        (_spatial_tiles, "build_orthorhombic_tiles", "cpu_tiles_inclusive"),
        (_spatial_tiles, "_cell_keys", "cpu_tile_bin"),
        (gpu, eval_name, "native_eval_inclusive"),
        (gpu, create_name, "native_plan_create"),
    )

    samples = defaultdict(list)
    rebuild_samples = defaultdict(list)
    with ExitStack() as stack:
        if not args.plain:
            for target, name, label in hooks:
                wrapped = timers.wrap(label, getattr(target, name))
                if native is not None and name == create_name:
                    wrapped = native.enable_after_create(wrapped)
                stack.enter_context(patch.object(target, name, wrapped))
            stack.enter_context(patch.object(_spatial_tiles, "np", TimedTileNumpy(timers)))
        plan = stack.enter_context(make_plan(positions, sigma, epsilon, box, charges))
        build_sample = timers.pop()
        _, forces, _ = plan.eval(positions, box, compute_virial=False)
        for index in range(args.warmup + args.samples):
            timers.pop()
            started = perf_counter()
            energy, forces = step(plan, positions, velocities, forces, box)
            elapsed = perf_counter() - started
            sample = timers.pop()
            if index < args.warmup:
                continue
            samples["total"].append(elapsed)
            if not args.plain:
                samples["host_integrator_and_residual"].append(max(0.0, elapsed - sample["python_eval_inclusive"]))
                samples["host_eval_setup_and_allocations"].append(subtract(sample, "python_eval_inclusive", "python_skin_inclusive", "native_eval_inclusive"))
                samples["host_skin_check"].append(subtract(sample, "python_skin_inclusive", "cpu_tiles_inclusive", "native_plan_create"))
                samples["native_eval_includes_pack_gpu_readback"].append(sample["native_eval_inclusive"])
                if sample["native_plan_create"]:
                    samples["natural_rebuild_inclusive"].append(sample["python_skin_inclusive"])
            if native is not None:
                for name, seconds in native.read(plan).items():
                    samples[name].append(seconds)
        for _ in range(args.rebuild_samples):
            # Rigid translation preserves separations while forcing the skin check to rebuild.
            positions[:, 0] += SKIN
            np.remainder(positions, box, out=positions)
            timers.pop()
            plan.eval(positions, box, compute_virial=False)
            sample = timers.pop()
            if not sample["native_plan_create"]:
                raise RuntimeError("Rigid-translation sample did not rebuild")
            rebuild_samples["rebuild_and_skin"].append(sample["python_skin_inclusive"])
            rebuild_samples["tile_periodic_binning"].append(sample["cpu_tile_bin"])
            rebuild_samples["tile_stable_sort"].append(sample["cpu_tile_sort"])
            rebuild_samples["tile_candidate_work_and_residual"].append(
                subtract(sample, "cpu_tiles_inclusive", "cpu_tile_bin", "cpu_tile_sort"),
            )
            rebuild_samples["native_plan_create"].append(sample["native_plan_create"])

    profile_export(positions, np.diag(box), DT, args.export_samples, samples)
    emit("phase_profile", model=args.model, shape=shape, atoms=n, backend=hardware.device_name,
         warmup=args.warmup, instrumented=not args.plain, dt_ps=DT, final_energy=energy,
         native_profile=args.native_profile,
         unavailable_native_phases=[] if native is None else [
             phase for phase in native.labels if phase is not None and not samples.get(phase)
         ],
         peaks={"process_rss_bytes": peak_rss_bytes(), **mac_memory()},
         step=summary(samples), forced_rebuild=summary(rebuild_samples),
         initial_plan_phases_ms={key: value * 1000 for key, value in build_sample.items()})


def write_aqueous_amber(directory):
    """Generate a small periodic explicit-water fixture with sodium and chloride."""
    import openmm as mm
    from openmm import app, unit
    import parmed
    from random import getstate, seed, setstate

    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    rng_state = getstate()
    try:
        seed(80341)
        modeller.addSolvent(forcefield, boxSize=mm.Vec3(2.25, 2.25, 2.25) * unit.nanometer,
                            ionicStrength=0.5 * unit.molar)
    finally:
        setstate(rng_state)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, constraints=None,
                                     rigidWater=False, removeCMMotion=False)
    source = parmed.openmm.load_topology(modeller.topology, system, xyz=modeller.positions)
    amber = parmed.amber.AmberParm.from_structure(source)
    amber.velocities = np.random.default_rng(80341).normal(0.0, 0.3, (len(amber.atoms), 3))
    topology = Path(directory) / "aqueous.prmtop"
    restart = Path(directory) / "aqueous.rst7"
    amber.write_parm(str(topology))
    amber.save(str(restart), format="rst7")
    return topology, restart


def profile_authored(args):
    import openmm
    import parmed

    from trium_studio.authored_amber import AuthoredAmberModel
    from trium_studio.engine_core import SimulationSession
    from trium_studio.structure_loader import load_structure_pair_from_bytes

    timers = PhaseTimers()
    samples = defaultdict(list)
    with TemporaryDirectory(prefix="biology-mm-aqueous-phase-") as directory, ExitStack() as stack:
        topology, restart = write_aqueous_amber(directory)
        top_bytes, restart_bytes = topology.read_bytes(), restart.read_bytes()
        system, metadata = load_structure_pair_from_bytes(top_bytes, topology.name, restart_bytes, restart.name)
        started = perf_counter()
        model = AuthoredAmberModel.from_bytes(top_bytes, restart_bytes)
        stack.callback(model.close)
        setup_time = perf_counter() - started
        sim = SimulationSession(system, mode="authored_amber", dt=0.001, temperature=0.0,
                                authored_model=model, structure_metadata=metadata, max_history=4)
        if not args.plain:
            for target, member, label in (
                (model, "evaluate", "authored_openmm_eval"),
                (sim, "_record_history", "studio_history"),
                (sim, "get_metrics", "studio_metrics"),
            ):
                stack.enter_context(patch.object(target, member, timers.wrap(label, getattr(target, member))))
        for index in range(args.warmup + args.samples):
            timers.pop()
            started = perf_counter()
            metrics = sim.step()
            elapsed = perf_counter() - started
            sample = timers.pop()
            if index < args.warmup:
                continue
            samples["total_without_export"].append(elapsed)
            if not args.plain:
                for name, seconds in sample.items():
                    samples[name].append(seconds)
                samples["host_integration_and_residual"].append(max(0.0, elapsed - sum(sample.values())))
        profile_export(sim.positions, sim.box_H, sim.dt, args.export_samples, samples)
        emit("phase_profile", model="authored", atoms=system.n_atoms,
             backend=model.platform_name, nonbonded_method=model.nonbonded_method,
             openmm_version=openmm.__version__, parmed_version=parmed.__version__,
             setup_ms=1000 * setup_time, warmup=args.warmup, instrumented=not args.plain,
             dt_ps=sim.dt, final_energy=metrics["potential_energy"], step=summary(samples),
             peaks={"process_rss_bytes": peak_rss_bytes(), **mac_memory()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("neutral", "dsf", "authored"), default="neutral")
    parser.add_argument("--shape", type=int, nargs=3, default=(20, 20, 25))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--rebuild-samples", type=int, default=3)
    parser.add_argument("--plain", action="store_true", help="disable phase timings to assess instrumentation cost")
    parser.add_argument("--native-profile", choices=("combined", "split"),
                        help="read optional native timings (split adds diagnostic GPU synchronization)")
    parser.add_argument("--allow-large", action="store_true")
    parser.add_argument("--memory-guard", action="store_true",
                        help="watch the child process and stop on low host memory or high RSS")
    parser.add_argument("--export-samples", type=int, default=0,
                        help="time separate one-frame DCD writes after the dynamics measurement")
    args = parser.parse_args()
    if min(args.shape) <= 0 or args.samples < 1 or min(args.warmup, args.rebuild_samples, args.export_samples) < 0:
        parser.error("shape and samples must be positive, other sample counts nonnegative")
    if args.plain:
        args.rebuild_samples = 0
    if args.native_profile and (args.plain or args.model == "authored"):
        parser.error("--native-profile requires instrumented Metal dynamics")
    if args.memory_guard:
        child_args = [arg for arg in sys.argv[1:] if arg != "--memory-guard"]
        return guard_memory([sys.executable, __file__, *child_args])
    if args.model == "authored":
        profile_authored(args)
    else:
        profile_metal(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
