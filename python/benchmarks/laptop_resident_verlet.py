"""Compare compact Metal resident integration with the Float64 host integrator."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from biology_mm import probe_hardware
from laptop_spatial_lj import (
    EPSILON, MASS, SIGMA, bounded_lattice_reference, checkerboard_charges,
    compare, emit, guard_memory, lattice, make_plan, max_abs_difference,
    max_finite_magnitude, peak_rss_bytes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, required=True)
    parser.add_argument("--mode", choices=("host", "resident"), required=True)
    parser.add_argument("--dsf", action="store_true")
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch-steps", type=int, default=8)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare-host", type=Path)
    parser.add_argument("--memory-guard", action="store_true")
    args = parser.parse_args()
    if min(args.shape) < 6 or args.batches < 1 or args.batch_steps < 1 or args.warmup < 0:
        parser.error("use lattice edges >=6, positive batch counts and nonnegative warmup")
    if not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("dt must be positive and finite")
    if args.memory_guard:
        command = [sys.executable, __file__, *(arg for arg in sys.argv[1:] if arg != "--memory-guard")]
        sys.exit(guard_memory(command))

    shape = tuple(args.shape)
    n = math.prod(shape)
    profile = probe_hardware()
    if not profile.has_gpu or profile.backend != "metal":
        raise RuntimeError("this benchmark requires Apple Metal")
    q, v, box = lattice(shape)
    p = v * MASS
    del v
    masses = np.full(n, MASS)
    charges = checkerboard_charges(shape) if args.dsf else None
    emit("start", atoms=n, shape=shape, model="lj+dsf" if args.dsf else "lj",
         device=profile.device_name, dt_ps=args.dt, mode=args.mode)

    with make_plan(q, np.full(n, SIGMA), np.full(n, EPSILON), box, charges) as plan:
        energy, init_force, _ = plan.eval(q, box=box, compute_virial=False)
        baseline_total = energy + float(0.5 * np.einsum("ij,ij->", p, p) / MASS)
        del init_force
        timings = []
        resident_steps = host_steps = 0
        drift_band = 0.0
        counts = ([args.warmup] if args.warmup else []) + [args.batch_steps] * args.batches
        for index, count in enumerate(counts):
            started = perf_counter()
            result = plan.run_batched_steps(q, p, masses, args.dt, count, resident=args.mode == "resident")
            elapsed = perf_counter() - started
            q, p = result["positions"], result["momenta"]
            drift_band = max(drift_band, abs(result["total_energy"] - baseline_total) / n)
            if not (args.warmup and index == 0):
                timings.append(elapsed / count)
                resident_steps += result["resident_steps"]
                host_steps += result["host_steps"]
                emit("batch", count=count, wall_seconds=elapsed, resident_steps=result["resident_steps"],
                     host_steps=result["host_steps"])
            del result
        if args.mode == "resident" and resident_steps == 0:
            raise RuntimeError("no timed step used the resident kernel")
        emit("timing", samples=len(timings), measured_steps=args.batches * args.batch_steps,
             median_seconds_per_step=float(np.median(timings)), p95_seconds_per_step=float(np.percentile(timings, 95)),
             resident_steps=resident_steps, host_steps=host_steps, rss_bytes=peak_rss_bytes(),
             boundary_drift_kj_mol_per_atom=drift_band)
        actual = plan.eval(q, box=box)

    max_finite_magnitude(q)
    max_finite_magnitude(p)
    max_finite_magnitude(actual[1])
    if args.compare_host:
        with np.load(args.compare_host, allow_pickle=False) as expected:
            if not (np.array_equal(expected["shape"], shape) and float(expected["dt"]) == args.dt
                    and int(expected["steps"]) == sum(counts) and bool(expected["dsf"]) == args.dsf):
                raise ValueError("host state must use the same model, lattice, timestep and step count")
            position_error = max_abs_difference(q, expected["q"])
            velocity_error = max_abs_difference(p, expected["p"]) / MASS
            emit("host_trajectory", max_position_error_nm=position_error, max_velocity_error_nm_ps=velocity_error)
            if position_error > 5e-7 or velocity_error > 5e-6:
                raise RuntimeError("resident trajectory diverged beyond the Float64 host acceptance band")
            compare("host_force_cell", actual, (float(expected["energy"]), expected["force"], expected["cell"]))
    if args.reference:
        compare("float64_reference", actual, bounded_lattice_reference(q, box, charges=charges))
    if args.save:
        with args.save.open("xb") as output:
            np.savez(output, shape=shape, dt=args.dt, steps=sum(counts), dsf=args.dsf,
                     q=q, p=p, energy=actual[0], force=actual[1], cell=actual[2])
    emit("process_end", rss_bytes=peak_rss_bytes())


if __name__ == "__main__":
    main()
