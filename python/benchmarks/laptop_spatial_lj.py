#!/usr/bin/env python3
"""Time and validate fixed-topology Lennard-Jones and cutoff DSF dynamics on Metal."""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from biology_mm import GPUVerletPlan, probe_hardware

SPACING = 0.4
SIGMA = 0.34
EPSILON = 0.997
CUTOFF = 1.0
SKIN = 0.18
MASS = 39.948
DT = 0.001
DSF_ALPHA = 0.35
CHARGE_MAGNITUDE = 0.15
COULOMB_PREFACTOR = 138.935456
DSF_CUTOFF_KERNEL = math.erfc(DSF_ALPHA * CUTOFF) / CUTOFF
DSF_RADIAL_FACTOR = 2.0 * DSF_ALPHA / math.sqrt(math.pi)
DSF_CUTOFF_DERIVATIVE = -(
    DSF_CUTOFF_KERNEL + DSF_RADIAL_FACTOR * math.exp(-(DSF_ALPHA * CUTOFF) ** 2)
) / CUTOFF
SEED = 80341
CHUNK = 262_144
ENERGY_ATOL_PER_ATOM = 2e-4
FORCE_ATOL = 1.5e-2
CELL_ATOL = 8e-2
GUARD_RSS_BYTES = 12 * 1024 ** 3
GUARD_FREE_PERCENT = 20


def emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def mac_memory() -> dict[str, int | None]:
    def measure(command: list[str], *, suffix: bool) -> int | None:
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=3)
            part = output.rsplit(":", 1)[-1].strip().rstrip("%") if suffix else output.strip()
            return int(part)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    return {
        "physical_bytes": measure(["/usr/sbin/sysctl", "-n", "hw.memsize"], suffix=False),
        "system_memory_free_pct": measure(["/usr/bin/memory_pressure", "-Q"], suffix=True),
    }


def guard_memory(command: list[str] | None = None) -> int:
    memory = mac_memory()
    free = memory["system_memory_free_pct"]
    if memory["physical_bytes"] is None or free is None or free < GUARD_FREE_PERCENT:
        raise RuntimeError(f"memory guard requires macOS and at least {GUARD_FREE_PERCENT}% free: {memory}")
    emit("memory_guard_start", rss_limit_bytes=GUARD_RSS_BYTES,
         free_limit_pct=GUARD_FREE_PERCENT, **memory)
    if command is None:
        args = [arg for arg in sys.argv[1:] if arg != "--memory-guard"]
        command = [sys.executable, __file__, *args]
    min_free, sampled_peak_rss = free, 0
    with subprocess.Popen(command) as child:
        try:
            while child.poll() is None:
                result = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(child.pid)],
                                        capture_output=True, text=True, timeout=3)
                if result.returncode and child.poll() is not None:
                    break
                rss = int(result.stdout) * 1024
                free = mac_memory()["system_memory_free_pct"]
                if free is None:
                    raise RuntimeError("memory guard could not measure system-wide free memory")
                min_free, sampled_peak_rss = min(free, min_free), max(rss, sampled_peak_rss)
                if rss > GUARD_RSS_BYTES or free < GUARD_FREE_PERCENT:
                    raise RuntimeError(f"memory guard stopped benchmark: RSS {rss} bytes, system free {free}%")
                try:
                    child.wait(timeout=0.75)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                child.kill()
            emit("memory_guard_end", sampled_peak_rss_bytes=sampled_peak_rss, min_system_memory_free_pct=min_free)
    return child.returncode


def lattice_indices(start: int, stop: int, shape: tuple[int, int, int]) -> np.ndarray:
    index = np.arange(start, stop)
    _, ny, nz = shape
    return np.column_stack((index // (ny * nz), index // nz % ny, index % nz))


def lattice(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate disjoint chunks without temporary full-grid coordinate arrays."""
    n = math.prod(shape)
    positions = np.empty((n, 3), dtype=np.float64)
    velocities = np.empty_like(positions)
    box = np.asarray(shape, dtype=np.float64) * SPACING
    rng = np.random.default_rng(SEED)
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        p = positions[start:stop]
        p[:] = (lattice_indices(start, stop, shape) + 0.5) * SPACING
        p += rng.uniform(-0.012, 0.012, size=p.shape)
        velocities[start:stop] = rng.uniform(-0.045, 0.045, size=p.shape)
    return positions, velocities, box


def checkerboard_charges(shape: tuple[int, int, int]) -> np.ndarray:
    if all(edge % 2 for edge in shape):
        raise ValueError("the DSF benchmark requires an even number of lattice sites")
    charges = np.empty(math.prod(shape))
    for start in range(0, len(charges), CHUNK):
        stop = min(start + CHUNK, len(charges))
        parity = lattice_indices(start, stop, shape).sum(axis=1) % 2
        charges[start:stop] = CHARGE_MAGNITUDE * (1 - 2 * parity)
    return charges


def pair_terms(d: np.ndarray, charge_products: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Float64 shifted pair energy and force strictly inside the cutoff."""
    r = np.sqrt(np.einsum("ij,ij->i", d, d))
    sr6 = (SIGMA / r) ** 6
    sc6 = (SIGMA / CUTOFF) ** 6
    u_cut = 4.0 * EPSILON * (sc6 ** 2 - sc6)
    derivative_cut = 24.0 * EPSILON * (sc6 - 2.0 * sc6 ** 2) / CUTOFF
    u = 4.0 * EPSILON * (sr6 ** 2 - sr6) - u_cut - (r - CUTOFF) * derivative_cut
    derivative = 24.0 * EPSILON * (sr6 - 2.0 * sr6 ** 2) / r - derivative_cut
    if charge_products is not None:
        from scipy.special import erfc

        damped = DSF_ALPHA * r
        kernel = erfc(damped) / r
        kernel_derivative = -(kernel + DSF_RADIAL_FACTOR * np.exp(-damped ** 2)) / r
        prefactor = COULOMB_PREFACTOR * charge_products
        u += prefactor * (kernel - DSF_CUTOFF_KERNEL - (r - CUTOFF) * DSF_CUTOFF_DERIVATIVE)
        derivative += prefactor * (kernel_derivative - DSF_CUTOFF_DERIVATIVE)
    return u, (-derivative / r)[:, None] * d


def dsf_self_energy(charges: np.ndarray | None) -> float:
    if charges is None:
        return 0.0
    coefficient = COULOMB_PREFACTOR * (0.5 * DSF_CUTOFF_KERNEL + 0.5 * DSF_RADIAL_FACTOR)
    return -coefficient * float(np.dot(charges, charges))


def interacting_displacements(origin: np.ndarray, other: np.ndarray,
                              box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact minimum-image candidates without using a production neighbor list."""
    d = origin - other
    d -= box * np.rint(d / box)
    r2 = np.einsum("ij,ij->i", d, d)
    mask = (r2 > 0.0) & (r2 < CUTOFF ** 2)
    return d[mask], mask


def independent_reference(
    positions: np.ndarray, box: np.ndarray, charges: np.ndarray | None = None
) -> tuple[float, np.ndarray, np.ndarray]:
    energy = dsf_self_energy(charges)
    forces = np.zeros_like(positions)
    cell = np.zeros((3, 3))
    for i, position in enumerate(positions):
        d, mask = interacting_displacements(position, positions[i + 1:], box)
        products = None if charges is None else charges[i] * charges[i + 1:][mask]
        u, f = pair_terms(d, products)
        energy += float(u.sum())
        forces[i] += f.sum(axis=0)
        forces[i + 1:][mask] -= f
        cell -= f.T @ (d / box)
    return energy, forces, cell


def bounded_lattice_reference(
    positions: np.ndarray, box: np.ndarray, charges: np.ndarray | None = None
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exactly enumerate pairs of a slightly perturbed labeled lattice."""
    shape = tuple(int(edge) for edge in np.rint(box / SPACING))
    n = len(positions)
    if not (math.prod(shape) == n and np.allclose(np.array(shape) * SPACING, box, rtol=0, atol=1e-12)):
        raise ValueError("lattice reference requires the benchmark lattice shape")
    # The bound is componentwise in the minimum image relative to each atom's lattice site.
    displacement_bound = 0.05
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        sites = (lattice_indices(start, stop, shape) + 0.5) * SPACING
        displacement = positions[start:stop] - sites
        displacement -= box * np.rint(displacement / box)
        if not np.all(np.abs(displacement) <= displacement_bound):
            raise ValueError("lattice reference requires atoms to stay within 0.05 nm per axis of their sites")

    # Beyond two sites along any axis, r >= 3*0.4 - 2*0.05 > 1.0 nm.
    reach = math.ceil((CUTOFF + 2 * displacement_bound) / SPACING) - 1
    if min(shape) <= 2 * reach:
        raise ValueError("lattice reference requires unique wrapped offsets")
    offsets = [offset for offset in product(range(-reach, reach + 1), repeat=3)
               if offset > (0, 0, 0)]
    # Skip offsets whose minimum possible separation already exceeds the cutoff.
    offsets = [offset for offset in offsets if sum(
        max(0.0, abs(k) * SPACING - 2 * displacement_bound) ** 2 for k in offset) <= CUTOFF ** 2]
    energy, forces, cell = dsf_self_energy(charges), np.zeros_like(positions), np.zeros((3, 3))
    _, ny, nz = shape
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        origins = positions[start:stop]
        origins_force = forces[start:stop]
        sites = lattice_indices(start, stop, shape)
        for offset in offsets:
            targets = (sites + offset) % shape
            target_indices = (targets[:, 0] * ny + targets[:, 1]) * nz + targets[:, 2]
            d = origins - positions[target_indices]
            d -= box * np.rint(d / box)
            included = np.einsum("ij,ij->i", d, d) < CUTOFF ** 2
            d = d[included]
            products = None if charges is None else charges[start:stop][included] * charges[target_indices[included]]
            u, f = pair_terms(d, products)
            energy += float(u.sum())
            origins_force[included] += f
            forces[target_indices[included]] -= f
            cell -= f.T @ (d / box)
    return energy, forces, cell


def independent_samples(positions: np.ndarray, box: np.ndarray,
                        count: int, charges: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    indices = np.linspace(0, len(positions) - 1, min(count, len(positions)), dtype=int)
    forces = np.zeros((len(indices), 3))
    neighbor_count = 0
    for sample, index in enumerate(indices):
        for start in range(0, len(positions), CHUNK):
            d, mask = interacting_displacements(positions[index], positions[start:start + CHUNK], box)
            products = None if charges is None else charges[index] * charges[start:start + CHUNK][mask]
            _, f = pair_terms(d, products)
            forces[sample] += f.sum(axis=0)
            neighbor_count += len(d)
    return indices, forces, neighbor_count


def make_plan(positions: np.ndarray, sigma: np.ndarray, epsilon: np.ndarray,
              box: np.ndarray, charges: np.ndarray | None = None) -> GPUVerletPlan:
    plan = GPUVerletPlan(positions, sigma, epsilon, charges=charges, box=box, rcut=CUTOFF, skin=SKIN,
                         alpha_dsf=DSF_ALPHA if charges is not None else 0.0,
                         coulomb_prefactor=COULOMB_PREFACTOR, include_self=charges is not None,
                         use_lfs=True, spatial=True, backend="metal")
    if not (plan.using_gpu and plan.uses_streaming_tiles and plan.num_pairs == 0):
        plan.close()
        raise RuntimeError("this workload requires the spatial streaming Metal kernel")
    return plan


def step(plan: GPUVerletPlan, positions: np.ndarray, velocities: np.ndarray,
         forces: np.ndarray, box: np.ndarray) -> tuple[float, np.ndarray]:
    for start in range(0, len(positions), CHUNK):
        block = slice(start, start + CHUNK)
        p, v, f = positions[block], velocities[block], forces[block]
        v += (0.5 * DT / MASS) * f
        p += DT * v
        np.remainder(p, box, out=p)
    energy, forces, _ = plan.eval(positions=positions, box=box, compute_virial=False)
    for start in range(0, len(velocities), CHUNK):
        v = velocities[start:start + CHUNK]
        v += (0.5 * DT / MASS) * forces[start:start + CHUNK]
    return energy, forces


def max_abs_difference(left: np.ndarray, right: np.ndarray) -> float:
    maximum = 0.0
    for start in range(0, len(left), CHUNK):
        block = slice(start, start + CHUNK)
        maximum = np.maximum(maximum, np.max(np.abs(left[block] - right[block])))
    return float(maximum)


def max_finite_magnitude(array: np.ndarray) -> float:
    maximum = 0.0
    for start in range(0, len(array), CHUNK):
        block = array[start:start + CHUNK]
        maximum = np.maximum(maximum, np.max(np.abs(block)))
    if not math.isfinite(maximum):
        raise RuntimeError("benchmark state contains a nonfinite component")
    return float(maximum)


def compare(label: str, actual: tuple[float, np.ndarray, np.ndarray],
            reference: tuple[float, np.ndarray, np.ndarray]) -> None:
    energy, force, cell = actual
    expected_energy, expected_force, expected_cell = reference
    energy_error = abs(energy - expected_energy)
    force_error = max_abs_difference(force, expected_force)
    cell_error = max_abs_difference(cell, expected_cell)
    energy_per_atom = energy_error / len(force)
    emit(label, energy_abs_error=energy_error, energy_abs_error_per_atom=energy_per_atom,
         force_component_max_abs_error=force_error, cell_max_abs_error=cell_error)
    cell_limit = CELL_ATOL + 2e-5 * float(np.max(np.abs(expected_cell)))
    if not (energy_per_atom <= ENERGY_ATOL_PER_ATOM and force_error <= FORCE_ATOL
            and cell_error <= cell_limit):
        raise RuntimeError(f"{label} energy, force, or cell derivative exceeded tolerance")


def load_checkpoint(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    with np.load(path, allow_pickle=False) as checkpoint:
        version = int(checkpoint["version"])
        if version not in (1, 2):
            raise ValueError("unsupported checkpoint format")
        dsf = bool(checkpoint["dsf"]) if version == 2 else False
        return (checkpoint["positions"], checkpoint["velocities"], checkpoint["box"],
                int(checkpoint["steps"]), dsf)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--shape", nargs=3, type=int, metavar=("NX", "NY", "NZ"))
    initial.add_argument("--restart", type=Path, help="load a state written by --checkpoint")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reference", action="store_true", help="evaluate all pairs independently in Float64 (up to 4096 atoms)")
    parser.add_argument("--lattice-reference", action="store_true",
                        help="check every force in Float64 while the labeled lattice stays near its sites")
    parser.add_argument("--force-samples", type=int, default=8)
    parser.add_argument("--dsf", action="store_true",
                        help="add cutoff DSF with checkerboard +/- 0.15e charges and alpha 0.35/nm")
    parser.add_argument("--checkpoint", type=Path, help="write the final state and verify its restart on a fresh plan")
    parser.add_argument("--memory-guard", action="store_true",
                        help="stop the benchmark above 12 GiB process RSS or below 20%% system-wide free memory")
    args = parser.parse_args()
    shape = tuple(args.shape or (10, 10, 10))
    if min(shape) * SPACING <= 2 * (CUTOFF + SKIN):
        parser.error("all box edges must exceed twice cutoff + skin")
    if args.steps < 1 or args.warmup < 0 or args.force_samples < 1:
        parser.error("steps and force samples must be positive and warmup nonnegative")
    if args.memory_guard:
        sys.exit(guard_memory())

    profile = probe_hardware()
    if not profile.has_gpu or "metal" not in profile.backend.lower():
        raise RuntimeError(f"Apple Metal required, got {profile}")
    emit("hardware", profile=profile.__dict__, initial_peak_rss_bytes=peak_rss_bytes(), **mac_memory())
    if args.restart:
        positions, velocities, box, initial_steps, dsf = load_checkpoint(args.restart)
        if args.dsf and not dsf:
            parser.error("--dsf cannot change a neutral checkpoint's model")
        shape = tuple(int(edge) for edge in np.rint(box / SPACING))
    else:
        positions, velocities, box = lattice(shape)
        initial_steps, dsf = 0, args.dsf
    n = len(positions)
    if args.reference and n > 4096:
        parser.error("the exhaustive Float64 reference is limited to 4096 atoms")
    charges = None
    if dsf:
        if math.prod(shape) != n or not np.allclose(np.array(shape) * SPACING, box, rtol=0, atol=1e-12):
            parser.error("DSF checkerboard charges require a matching benchmark lattice")
        charges = checkerboard_charges(shape)
        emit("dsf_model", alpha_per_nm=DSF_ALPHA, charge_magnitude_e=CHARGE_MAGNITUDE,
             net_charge_e=float(np.sum(charges)), self_energy_kj_mol=dsf_self_energy(charges))
    emit("system", atoms=n, box_nm=box.tolist(), dt_ps=DT,
         density_per_nm3=n / float(box.prod()), checkpoint_start_step=initial_steps,
         max_initial_speed_component_nm_ps=max_finite_magnitude(velocities))
    sigma, epsilon = np.full(n, SIGMA), np.full(n, EPSILON)

    build_start = perf_counter()
    with make_plan(positions, sigma, epsilon, box, charges) as plan:
        emit("plan_build", seconds=perf_counter() - build_start, peak_rss_bytes=peak_rss_bytes(),
             using_gpu=plan.using_gpu, spatial=plan.uses_spatial_tiles,
             streaming=plan.uses_streaming_tiles, candidate_tile_pairs=plan.candidate_tile_pairs)
        initial_energy, forces, _ = plan.eval(positions=positions, box=box, compute_virial=False)
        if not math.isfinite(initial_energy):
            raise RuntimeError("the initial potential energy is not finite")
        emit("initial_energy", potential_kj_mol=initial_energy,
             max_abs_force_component=max_finite_magnitude(forces))
        timings = []
        for i in range(args.warmup + args.steps):
            start = perf_counter()
            energy, forces = step(plan, positions, velocities, forces, box)
            elapsed = perf_counter() - start
            if not math.isfinite(energy):
                raise RuntimeError(f"potential energy became nonfinite at step {initial_steps + i + 1}")
            if i >= args.warmup:
                timings.append(elapsed)
            emit("step", index=initial_steps + i + 1, wall_seconds=elapsed,
                 measured=i >= args.warmup, potential_kj_mol=energy,
                 peak_rss_bytes=peak_rss_bytes())
        del forces
        median = float(np.median(timings))
        emit("steady_state", samples=len(timings), median_seconds=median,
             p95_seconds=float(np.percentile(timings, 95)), ns_per_day=DT * 86.4 / median,
             peak_rss_bytes=peak_rss_bytes(), **mac_memory())
        final = plan.eval(positions=positions, box=box, compute_virial=True)
        emit("final_state", potential_kj_mol=final[0], cell_gradient=final[2].tolist(),
             max_position_component_nm=max_finite_magnitude(positions),
             max_abs_speed_component_nm_ps=max_finite_magnitude(velocities),
             max_abs_force_component=max_finite_magnitude(final[1]),
             peak_rss_bytes=peak_rss_bytes())
        if args.reference:
            compare("float64_reference", final, independent_reference(positions, box, charges))
        if args.lattice_reference:
            started = perf_counter()
            compare("float64_lattice_reference", final, bounded_lattice_reference(positions, box, charges))
            emit("float64_lattice_reference_wall", seconds=perf_counter() - started,
                 peak_rss_bytes=peak_rss_bytes())
        indices, independent_forces, count = independent_samples(positions, box, args.force_samples, charges)
        sampled_error = max_abs_difference(final[1][indices], independent_forces)
        emit("float64_force_sample", atoms=indices.tolist(), sampled_interacting_neighbors=count,
             max_abs_force_component_error=sampled_error)
        if not (sampled_error <= FORCE_ATOL and count > 0 and final[0] < 0):
            raise RuntimeError("the sampled forces failed or the workload was noninteracting")

        if args.checkpoint:
            checkpoint_steps = initial_steps + args.steps + args.warmup
            with args.checkpoint.open("wb") as checkpoint:
                np.savez(checkpoint, version=2, positions=positions, velocities=velocities,
                         box=box, steps=checkpoint_steps, dsf=dsf)
            expected_next_energy, expected_next_force = step(plan, positions, velocities, final[1], box)
            expected_next_pos, expected_next_vel = positions, velocities
            positions, velocities, box, steps_saved, dsf_saved = load_checkpoint(args.checkpoint)
            if steps_saved != checkpoint_steps or dsf_saved != dsf:
                raise RuntimeError("checkpoint lost the completed step count or model")
            emit("checkpoint_reload", completed_steps=steps_saved, peak_rss_bytes=peak_rss_bytes())

    build_start = perf_counter()
    with make_plan(positions, sigma, epsilon, box, charges) as fresh:
        emit("fresh_plan_build", seconds=perf_counter() - build_start, peak_rss_bytes=peak_rss_bytes())
        fresh_eval = fresh.eval(positions=positions, box=box, compute_virial=True)
        compare("fresh_plan_parity", final, fresh_eval)
        if args.checkpoint:
            restart_energy, restart_force = step(fresh, positions, velocities, fresh_eval[1], box)
            position_error = max_abs_difference(positions, expected_next_pos)
            velocity_error = max_abs_difference(velocities, expected_next_vel)
            force_error = max_abs_difference(restart_force, expected_next_force)
            energy_error = abs(restart_energy - expected_next_energy) / n
            emit("restart_next_step", position_max_abs_error_nm=position_error,
                 velocity_max_abs_error_nm_ps=velocity_error, energy_abs_error_per_atom=energy_error,
                 force_component_max_abs_error=force_error)
            if not (energy_error <= ENERGY_ATOL_PER_ATOM and force_error <= FORCE_ATOL
                    and velocity_error <= DT / MASS * FORCE_ATOL and position_error <= 1e-8):
                raise RuntimeError("checkpoint continuation exceeded tolerance")
    emit("passed", atoms=n, peak_rss_bytes=peak_rss_bytes(), **mac_memory())


if __name__ == "__main__":
    main()
