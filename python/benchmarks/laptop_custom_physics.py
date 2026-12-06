"""Validate named periodic custom models through the local SDK and Studio REST.

From the repository root, with the SDK and Studio dependencies installed:
  PYTHONPATH=python python python/benchmarks/laptop_custom_physics.py sdk --shape 250 200 200
  PYTHONPATH=python:studio/backend python python/benchmarks/laptop_custom_physics.py studio --shape 100 100 100
Run large models one at a time. Use a checkpoint directory with ~0.5 GB free at 10M.
The SDK callback runs as trusted local Python. Its oriented nearest-site harmonic
springs and independent periodic substrate along each axis model a pinned crystal.
The Studio variant registers a Float64 session and applies a safe radial expression
via REST. It evaluates one perturbed crystal without timing trajectory steps.
"""

import argparse
import _thread
import hashlib
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import numpy as np

from laptop_spatial_lj import emit, lattice_indices, mac_memory, peak_rss_bytes


SPACING = 0.48
MASS = 39.948
CHUNK = 262144
DT_PS = 0.001
K = 200.0
WAVE = 2.0 * np.pi / SPACING
AMPLITUDE = np.array([0.3, 0.5, 0.8])
PHASE = np.array([0.1, -0.3, 0.7])


def lattice(shape, perturb):
    q = np.empty((int(np.prod(shape)), 3))
    rng = np.random.default_rng(75819)
    for start in range(0, len(q), CHUNK):
        end = min(start + CHUNK, len(q))
        q[start:end] = SPACING * lattice_indices(start, end, shape) + 0.12
        if perturb:
            q[start:end] += rng.uniform(-0.018, 0.018, (end - start, 3))
    return q


def make_callback(shape):
    def potential(q, box, _params):
        f = np.empty_like(q)
        energy = 0.0
        for start in range(0, len(q), CHUNK):
            end = min(start + CHUNK, len(q))
            t = WAVE * q[start:end] + PHASE
            energy += float(np.sum((1 - np.cos(t)) * AMPLITUDE))
            f[start:end] = -WAVE * np.sin(t) * AMPLITUDE
        lengths = np.diag(box)
        for axis in range(3):
            x = np.moveaxis(q.reshape(*shape, 3), axis, 0)
            g = np.moveaxis(f.reshape(*shape, 3), axis, 0)
            for left, right, gl, gr in (
                (x[:-1], x[1:], g[:-1], g[1:]),
                (x[-1:], x[:1], g[-1:], g[:1]),
            ):
                d = right - left
                d -= np.rint(d / lengths) * lengths
                d[..., axis] -= SPACING
                energy += 0.5 * K * float(np.einsum("ijkl,ijkl->", d, d))
                gl += K * d
                gr -= K * d
        return energy, f
    return potential


def check_sdk_reference(q, energy, f, shape, model_box):
    # Centered discrete Laplacian of displacements from nominal sites. The
    # harmonic energy follows from homogeneity: U = -1/2 f_spring dot u.
    u = np.empty_like(q)
    lengths = np.diag(model_box)
    for start in range(0, len(q), CHUNK):
        end = min(start + CHUNK, len(q))
        ref = SPACING * lattice_indices(start, end, shape) + 0.12
        delta = q[start:end] - ref
        u[start:end] = delta - lengths * np.rint(delta / lengths)
    assert np.max(np.abs(u)) < SPACING / 5
    field = u.reshape(*shape, 3)
    spring = np.zeros_like(field)
    for axis in range(3):
        spring += K * (np.roll(field, 1, axis=axis) + np.roll(field, -1, axis=axis) - 2 * field)
    expected_u = -0.5 * float(np.einsum("ijkl,ijkl->", spring, field))
    force_error = 0.0
    for start in range(0, len(q), CHUNK):
        end = min(start + CHUNK, len(q))
        t = WAVE * q[start:end] + PHASE
        expected_u += float(np.sum(2 * np.sin(t / 2) ** 2 * AMPLITUDE))
        expected_f = spring.reshape(-1, 3)[start:end] - WAVE * np.cos(t - np.pi / 2) * AMPLITUDE
        force_error = max(force_error, float(np.max(np.abs(f[start:end] - expected_f))))
    energy_error = abs(energy - expected_u)
    assert energy_error <= 2e-10 * len(q), (energy, expected_u)
    assert force_error <= 5e-10, force_error
    return dict(energy_error=energy_error, force_max_abs_error=force_error, energy=energy)


def checksum(engine):
    digest = hashlib.sha256()
    for array in (engine.positions, engine.velocities, engine.forces):
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def sdk(shape, steps, checkpoint):
    from biology_mm.open_science import MolecularTopology, OpenScienceEngine, PhysicsParameters

    n = int(np.prod(shape))
    q = lattice(shape, perturb=True)
    box = np.diag(SPACING * np.asarray(shape))
    top = MolecularTopology(q, np.full(n, MASS), np.zeros(n), np.zeros(n), np.zeros(n),
                            ["Ar"] * n, box_nm=box)
    params = PhysicsParameters(integrator="nve_verlet", pair_style="none", dt_ps=DT_PS,
                               temperature_K=30, seed=317087, custom_potential=make_callback(shape))
    start = perf_counter()
    engine = OpenScienceEngine(top, params)
    build_s = perf_counter() - start
    initial_u, _, _, _, _ = engine.compute_forces(engine.positions, box)
    initial_total = initial_u + engine.kinetic_energy()
    emit("sdk_initial", build_s=build_s, **check_sdk_reference(engine.positions, initial_u, engine.forces, shape, box))
    for _ in range(3):
        engine.step()
    times = []
    for _ in range(steps):
        start = perf_counter()
        engine.step()
        times.append(perf_counter() - start)
    u, _, _, _, _ = engine.compute_forces(engine.positions, box)
    validation = check_sdk_reference(engine.positions, u, engine.forces, shape, box)
    relative_drift = abs(u + engine.kinetic_energy() - initial_total) / abs(initial_total)
    assert relative_drift < 1e-5, relative_drift
    np.savez(checkpoint, q=engine.positions, v=engine.velocities)
    recorded = checksum(engine)
    max_v = float(np.max(np.abs(engine.velocities)))
    engine.step()
    continuous = checksum(engine)
    elapsed_ps = engine.time_ps
    del engine, q
    with np.load(checkpoint) as stored:
        top.positions_nm = stored["q"]
        restart = OpenScienceEngine(top, params)
        restart.velocities[:] = stored["v"]
    assert checksum(restart) == recorded
    restart.step()
    assert checksum(restart) == continuous
    emit("sdk_result", atoms=n, density_nm3=SPACING ** -3, **validation,
         timed_steps=steps, warmup_steps=3, continuation_steps=1, dt_ps=DT_PS, elapsed_ps=elapsed_ps,
         median_ms=1000 * float(np.median(times)), p95_ms=1000 * float(np.percentile(times, 95)),
         ns_day=86.4 * DT_PS / float(np.median(times)), max_velocity_nm_ps=max_v,
         relative_nve_energy_drift=relative_drift,
         restart_bitwise_match=True, trajectory_sha256=continuous, peak_rss_bytes=peak_rss_bytes())


def studio(shape):
    from fastapi.testclient import TestClient
    from biology_mm import AtomicSystem
    from trium_studio.app import create_app
    from trium_studio.engine_core import SimulationSession

    cutoff, rmin = 0.92, 0.10
    a = np.pi / (cutoff - rmin)
    perturb = np.array([0.019, -0.013, 0.007])
    q = lattice(shape, perturb=False)
    q[0] += perturb
    n = len(q)
    system = AtomicSystem(q, np.full(n, MASS), np.zeros(n),
                          tuple(SPACING * np.asarray(shape)), ["Ar"] * n, units="md")
    start = perf_counter()
    session = SimulationSession(system, mode="unconfigured", max_history=1)
    app = create_app()
    with TestClient(app) as client:
        sid = app.state.session_manager.register_session(session).session_id
        ready = perf_counter()
        response = client.post(f"/api/sessions/{sid}/custom-physics", json={
            "potential_expr": "sin(a*(r-r0))", "r_min": rmin, "r_max": cutoff,
            "n_points": 2048, "params": {"a": a, "r0": rmin},
        })
    evaluation_s = perf_counter() - ready
    assert response.status_code == 200, response.text

    def potential(d):
        r = np.linalg.norm(d, axis=1)
        active = r < cutoff
        x = a * (r[active] - rmin)
        u = np.sum(np.sin(x) + a * (r[active] - cutoff))
        f = np.zeros_like(d)
        f[active] = (-a * (np.cos(x) + 1) / r[active])[:, None] * d[active]
        return u, f

    offsets = np.array([offset for offset in product(range(-2, 3), repeat=3) if any(offset)])
    base_u, base_f = potential(-SPACING * offsets)
    defect_u, defect_f = potential(-SPACING * offsets + perturb)
    expected = np.zeros_like(q)
    expected[0] = (defect_f - base_f).sum(axis=0)
    expected[np.ravel_multi_index((offsets % shape).T, shape)] = base_f - defect_f
    analytic_u = n * base_u / 2 + defect_u - base_u
    error_u = abs(session.potential_energy - analytic_u)
    error_f = float(np.max(np.abs(expected - session.forces[:n])))
    assert error_u <= 2e-9 * n, error_u
    assert error_f <= 1e-8, error_f
    emit("studio_result", atoms=n, density_nm3=SPACING ** -3,
         energy_error=error_u, force_max_abs_error=error_f,
         max_force=float(np.max(np.abs(expected))), build_s=ready - start,
         wall_s=evaluation_s, peak_rss_bytes=peak_rss_bytes())


def watch_memory(done, samples):
    while not done.wait(2.0):
        available = mac_memory()["system_memory_free_pct"]
        if available is None or available < 20 or peak_rss_bytes() > 11 * 1024 ** 3:
            emit("memory_guard_stop", system_memory_free_pct=available, peak_rss_bytes=peak_rss_bytes())
            _thread.interrupt_main()
            return
        samples.append(available)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("sdk", "studio"))
    parser.add_argument("--shape", nargs=3, type=int, default=(50, 50, 40))
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    if min(args.shape) < 5 or args.steps < 1:
        parser.error("Each axis requires at least five sites and steps must be positive.")
    memory = mac_memory()
    available = memory["system_memory_free_pct"]
    large = int(np.prod(args.shape)) >= 1_000_000
    if large and (available is None or available < 20):
        sys.exit(f"Large benchmark needs measured macOS memory headroom: {memory}")
    emit("starting", model=args.model, shape=args.shape, **memory)
    done, samples = Event(), [available]
    monitor = Thread(target=watch_memory, args=(done, samples), daemon=True) if large else None
    if monitor:
        monitor.start()
    try:
        if args.model == "sdk":
            with TemporaryDirectory(prefix="biology-custom-checkpoint-") as directory:
                sdk(tuple(args.shape), args.steps, Path(directory) / "checkpoint.npz")
        else:
            studio(tuple(args.shape))
    finally:
        done.set()
        if monitor:
            monitor.join()
            emit("memory_guard_end", min_system_memory_free_pct=min(samples), samples=len(samples))
