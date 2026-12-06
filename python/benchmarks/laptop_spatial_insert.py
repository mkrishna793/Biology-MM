#!/usr/bin/env python3
"""Verify a neutral two-site insertion in a playing Studio Metal session."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
import os
import subprocess
from threading import Event
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from biology_mm import AtomicSystem, GPUVerletPlan, probe_hardware
from laptop_spatial_lj import (
    CHUNK, CUTOFF, DT, ENERGY_ATOL_PER_ATOM, EPSILON, FORCE_ATOL, MASS, SIGMA, SKIN,
    SPACING, emit, lattice, mac_memory, max_abs_difference, peak_rss_bytes,
)
from trium_studio.app import create_app
from trium_studio.engine_core import SimulationSession

REST_LENGTH = 0.39
STIFFNESS = 12_000.0
GUEST_MASSES = np.array([32.0, 36.0])
GUEST_VELOCITIES = np.array([[0.03, -0.02, 0.01], [-0.03, 0.02, -0.01]])


@dataclass(frozen=True)
class State:
    positions: np.ndarray
    momenta: np.ndarray
    forces: np.ndarray
    potential: float
    kinetic: float
    step: int


def resident_bytes() -> int:
    output = subprocess.check_output(["/bin/ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    return int(output) * 1024


def snapshot(session: SimulationSession) -> State:
    n = session.n_real
    return State(session.positions[:n].copy(), session.momenta[:n].copy(),
                 session.forces[:n].copy(), session.potential_energy, session.kinetic_energy,
                 session.step_count)


def host_digest(session: SimulationSession, n_host: int) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(session.positions[:n_host])
    digest.update(session.momenta[:n_host])
    return digest.digest()


def require_streaming(plan: GPUVerletPlan | None) -> None:
    if (plan is None or not plan.using_gpu or not plan.uses_spatial_tiles
            or not plan.uses_streaming_tiles or plan.candidate_tile_pairs <= 0
            or plan.num_pairs != 0 or not plan.use_lfs):
        raise RuntimeError("expected a force-shifted Metal spatial streaming plan without CSR pairs")


def run_live(shape: tuple[int, int, int], playback_ticks: int) -> tuple[State, State, np.ndarray]:
    coordinates, velocities, box = lattice(shape)
    n_final = len(coordinates)
    n_host = n_final - 2
    guest = coordinates[n_host:].copy()
    system = AtomicSystem(positions=coordinates[:n_host], masses=np.full(n_host, MASS),
                          charges=np.zeros(n_host), box_lengths=tuple(box), units="md")
    session = SimulationSession(system, mode="metal_verlet", dt=DT, temperature=0.0, gamma=0.0,
                                sigma=np.full(n_host, SIGMA), epsilon=np.full(n_host, EPSILON),
                                rcut=CUTOFF, max_history=2)
    np.multiply(velocities[:n_host], MASS, out=session.momenta[:n_host])
    del system, velocities, coordinates
    require_streaming(session._gpu_plan)
    emit("session_ready", atoms=n_host, candidate_tile_pairs=session._gpu_plan.candidate_tile_pairs,
         current_rss_bytes=resident_bytes(), peak_rss_bytes=peak_rss_bytes())

    app = create_app()
    manager = app.state.session_manager
    record = manager.register_session(session)
    target = f"/api/sessions/{record.session_id}"
    original_step = session.step
    original_insert = session.insert_molecule
    pre_tick = Event()
    playback_done = Event()
    observed: dict[str, State] = {}
    observer_seconds = 0.0
    post_tick_seconds: list[float] = []

    def observe_step(*args, **kwargs):
        started = perf_counter()
        result = original_step(*args, **kwargs)
        elapsed = perf_counter() - started
        if "post" in observed:
            if not post_tick_seconds:
                observed["next"] = snapshot(session)
            post_tick_seconds.append(elapsed)
            if len(post_tick_seconds) >= playback_ticks:
                playback_done.set()
        else:
            pre_tick.set()
        return result

    def observe_insert(**kwargs):
        nonlocal observer_seconds
        observer_start = perf_counter()
        if not record.playing or session.step_count == 0:
            raise RuntimeError("worker must be advancing when the edit is committed")
        start_step, start_time = session.step_count, session.sim_time_ps
        pre_total = session.potential_energy + session.kinetic_energy
        before_digest = host_digest(session, n_host)
        emit("before_insertion", step=start_step, current_rss_bytes=resident_bytes(),
             peak_rss_bytes=peak_rss_bytes())
        started = perf_counter()
        result = original_insert(**kwargs)
        core_seconds = perf_counter() - started
        emit("insertion_commit", core_seconds=core_seconds, peak_rss_bytes=peak_rss_bytes())
        require_streaming(session._gpu_plan)
        if session.step_count != start_step or session.sim_time_ps != start_time:
            raise RuntimeError("insertion advanced the integration clock")
        if before_digest != host_digest(session, n_host):
            raise RuntimeError("insertion changed host positions or momenta")
        if session.n_real != n_final or session.bonds != [(n_host, n_host + 1)]:
            raise RuntimeError("inserted topology differs from the requested neutral pair")
        np.testing.assert_allclose(session.positions[n_host:n_final], guest, atol=1e-12, rtol=0)
        np.testing.assert_allclose(session.momenta[n_host:n_final],
                                   GUEST_VELOCITIES * GUEST_MASSES[:, None], atol=1e-12, rtol=0)
        if not math.isclose(result["energy_jump"], session.potential_energy + session.kinetic_energy - pre_total,
                            abs_tol=1e-10, rel_tol=0):
            raise RuntimeError("reported energy jump differs from the committed energy change")
        observed["post"] = snapshot(session)
        observer_seconds = perf_counter() - observer_start - core_seconds
        return result

    session.step = observe_step
    session.insert_molecule = observe_insert
    try:
        with TestClient(app) as client:
            # Same manager worker used by Studio's WebSocket play command. Avoid a viewer
            # queue of full frames while timing the backend insertion in this process.
            with record.lock:
                record.playing = True
            manager._ensure_worker(record)
            if not pre_tick.wait(timeout=120):
                raise RuntimeError(f"Studio worker did not start: {record.last_error}")
            started = perf_counter()
            response = client.post(f"{target}/molecules", json={
                "positions": guest.tolist(), "masses": GUEST_MASSES.tolist(), "atomic_numbers": [18, 18],
                "sigma": [SIGMA, SIGMA], "epsilon": [EPSILON, EPSILON], "bonds": [[0, 1, REST_LENGTH]],
                "velocities": GUEST_VELOCITIES.tolist(),
            })
            http_seconds = perf_counter() - started
            if response.status_code != 200:
                raise RuntimeError(f"molecule insertion failed ({response.status_code}): {response.text}")
            body = response.json()
            emit("insertion_reply", http_seconds=http_seconds, observer_seconds=observer_seconds,
                 n_atoms=body["metrics"]["n_atoms"],
                 step=body["metrics"]["step"], energy_jump=body["energy_jump"],
                 current_rss_bytes=resident_bytes(), peak_rss_bytes=peak_rss_bytes())
            if body["inserted_atom_indices"] != [n_host, n_host + 1]:
                raise RuntimeError("the route returned the wrong inserted IDs")
            post = observed["post"]
            if body["metrics"]["step"] != post.step or body["metrics"]["potential_energy"] != post.potential:
                raise RuntimeError("the route did not report the capture-boundary state")
            if not playback_done.wait(timeout=180):
                raise RuntimeError(f"Studio worker did not continue after insertion: {record.last_error}")
            with record.lock:
                if not record.playing or record.last_error is not None or session.step_count <= post.step:
                    raise RuntimeError(f"Studio playback did not stay active after insertion: {record.last_error}")
                record.playing = False
                emit("playback", completed_steps=session.step_count - post.step,
                     first_tick_steps=observed["next"].step - post.step,
                     engine_tick_seconds=post_tick_seconds[:playback_ticks],
                     current_rss_bytes=resident_bytes(), peak_rss_bytes=peak_rss_bytes(), **mac_memory())
    finally:
        manager.remove_session(record.session_id)
        del session.step, session.insert_molecule
    return post, observed["next"], box


def evaluate(plan: GPUVerletPlan, positions: np.ndarray, box: np.ndarray) -> tuple[float, np.ndarray]:
    energy, forces, _ = plan.eval(positions, box=box, compute_virial=False)
    dr = positions[-2] - positions[-1]
    dr -= box * np.rint(dr / box)
    r = float(np.linalg.norm(dr))
    stretch = r - REST_LENGTH
    bond_force = (-STIFFNESS * stretch / r) * dr
    forces[-2] += bond_force
    forces[-1] -= bond_force
    return energy + 0.5 * STIFFNESS * stretch**2, forces


def verify(post: State, advanced: State, box: np.ndarray) -> None:
    n = len(post.positions)
    sigma, epsilon = np.full(n, SIGMA), np.full(n, EPSILON)
    masses = np.full(n, MASS)
    masses[-2:] = GUEST_MASSES
    q, p = post.positions, post.momenta
    with GPUVerletPlan(q, sigma, epsilon, box=box, exclusions=[(n - 2, n - 1)],
                       rcut=CUTOFF, skin=SKIN, spatial=True, backend="metal", use_lfs=True) as fresh:
        require_streaming(fresh)
        energy, forces = evaluate(fresh, q, box)
        check_force_energy("fresh_post_insertion", post, energy, forces)
        for _ in range(advanced.step - post.step):
            for start in range(0, n, CHUNK):
                block = slice(start, start + CHUNK)
                p[block] += (0.5 * DT) * forces[block]
                q[block] += DT * p[block] / masses[block, None]
                np.remainder(q[block], box, out=q[block])
            energy, forces = evaluate(fresh, q, box)
            for start in range(0, n, CHUNK):
                block = slice(start, start + CHUNK)
                p[block] += (0.5 * DT) * forces[block]
        check_force_energy("fresh_next_worker_tick", advanced, energy, forces)
        position_error = max_abs_difference(advanced.positions, q)
        momentum_error = max_abs_difference(advanced.momenta, p)
        emit("continued_state", position_max_abs_error_nm=position_error,
             momentum_max_abs_error=momentum_error)
        if not (position_error <= 1e-8 and momentum_error <= (advanced.step - post.step) * DT * FORCE_ATOL):
            raise RuntimeError("positions or momenta after the first playback tick differ from the fresh plan")


def check_force_energy(name: str, state: State, energy: float, forces: np.ndarray) -> None:
    energy_error = abs(state.potential - energy)
    force_error = max_abs_difference(state.forces, forces)
    emit(name, energy_abs_error=energy_error, energy_abs_error_per_atom=energy_error / len(forces),
         max_abs_force_component_error=force_error)
    if not (energy_error <= len(forces) * ENERGY_ATOL_PER_ATOM and force_error <= FORCE_ATOL):
        raise RuntimeError(f"{name} energy or forces differ from the fresh plan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, default=(40, 50, 50), metavar=("NX", "NY", "NZ"))
    parser.add_argument("--playback-ticks", type=int, default=3)
    args = parser.parse_args()
    shape = tuple(args.shape)
    if min(shape) * SPACING <= 2 * (CUTOFF + SKIN) or math.prod(shape) <= 8_002 or args.playback_ticks < 1:
        parser.error("choose more than 8,002 lattice sites, edges greater than 2.36 nm, and positive playback ticks")
    profile = probe_hardware()
    if not profile.has_gpu or profile.backend != "metal":
        raise RuntimeError(f"Apple Metal required, got {profile}")
    emit("hardware", profile=profile.__dict__, peak_rss_bytes=peak_rss_bytes(), **mac_memory())
    post, advanced, box = run_live(shape, args.playback_ticks)
    verify(post, advanced, box)
    emit("passed", atoms=math.prod(shape), peak_rss_bytes=peak_rss_bytes(), **mac_memory())


if __name__ == "__main__":
    main()
