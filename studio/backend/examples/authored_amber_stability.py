"""Check picosecond-scale stability of a synthetic aqueous authored AMBER model."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
import numpy as np
import openmm as mm
from openmm import unit as u

from authored_amber_experiment import (
    FORCE_UNIT, SEED, TEMPERATURE_K, VELOCITY_UNIT, evaluate, make_fixture,
    observe, read_atoms, response_json, save_restart,
)
from trium_studio.app import create_app


def upload(client, topology, restart, dt, *, lj_switch_nm=None, ewald_error_tolerance=None,
           temperature_k=0.0, seed=None):
    params = {"dt": dt, "temperature": temperature_k}
    if seed is not None:
        params["seed"] = seed
    if lj_switch_nm is not None:
        params["lj_switch_nm"] = lj_switch_nm
    if ewald_error_tolerance is not None:
        params["ewald_error_tolerance"] = ewald_error_tolerance
    with topology.open("rb") as top, restart.open("rb") as rst:
        session = response_json(client.post(
            "/api/sessions/upload", params=params,
            files={"topology": (topology.name, top), "coordinates": (restart.name, rst)},
        ))
    assert session["metrics"]["force_model"]["nonbonded_method"] == "PME"
    assert session["metrics"]["force_model"].get("lj_switch_nm") == lj_switch_nm
    if ewald_error_tolerance is not None:
        assert session["metrics"]["force_model"]["ewald_error_tolerance"] == ewald_error_tolerance
    return f"/api/sessions/{session['session_id']}"


def exact_count(duration, dt):
    count = round(duration / dt)
    if count < 1 or not np.isclose(count * dt, duration, rtol=0, atol=1e-12):
        raise ValueError("durations and observation intervals must divide into whole steps")
    return count


def prepare(client, output, platform, warmup_ps):
    parm, system, _, q, masses = make_fixture()
    topology = output / "model.prmtop"
    initial = output / "initial.rst7"
    prepared = output / "prepared.rst7"
    parm.write_parm(str(topology))
    save_restart(parm, initial, q)
    session = upload(client, topology, initial, 0.0005)
    minimum = response_json(client.post(f"{session}/minimize", json={"max_iterations": 700}))
    assert minimum["converged"]
    q, _, _ = read_atoms(client, session, len(masses))
    integrator = mm.LangevinMiddleIntegrator(TEMPERATURE_K, 1.0, 0.0005)
    integrator.setRandomNumberSeed(SEED)
    context = mm.Context(system, integrator, platform)
    context.setPositions(q * u.nanometer)
    context.setVelocitiesToTemperature(TEMPERATURE_K, SEED)
    integrator.step(exact_count(warmup_ps, 0.0005))
    state = context.getState(getPositions=True, getVelocities=True)
    save_restart(parm, prepared, state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                 state.getVelocities(asNumpy=True).value_in_unit(VELOCITY_UNIT))
    return topology, prepared, system, masses


def reference_integrator(dt):
    """Velocity Verlet with synchronous coordinates and velocities."""
    integrator = mm.CustomIntegrator(dt)
    integrator.addComputePerDof("v", "v+0.5*dt*f/m")
    integrator.addComputePerDof("x", "x+dt*v")
    integrator.addComputePerDof("v", "v+0.5*dt*f/m")
    return integrator


def run_trajectory(client, topology, prepared, system, masses, platform, dt, duration, cadence):
    session = upload(client, topology, prepared, dt)
    count = exact_count(cadence, dt)
    samples = exact_count(duration, cadence)
    integrator = reference_integrator(dt)
    reference = mm.Context(system, integrator, platform)
    window_integrator = reference_integrator(dt)
    window = mm.Context(system, window_integrator, platform)
    q, v, _ = read_atoms(client, session, len(masses))
    reference.setPositions(q * u.nanometer)
    reference.setVelocities(v * VELOCITY_UNIT)
    force_errors, potential_errors, position_errors, velocity_errors = [], [], [], []
    energies, reference_energies, observations, temperatures = [], [], [], []
    short_position_errors, short_velocity_errors = [], []
    starts = {index for index in (0, samples // 2) if index < samples}
    ends = {index + 1 for index in starts}
    wall = perf_counter()
    for index in range(samples + 1):
        if index:
            metrics = response_json(client.post(f"{session}/step", json={"n_steps": count}))
            integrator.step(count)
        else:
            metrics = response_json(client.get(f"{session}/metrics"))
        assert metrics["step"] == index * count
        np.testing.assert_allclose(metrics["time_ps"], index * cadence, atol=1e-9, rtol=0)
        assert np.isfinite([metrics["total_energy"], metrics["max_force"], metrics["temperature_K"]]).all()
        assert metrics["health_status"] != "clash"
        energies.append(metrics["total_energy"])
        temperatures.append(metrics["temperature_K"])
        state = reference.getState(getPositions=True, getVelocities=True, getEnergy=True)
        ref_q = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        ref_v = state.getVelocities(asNumpy=True).value_in_unit(VELOCITY_UNIT)
        ref_energy = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        reference_energies.append(float(ref_energy + 0.5 * np.sum(masses[:, None] * ref_v**2)))
        if index in starts | ends | {samples}:
            q, v, f = read_atoms(client, session, len(masses))
        else:
            q = np.array([response_json(client.get(f"{session}/atom/{i}"))["position_nm"] for i in range(5)])
        if index in ends:
            synchronized = window.getState(getPositions=True, getVelocities=True)
            window_q = synchronized.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            window_v = synchronized.getVelocities(asNumpy=True).value_in_unit(VELOCITY_UNIT)
            short_position_errors.append(float(np.max(np.abs(q - window_q))))
            short_velocity_errors.append(float(np.max(np.abs(v - window_v))))
            np.testing.assert_allclose(q, window_q, atol=8e-7, rtol=0)
            np.testing.assert_allclose(v, window_v, atol=2e-4, rtol=0)
        if index in (0, samples // 2, samples):
            position_errors.append(float(np.max(np.abs(q - ref_q))))
            velocity_errors.append(float(np.max(np.abs(v - ref_v))))
            u_ref, f_ref = evaluate(window, q)
            force_errors.append(float(np.max(np.abs(f - f_ref))))
            potential_errors.append(abs(metrics["potential_energy"] - u_ref))
            np.testing.assert_allclose(f, f_ref, atol=0.01, rtol=0)
            np.testing.assert_allclose(metrics["potential_energy"], u_ref, atol=0.002, rtol=0)
        if index in starts:
            window.setPositions(q * u.nanometer)
            window.setVelocities(v * VELOCITY_UNIT)
            window_integrator.step(count)
        observations.append(observe(q))
    drift = np.asarray(energies) - energies[0]
    reference_drift = np.asarray(reference_energies) - reference_energies[0]
    return {
        "steps": samples * count, "dt_ps": dt, "time_ps": duration, "wall_seconds": perf_counter() - wall,
        "nve_max_excursion_kj_mol_atom": float(np.max(np.abs(drift)) / len(masses)),
        "reference_nve_max_excursion_kj_mol_atom": float(np.max(np.abs(reference_drift)) / len(masses)),
        "nve_end_change_kj_mol_atom": float(drift[-1] / len(masses)),
        "max_force_component_error_kj_mol_nm": max(force_errors), "max_potential_error_kj_mol": max(potential_errors),
        "max_position_component_error_nm": max(position_errors), "max_velocity_component_error_nm_ps": max(velocity_errors),
        "max_short_window_position_error_nm": max(short_position_errors),
        "max_short_window_velocity_error_nm_ps": max(short_velocity_errors),
        "temperature_sample_bounds_K": [min(temperatures), max(temperatures)],
        "sampled_total_energy_kj_mol": energies,
        "sampled_probe_distance_nm": [distance for _, distance in observations],
        "sampled_torsion_cosine": [float(np.cos(angle)) for angle, _ in observations],
    }


def describe_blocks(values, cadence):
    """Summarize block-to-block variability with finite-window samples."""
    x = np.asarray(values[1:])
    if len(x) < 5 or len(x) % 5:
        return None
    blocks = x.reshape(5, -1).mean(axis=1)
    if np.std(blocks[:-1]) > 0 and np.std(blocks[1:]) > 0:
        adjacent_corr = float(np.corrcoef(blocks[:-1], blocks[1:])[0, 1])
    else:
        adjacent_corr = None
    return {"mean": float(np.mean(x)), "block_means": blocks.tolist(),
            "block_duration_ps": (len(x) // 5) * cadence,
            "block_standard_error": float(np.std(blocks, ddof=1) / np.sqrt(len(blocks))),
            "lag_one_block_correlation": adjacent_corr}


def run(output, duration, dt, cadence, warmup_ps):
    output.mkdir(parents=True, exist_ok=True)
    platform = mm.Platform.getPlatformByName("Reference")
    with TestClient(create_app()) as client:
        topology, prepared, system, masses = prepare(client, output, platform, warmup_ps)
        coarse = run_trajectory(client, topology, prepared, system, masses, platform, dt, duration, cadence)
        fine = run_trajectory(client, topology, prepared, system, masses, platform, dt / 2, duration, cadence)
    ratio = fine["nve_max_excursion_kj_mol_atom"] / coarse["nve_max_excursion_kj_mol_atom"]
    reference_ratio = (fine["reference_nve_max_excursion_kj_mol_atom"]
                       / coarse["reference_nve_max_excursion_kj_mol_atom"])
    report = {
        "atoms": len(masses), "temperature_target_K": TEMPERATURE_K, "warmup_ps": warmup_ps,
        "seed": SEED, "platform": platform.getName(), "openmm_version": mm.__version__,
        "observation_interval_ps": cadence,
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (topology, prepared)},
        "coarse": coarse, "fine": fine, "fine_to_coarse_nve_excursion_ratio": ratio,
        "reference_fine_to_coarse_nve_excursion_ratio": reference_ratio,
        "fine_probe_distance_nm": describe_blocks(fine["sampled_probe_distance_nm"], cadence),
        "fine_torsion_cosine": describe_blocks(fine["sampled_torsion_cosine"], cadence),
    }
    (output / "stability.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert ratio <= 0.45, f"expected improved NVE energy conservation when halving dt, observed ratio {ratio}"
    assert reference_ratio <= 0.45, f"expected improved reference NVE energy conservation, observed ratio {reference_ratio}"
    for result in (coarse, fine):
        assert result["nve_max_excursion_kj_mol_atom"] <= 0.15
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-ps", type=float, default=2.0)
    parser.add_argument("--dt-ps", type=float, default=0.001)
    parser.add_argument("--sample-ps", type=float, default=0.01)
    parser.add_argument("--warmup-ps", type=float, default=0.5)
    args = parser.parse_args()
    values = args.duration_ps, args.dt_ps, args.sample_ps, args.warmup_ps
    if not all(np.isfinite(value) and value > 0 for value in values) or args.sample_ps > args.duration_ps:
        parser.error("use positive finite durations with at least one sample interval")
    report = run(args.output, *values)
    print(f"Passed {report['atoms']} atoms, {args.duration_ps:g} ps at each timestep. "
          f"Fine/coarse NVE excursion ratio {report['fine_to_coarse_nve_excursion_ratio']:.4f}.")
