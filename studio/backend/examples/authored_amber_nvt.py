"""Check authored Studio BAOAB temperature and same-coordinate force agreement."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

from fastapi.testclient import TestClient
import numpy as np
import openmm as mm
from openmm import unit as u

from authored_amber_experiment import evaluate, read_atoms, response_json, save_restart
from molecular_campaign_aqueous import water_ions_fixture
from trium_studio.app import create_app


TARGET_K = 300.0
TIMESTEP_PS = 0.001
SAMPLE_PS = 0.05
PREPARATION_PS = 5.0
BLOCK_PS = 2.0
MIN_PRODUCTION_PS = 20.0


def run(output: Path, production_ps: float, preparation_ps: float = PREPARATION_PS,
        timestep_ps: float = TIMESTEP_PS, seed: int = 202611,
        raise_on_failure: bool = True) -> dict:
    if (not np.isfinite(production_ps) or production_ps < MIN_PRODUCTION_PS
            or abs(production_ps / BLOCK_PS - round(production_ps / BLOCK_PS)) > 1e-10):
        raise ValueError("production must be at least 20 ps and contain whole 2 ps blocks")
    if not np.isfinite(preparation_ps) or preparation_ps <= 0:
        raise ValueError("preparation time must be positive and finite")
    if (not np.isfinite(timestep_ps) or timestep_ps <= 0 or timestep_ps > SAMPLE_PS / 2
            or abs(SAMPLE_PS / timestep_ps - round(SAMPLE_PS / timestep_ps)) > 1e-10
            or abs(preparation_ps / timestep_ps - round(preparation_ps / timestep_ps)) > 1e-8):
        raise ValueError("preparation and sampling intervals must contain whole integration steps")
    output.mkdir(parents=True, exist_ok=True)
    _, system, parm, q = water_ions_fixture()
    n = system.getNumParticles()
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)])[:, None]
    topology, restart = output / "water_ions.prmtop", output / "water_ions.rst7"
    parm.write_parm(str(topology))
    save_restart(parm, restart, q)
    integrator = mm.VerletIntegrator(timestep_ps * u.picosecond)
    reference = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    sampling_steps = round(SAMPLE_PS / timestep_ps)
    production_samples = round(production_ps / SAMPLE_PS)
    histories = []
    energies, components = [], []
    anchor_errors = []
    application = create_app()
    with TestClient(application) as client:
        created = response_json(client.post(
            f"/api/sessions/upload?temperature={TARGET_K}&dt={timestep_ps}&seed={seed}",
            files=[("files", (f.name, f.read_bytes())) for f in (topology, restart)],
        ))
        session = f"/api/sessions/{created['session_id']}"
        minimum = response_json(client.post(
            f"{session}/minimize", json={"max_iterations": 2000, "tolerance_kj_mol_nm": 10.0},
        ))
        if not minimum["converged"]:
            raise RuntimeError(f"NVT preparation minimization RMS force {minimum['rms_force_after']:.6g}")
        prepared_steps = round(preparation_ps / timestep_ps)
        for start in range(0, prepared_steps, 5000):
            response_json(client.post(f"{session}/step", json={"n_steps": min(5000, prepared_steps - start)}))
        simulation = application.state.session_manager.get_session(created["session_id"]).session
        started = perf_counter()
        for sample in range(production_samples):
            remaining = sampling_steps
            if sample in (0, production_samples // 2):
                q, v, _ = read_atoms(client, session, n)
                _, before_force = evaluate(reference, q)
                rng = np.random.default_rng()
                rng.bit_generator.state = simulation._rng.bit_generator.state
                half = timestep_ps / 2
                retention = np.exp(-simulation.gamma * timestep_ps)
                sigma = np.sqrt((1 - retention**2) * 0.00831446261815324 * TARGET_K / masses)
                v_kick = v + half * before_force / masses
                v_ou = retention * v_kick + sigma * rng.normal(size=q.shape)
                q_expected = q + half * (v_kick + v_ou)
                _, after_force = evaluate(reference, q_expected)
                v_expected = v_ou + half * after_force / masses
                response_json(client.post(f"{session}/step"))
                actual_q, actual_v, _ = read_atoms(client, session, n)
                anchor_errors.append((float(np.max(np.abs(actual_q - q_expected))),
                                      float(np.max(np.abs(actual_v - v_expected)))))
                remaining -= 1
            metrics = response_json(client.post(f"{session}/step", json={"n_steps": remaining}))
            histories.append((metrics["time_ps"], metrics["temperature_K"], metrics["max_force"]))
            if sample in (0, production_samples // 2, production_samples - 1):
                positions, _, forces = read_atoms(client, session, n)
                energy, expected = evaluate(reference, positions)
                energies.append(abs(energy - metrics["potential_energy"]))
                components.append(float(np.max(np.abs(expected - forces))))
        elapsed = perf_counter() - started

    samples = np.asarray(histories)
    if not np.isfinite(samples).all():
        raise RuntimeError("nonfinite NVT sample")
    temperatures = samples[:, 1]
    blocks = temperatures.reshape(-1, round(BLOCK_PS / SAMPLE_PS)).mean(axis=1)
    block_se = float(np.std(blocks, ddof=1) / np.sqrt(len(blocks)))
    predicted_sd = TARGET_K * np.sqrt(2 / (3 * n))
    mean_temperature = float(temperatures.mean())
    sd = float(temperatures.std(ddof=1))
    force_error = max(components)
    energy_error = max(energies)
    anchor_q, anchor_v = np.max(anchor_errors, axis=0)
    mean_tolerance = min(15.0, max(5.0, 4.0 * block_se))
    accepted = (
        abs(mean_temperature - TARGET_K) <= mean_tolerance
        and 0.65 <= sd / predicted_sd <= 1.45
        and force_error <= 0.003 and energy_error / n <= 1e-4
        and anchor_q <= 5e-9 and anchor_v <= 2e-7
    )
    report = {
        "accepted": bool(accepted), "n_atoms": n, "preparation_ps": preparation_ps, "seed": seed,
        "production_ps": production_ps, "steps": production_samples * sampling_steps,
        "dt_ps": timestep_ps, "bath_temperature_k": TARGET_K,
        "mean_temperature_k": mean_temperature, "sd_temperature_k": sd,
        "mean_temperature_sanity_tolerance_k": mean_tolerance,
        "canonical_kinetic_temperature_sd_k": float(predicted_sd),
        "temperature_block_ps": BLOCK_PS, "temperature_blocks": blocks.tolist(),
        "descriptive_block_se_k": block_se,
        "adjacent_temperature_block_correlation": float(np.corrcoef(blocks[:-1], blocks[1:])[0, 1]),
        "one_step_openmm_same_noise_max_q_error_nm": float(anchor_q),
        "one_step_openmm_same_noise_max_v_error_nm_ps": float(anchor_v),
        "max_sampled_force_kj_mol_nm": float(np.max(samples[:, 2])),
        "max_reference_force_component_error_kj_mol_nm": force_error,
        "max_reference_energy_error_kj_mol": energy_error,
        "production_seconds": elapsed,
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (output / "nvt_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savetxt(output / "nvt_samples.csv", samples, delimiter=",", header="time_ps,temperature_k,max_force_kj_mol_nm")
    if not accepted and raise_on_failure:
        raise RuntimeError("NVT run exceeded a preselected acceptance bound. See nvt_report.json")
    return report


def run_replicates(output: Path, production_ps: float, preparation_ps: float,
                   timestep_ps: float, seeds: list[int]) -> dict:
    """Check kinetic moments across independent seeds with five-ps batch means.

    This checks the measured kinetic distribution for this flexible aqueous
    model. Configurational equilibrium requires separate observables.
    """
    block_ps = 5.0
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("use at least three distinct nonnegative seeds")
    if production_ps < 40 or abs(production_ps / block_ps - round(production_ps / block_ps)) > 1e-10:
        raise ValueError("replicates require at least 40 ps and whole five-ps blocks")
    output.mkdir(parents=True, exist_ok=True)
    plan = {"seeds": seeds, "preparation_ps": preparation_ps, "production_ps_per_seed": production_ps,
            "dt_ps": timestep_ps, "block_ps": block_ps,
            "mean_rule": "absolute error <= max(3 K, three standard errors); use larger batch or seed error",
            "maximum_standard_error_k": 2.0,
            "sd_ratio_bounds": [0.85, 1.15]}
    (output / "replicate_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    reports, temperatures = [], []
    for seed in seeds:
        directory = output / f"seed_{seed}"
        reports.append(run(directory, production_ps, preparation_ps, timestep_ps, seed, raise_on_failure=False))
        temperatures.append(np.loadtxt(directory / "nvt_samples.csv", delimiter=",")[:, 1])
    blocks = np.stack(temperatures).reshape(len(seeds), -1, round(block_ps / SAMPLE_PS)).mean(axis=2)
    block_se = float(np.std(blocks, ddof=1) / np.sqrt(blocks.size))
    seed_means = np.mean(temperatures, axis=1)
    seed_se = float(np.std(seed_means, ddof=1) / np.sqrt(len(seeds)))
    standard_error = max(block_se, seed_se)
    values = np.concatenate(temperatures)
    mean = float(np.mean(values))
    predicted_sd = TARGET_K * np.sqrt(2 / (3 * reports[0]["n_atoms"]))
    sd_ratio = float(np.std(values, ddof=1) / predicted_sd)
    mean_tolerance = max(3.0, 3.0 * standard_error)
    accepted = (all(report["accepted"] for report in reports)
                and standard_error <= 2.0 and abs(mean - TARGET_K) <= mean_tolerance
                and 0.85 <= sd_ratio <= 1.15)
    report = {**plan, "accepted": bool(accepted), "target_temperature_k": TARGET_K,
              "mean_temperature_k": mean, "batch_standard_error_k": block_se,
              "seed_means_k": seed_means.tolist(), "seed_standard_error_k": seed_se,
              "standard_error_k": standard_error,
              "mean_tolerance_k": mean_tolerance, "sd_ratio": sd_ratio,
              "block_means_k": blocks.tolist(), "replicates": reports}
    (output / "replicate_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not accepted:
        raise RuntimeError("replicated kinetic-moment check failed; see replicate_report.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--production-ps", type=float, default=MIN_PRODUCTION_PS)
    parser.add_argument("--preparation-ps", type=float, default=PREPARATION_PS)
    parser.add_argument("--dt-ps", type=float, default=TIMESTEP_PS)
    parser.add_argument("--seed", type=int, default=202611)
    parser.add_argument("--seeds", type=int, nargs="+")
    options = parser.parse_args()
    if options.seeds:
        result = run_replicates(options.output, options.production_ps, options.preparation_ps,
                                options.dt_ps, options.seeds)
    else:
        result = run(options.output, options.production_ps, options.preparation_ps, options.dt_ps, options.seed)
    print(json.dumps(result, indent=2))
