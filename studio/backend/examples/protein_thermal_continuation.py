"""Extend the verified 1XEP state with fixed-cell, seeded OpenMM BAOAB."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np
from scipy.stats import t as student_t


GAS_CONSTANT = 0.00831446261815324  # kJ mol^-1 K^-1
OBSERVABLES = (
    "temperature_k", "potential_kj_mol_per_atom", "protein_ca_rmsd_nm",
    "ligand_aligned_rmsd_nm", "ligand_hydration_oxygen_count",
)
STATIONARITY_MARGINS = dict(zip(OBSERVABLES, (3.0, 0.05, 0.05, 0.10, 2.0)))


def align_on_protein(positions, reference, indices):
    """Fit a proper rigid transform on protein C-alpha atoms and apply it to every row."""
    center = positions[indices].mean(axis=0)
    target = reference[indices].mean(axis=0)
    centered = positions - center
    left, _, right = np.linalg.svd(centered[indices].T @ (reference[indices] - target))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return centered @ left @ right + target


def baoab_integrator(mm, dt_ps, temperature_k, friction_ps_inverse, seed):
    """Use on-step velocities, so a Studio BAOAB state needs no velocity conversion."""
    integrator = mm.CustomIntegrator(dt_ps)
    integrator.setRandomNumberSeed(seed)
    decay = np.exp(-friction_ps_inverse * dt_ps)
    integrator.addGlobalVariable("ou_decay", decay)
    integrator.addGlobalVariable("ou_variance_energy", GAS_CONSTANT * temperature_k * (-np.expm1(-2 * friction_ps_inverse * dt_ps)))
    integrator.addComputePerDof("v", "v + (dt/2)*f/m")
    integrator.addComputePerDof("x", "x + (dt/2)*v")
    integrator.addComputePerDof("v", "ou_decay*v + sqrt(ou_variance_energy/m)*gaussian")
    integrator.addComputePerDof("x", "x + (dt/2)*v")
    integrator.addComputePerDof("v", "v + (dt/2)*f/m")
    return integrator


def _integrated_autocorrelation(values):
    """Return the positive monotone paired-lag estimate in samples."""
    centered = values - values.mean()
    n = len(centered)
    # Zero padding obtains the linear, rather than circular, autocovariance.
    spectrum = np.fft.rfft(centered, n=2 * n)
    autocov = np.fft.irfft(np.abs(spectrum)**2, n=2 * n)[:n]
    if autocov[0] <= 0:
        return 1.0
    paired = autocov[:n - n % 2].reshape(-1, 2).sum(axis=1) / autocov[0]
    stop = np.flatnonzero(paired <= 0)
    positive = paired[:stop[0]] if len(stop) else paired
    return max(1.0, float(-1 + 2 * np.minimum.accumulate(positive).sum()))


def _confidence(values, within_variances, bounds, *, exponentiate=False):
    # Use the larger uncertainty from independent replica means and from
    # measured batch means, with replica-level Student-t degrees of freedom.
    replicas = len(values)
    error = max(np.std(values, ddof=1)/np.sqrt(replicas), np.sqrt(np.sum(within_variances))/replicas)
    center = float(np.mean(values))
    radius = float(student_t.ppf(.975, replicas-1) * error)
    interval = [center-radius, center+radius]
    if exponentiate:
        center = float(np.exp(center))
        interval = np.exp(interval).tolist()
    return {
        "estimate": center, "ci95": interval, "margin": list(bounds),
        "within_margin": bool(bounds[0] <= interval[0] <= interval[1] <= bounds[1]),
    }


def diagnose_equilibration(samples, target_k, kinetic_dof, block_samples):
    """Test declared equivalence on fixed measurement halves and canonical moments."""
    values = np.asarray(samples, dtype=float)
    if values.ndim != 3 or values.shape[-1] != len(OBSERVABLES) or not np.isfinite(values).all():
        raise ValueError("Expected finite replicate-by-time-by-observable measurements")
    replicas, n_samples, _ = values.shape
    if replicas < 3 or block_samples < 3 or n_samples < 4 * block_samples or n_samples % (2 * block_samples):
        return {"qualified": False, "status": "insufficient_samples", "checks": {}}
    expected_variance = 2.0 * target_k**2 / kinetic_dof
    blocks = values.reshape(replicas, -1, block_samples, len(OBSERVABLES))
    means = blocks.mean(axis=2)
    checks = {
        "temperature_mean": _confidence(
            means[:, :, 0].mean(axis=1), means[:, :, 0].var(axis=1, ddof=1) / means.shape[1],
            (target_k-3, target_k+3),
        ),
    }
    variance_blocks = blocks[:, :, :, 0].var(axis=2, ddof=1) / expected_variance
    variance_logs = np.log(np.maximum(variance_blocks, np.finfo(float).tiny))
    whole_variance = np.maximum(values[:, :, 0].var(axis=1, ddof=1) / expected_variance, np.finfo(float).tiny)
    checks["temperature_variance_ratio"] = _confidence(
        np.log(whole_variance), variance_logs.var(axis=1, ddof=1) / means.shape[1], (0.75, 1.25), exponentiate=True,
    )
    first, second = np.split(means, 2, axis=1)
    for index, name in enumerate(OBSERVABLES):
        margin = STATIONARITY_MARGINS[name]
        contrast = second[:, :, index].mean(axis=1) - first[:, :, index].mean(axis=1)
        uncertainty = (second[:, :, index].var(axis=1, ddof=1) + first[:, :, index].var(axis=1, ddof=1))/first.shape[1]
        checks[name] = _confidence(contrast, uncertainty, (-margin, margin))
    tau = {
        name: max(_integrated_autocorrelation(half) for replicate in values[:, :, index] for half in np.split(replicate, 2))
        for index, name in enumerate(OBSERVABLES)
    }
    tau["temperature_squared_deviation"] = max(
        _integrated_autocorrelation((half - target_k)**2)
        for replicate in values[:, :, 0] for half in np.split(replicate, 2)
    )
    block_resolves_correlation = max(tau.values()) <= block_samples / 2
    qualified = block_resolves_correlation and all(check["within_margin"] for check in checks.values())
    return {
        "quoted_intervals": "95% replica-aware intervals with fixed-block uncertainty",
        "status": "qualified" if qualified else "equilibration_unresolved",
        "qualified": qualified, "checks": checks, "replicate_means": values.mean(axis=1).tolist(),
        "reference_temperature_sd_k": np.sqrt(expected_variance),
        "max_integrated_autocorrelation_samples": tau,
        "block_resolves_correlation": block_resolves_correlation,
    }


def _geometry(topology, reference, box):
    ligand = [atom for atom in topology.atoms() if atom.residue.name == "UNL"]
    if len(ligand) != 14:
        raise ValueError("Expected the fourteen-site 1XEP catechol residue")
    ca = np.array([atom.index for atom in topology.atoms() if atom.name == "CA" and atom.element.symbol == "C"])
    heavy = np.array([atom.index for atom in ligand if atom.element.atomic_number > 1])
    oxygens = np.array([atom.index for atom in ligand if atom.element.symbol == "O"])
    water = np.array([atom.index for atom in topology.atoms()
                      if atom.residue.name in {"HOH", "WAT"} and atom.element.symbol == "O"])
    if len(ca) < 3 or len(oxygens) != 2 or not len(water):
        raise ValueError("Incomplete 1XEP protein, catechol, or water identities")
    # The measured ligand pose is fitted to the protein, with its molecular
    # image anchored using the nearest crystallographic pocket C-alpha atoms.
    distances = np.linalg.norm(reference[ca, None] - reference[heavy], axis=-1).min(axis=1)
    pocket = ca[np.argsort(distances)[:8]]

    def measure(positions):
        relative = positions[oxygens, None] - positions[water]
        relative -= box * np.rint(relative / box)
        hydration = float(np.count_nonzero(np.min(np.sum(relative**2, axis=-1), axis=0) < 0.35**2))
        solute = positions[:max(heavy)+1].copy()
        shift = solute[heavy].mean(axis=0) - solute[pocket].mean(axis=0)
        solute[heavy] -= box * np.rint(shift / box)
        aligned = align_on_protein(solute, reference, ca)
        errors = np.sum((aligned-reference[:len(aligned)])**2, axis=1)
        return float(np.sqrt(np.mean(errors[ca]))), float(np.sqrt(np.mean(errors[heavy]))), hydration

    return measure


def _checkpoint(path, context, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, samples=np.asarray(rows, dtype=float).reshape(-1, len(OBSERVABLES)),
                 checkpoint=np.frombuffer(context.createCheckpoint(), dtype=np.uint8))
    temporary.replace(path)


def _phase_space(state, units):
    return (state.getPositions(asNumpy=True).value_in_unit(units.nanometer),
            state.getVelocities(asNumpy=True).value_in_unit(units.nanometer / units.picosecond))


def _restart_check(context, integrator, units):
    initial = context.createCheckpoint()
    before = context.getStepCount()
    integrator.step(2)
    expected = _phase_space(context.getState(getPositions=True, getVelocities=True), units)
    context.loadCheckpoint(initial)
    integrator.step(2)
    repeated = _phase_space(context.getState(getPositions=True, getVelocities=True), units)
    errors = [float(np.max(np.abs(a-b))) for a, b in zip(expected, repeated)]
    if context.getStepCount() != before+2 or not (errors[0] <= 1e-10 and errors[1] <= 1e-8):
        raise RuntimeError(f"Same-platform BAOAB checkpoint replay disagreed: q/v errors {errors}")
    context.loadCheckpoint(initial)
    return {"q_error_nm": errors[0], "v_error_nm_ps": errors[1], "steps_replayed": 2}


def _replica(source, output, seed, protocol, wall_seconds):
    import openmm as mm
    from openmm import app, unit as u
    from trium_studio.authored_amber import AuthoredAmberModel

    started = monotonic()
    prmtop = source / "model.prmtop"
    source_restart = source / "prepared.rst7"
    model = AuthoredAmberModel.from_bytes(
        prmtop.read_bytes(), source_restart.read_bytes(), rcut_nm=1., lj_switch_nm=.9, ewald_error_tolerance=1e-6,
    )
    positions, velocities, box, masses = model.positions_nm, model.velocities_nm_ps, model.box_nm, model.masses_dalton
    if velocities is None or box is None or not np.array_equal(box, np.diag(np.diag(box))):
        raise ValueError("Expected the periodic 1XEP prepared state with velocities and orthorhombic box")
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(model._context.getSystem()))
    if any(isinstance(force, mm.CMMotionRemover) for force in system.getForces()):
        raise ValueError("Thermal diagnostics require all Cartesian momentum degrees of freedom")
    dof = 3 * len(masses)
    topology = app.AmberPrmtopFile(str(prmtop)).topology
    geom = _geometry(topology, positions, np.diag(box))
    integrator = baoab_integrator(mm, protocol["dt_ps"], 298.0, .5, seed)
    properties = {"Threads": str(protocol["threads"]), "DeterministicForces": "true"} if protocol["platform"] == "CPU" else {}
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName(protocol["platform"]), properties)
    context.setPositions(positions)
    context.setVelocities(velocities)
    energy_unit = u.kilojoule_per_mole
    force_unit = energy_unit / u.nanometer
    cold = context.getState(getEnergy=True, getForces=True)
    reference_e, reference_f = model.evaluate(positions)
    delta_f = cold.getForces(asNumpy=True).value_in_unit(force_unit) - reference_f
    parity = {
        "force_component_abs_kj_mol_nm": float(np.max(np.abs(delta_f))),
        "force_relative_norm": float(np.linalg.norm(delta_f) / max(np.linalg.norm(reference_f), 1e-12)),
        "energy_abs_per_atom_kj_mol": abs(cold.getPotentialEnergy().value_in_unit(energy_unit) - reference_e) / len(masses),
    }
    if not all(error <= limit for error, limit in zip(parity.values(), (.003, 1e-5, 1e-4))):
        raise RuntimeError(f"Prepared-state parity with Studio Reference exceeded its declared limits: {parity}")
    model.close()

    path = output / f"replica-{seed}.npz"
    rows = []
    cadence = protocol["sample_steps"]
    total = protocol["burn_steps"] + protocol["measured_steps"]
    resuming = path.exists()
    if resuming:
        with np.load(path, allow_pickle=False) as saved:
            context.loadCheckpoint(saved["checkpoint"].tobytes())
            rows = saved["samples"].tolist()
        if (context.getStepCount() != len(rows) * cadence or context.getStepCount() > total):
            raise ValueError("Checkpoint step does not match its samples and declared protocol")
    replay = _restart_check(context, integrator, u)
    coordinates = None
    if protocol["save_coordinates"]:
        coordinate_path = output / f"coordinates-{seed}.npy"
        shape = (total//cadence+1, len(masses), 3)
        coordinates = np.lib.format.open_memmap(coordinate_path, mode="r+" if resuming else "w+",
                                                dtype=np.float32, shape=shape)
        if coordinates.shape != shape or coordinates.dtype != np.float32:
            raise ValueError("Coordinate cache does not match the declared sampling schedule")
        if not resuming:
            coordinates[0] = positions
    step_seconds = 0.0
    start_step = context.getStepCount()
    while context.getStepCount() < total and monotonic()-started < wall_seconds:
        step_started = monotonic()
        integrator.step(cadence)
        step_seconds += monotonic()-step_started
        state = context.getState(getPositions=True, getVelocities=True, getEnergy=True)
        q, v = _phase_space(state, u)
        temperature = float(np.sum(masses[:, None] * v**2) / (dof * GAS_CONSTANT))
        potential = state.getPotentialEnergy().value_in_unit(energy_unit) / len(masses)
        row = [temperature, potential, *geom(q)]
        if not np.isfinite(row).all():
            raise RuntimeError(f"Nonfinite thermal observation at seed {seed}, step {context.getStepCount()}")
        rows.append(row)
        if coordinates is not None:
            coordinates[len(rows)] = q
        if len(rows) % protocol["block_samples"] == 0:
            if coordinates is not None:
                coordinates.flush()
            _checkpoint(path, context, rows)
    if coordinates is not None:
        coordinates.flush()
    _checkpoint(path, context, rows)

    final_state = context.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=True)
    q, v = _phase_space(final_state, u)
    # Independently compare the current coordinates to the same decoded
    # double-precision Reference evaluator, including on resumed runs.
    oracle = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    oracle.setPositions(q)
    comparison = oracle.getState(getForces=True, getEnergy=True)
    expected = comparison.getForces(asNumpy=True).value_in_unit(force_unit)
    difference = final_state.getForces(asNumpy=True).value_in_unit(force_unit) - expected
    terminal_parity = {
        "force_component_abs_kj_mol_nm": float(np.max(np.abs(difference))),
        "force_relative_norm": float(np.linalg.norm(difference)/max(np.linalg.norm(expected), 1e-12)),
        "energy_abs_per_atom_kj_mol": abs(final_state.getPotentialEnergy().value_in_unit(energy_unit)
                                           - comparison.getPotentialEnergy().value_in_unit(energy_unit))/len(masses),
    }
    if not all(error <= limit for error, limit in zip(terminal_parity.values(), (.003, 1e-5, 1e-4))):
        raise RuntimeError(f"Terminal-state parity with Reference exceeded limits: {terminal_parity}")
    completed = context.getStepCount() == total
    trajectory = None
    if completed:
        np.savez(output/f"state-{seed}.npz", positions_nm=q, velocities_nm_ps=v, box_nm=box)
        if coordinates is not None:
            from biology_mm.trajectory_io import XTCWriter

            xtc = output / f"trajectory-{seed}.xtc"
            temporary = xtc.with_suffix(".tmp")
            with XTCWriter(temporary, precision=1000.0) as writer:
                for index, frame in enumerate(coordinates):
                    step = index * cadence
                    writer.write_frame(frame, step=step, time_ps=step*protocol["dt_ps"], box=box)
            temporary.replace(xtc)
            trajectory = {"file": xtc.name, "frames": len(coordinates), "precision_nm": .001}
    return {
        "seed": seed, "steps": context.getStepCount(), "completed": completed, "dof": dof,
        "cold_reference": parity, "terminal_reference": terminal_parity, "checkpoint_replay": replay,
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "initial_temperature_k": float(np.sum(masses[:, None] * velocities**2) / (dof * GAS_CONSTANT)),
        "terminal_temperature_k": float(np.sum(masses[:, None] * v**2) / (dof * GAS_CONSTANT)),
        "seconds_per_integrator_step_this_run": step_seconds/max(1, context.getStepCount()-start_step),
        "trajectory": trajectory,
        "wall_seconds": monotonic()-started, "samples": rows,
    }


def run(source, output, *, burn_ps, measure_ps, sample_ps, block_ps, dt_ps, seeds, platform, threads, workers, wall_seconds,
        save_coordinates=False):
    import openmm as mm
    from authored_amber_stability import exact_count

    if len(set(seeds)) != len(seeds) or any(not 0 < seed < 2**31 for seed in seeds):
        raise ValueError("Replica seeds must be unique positive OpenMM seeds")
    if any(not np.isfinite(value) or value <= 0 for value in (dt_ps, burn_ps, measure_ps, sample_ps, block_ps, wall_seconds)):
        raise ValueError("Simulation times must be positive and finite")
    if not 1 <= workers <= len(seeds) or threads < 1:
        raise ValueError("Worker and CPU thread counts must be positive, with at most one worker per replica")
    source = source.resolve()
    output = output.resolve()
    if source == output:
        raise ValueError("Use a separate output directory for continuation")
    prior = json.loads((source / "report.json").read_text())
    origin = json.loads((source / "provenance.json").read_text())
    digests = {name: sha256((source/name).read_bytes()).hexdigest() for name in ("model.prmtop", "prepared.rst7")}
    if any(prior["input_sha256"][name] != digest for name, digest in digests.items()):
        raise ValueError("Continuation inputs do not match the published campaign report")
    if (prior["status"] != "passed" or origin["structure_id"] != "1XEP"
            or prior["nonbonded"] != {"method": "PME", "cutoff_nm": 1., "lj_switch_nm": .9, "ewald_error_tolerance": 1e-6}):
        raise ValueError("Expected the verified 1XEP PME/switch campaign as thermal source")
    burn_steps = exact_count(burn_ps, dt_ps)
    measured_steps = exact_count(measure_ps, dt_ps)
    cadence = exact_count(sample_ps, dt_ps)
    block_samples = exact_count(block_ps, sample_ps)
    if burn_steps % cadence or measured_steps % cadence:
        raise ValueError("Burn and measurement durations must contain exact sample periods")
    protocol = {
        "openmm_version": mm.__version__, "platform": platform, "threads": threads, "input_sha256": digests,
        "seeds": list(seeds), "burn_steps": burn_steps, "measured_steps": measured_steps, "sample_steps": cadence,
        "dt_ps": dt_ps, "block_samples": block_samples, "temperature_k": 298., "friction_ps_inverse": .5,
        "nonbonded": prior["nonbonded"], "geometry_observables": list(OBSERVABLES),
        "stationarity_margins": STATIONARITY_MARGINS, "cell_control": "fixed", "save_coordinates": save_coordinates,
        "kinetic_variance_ratio_margin": [.75, 1.25], "confidence_level": .95, "blocks_per_integrated_autocorrelation": 2,
    }
    output.mkdir(parents=True, exist_ok=True)
    configuration = output / "protocol.json"
    if configuration.exists():
        if json.loads(configuration.read_text()) != protocol:
            raise ValueError("Resuming requires the identical numerical and scientific protocol with the same inputs")
    else:
        configuration.write_text(json.dumps(protocol, indent=2, allow_nan=False)+"\n")
    started = monotonic()
    if workers == 1:
        replicas = [_replica(source, output, seed, protocol, wall_seconds) for seed in seeds]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(_replica, source, output, seed, protocol, wall_seconds) for seed in seeds]
            replicas = [future.result() for future in futures]
    rows = [replica.pop("samples")[burn_steps//cadence:] for replica in replicas]
    if all(replica["completed"] for replica in replicas):
        diagnostic = diagnose_equilibration(rows, 298., replicas[0]["dof"], block_samples)
    else:
        diagnostic = {"status": "paused_at_checkpoint", "qualified": False, "checks": {}}
    report = {**diagnostic, "replicas": replicas, "wall_seconds": monotonic()-started, "protocol": protocol}
    output.joinpath("report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Completed 1XEP molecular campaign directory")
    parser.add_argument("--output", required=True, type=Path, help="Separate, resumable output directory")
    parser.add_argument("--burn-ps", type=float, default=4.)
    parser.add_argument("--measure-ps", type=float, default=4.)
    parser.add_argument("--sample-ps", type=float, default=.05)
    parser.add_argument("--block-ps", type=float, default=1.)
    parser.add_argument("--dt-ps", type=float, default=.0005)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--platform", choices=("Reference", "CPU"), default="Reference")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wall-seconds", type=float, default=14400., help="Wall limit per replica, checked at each sample")
    parser.add_argument("--save-coordinates", action="store_true", help="Retain the sampled trajectory as disk-backed coordinates and XTC")
    result = run(**vars(parser.parse_args()))
    print(result["status"], [replica["steps"] for replica in result["replicas"]])
