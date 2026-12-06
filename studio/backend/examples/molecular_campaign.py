"""Validate fixed-cell authored AMBER dynamics through the public Studio API."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
from pathlib import Path
import resource
import shutil
import sys
from time import perf_counter

import numpy as np
import openmm as mm
from openmm import app, unit as u
from fastapi.testclient import TestClient

from authored_amber_experiment import evaluate, read_atoms, response_json, save_restart, VELOCITY_UNIT
from authored_amber_stability import exact_count, reference_integrator, upload
from biology_mm.trajectory_io import read_xtc
from trium_studio.app import create_app


@dataclass(frozen=True)
class Acceptance:
    force_abs: float = 0.003
    force_rel: float = 1e-5
    energy_per_atom: float = 1e-4
    nve_per_atom: float = 0.1
    halving_ratio: float = 0.4


def inventory(system):
    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    ex = [nonbonded.getExceptionParameters(i) for i in range(nonbonded.getNumExceptions())]
    scaled = sum(qq.value_in_unit(u.elementary_charge**2) != 0 or
                 eps.value_in_unit(u.kilojoule_per_mole) != 0 for _, _, qq, _, eps in ex)
    return {
        "particles": system.getNumParticles(), "constraints": system.getNumConstraints(),
        "exceptions": len(ex), "excluded_pairs": len(ex)-scaled, "scaled_1_4_pairs": scaled,
        "bonds": sum(f.getNumBonds() for f in system.getForces() if isinstance(f, mm.HarmonicBondForce)),
        "angles": sum(f.getNumAngles() for f in system.getForces() if isinstance(f, mm.HarmonicAngleForce)),
        # AMBER serialization may write zero-amplitude placeholders for
        # topology bookkeeping. Only nonzero Fourier terms contribute U/F.
        "torsions": sum(
            f.getTorsionParameters(i)[-1].value_in_unit(u.kilojoule_per_mole) != 0.0
            for f in system.getForces() if isinstance(f, mm.PeriodicTorsionForce)
            for i in range(f.getNumTorsions())
        ),
    }


def check_authored_inventory(topology_path, initial_path, source_system, box, source_counts):
    restart = app.AmberInpcrdFile(str(initial_path))
    authored = app.AmberPrmtopFile(str(topology_path), periodicBoxVectors=restart.boxVectors)
    cutoff_nm = min(1.0, 0.475 * min(box))
    decoded = authored.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=cutoff_nm * u.nanometer,
                                     constraints=None, rigidWater=False, removeCMMotion=False)
    decoded_counts = inventory(decoded)
    if decoded_counts != source_counts:
        raise RuntimeError(f"authored inventory mismatch: reference {source_counts}, decoded {decoded_counts}")
    source = next(force for force in source_system.getForces() if isinstance(force, mm.NonbondedForce))
    expected_cutoff = source.getCutoffDistance().value_in_unit(u.nanometer)
    if source.getNonbondedMethod() != mm.NonbondedForce.PME or not np.isclose(expected_cutoff, cutoff_nm, atol=1e-7, rtol=0):
        raise ValueError(f"reference PME cutoff {expected_cutoff:g} nm must agree with authored cutoff {cutoff_nm:g} nm")
    return decoded_counts


def independent_check(ref, q, f, energy, limits):
    u_ref, f_ref = evaluate(ref, q)
    diff = f - f_ref
    values = {
        "force_component_abs_kj_mol_nm": float(np.max(np.abs(diff))),
        "force_relative_norm": float(np.linalg.norm(diff) / max(np.linalg.norm(f_ref), 1e-12)),
        "energy_abs_per_atom_kj_mol": float(abs(energy - u_ref) / len(q)),
    }
    if not all(a <= b for a, b in zip(values.values(), (limits.force_abs, limits.force_rel, limits.energy_per_atom))):
        raise RuntimeError(f"same-coordinate reference exceeded acceptance: {values}")
    return values


def block_summary(samples, duration):
    blocks = [float(np.mean(chunk)) for chunk in np.array_split(samples, min(5, len(samples)))]
    return {"mean": float(np.mean(samples)), "block_means": blocks,
            "approximate_block_duration_ps": duration / len(blocks),
            "descriptive_block_se": float(np.std(blocks, ddof=1) / np.sqrt(len(blocks))) if len(blocks) > 1 else None}


def check_exports(client, session, output, label, topology, box, dt, frames, anchors):
    pdb_path, xtc_path = output / f"{label}.pdb", output / f"{label}.xtc"
    for path in (pdb_path, xtc_path):
        response = client.get(f"{session}/export/{path.suffix[1:]}")
        if response.status_code != 200:
            raise RuntimeError(f"export {path.suffix}: {response.status_code} {response.text}")
        path.write_bytes(response.content)
    pdb = app.PDBFile(str(pdb_path))

    # OpenMM aliases some valid PDB atom names to its own conventions on
    # readback, e.g. NME CH3 -> C. Check written names verbatim and use its
    # independent reader to verify elements, coordinates and atom count.
    written_names = [line[12:16].strip() for line in pdb_path.read_text().splitlines()
                     if line.startswith(("ATOM  ", "HETATM"))]
    assert written_names == [a.name for a in topology.atoms()], "PDB exported atom names or order differ"
    assert [a.element.atomic_number for a in pdb.topology.atoms()] == [
        a.element.atomic_number for a in topology.atoms()
    ], "PDB exported elements or order differ"
    np.testing.assert_allclose(pdb.positions.value_in_unit(u.nanometer), anchors[0], atol=5.1e-5, rtol=0)
    xtc = read_xtc(xtc_path.read_bytes())
    np.testing.assert_array_equal(xtc.steps, frames)
    np.testing.assert_allclose(xtc.times_ps, np.asarray(frames) * dt, atol=3e-6, rtol=0)
    np.testing.assert_allclose(xtc.box_nm, np.broadcast_to(np.diag(box), xtc.box_nm.shape), atol=2e-6, rtol=0)
    for step, q in anchors.items():
        np.testing.assert_allclose(xtc.positions_nm[frames.index(step)], q, atol=0.00051, rtol=0)
    return {"frames": len(frames), "pdb_atoms": pdb.topology.getNumAtoms(), "xtc_precision_nm": 0.001}


def trajectory(client, topology_path, prepared, topology, ref, box, dt, duration, cadence,
               output, label, limits, observe, check_time, report, upload_options):
    session = upload(client, topology_path, prepared, dt, **upload_options)
    count, n_samples = exact_count(cadence, dt), exact_count(duration, cadence)
    n = topology.getNumAtoms()
    frames, energies, temperatures, samples = [0], [], [], []
    anchors, errors, timings = {}, [], []
    max_q_window = max_v_window = max_bond = max_speed = max_force = 0.0
    pairs = np.asarray([(a.index, b.index) for a, b in topology.bonds()])
    integrator = reference_integrator(dt)
    local = mm.Context(ref.getSystem(), integrator, ref.getPlatform())
    report.update(dt_ps=dt, steps=0, duration_ps=0.0)

    def advance(steps):
        check_time()
        start = perf_counter()
        m = response_json(client.post(f"{session}/step", json={"n_steps": steps}))
        timings.append((perf_counter() - start, steps))
        frames.append(frames[-1] + steps)
        report.update(steps=m["step"], duration_ps=m["time_ps"])
        return m

    metrics = response_json(client.get(f"{session}/metrics"))
    for index in range(n_samples + 1):
        step = index * count
        assert metrics["step"] == step and np.isclose(metrics["time_ps"], step * dt, atol=1e-9, rtol=0)
        energies.append(float(metrics["total_energy"]))
        temperatures.append(float(metrics["temperature_K"]))
        max_force = max(max_force, float(metrics["max_force"]))
        if not np.isfinite([energies[-1], temperatures[-1], max_force]).all() or metrics["health_status"] == "clash":
            raise RuntimeError(f"invalid {label} state at step {step}")
        anchor = index in (0, n_samples // 2, n_samples)
        if anchor:
            q, v, f = read_atoms(client, session, n)
            if not all(np.isfinite(axis).all() for axis in (q, v, f)):
                raise RuntimeError(f"nonfinite phase-space state in {label} at step {step}")
            anchors[step] = q
            errors.append(independent_check(ref, q, f, metrics["potential_energy"], limits))
            max_speed = max(max_speed, float(np.max(np.linalg.norm(v, axis=1))))
            if len(pairs):
                d = q[pairs[:, 0]] - q[pairs[:, 1]]
                d -= box * np.rint(d / box)
                max_bond = max(max_bond, float(np.max(np.linalg.norm(d, axis=1))))
        if index == n_samples:
            break
        if anchor:
            local.setPositions(q * u.nanometer)
            local.setVelocities(v * VELOCITY_UNIT)
            integrator.step(1)
            expected = local.getState(getPositions=True, getVelocities=True)
            metrics = advance(1)
            actual_q, actual_v, _ = read_atoms(client, session, n)
            expected_q = expected.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            expected_v = expected.getVelocities(asNumpy=True).value_in_unit(VELOCITY_UNIT)
            max_q_window = max(max_q_window, float(np.max(np.abs(actual_q - expected_q))))
            max_v_window = max(max_v_window, float(np.max(np.abs(actual_v - expected_v))))
            np.testing.assert_allclose(actual_q, expected_q, atol=2e-8, rtol=0)
            np.testing.assert_allclose(actual_v, expected_v, atol=5e-6, rtol=0)
            anchors[step + 1] = actual_q
        if not anchor or count > 1:
            metrics = advance(count - int(anchor))
    exports = check_exports(client, session, output, label, topology, box, dt, frames, anchors)
    if observe is not None:
        xtc = read_xtc((output / f"{label}.xtc").read_bytes())
        samples = [observe(x) for s, x in zip(xtc.steps, xtc.positions_nm) if s % count == 0]
    drift = (np.asarray(energies) - energies[0]) / n
    report.update({
        "nve_band_kj_mol_atom": float(np.max(np.abs(drift))), "nve_end_kj_mol_atom": float(drift[-1]),
        "nve_slope_kj_mol_atom_ps": float(np.polyfit(np.arange(len(drift)) * cadence, drift, 1)[0]),
        "temperature_K": block_summary(temperatures, duration),
        "observables": {k: block_summary([item[k] for item in samples], duration) for k in samples[0]} if samples else {},
        "reference": {"sample_count": len(errors), **{k: max(e[k] for e in errors) for k in errors[0]}},
        "max_sampled_force_norm_kj_mol_nm": max_force, "max_anchor_speed_nm_ps": max_speed,
        "max_anchor_bond_nm": max_bond, "max_single_step_q_error_nm": max_q_window,
        "max_single_step_v_error_nm_ps": max_v_window, "exports": exports,
        "public_step_seconds_per_step": sum(secs for secs, _ in timings) / sum(s for _, s in timings),
    })
    return session, q, v


def check_restart(client, session, topology, parm, path, q, v, dt, upload_options):
    save_restart(parm, path, q, v)
    restarted = upload(client, topology, path, dt, **upload_options)
    qr, vr, _ = read_atoms(client, restarted, len(q))
    np.testing.assert_allclose(qr, q, atol=5.1e-9, rtol=0)
    np.testing.assert_allclose(vr, v, atol=1.1e-7, rtol=0)
    for active in (session, restarted):
        response_json(client.post(f"{active}/step"))
    continued = read_atoms(client, session, len(q))
    resumed = read_atoms(client, restarted, len(q))
    for actual, expected, limit in zip(resumed, continued, (6e-9, 8e-6, 0.015)):
        np.testing.assert_allclose(actual, expected, atol=limit, rtol=0)
    return {"q_delta_nm": float(np.max(np.abs(qr-q))), "v_delta_nm_ps": float(np.max(np.abs(vr-v))),
            "continued_force_error_kj_mol_nm": float(np.max(np.abs(continued[2]-resumed[2])))}


def write_report(output, report):
    staged = output / "report.pending.json"
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    staged.replace(output / "report.json")


def run_campaign(output, fixture, *, duration_ps=20.0, dt_ps=0.0005, sample_ps=0.2, warmup_ps=1.0,
                 seed=9273, temperature_k=298.0, observe=None, acceptance=Acceptance(),
                 max_wall_seconds=1000, min_iterations=3000, lj_switch_width_nm=None, prepared_from=None,
                 ewald_error_tolerance=None, public_preparation=False, provenance=None):
    """Run a provider returning (topology, reference_system, parm, positions_nm)."""
    if not all(np.isfinite(v) and v > 0 for v in (duration_ps, dt_ps, sample_ps, warmup_ps, max_wall_seconds)):
        raise ValueError("time settings must be positive and finite")
    if ewald_error_tolerance is not None and not 0 < ewald_error_tolerance < 0.5:
        raise ValueError("Ewald error tolerance must be finite and between 0 and 0.5")
    if prepared_from is not None:
        source = Path(prepared_from)
        if output.resolve() == source.resolve() or (output.exists() and source.exists() and output.samefile(source)):
            raise ValueError("output must differ from prepared source directory")
    samples = exact_count(duration_ps, sample_ps)
    exact_count(sample_ps, dt_ps)
    warm_dt = 0.0005
    warm_steps = exact_count(warmup_ps, warm_dt)
    if not 2 <= samples <= 120:
        raise ValueError("2–120 data samples are supported by the retained trajectory")
    started = perf_counter()

    def check_time():
        if perf_counter() - started > max_wall_seconds:
            raise RuntimeError(f"campaign exceeded {max_wall_seconds} s wall budget; validation incomplete")

    output.mkdir(parents=True, exist_ok=True)
    if provenance is not None:
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    report = {"status": "failed", "acceptance": asdict(acceptance), "seed": seed}
    report["protocol"] = {
        "cell_control": "fixed", "production_integrator": "velocity_verlet", "production_ensemble": "NVE",
        "production_timesteps_ps": [dt_ps, dt_ps/2], "production_duration_ps_each": duration_ps,
        "sample_every_ps": sample_ps, "minimization_max_iterations": min_iterations,
        "minimization_rms_force_limit_kj_mol_nm": 10.0,
    }
    try:
        topology, system, parm, q = fixture()
        box_matrix = np.asarray([vector.value_in_unit(u.nanometer) for vector in system.getDefaultPeriodicBoxVectors()])
        box = np.diag(box_matrix)
        if np.any(box <= 0) or not np.allclose(box_matrix, np.diag(box)) or system.getNumConstraints():
            raise ValueError("campaign requires a fixed orthorhombic box and flexible authored force field")
        n = system.getNumParticles()
        masses = np.asarray([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)])
        report.update(atoms=n, topology=inventory(system), box_nm=box.tolist(), openmm_version=mm.__version__)
        topology_path, initial, prepared = [output / name for name in ("model.prmtop", "initial.rst7", "prepared.rst7")]
        parm.write_parm(str(topology_path))
        if prepared_from is None:
            save_restart(parm, initial, q)
        else:
            source = Path(prepared_from)
            old_topology = (source / topology_path.name).read_bytes().split(b"\n", 1)[1]
            new_topology = topology_path.read_bytes().split(b"\n", 1)[1]
            if old_topology != new_topology:
                raise ValueError("prepared coordinates require the exact authored topology")
            for path in (initial, prepared):
                shutil.copyfile(source / path.name, path)
        report["decoded_authored_topology"] = check_authored_inventory(topology_path, initial, system, box, report["topology"])
        nonbonded = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
        cutoff = nonbonded.getCutoffDistance().value_in_unit(u.nanometer)
        lj_switch_nm = None
        if lj_switch_width_nm is not None:
            if not np.isfinite(lj_switch_width_nm) or not 0 < lj_switch_width_nm < cutoff:
                raise ValueError("LJ switch width must be positive and less than the cutoff")
            lj_switch_nm = cutoff - lj_switch_width_nm
            nonbonded.setSwitchingDistance(lj_switch_nm * u.nanometer)
            nonbonded.setUseSwitchingFunction(True)
        if ewald_error_tolerance is not None:
            nonbonded.setEwaldErrorTolerance(ewald_error_tolerance)
        report["nonbonded"] = {
            "method": "PME", "cutoff_nm": cutoff, "lj_switch_nm": lj_switch_nm,
            "ewald_error_tolerance": nonbonded.getEwaldErrorTolerance(),
        }
        upload_options = {"lj_switch_nm": lj_switch_nm, "ewald_error_tolerance": ewald_error_tolerance}
        platform = mm.Platform.getPlatformByName("Reference")
        ref_integrator = reference_integrator(dt_ps)
        ref = mm.Context(system, ref_integrator, platform)
        with TestClient(create_app()) as client:
            warm_options = {"temperature_k": temperature_k, "seed": seed} if public_preparation else {}
            session = upload(client, topology_path, initial, warm_dt if public_preparation else dt_ps,
                             **upload_options, **warm_options)
            q, _, f = read_atoms(client, session, n)
            m = response_json(client.get(f"{session}/metrics"))
            assert m["n_atoms"] == n
            report["cold_reference"] = independent_check(ref, q, f, m["potential_energy"], acceptance)
            if prepared_from is None:
                minimum = response_json(client.post(f"{session}/minimize", json={"max_iterations": min_iterations}))
                report["minimization"] = {k: minimum[k] for k in ("converged", "rms_force_after", "energy_before", "energy_after")}
                if not minimum["converged"] or minimum["energy_after"] > minimum["energy_before"]:
                    raise RuntimeError(f"authored minimization did not converge: {report['minimization']}")
                q, _, f = read_atoms(client, session, n)
                report["minimized_reference"] = independent_check(ref, q, f, minimum["energy_after"], acceptance)
                temperatures = []
                batches = np.array_split(np.arange(warm_steps), min(warm_steps, 25))
                if public_preparation:
                    for batch in batches:
                        check_time()
                        metrics = response_json(client.post(f"{session}/step", json={"n_steps": len(batch)}))
                        temperatures.append(metrics["temperature_K"])
                    if metrics["step"] != warm_steps:
                        raise RuntimeError("Studio preparation did not complete the requested steps")
                    q, v, _ = read_atoms(client, session, n)
                    preparation_key = "Studio_BAOAB_ps"
                else:
                    integrator = mm.LangevinMiddleIntegrator(temperature_k, 1.0, warm_dt)
                    integrator.setRandomNumberSeed(seed)
                    warm = mm.Context(system, integrator, platform)
                    warm.setPositions(q * u.nanometer)
                    warm.setVelocitiesToTemperature(temperature_k, seed)
                    for batch in batches:
                        check_time()
                        integrator.step(len(batch))
                        state = warm.getState(getPositions=True, getVelocities=True)
                        v = state.getVelocities(asNumpy=True).value_in_unit(VELOCITY_UNIT)
                        temperatures.append(float(np.sum(masses[:, None] * v**2) / (3 * n * 0.008314462618)))
                    q = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
                    del warm, integrator, state
                    preparation_key = "OpenMM_Langevin_ps"
                if not np.isfinite(temperatures).all():
                    raise RuntimeError("nonfinite NVT preparation temperatures")
                save_restart(parm, prepared, q, v)
                report["preparation"] = {preparation_key: warmup_ps, "steps": warm_steps,
                                         "dt_ps": warm_dt, "target_K": temperature_k,
                                         "sampled_K": block_summary(temperatures, warmup_ps)}
            else:
                report["preparation"] = {"reused_checkpoint": str(prepared_from)}
            report["input_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (topology_path, initial, prepared)}
            report["status"] = "running"
            write_report(output, report)
            report["coarse"] = coarse = {}
            report["fine"] = fine = {}
            session, q, v = trajectory(client, topology_path, prepared, topology, ref, box, dt_ps, duration_ps, sample_ps,
                                       output, "coarse", acceptance, observe, check_time, coarse, upload_options)
            coarse["restart"] = check_restart(
                client, session, topology_path, parm, output / "recovery.rst7", q, v, dt_ps, upload_options,
            )
            write_report(output, report)
            trajectory(client, topology_path, prepared, topology, ref, box, dt_ps/2, duration_ps, sample_ps,
                       output, "fine", acceptance, observe, check_time, fine, upload_options)
            band = coarse["nve_band_kj_mol_atom"]
            ratio = fine["nve_band_kj_mol_atom"] / max(band, np.finfo(float).tiny)
            report["fine_to_coarse_nve_band"] = ratio
            if band > acceptance.nve_per_atom or ratio > acceptance.halving_ratio:
                raise RuntimeError(f"NVE acceptance failed: coarse band {band:.6g}, halving ratio {ratio:.6g}")
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        report["wall_seconds"] = perf_counter() - started
        report["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        write_report(output, report)
    return report


def load_callable(spec):
    module, function = spec.split(":", 1)
    return getattr(importlib.import_module(module), function)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixture", required=True, metavar="MODULE:CALLABLE")
    parser.add_argument("--observe", metavar="MODULE:CALLABLE")
    parser.add_argument("--duration-ps", type=float, default=20.0)
    parser.add_argument("--dt-ps", type=float, default=0.0005)
    parser.add_argument("--sample-ps", type=float, default=0.2)
    parser.add_argument("--warmup-ps", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=9273)
    parser.add_argument("--temperature-k", type=float, default=298.0)
    parser.add_argument("--max-wall-seconds", type=float, default=1000)
    parser.add_argument("--min-iterations", type=int, default=3000)
    parser.add_argument("--lj-switch-width-nm", type=float, help="apply an explicit quintic LJ switch below the original cutoff")
    parser.add_argument("--ewald-error-tolerance", type=float, help="request the same PME error tolerance for upload and reference")
    parser.add_argument("--public-preparation", action="store_true", help="prepare the fixed cell with Studio BAOAB")
    parser.add_argument("--prepared-from", type=Path, help="reuse saved initial and prepared coordinates with the exact topology")
    options = vars(parser.parse_args())
    options["fixture"] = load_callable(options["fixture"])
    if options["observe"] is not None:
        options["observe"] = load_callable(options["observe"])
    result = run_campaign(**options)
    print(f"Passed {result['atoms']} sites at each timestep; report in {options['output']}")
