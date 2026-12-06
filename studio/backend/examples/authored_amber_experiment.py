"""Exercise fixed-cell authored AMBER using a synthetic aqueous reference model."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit as u
import parmed
from fastapi.testclient import TestClient

from biology_mm.trajectory_io import read_xtc
from trium_studio.app import create_app


SEED = 9273
DT_PS = 0.00025
BOX_NM = 1.24
TEMPERATURE_K = 298.0
FORCE_UNIT = u.kilojoule_per_mole / u.nanometer
VELOCITY_UNIT = u.nanometer / u.picosecond


def make_fixture():
    """Build an independent OpenMM model, then serialize it as an AMBER topology."""
    rng = np.random.default_rng(SEED)
    topology = app.Topology()
    chain = topology.addChain()
    box = tuple(mm.Vec3(*row) for row in np.eye(3) * BOX_NM) * u.nanometer
    topology.setPeriodicBoxVectors(box)
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*box)
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(0.475 * BOX_NM)
    bonds = mm.HarmonicBondForce()
    angles = mm.HarmonicAngleForce()
    torsions = mm.PeriodicTorsionForce()
    positions = []
    bond_pairs = []

    def atom(residue, name, element, mass, charge, sigma, epsilon, position):
        out = topology.addAtom(name, element, residue)
        system.addParticle(mass)
        nonbonded.addParticle(charge, sigma, epsilon)
        positions.append(position)
        return out

    def connect(a, b, length, stiffness):
        topology.addBond(a, b)
        bonds.addBond(a.index, b.index, length, stiffness)
        bond_pairs.append((a.index, b.index))

    organic = topology.addResidue("ORG", chain)
    geometry = np.array([[0.40, 0.56, 0.55], [0.54, 0.56, 0.55],
                         [0.60, 0.70, 0.55], [0.73, 0.72, 0.62]])
    sites = [atom(organic, f"C{i+1}", app.element.carbon, 12.011, charge, sigma, eps, q)
             for i, (charge, sigma, eps, q) in enumerate(
                 zip([0.2, -0.2, -0.15, 0.15], [0.32, 0.31, 0.33, 0.34],
                     [0.30, 0.28, 0.34, 0.36], geometry))]
    for a, b in zip(sites, sites[1:]):
        connect(a, b, 0.153, 210000.0)
    for i in range(2):
        angles.addAngle(i, i + 1, i + 2, np.deg2rad(112), 340.0)
    torsions.addTorsion(0, 1, 2, 3, 3, 0.0, 1.5)
    probe = np.array([0.77, 0.48, 0.68])
    atom(topology.addResidue("PRB", chain), "AR", app.element.argon, 39.948,
         0.0, 0.34, 0.5, probe)

    water_angle = np.deg2rad(104.52)
    water_geometry = np.array([[0, 0, 0], [1, 0, 0],
                               [np.cos(water_angle), np.sin(water_angle), 0]]) * 0.09572
    exclusion_centers = np.vstack((geometry, probe))
    for grid_index in np.ndindex(4, 4, 4):
        center = (np.asarray(grid_index) + 0.5) * (BOX_NM / 4)
        displacement = center - exclusion_centers
        displacement -= BOX_NM * np.rint(displacement / BOX_NM)
        if np.min(np.linalg.norm(displacement, axis=1)) < 0.26:
            continue
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation[:, 0] *= np.linalg.det(rotation)
        q = center + water_geometry @ rotation
        water = topology.addResidue("HOH", chain)
        oxygen = atom(water, "O", app.element.oxygen, 15.999, -0.834, 0.315075, 0.635968, q[0])
        for i in (1, 2):
            connect(oxygen, atom(water, f"H{i}", app.element.hydrogen, 1.008,
                                 0.417, 1.0, 0.0, q[i]), 0.09572, 462750)
        angles.addAngle(oxygen.index + 1, oxygen.index, oxygen.index + 2, water_angle, 836.8)
    nonbonded.createExceptionsFromBonds(bond_pairs, 1 / 1.2, 0.5)
    for force in (nonbonded, bonds, angles, torsions):
        system.addForce(force)
    q = np.asarray(positions)
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton)
                       for i in range(system.getNumParticles())])
    structure = parmed.openmm.load_topology(topology, system, xyz=q * u.nanometer)
    for exported, mass in zip(structure.atoms, masses):
        exported.mass = mass
    parm = parmed.amber.AmberParm.from_structure(structure)
    return parm, system, nonbonded, q, masses


def save_restart(parm, path, q, v=None):
    parm.coordinates = q * 10
    if v is not None:
        parm.velocities = v * 10
    parm.save(str(path), format="rst7", overwrite=True)


def evaluate(context, q):
    context.setPositions(q * u.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    return (state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            state.getForces(asNumpy=True).value_in_unit(FORCE_UNIT))


def response_json(response):
    if response.status_code != 200:
        raise RuntimeError(f"{response.request.url} returned {response.status_code}: {response.text}")
    return response.json()


def upload(client, topology, restart):
    with topology.open("rb") as topology_file, restart.open("rb") as restart_file:
        created = response_json(client.post(
            "/api/sessions/upload", params={"dt": DT_PS, "temperature": 0.0},
            files={"topology": (topology.name, topology_file),
                   "coordinates": (restart.name, restart_file)},
        ))
    assert created["metrics"]["force_model"]["nonbonded_method"] == "PME"
    return f"/api/sessions/{created['session_id']}"


def read_atoms(client, session, n):
    rows = [response_json(client.get(f"{session}/atom/{index}")) for index in range(n)]
    return tuple(np.array([row[key] for row in rows]) for key in ("position_nm", "velocity_nm_ps", "force"))


def compare_reference(client, session, reference, n):
    q, v, f = read_atoms(client, session, n)
    metrics = response_json(client.get(f"{session}/metrics"))
    u_ref, f_ref = evaluate(reference, q)
    np.testing.assert_allclose(metrics["potential_energy"], u_ref, atol=0.002, rtol=0)
    np.testing.assert_allclose(f, f_ref, atol=0.01, rtol=0)
    return q, v, f, metrics, float(np.max(np.abs(f - f_ref)))


def observe(q):
    unit_bonds = np.diff(q[:4], axis=0)
    u0, u1, u2 = unit_bonds / np.linalg.norm(unit_bonds, axis=1, keepdims=True)
    n1, n2 = np.cross(u0, u1), np.cross(u1, u2)
    angle = np.arctan2(np.dot(np.cross(n1, n2), u1), np.dot(n1, n2))
    distance = q[4] - np.mean(q[:4], axis=0)
    distance -= BOX_NM * np.rint(distance / BOX_NM)
    return float(angle), float(np.linalg.norm(distance))


def run_experiment(output, *, production_steps=32, warmup_steps=40):
    if not 4 <= production_steps <= 240 or warmup_steps < 1:
        raise ValueError("Use 4–240 production steps and at least one thermal preparation step")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    topology = output / "aqueous-surrogate.prmtop"
    initial, warm, recovery = [output / f"{stem}.rst7" for stem in ("initial", "prepared", "recovery")]
    parm, system, nonbonded, coordinates, masses = make_fixture()
    parm.write_parm(str(topology))
    save_restart(parm, initial, coordinates)
    platform = mm.Platform.getPlatformByName("Reference")
    integrator = mm.LangevinMiddleIntegrator(TEMPERATURE_K, 1.0, DT_PS)
    integrator.setRandomNumberSeed(SEED)
    reference = mm.Context(system, integrator, platform)

    with TestClient(create_app()) as client:
        raw_session = upload(client, topology, initial)
        n = len(masses)
        _, _, _, raw, err_initial = compare_reference(client, raw_session, reference, n)
        minimum = response_json(client.post(f"{raw_session}/minimize", json={"max_iterations": 700}))
        minimized, _, min_force, min_metrics, err_min = compare_reference(client, raw_session, reference, n)
        drop = raw["potential_energy"] - min_metrics["potential_energy"]
        assert drop > 0
        rms_after = float(np.sqrt(np.mean(min_force**2)))
        np.testing.assert_allclose(minimum["rms_force_after"], rms_after, atol=1e-8, rtol=0)
        assert bool(minimum["converged"]) == (rms_after <= 10.0)

        reference.setPositions(minimized * u.nanometer)
        reference.setVelocitiesToTemperature(TEMPERATURE_K, SEED)
        integrator.step(warmup_steps)
        state = reference.getState(getPositions=True, getVelocities=True)
        save_restart(parm, warm, state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                     state.getVelocities(asNumpy=True).value_in_unit(VELOCITY_UNIT))
        session = upload(client, topology, warm)
        q, v, f, prepared, err_prepared = compare_reference(client, session, reference, n)
        reference_q, reference_v = q.copy(), v.copy()
        _, reference_f = evaluate(reference, reference_q)
        sampled_positions = [q]
        observations = [observe(q)]
        cadence = [1, 2, *([3] * ((production_steps - 3) // 3))]
        if sum(cadence) < production_steps:
            cadence.append(production_steps - sum(cadence))
        energies = [prepared["total_energy"]]
        for count in cadence:
            metrics = response_json(client.post(f"{session}/step", json={"n_steps": count}))
            q, v, f = read_atoms(client, session, n)
            for _ in range(count):
                reference_v += 0.5 * DT_PS * reference_f / masses[:, None]
                reference_q += DT_PS * reference_v
                _, reference_f = evaluate(reference, reference_q)
                reference_v += 0.5 * DT_PS * reference_f / masses[:, None]
            np.testing.assert_allclose(q, reference_q, atol=8e-7, rtol=0)
            np.testing.assert_allclose(v, reference_v, atol=2e-4, rtol=0)
            sampled_positions.append(q)
            observations.append(observe(q))
            energies.append(metrics["total_energy"])
        _, _, _, _, err_final = compare_reference(client, session, reference, n)

        xtc = client.get(f"{session}/export/xtc")
        pdb = client.get(f"{session}/export/pdb")
        assert xtc.status_code == pdb.status_code == 200
        (output / "production.xtc").write_bytes(xtc.content)
        (output / "production.pdb").write_bytes(pdb.content)
        parsed_pdb = app.PDBFile(str(output / "production.pdb"))
        assert parsed_pdb.topology.getNumAtoms() == n
        np.testing.assert_allclose(parsed_pdb.positions.value_in_unit(u.nanometer),
                                   sampled_positions[0], atol=5.1e-5, rtol=0)
        frames = read_xtc(xtc.content)
        expected_steps = [0, *np.cumsum(cadence).tolist()]
        np.testing.assert_array_equal(frames.steps, expected_steps)
        np.testing.assert_allclose(frames.times_ps, np.asarray(expected_steps) * DT_PS, atol=5e-9, rtol=0)
        np.testing.assert_allclose(frames.positions_nm, sampled_positions, atol=0.00051, rtol=0)
        np.testing.assert_allclose(frames.box_nm, np.broadcast_to(np.eye(3) * BOX_NM, frames.box_nm.shape),
                                   atol=1e-6, rtol=0)

        save_restart(parm, recovery, q, v)
        restarted = upload(client, topology, recovery)
        recovered_q, recovered_v, _ = read_atoms(client, restarted, n)
        np.testing.assert_allclose(recovered_q, q, atol=5e-8, rtol=0)
        np.testing.assert_allclose(recovered_v, v, atol=3e-7, rtol=0)
        for active in (session, restarted):
            response_json(client.post(f"{active}/step"))
        kept_q, kept_v, kept_f = read_atoms(client, session, n)
        restarted_q, restarted_v, restarted_f = read_atoms(client, restarted, n)
        np.testing.assert_allclose(restarted_q, kept_q, atol=5e-8, rtol=0)
        np.testing.assert_allclose(restarted_v, kept_v, atol=8e-6, rtol=0)
        np.testing.assert_allclose(restarted_f, kept_f, atol=0.008, rtol=0)
        assert client.post(f"{session}/physics-params", json={"strain_rate": 0.1}).status_code == 409

    dihedrals, distances = np.asarray(observations).T
    report = {
        "scenario": "synthetic fixed-charge four-site torsional surrogate and neutral probe in flexible water",
        "seed": SEED,
        "versions": {package: importlib.metadata.version(package) for package in ("numpy", "openmm", "parmed")},
        "inputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (topology, initial, warm, recovery)},
        "atoms": n,
        "constraints": system.getNumConstraints(),
        "nonexcluded_one_four_pairs": sum(
            abs(nonbonded.getExceptionParameters(i)[2].value_in_unit(u.elementary_charge**2)) > 0
            for i in range(nonbonded.getNumExceptions())
        ),
        "dt_ps": DT_PS,
        "force_model": prepared["force_model"],
        "minimization": {"energy_decrease_kj_mol": drop, "rms_force_after_kj_mol_nm": rms_after,
                         "converged": minimum["converged"]},
        "preparation": {"openmm_langevin_steps": warmup_steps, "temperature_K": TEMPERATURE_K},
        "production": {"steps": production_steps,
                       "max_energy_excursion_kj_mol": float(np.max(np.abs(np.asarray(energies) - energies[0])))},
        "references": {"maximum_force_error_kj_mol_nm": max(err_initial, err_min, err_prepared, err_final)},
        "observations": {"saved_frames": len(observations), "probe_distance_range_nm": [distances.min(), distances.max()],
                         "torsion_circular_mean_rad": float(np.angle(np.mean(np.exp(1j * dihedrals)))),
                         "interpretation": "descriptive correlated frames; no equilibrium confidence interval"},
        "restart": {"maximum_position_error_nm": float(np.max(np.abs(recovered_q - q))),
                    "continued_force_error_kj_mol_nm": float(np.max(np.abs(restarted_f - kept_f)))},
        "exports": {"steps": expected_steps, "times_ps": frames.times_ps.tolist()},
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--production-steps", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(run_experiment(args.output, production_steps=args.production_steps,
                                    warmup_steps=args.warmup_steps), indent=2))
