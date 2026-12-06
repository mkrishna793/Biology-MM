"""Audit original-Hamiltonian 1XEP trajectories for reversible binding sampling.

This reports geometric basin visits and pocket torsion coverage. Even if the
necessary reversibility check passes, equilibrium, volume and standard-state
corrections require a separate estimator and additional validation.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from openmm import app, unit as u

from biology_mm.trajectory_io import read_xtc
from molecular_campaign_protein_ligand import SOLUTE


BASIN_CRITERIA = {"bound_contact_max_nm": 0.45, "bound_anchor_distance_change_max_nm": 0.25,
                  "bulk_contact_min_nm": 1.0, "minimum_transitions_each_direction_per_path": 5,
                  "minimum_independent_paths": 2}
ANCHORS = (1562, 1392, 1321)
ROTAMER_SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC2788029/"


def basin_labels(contacts, pose_shifts):
    """Apply fixed, disjoint pocket and bulk masks at saved coordinates."""
    contacts, pose_shifts = np.asarray(contacts), np.asarray(pose_shifts)
    if contacts.shape != pose_shifts.shape or contacts.ndim != 1 or not contacts.size:
        raise ValueError("Contact and pocket shifts must be nonempty, equally sized traces")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (contacts, pose_shifts)):
        raise ValueError("Distances must be finite and nonnegative")
    bound = ((contacts <= BASIN_CRITERIA["bound_contact_max_nm"])
             & (pose_shifts <= BASIN_CRITERIA["bound_anchor_distance_change_max_nm"]))
    return np.where(bound, "bound", np.where(contacts >= BASIN_CRITERIA["bulk_contact_min_nm"], "bulk", "other"))


def assess_sampling(traces, *, same_prepared_origin):
    """Count committed visits per path, including crossings through intermediate frames."""
    summaries = {}
    for name, labels in traces.items():
        labels = np.asarray(labels)
        if labels.ndim != 1 or not labels.size or not np.isin(labels, ["bound", "bulk", "other"]).all():
            raise ValueError("Each path must have valid basin labels")
        visits = labels[labels != "other"]
        stats = {state: int(np.sum(labels == state)) for state in ("bound", "bulk", "other")}
        stats.update(bound_to_bulk=int(np.sum((visits[:-1] == "bound") & (visits[1:] == "bulk"))),
                     bulk_to_bound=int(np.sum((visits[:-1] == "bulk") & (visits[1:] == "bound"))))
        summaries[name] = stats
    n = BASIN_CRITERIA["minimum_transitions_each_direction_per_path"]
    ready = (not same_prepared_origin and len(summaries) >= BASIN_CRITERIA["minimum_independent_paths"]
             and all(min(s["bound_to_bulk"], s["bulk_to_bound"]) >= n for s in summaries.values()))
    return {"criteria": BASIN_CRITERIA, "traces": summaries, "same_prepared_origin": same_prepared_origin,
            "passes_reversibility_prerequisite": ready, "binding_free_energy_kj_mol": None}


def minimum_image(displacement, box):
    return displacement - box * np.rint(displacement / box)


def periodic_torsion(positions, box):
    """Signed dihedral in degrees using individually imaged consecutive bonds."""
    left, axis, right = minimum_image(np.diff(positions, axis=0), box)
    axis = axis / np.linalg.norm(axis)
    left = -left + np.dot(left, axis) * axis
    right -= np.dot(right, axis) * axis
    return float(np.degrees(np.arctan2(np.dot(np.cross(axis, left), right), np.dot(left, right))))


def _rotamers(angles):
    labels = np.where(np.asarray(angles) < -120, "trans",
                      np.where(np.asarray(angles) < 0, "gauche_minus",
                               np.where(np.asarray(angles) < 120, "gauche_plus", "trans")))
    states = {key: int(np.sum(labels == key)) for key in ("gauche_minus", "gauche_plus", "trans")}
    return {"bin_counts": states, "adjacent_bin_changes": int(np.sum(labels[1:] != labels[:-1]))}


def _campaign_geometry(directory):
    from molecular_campaign_protein_ligand import protein_ligand_provenance

    directory = Path(directory)
    campaign = json.loads((directory / "report.json").read_text())
    provenance = json.loads((directory / "provenance.json").read_text())
    if provenance["source_sha256"] != protein_ligand_provenance()["source_sha256"]:
        raise ValueError("Campaign provenance does not match the checked-in 1XEP inputs")
    for name in ("model.prmtop", "initial.rst7", "prepared.rst7"):
        if sha256((directory / name).read_bytes()).hexdigest() != campaign["input_sha256"][name]:
            raise ValueError(f"Input digest mismatch for {name}")
    crystal = app.AmberPrmtopFile(str(SOLUTE.with_suffix(".prmtop")))
    authored = app.AmberPrmtopFile(str(directory / "model.prmtop"))
    source_atoms = list(crystal.topology.atoms())
    def identity(atom):
        return atom.residue.name, atom.name, atom.element.atomic_number

    if [identity(a) for a in source_atoms] != [identity(a) for a in list(authored.topology.atoms())[:len(source_atoms)]]:
        raise ValueError("Ordered 1XEP solute atoms differ from the reference topology")
    protein = [a.index for a in source_atoms if a.element.atomic_number > 1 and a.residue.name != "UNL"]
    ligand = [a.index for a in source_atoms if a.element.atomic_number > 1 and a.residue.name == "UNL"]
    if sorted(source_atoms[i].element.atomic_number for i in ligand) != [6] * 6 + [8] * 2:
        raise ValueError("Binding masks require the authored catechol heavy atoms")
    residues = list(crystal.topology.residues())
    torsions = {}
    for index, name, chis in ((102, "VAL", [("N", "CA", "CB", "CG1")]),
                              (117, "LEU", [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")])):
        residue = residues[index]
        if residue.name != name:
            raise ValueError("Unexpected crystal rotamer identity")
        atoms = {atom.name: atom.index for atom in residue.atoms()}
        for k, chi in enumerate(chis, 1):
            torsions[f"{name}{index + 1}_chi{k}"] = [atoms[atom_name] for atom_name in chi]

    box = np.asarray(campaign["box_nm"])
    if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError("Binding audit requires a finite orthorhombic box")
    crystal_q = app.AmberInpcrdFile(str(SOLUTE.with_suffix(".inpcrd"))).positions.value_in_unit(u.nanometer)

    def anchor_distances(q):
        center = q[ligand[0]] + minimum_image(q[ligand] - q[ligand[0]], box).mean(axis=0)
        return np.linalg.norm(minimum_image(center - q[list(ANCHORS)], box), axis=1)

    original_distances = anchor_distances(np.asarray(crystal_q))

    def observe(q):
        d = minimum_image(q[ligand, None] - q[protein], box)
        return (float(np.min(np.linalg.norm(d, axis=-1))),
                float(np.max(np.abs(anchor_distances(q) - original_distances))),
                {key: periodic_torsion(q[indices], box) for key, indices in torsions.items()})

    return campaign, box, observe


def _frame_geometry(measurements):
    contacts, shifts, angles = zip(*measurements)
    return basin_labels(contacts, shifts), {
        "sample_frames": len(contacts), "contact_range_nm": [min(contacts), max(contacts)],
        "anchor_distance_change_range_nm": [min(shifts), max(shifts)],
        "pocket_rotamers": {key: _rotamers([row[key] for row in angles]) for key in angles[0]},
    }


def audit_campaign(directory):
    """Read the paired qualification outputs from the native authored campaign."""
    directory = Path(directory)
    campaign, box, observe = _campaign_geometry(directory)
    traces, details = {}, {}
    for name in ("coarse", "fine"):
        path = directory / f"{name}.xtc"
        payload = path.read_bytes()
        xtc = read_xtc(payload)
        np.testing.assert_allclose(xtc.box_nm, np.broadcast_to(np.diag(box), xtc.box_nm.shape), atol=2e-6, rtol=0)
        sample_stride = round(campaign["protocol"]["sample_every_ps"] / campaign[name]["dt_ps"])
        frames = xtc.steps % sample_stride == 0
        traces[name], geometry = _frame_geometry([observe(q) for q in xtc.positions_nm[frames]])
        details[name] = {"xtc_sha256": sha256(payload).hexdigest(), "sample_frames": geometry.pop("sample_frames"),
                         "duration_ps": float(xtc.times_ps[-1] - xtc.times_ps[0]), **geometry}
    return {**assess_sampling(traces, same_prepared_origin=True), "details": details,
            "rotamer_reference": ROTAMER_SOURCE, "model_options": campaign["nonbonded"],
            "prepared_sha256": campaign["input_sha256"]["prepared.rst7"]}


def thermal_frame_groups(steps, protocol):
    """Partition the validated thermal schedule; keep the burn endpoint in burn."""
    steps = np.asarray(steps)
    burn, measure, cadence = (protocol[key] for key in ("burn_steps", "measured_steps", "sample_steps"))
    if (cadence <= 0 or burn < 0 or measure <= 0 or burn % cadence or measure % cadence or
            steps.ndim != 1 or len(steps) != (burn + measure) // cadence + 1 or
            steps[0] != 0 or not np.all(np.diff(steps) == cadence)):
        raise ValueError("XTC frames must match the exact completed thermal step schedule")
    midpoint = burn + measure / 2
    measurement = steps > burn
    first = measurement & (steps <= midpoint)
    second = steps > midpoint
    if not first.any() or not second.any():
        raise ValueError("The thermal measurement needs samples in both halves")
    return {"burn": ~measurement, "measurement": measurement, "first_half": first, "second_half": second}


def audit_thermal_campaign(directory, thermal):
    """Check fixed-cell thermal branches from the verified original 1XEP precursor."""
    directory, thermal = Path(directory), Path(thermal)
    source, box, observe = _campaign_geometry(directory)
    report = json.loads((thermal / "report.json").read_text())
    protocol = json.loads((thermal / "protocol.json").read_text())
    inputs = {name: source["input_sha256"][name] for name in ("model.prmtop", "prepared.rst7")}
    if (protocol != report["protocol"] or protocol["input_sha256"] != inputs or
            protocol["nonbonded"] != source["nonbonded"] or protocol["cell_control"] != "fixed"):
        raise ValueError("Thermal protocol or input hashes differ from the verified 1XEP precursor")
    restart = app.AmberInpcrdFile(str(directory / "prepared.rst7"))
    np.testing.assert_allclose(restart.boxVectors.value_in_unit(u.nanometer), np.diag(box), atol=1e-8, rtol=0)
    initial = restart.positions.value_in_unit(u.nanometer)
    replicas = {replica["seed"]: replica for replica in report["replicas"]}
    if len(replicas) != len(report["replicas"]) or set(replicas) != set(protocol["seeds"]):
        raise ValueError("Thermal seed list does not match its saved trajectories")
    traces, details = {}, {}
    for seed, replica in sorted(replicas.items()):
        name = f"seed_{seed}"
        path = thermal / f"trajectory-{seed}.xtc"
        trajectory = replica["trajectory"]
        if not replica["completed"] or trajectory is None or trajectory["file"] != path.name:
            raise ValueError(f"Thermal branch {seed} needs a complete saved XTC trajectory")
        payload = path.read_bytes()
        xtc = read_xtc(payload)
        if len(xtc.steps) != trajectory["frames"] or xtc.steps[-1] != replica["steps"]:
            raise ValueError(f"Thermal branch {seed} XTC frame metadata does not match its report")
        groups = thermal_frame_groups(xtc.steps, protocol)
        np.testing.assert_allclose(xtc.times_ps, xtc.steps * protocol["dt_ps"], atol=3e-6, rtol=0)
        np.testing.assert_allclose(xtc.box_nm, np.broadcast_to(np.diag(box), xtc.box_nm.shape), atol=2e-6, rtol=0)
        np.testing.assert_allclose(xtc.positions_nm[0], initial, atol=0.00051, rtol=0)
        measurements = [observe(q) for q in xtc.positions_nm]
        details[name] = {"xtc_sha256": sha256(payload).hexdigest(), "windows": {}}
        for window, mask in groups.items():
            labels, geometry = _frame_geometry([measurements[i] for i in np.flatnonzero(mask)])
            if window == "measurement":
                traces[name] = labels
            counts = assess_sampling({window: labels}, same_prepared_origin=True)["traces"][window]
            times = xtc.times_ps[mask]
            details[name]["windows"][window] = {**geometry, "basins": counts,
                                                 "sample_time_range_ps": [float(times[0]), float(times[-1])]}
    return {**assess_sampling(traces, same_prepared_origin=True), "details": details,
            "rotamer_reference": ROTAMER_SOURCE, "model_options": source["nonbonded"],
            "input_sha256": inputs, "thermal_protocol": protocol}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="directory of the paired 1XEP qualification artifacts")
    parser.add_argument("--thermal", type=Path, help="audit thermal branches from that same prepared checkpoint")
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    report = (audit_campaign(options.campaign) if options.thermal is None
              else audit_thermal_campaign(options.campaign, options.thermal))
    options.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
