"""Deterministic flexible TIP3P solvation of the checked-in 1XEP complex.

The solute is the deposited catechol pose in T4 lysozyme with the committed
ff14SB/OpenFF parameters. See chemistry/fixtures/protein_ligand/README.md
and PROVENANCE.json for the preparation, licenses and input digests. Water
and counterion parameters come from OpenMM amber14/tip3p.xml (TIP3P and
Joung–Cheatham chloride). No additional salt or constraints are applied.
"""

from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit as u
import parmed as pmd


SOLUTE = Path(__file__).resolve().parents[3] / "chemistry/fixtures/protein_ligand/protein_ligand"
LJ_FLAGS = ("LENNARD_JONES_ACOEF", "LENNARD_JONES_BCOEF")
CUTOFF_NM = 1.0
PADDING_NM = 0.6
SOLVATION_SEED = 9273
WATER_XML = "amber14/tip3p.xml"


class _SoluteClashRadii:
    """Supply authored self radii to Modeller's water packing only."""

    def __init__(self, atoms):
        self.atoms = atoms

    def createSystem(self, topology, *, residueTemplates):
        system = mm.System()
        parameters = mm.NonbondedForce()
        for atom in self.atoms:
            system.addParticle(atom.mass)
            parameters.addParticle(atom.charge, atom.sigma * u.angstrom, atom.epsilon * u.kilocalories_per_mole)
        system.addForce(parameters)
        return system


def _solvent(modeller, first_solvent_atom, box, n_chloride, seed):
    """Select separated water sites for neutralizing chloride with a local RNG."""
    q = np.asarray(modeller.positions.value_in_unit(u.nanometer))
    waters = [res for res in modeller.topology.residues() if next(res.atoms()).index >= first_solvent_atom]
    if any(len(list(res.atoms())) != 3 or res.name != "HOH" for res in waters):
        raise ValueError("1XEP solvation expects three-site waters after the unchanged solute")
    chosen = []
    for water_idx in np.random.default_rng(seed).permutation(len(waters)):
        if len(chosen) == n_chloride:
            break
        oxygen = next(waters[water_idx].atoms()).index
        delta = q[oxygen] - q[chosen]
        delta -= box * np.rint(delta / box)
        if np.all(np.linalg.norm(delta, axis=1) >= 0.5):
            chosen.append(oxygen)
    if len(chosen) != n_chloride:
        raise ValueError("Could not pack the required separated chloride counterions")
    ions = set(chosen)
    topology = app.Topology()
    topology.setPeriodicBoxVectors(modeller.topology.getPeriodicBoxVectors())
    water_chain = topology.addChain()
    coords = []
    for water in waters:
        atoms = list(water.atoms())
        oxygen = atoms[0].index
        if oxygen in ions:
            continue
        residue = topology.addResidue("HOH", water_chain)
        copy = [topology.addAtom(atom.name, atom.element, residue) for atom in atoms]
        for hydrogen in copy[1:]:
            topology.addBond(copy[0], hydrogen)
        coords.extend(q[atom.index] for atom in atoms)
    ion_chain = topology.addChain()
    for oxygen in sorted(ions):
        residue = topology.addResidue("Cl-", ion_chain)
        topology.addAtom("Cl", app.element.chlorine, residue)
        coords.append(q[oxygen])
    return topology, np.asarray(coords)


def _restore_solute_lj(source, combined, n_solute):
    """Preserve the used original AMBER type-pair entries byte-for-byte on export."""
    n_source = source.ptr("ntypes")
    n_combined = combined.ptr("ntypes")
    old = source.parm_data["ATOM_TYPE_INDEX"]
    new = combined.parm_data["ATOM_TYPE_INDEX"][:n_solute]
    pairs = set(zip(old, new))
    if len(pairs) != len(set(old)) or len(pairs) != len(set(new)):
        raise ValueError("Combining 1XEP with solvent aliased an original AMBER Lennard-Jones type")
    if set(new) & set(combined.parm_data["ATOM_TYPE_INDEX"][n_solute:]):
        raise ValueError("Solute and added solvent must retain separate AMBER Lennard-Jones types")
    for i, ii in pairs:
        for j, jj in pairs:
            src = source.parm_data["NONBONDED_PARM_INDEX"][(i - 1) * n_source + j - 1] - 1
            dst = combined.parm_data["NONBONDED_PARM_INDEX"][(ii - 1) * n_combined + jj - 1] - 1
            if min(src, dst) < 0:
                raise ValueError("Solvation requires standard AMBER 12-6 Lennard-Jones entries")
            for key in LJ_FLAGS:
                combined.parm_data[key][dst] = source.parm_data[key][src]


def protein_ligand_fixture(*, padding_nm=PADDING_NM, seed=SOLVATION_SEED):
    """Return the solvated topology, independent system, AMBER parameters and nm positions.

    ``padding_nm`` adds solvent on either side of each Cartesian bounding
    interval. It must exceed half the 1 nm PME cutoff to separate the
    initial solute from its own images by more than that cutoff. ``seed``
    controls only the placement of the neutralizing counterions.
    """
    if not np.isfinite(padding_nm) or padding_nm <= CUTOFF_NM / 2:
        raise ValueError("Each side's solvent padding must exceed half the 1 nm PME cutoff")
    source = pmd.load_file(str(SOLUTE.with_suffix(".prmtop")), xyz=str(SOLUTE.with_suffix(".inpcrd")))
    solute_pos = source.coordinates * 0.1
    box = np.ptp(solute_pos, axis=0) + 2 * padding_nm
    if np.min(box) <= CUTOFF_NM / 0.475:
        raise ValueError("Increase padding so the fixed-cell authored PME cutoff is 1 nm")
    positions = solute_pos + padding_nm - np.min(solute_pos, axis=0)
    modeller = app.Modeller(source.topology, positions * u.nanometer)
    modeller.addSolvent(_SoluteClashRadii(source.atoms), boxSize=mm.Vec3(*box) * u.nanometer, neutralize=False)
    charge = sum(atom.charge for atom in source.atoms)
    n_chloride = round(charge)
    if n_chloride < 0 or abs(charge - n_chloride) > 1e-6:
        raise ValueError("The committed 1XEP solute must have nonnegative integer net charge")
    topology, q_solvent = _solvent(modeller, len(source.atoms), box, n_chloride, seed)
    water_force_field = app.ForceField(WATER_XML)
    solvent_system = water_force_field.createSystem(topology, rigidWater=False, removeCMMotion=False)
    solvent = pmd.openmm.load_topology(topology, solvent_system, xyz=q_solvent * u.nanometer)
    combined = source + solvent
    combined.box = np.array([*(10 * box), 90.0, 90.0, 90.0])
    q = np.concatenate((positions, q_solvent))
    combined.coordinates = 10 * q
    _restore_solute_lj(source, combined, len(source.atoms))
    reference = combined.createSystem(
        nonbondedMethod=app.PME, nonbondedCutoff=CUTOFF_NM * u.nanometer,
        constraints=None, rigidWater=False, removeCMMotion=False,
    )
    return combined.topology, reference, combined, q


def protein_ligand_provenance(*, padding_nm=PADDING_NM, seed=SOLVATION_SEED):
    water_file = files("openmm.app").joinpath("data", WATER_XML)
    source_files = [SOLUTE.with_suffix(ext) for ext in (".pdb", ".prmtop", ".inpcrd")]
    source_files.append(SOLUTE.with_name("PROVENANCE.json"))
    return {
        "structure_id": "1XEP",
        "structure_url": "https://www.rcsb.org/structure/1XEP",
        "solute_model": "committed ff14SB protein and OpenFF catechol parameters",
        "solute_openff_version": "unrecorded by upstream; AMBER parameter bytes pinned",
        "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in source_files},
        "solvent_model": "Flexible TIP3P and neutralizing Joung–Cheatham chloride; no added salt",
        "solvent_xml": WATER_XML,
        "solvent_xml_sha256": sha256(water_file.read_bytes()).hexdigest(),
        "openmm_version": mm.__version__,
        "parmed_version": pmd.__version__,
        "packing": {"box": "orthorhombic", "padding_nm": padding_nm, "counterion_seed": seed},
        "cutoff_nm": CUTOFF_NM,
    }


def make_protein_ligand_observer(box_nm):
    """Track local contact and ring geometry using periodic displacement vectors."""
    source = pmd.load_file(str(SOLUTE.with_suffix(".prmtop")), xyz=str(SOLUTE.with_suffix(".inpcrd")))
    ligand = source.residues[-1]
    if ligand.name != "UNL" or len(ligand.atoms) != 14:
        raise ValueError("Unexpected catechol identity in the committed 1XEP input")
    ligand_heavy = [atom.idx for atom in ligand.atoms if atom.atomic_number > 1]
    protein_heavy = [atom.idx for atom in source.atoms if atom.residue != ligand and atom.atomic_number > 1]
    carbons = {atom.idx for atom in ligand.atoms if atom.atomic_number == 6}
    ring = np.asarray([
        (bond.atom1.idx, bond.atom2.idx) for bond in source.bonds
        if {bond.atom1.idx, bond.atom2.idx} <= carbons
    ])
    if ring.shape != (6, 2):
        raise ValueError("Expected six catechol carbon ring bonds")
    box_nm = np.asarray(box_nm, dtype=float)
    if box_nm.shape != (3,) or np.any(~np.isfinite(box_nm)) or np.any(box_nm <= 0):
        raise ValueError("The catechol observer requires three positive orthorhombic box lengths")

    def minimum_image(d):
        return d - box_nm * np.rint(d / box_nm)

    def ring_lengths(q):
        return np.linalg.norm(minimum_image(q[ring[:, 0]] - q[ring[:, 1]]), axis=-1)

    initial = ring_lengths(0.1 * source.coordinates)

    def observe(q_nm):
        distance = minimum_image(q_nm[ligand_heavy, None] - q_nm[protein_heavy])
        return {
            "nearest_protein_catechol_heavy_atom_nm": float(np.min(np.linalg.norm(distance, axis=-1))),
            "max_catechol_ring_bond_change_from_crystal_nm": float(np.max(np.abs(ring_lengths(q_nm) - initial))),
        }

    return observe


def main():
    """Run the protein–ligand campaign through the public Studio interface."""
    import argparse

    from molecular_campaign import run_campaign

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration-ps", type=float, default=1.0, help="NVE duration at each timestep")
    parser.add_argument("--dt-ps", type=float, default=0.001, help="coarse NVE timestep, refined by a factor of two")
    parser.add_argument("--sample-ps", type=float, default=0.05)
    parser.add_argument("--warmup-ps", type=float, default=0.5, help="fixed-cell BAOAB preparation duration")
    parser.add_argument("--temperature-k", type=float, default=298.0)
    parser.add_argument("--padding-nm", type=float, default=PADDING_NM)
    parser.add_argument("--seed", type=int, default=SOLVATION_SEED)
    parser.add_argument("--lj-switch-width-nm", type=float, default=0.1)
    parser.add_argument("--ewald-error-tolerance", type=float, default=1e-6)
    parser.add_argument("--min-iterations", type=int, default=3000)
    parser.add_argument("--max-wall-seconds", type=float, default=2500)
    parser.add_argument("--prepared-from", type=Path, help="reuse an exact-topology prepared checkpoint")
    options = vars(parser.parse_args())
    output = options["output"]
    padding_nm = options.pop("padding_nm")
    manifest = protein_ligand_provenance(padding_nm=padding_nm, seed=options["seed"])
    contact_bounds_nm = (0.16, 0.50)
    max_ring_change_nm = 0.035
    manifest["short_trajectory_geometry_limits"] = {
        "nearest_protein_catechol_heavy_atom_nm": contact_bounds_nm,
        "max_catechol_ring_bond_change_from_crystal_nm": max_ring_change_nm,
    }
    manifest["campaign_options"] = {key: str(value) if isinstance(value, Path) else value
                                    for key, value in options.items() if key != "output"}
    measure = None

    def fixture():
        nonlocal measure
        result = protein_ligand_fixture(padding_nm=padding_nm, seed=options["seed"])
        box_vectors = result[1].getDefaultPeriodicBoxVectors()
        box = np.diag([vector.value_in_unit(u.nanometer) for vector in box_vectors])
        measure = make_protein_ligand_observer(box)
        return result

    def observe(positions_nm):
        values = measure(positions_nm)
        contact = values["nearest_protein_catechol_heavy_atom_nm"]
        ring_change = values["max_catechol_ring_bond_change_from_crystal_nm"]
        if not contact_bounds_nm[0] <= contact <= contact_bounds_nm[1] or not ring_change <= max_ring_change_nm:
            raise RuntimeError(f"short-trajectory protein–ligand geometry exceeded its bounds: {values}")
        return values

    report = run_campaign(**options, fixture=fixture, observe=observe, public_preparation=True, provenance=manifest)
    print(f"Passed the protein–ligand workflow for {report['atoms']} sites. Report in {output}")


if __name__ == "__main__":
    main()
