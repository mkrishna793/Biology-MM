"""RDKit + OpenFF + PDBFixer Ligand Parameterization, MCS Mapping & Complex Prep.

Provides real cheminformatics & physics-based ligand and complex preparation:
  1. `parameterize_ligand_smiles`: RDKit 3D conformer generation (ETKDGv3 + MMFF94/UFF),
     OpenFF Toolkit partial charge assignment (preferring `openff-nagl` neural AM1-BCC),
     OpenFF Sage (`openff-2.2.0.offxml`) parameterization via `openff-interchange`,
     and AMBER `.prmtop`/`.inpcrd` export.
  2. `map_ligands_mcs`: Maximum Common Substructure (MCS) atom mapping via `rdkit.Chem.rdFMCS.FindMCS`
     with ring/chiral awareness for RBFE perturbation graphs.
  3. `prepare_protein_ligand_complex`: PDBFixer protein repair + protonation at target pH,
     ligand parameterization, consistent OpenMM PME `System` merging (`amber14-all` + `openff` + `TIP3P` + ions),
     and optional energy minimization.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class ParameterizedLigand:
    """OpenFF-parameterized small-molecule ligand ready for OpenMM / AMBER simulation."""

    name: str
    smiles: str
    rdkit_mol: Any
    openff_mol: Any
    system: Any
    topology: Any
    positions_nm: np.ndarray
    charges_e: np.ndarray
    net_charge_e: float
    forcefield_name: str
    charge_method_used: str
    prmtop_bytes: Optional[bytes] = None
    inpcrd_bytes: Optional[bytes] = None


@dataclass
class AtomMapping:
    """Maximum Common Substructure (MCS) atom correspondence between two ligands."""

    smiles_a: str
    smiles_b: str
    mcs_smarts: str
    core_pairs: List[Tuple[int, int]]
    unique_a: List[int]
    unique_b: List[int]
    num_core_atoms: int


@dataclass
class PreparedComplex:
    """Solvated, neutralized protein-ligand complex in a single OpenMM PME System."""

    system: Any
    topology: Any
    positions_nm: np.ndarray
    protein_indices: List[int]
    ligand_indices: List[int]
    solvent_indices: List[int]
    ligand: ParameterizedLigand
    box_vectors_nm: np.ndarray
    net_charge_e: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def _assign_openff_charges(off_mol: Any, charge_method: str) -> str:
    """Assign partial charges on an OpenFF Molecule, preferring NAGL neural AM1-BCC."""
    from openff.toolkit.utils.toolkits import (
        BuiltInToolkitWrapper,
        NAGLToolkitWrapper,
        RDKitToolkitWrapper,
    )

    req = str(charge_method).strip()
    req_low = req.lower()

    if req_low in ("auto", "nagl", "openff-nagl") or req_low.endswith(".pt"):
        candidates = (
            [req]
            if req_low.endswith(".pt")
            else [
                "openff-gnn-am1bcc-1.0.0.pt",
                "openff-gnn-am1bcc-0.1.0-rc.3.pt",
            ]
        )
        nagl_err: Optional[Exception] = None
        try:
            nagl = NAGLToolkitWrapper()
            for model_name in candidates:
                try:
                    off_mol.assign_partial_charges(model_name, toolkit_registry=nagl)
                    return f"nagl:{model_name}"
                except Exception as exc:  # pragma: no cover - fallback chain
                    nagl_err = exc
        except Exception as exc:  # pragma: no cover
            nagl_err = exc

        if req_low != "auto":
            raise RuntimeError(f"Failed to assign NAGL charges ({req}): {nagl_err}") from nagl_err

        # Auto fallback chain: am1bcc -> mmff94 -> gasteiger
        for fallback in ("am1bcc", "mmff94", "gasteiger"):
            try:
                if fallback == "am1bcc":
                    off_mol.assign_partial_charges("am1bcc")
                else:
                    off_mol.assign_partial_charges(fallback, toolkit_registry=RDKitToolkitWrapper())
                return fallback
            except Exception:
                continue
        raise RuntimeError(f"All charge assignment methods failed; last NAGL error: {nagl_err}")

    if req_low == "am1bcc":
        off_mol.assign_partial_charges("am1bcc")
        return "am1bcc"

    if req_low in ("mmff94", "gasteiger"):
        off_mol.assign_partial_charges(req_low, toolkit_registry=RDKitToolkitWrapper())
        return req_low

    if req_low in ("formal_charge", "zeros"):
        off_mol.assign_partial_charges(req_low, toolkit_registry=BuiltInToolkitWrapper())
        return req_low

    off_mol.assign_partial_charges(req)
    return req


def parameterize_ligand_smiles(
    smiles: str,
    name: str = "LIG",
    forcefield: str = "openff-2.2.0.offxml",
    charge_method: str = "auto",
    export_amber: bool = True,
    seed: int = 2026,
) -> ParameterizedLigand:
    """Generate a 3D conformer, assign partial charges, and parameterize a ligand with OpenFF."""
    from openff.toolkit import ForceField, Molecule
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid ligand SMILES: {smiles!r}")

    mol_h = Chem.AddHs(mol, addCoords=True)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    embed_status = AllChem.EmbedMolecule(mol_h, params)
    if embed_status != 0:
        params.useRandomCoords = True
        embed_status = AllChem.EmbedMolecule(mol_h, params)
    if embed_status != 0:
        raise RuntimeError(f"RDKit ETKDGv3 conformer embedding failed for SMILES {smiles!r}")

    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
    else:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)

    off_mol = Molecule.from_rdkit(mol_h, allow_undefined_stereo=True)
    clean_name = (str(name).strip() or "LIG")[:8]
    res_name = clean_name[:3].upper()
    off_mol.name = clean_name
    for idx, atom in enumerate(off_mol.atoms):
        atom.metadata["residue_name"] = res_name
        atom.name = f"{atom.symbol}{idx + 1}"

    charge_used = _assign_openff_charges(off_mol, charge_method)
    ff = ForceField(str(forcefield))
    interchange = ff.create_interchange(off_mol.to_topology(), charge_from_molecules=[off_mol])

    omm_system = interchange.to_openmm_system()
    omm_topology = interchange.to_openmm_topology()
    positions_nm = np.asarray(interchange.positions.m_as("nanometer"), dtype=np.float64)
    charges_e = np.asarray(off_mol.partial_charges.m_as("elementary_charge"), dtype=np.float64)
    net_charge_e = float(np.sum(charges_e))

    prmtop_bytes: Optional[bytes] = None
    inpcrd_bytes: Optional[bytes] = None
    if export_amber:
        with TemporaryDirectory(prefix="bmm-lig-") as tmp:
            p_path = Path(tmp) / f"{clean_name}.prmtop"
            r_path = Path(tmp) / f"{clean_name}.inpcrd"
            interchange.to_prmtop(str(p_path))
            interchange.to_inpcrd(str(r_path))
            prmtop_bytes = p_path.read_bytes()
            inpcrd_bytes = r_path.read_bytes()

    return ParameterizedLigand(
        name=clean_name,
        smiles=str(smiles),
        rdkit_mol=mol_h,
        openff_mol=off_mol,
        system=omm_system,
        topology=omm_topology,
        positions_nm=positions_nm,
        charges_e=charges_e,
        net_charge_e=net_charge_e,
        forcefield_name=str(forcefield),
        charge_method_used=charge_used,
        prmtop_bytes=prmtop_bytes,
        inpcrd_bytes=inpcrd_bytes,
    )


def map_ligands_mcs(
    smiles_a: str,
    smiles_b: str,
    *,
    ring_matches_ring: bool = True,
    complete_rings_only: bool = True,
    match_chiral: bool = True,
) -> AtomMapping:
    """Compute heavy-atom Maximum Common Substructure (MCS) mapping between two SMILES."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    mol_a = Chem.MolFromSmiles(str(smiles_a))
    mol_b = Chem.MolFromSmiles(str(smiles_b))
    if mol_a is None:
        raise ValueError(f"Invalid smiles_a: {smiles_a!r}")
    if mol_b is None:
        raise ValueError(f"Invalid smiles_b: {smiles_b!r}")

    mcs = rdFMCS.FindMCS(
        [mol_a, mol_b],
        ringMatchesRingOnly=bool(ring_matches_ring),
        completeRingsOnly=bool(complete_rings_only),
        matchChiralTag=bool(match_chiral),
    )

    if mcs.numAtoms == 0 or not mcs.smartsString:
        return AtomMapping(
            smiles_a=str(smiles_a),
            smiles_b=str(smiles_b),
            mcs_smarts="",
            core_pairs=[],
            unique_a=list(range(mol_a.GetNumAtoms())),
            unique_b=list(range(mol_b.GetNumAtoms())),
            num_core_atoms=0,
        )

    query = Chem.MolFromSmarts(mcs.smartsString)
    match_a = mol_a.GetSubstructMatch(query)
    match_b = mol_b.GetSubstructMatch(query)
    core_pairs = [(int(ia), int(ib)) for ia, ib in zip(match_a, match_b)]
    mapped_a = {ia for ia, _ in core_pairs}
    mapped_b = {ib for _, ib in core_pairs}
    unique_a = [i for i in range(mol_a.GetNumAtoms()) if i not in mapped_a]
    unique_b = [j for j in range(mol_b.GetNumAtoms()) if j not in mapped_b]

    return AtomMapping(
        smiles_a=str(smiles_a),
        smiles_b=str(smiles_b),
        mcs_smarts=str(mcs.smartsString),
        core_pairs=core_pairs,
        unique_a=unique_a,
        unique_b=unique_b,
        num_core_atoms=len(core_pairs),
    )


def _load_pdbfixer(protein_pdb: Union[str, bytes, Path]):
    import pdbfixer

    if isinstance(protein_pdb, Path):
        text = protein_pdb.read_text(encoding="utf-8")
        suffix = protein_pdb.suffix.lower()
    elif isinstance(protein_pdb, bytes):
        text = protein_pdb.decode("utf-8", errors="replace")
        suffix = ".cif" if "data_" in text[:256] else ".pdb"
    elif isinstance(protein_pdb, str) and "\n" not in protein_pdb and Path(protein_pdb).is_file():
        p = Path(protein_pdb)
        text = p.read_text(encoding="utf-8")
        suffix = p.suffix.lower()
    else:
        text = str(protein_pdb)
        suffix = ".cif" if "data_" in text[:256] else ".pdb"

    if suffix in (".cif", ".mmcif"):
        return pdbfixer.PDBFixer(pdbxfile=io.StringIO(text))
    return pdbfixer.PDBFixer(pdbfile=io.StringIO(text))


def _water_keyword(water_ff: str) -> str:
    w = str(water_ff).lower()
    if "tip4pew" in w:
        return "tip4pew"
    if "tip5p" in w:
        return "tip5p"
    if "spce" in w:
        return "spce"
    if "opc3" in w:
        return "opc3"
    if "opc" in w:
        return "opc"
    return "tip3p"


def _ligand_solvation_xml(ligand: ParameterizedLigand, resname: str = "LIG") -> str:
    """Build a minimal OpenMM XML template so Modeller.addSolvent recognizes ligand charge/LJ."""
    import openmm as mm
    from openmm import unit

    nb = next(f for f in ligand.system.getForces() if isinstance(f, mm.NonbondedForce))
    atoms = list(ligand.topology.atoms())
    lines = [
        "<ForceField>",
        "  <AtomTypes>",
    ]
    for idx, atom in enumerate(atoms):
        elem = atom.element.symbol if atom.element is not None else "C"
        mass = ligand.system.getParticleMass(idx).value_in_unit(unit.dalton)
        lines.append(
            f'    <Type name="LIG_{idx}" class="LIG_{idx}" element="{elem}" mass="{mass:.6f}"/>'
        )
    lines.append("  </AtomTypes>")
    lines.append("  <Residues>")
    lines.append(f'    <Residue name="{resname}">')
    for idx, atom in enumerate(atoms):
        lines.append(f'      <Atom name="{atom.name}" type="LIG_{idx}"/>')
    for bond in ligand.topology.bonds():
        lines.append(f'      <Bond atomName1="{bond.atom1.name}" atomName2="{bond.atom2.name}"/>')
    lines.append("    </Residue>")
    lines.append("  </Residues>")
    lines.append('  <NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">')
    for idx in range(len(atoms)):
        q, sig, eps = nb.getParticleParameters(idx)
        lines.append(
            f'    <Atom type="LIG_{idx}" charge="{q.value_in_unit(unit.elementary_charge):.8f}" '
            f'sigma="{sig.value_in_unit(unit.nanometer):.8f}" '
            f'epsilon="{eps.value_in_unit(unit.kilojoule_per_mole):.8f}"/>'
        )
    lines.append("  </NonbondedForce>")
    lines.append("</ForceField>")
    return "\n".join(lines)


def _merge_protein_solvent_and_ligand_systems(
    prot_solv_sys: Any,
    lig_sys: Any,
    n_protein: int,
    n_ligand: int,
    n_total: int,
) -> Any:
    """Merge an AMBER protein+solvent System and an OpenFF ligand System in exact topology order."""
    import openmm as mm

    merged = mm.System()
    merged.setDefaultPeriodicBoxVectors(*prot_solv_sys.getDefaultPeriodicBoxVectors())

    def map_ps(idx: int) -> int:
        return idx if idx < n_protein else idx + n_ligand

    def map_lig(idx: int) -> int:
        return n_protein + idx

    # Particles ordered: [protein (0..n_protein-1), ligand (n_protein..n_protein+n_ligand-1), solvent]
    for i in range(n_protein):
        merged.addParticle(prot_solv_sys.getParticleMass(i))
    for i in range(n_ligand):
        merged.addParticle(lig_sys.getParticleMass(i))
    for i in range(n_protein, prot_solv_sys.getNumParticles()):
        merged.addParticle(prot_solv_sys.getParticleMass(i))

    # Constraints
    for c in range(prot_solv_sys.getNumConstraints()):
        p1, p2, d = prot_solv_sys.getConstraintParameters(c)
        merged.addConstraint(map_ps(p1), map_ps(p2), d)
    for c in range(lig_sys.getNumConstraints()):
        p1, p2, d = lig_sys.getConstraintParameters(c)
        merged.addConstraint(map_lig(p1), map_lig(p2), d)

    # Virtual sites if any (e.g. TIP4P/OPC)
    for i in range(prot_solv_sys.getNumParticles()):
        if prot_solv_sys.isVirtualSite(i):
            vs = prot_solv_sys.getVirtualSite(i)
            if isinstance(vs, mm.ThreeParticleAverageSite):
                merged.setVirtualSite(
                    map_ps(i),
                    mm.ThreeParticleAverageSite(
                        map_ps(vs.getParticle(0)),
                        map_ps(vs.getParticle(1)),
                        map_ps(vs.getParticle(2)),
                        vs.getWeight(0),
                        vs.getWeight(1),
                        vs.getWeight(2),
                    ),
                )

    bonds = mm.HarmonicBondForce()
    angles = mm.HarmonicAngleForce()
    torsions = mm.PeriodicTorsionForce()
    nb = mm.NonbondedForce()

    ps_nb = next(f for f in prot_solv_sys.getForces() if isinstance(f, mm.NonbondedForce))
    lig_nb = next(f for f in lig_sys.getForces() if isinstance(f, mm.NonbondedForce))

    nb.setNonbondedMethod(ps_nb.getNonbondedMethod())
    nb.setCutoffDistance(ps_nb.getCutoffDistance())
    nb.setUseDispersionCorrection(ps_nb.getUseDispersionCorrection())
    nb.setEwaldErrorTolerance(ps_nb.getEwaldErrorTolerance())
    if ps_nb.getUseSwitchingFunction():
        nb.setUseSwitchingFunction(True)
        nb.setSwitchingDistance(ps_nb.getSwitchingDistance())

    # Copy particle nonbonded parameters in exact topology order
    for i in range(n_protein):
        nb.addParticle(*ps_nb.getParticleParameters(i))
    for i in range(n_ligand):
        nb.addParticle(*lig_nb.getParticleParameters(i))
    for i in range(n_protein, prot_solv_sys.getNumParticles()):
        nb.addParticle(*ps_nb.getParticleParameters(i))

    # Copy exceptions
    for ex in range(ps_nb.getNumExceptions()):
        p1, p2, q, sig, eps = ps_nb.getExceptionParameters(ex)
        nb.addException(map_ps(p1), map_ps(p2), q, sig, eps)
    for ex in range(lig_nb.getNumExceptions()):
        p1, p2, q, sig, eps = lig_nb.getExceptionParameters(ex)
        nb.addException(map_lig(p1), map_lig(p2), q, sig, eps)

    # Copy bonded forces
    def _copy_forces(src_sys: Any, mapper) -> None:
        for force in src_sys.getForces():
            if isinstance(force, mm.HarmonicBondForce):
                for idx in range(force.getNumBonds()):
                    p1, p2, length, k = force.getBondParameters(idx)
                    bonds.addBond(mapper(p1), mapper(p2), length, k)
            elif isinstance(force, mm.HarmonicAngleForce):
                for idx in range(force.getNumAngles()):
                    p1, p2, p3, angle, k = force.getAngleParameters(idx)
                    angles.addAngle(mapper(p1), mapper(p2), mapper(p3), angle, k)
            elif isinstance(force, mm.PeriodicTorsionForce):
                for idx in range(force.getNumTorsions()):
                    p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(idx)
                    torsions.addTorsion(mapper(p1), mapper(p2), mapper(p3), mapper(p4), per, phase, k)

    _copy_forces(prot_solv_sys, map_ps)
    _copy_forces(lig_sys, map_lig)

    for f in (bonds, angles, torsions, nb):
        merged.addForce(f)
    merged.addForce(mm.CMMotionRemover())
    assert merged.getNumParticles() == n_total
    return merged


def prepare_protein_ligand_complex(
    protein_pdb: Union[str, bytes, Path],
    ligand_smiles: str,
    *,
    ph: float = 7.0,
    protein_ff: str = "amber14-all.xml",
    water_ff: str = "amber14/tip3p.xml",
    ligand_ff: str = "openff-2.2.0.offxml",
    padding_nm: float = 0.9,
    ionic_strength_molar: float = 0.15,
    cutoff_nm: float = 0.9,
    ligand_positions_nm: Optional[np.ndarray] = None,
    minimize: bool = True,
    max_minimize_iters: int = 200,
) -> PreparedComplex:
    """Repair protein via PDBFixer, parameterize ligand via OpenFF, solvate, and merge into one PME System."""
    import openmm as mm
    from openmm import app, unit

    if not 0.0 <= float(ph) <= 14.0:
        raise ValueError(f"pH must be in [0, 14], got {ph}")

    fixer = _load_pdbfixer(protein_pdb)
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(float(ph))

    lig = parameterize_ligand_smiles(
        ligand_smiles,
        name="LIG",
        forcefield=ligand_ff,
        charge_method="auto",
        export_amber=False,
    )

    prot_pos_nm = np.asarray(fixer.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    if ligand_positions_nm is not None:
        lig_pos_nm = np.asarray(ligand_positions_nm, dtype=np.float64)
        if lig_pos_nm.shape != lig.positions_nm.shape:
            raise ValueError(
                f"ligand_positions_nm shape {lig_pos_nm.shape} does not match {lig.positions_nm.shape}"
            )
    else:
        # Place ligand cleanly adjacent to protein bounding box to avoid steric clashes
        prot_max_x = float(np.max(prot_pos_nm[:, 0]))
        prot_ctr_yz = np.mean(prot_pos_nm[:, 1:3], axis=0)
        lig_centered = lig.positions_nm - np.mean(lig.positions_nm, axis=0, keepdims=True)
        lig_min_x = float(np.min(lig_centered[:, 0]))
        shift = np.array([prot_max_x - lig_min_x + 0.35, prot_ctr_yz[0], prot_ctr_yz[1]], dtype=np.float64)
        lig_pos_nm = lig_centered + shift[None, :]

    modeller = app.Modeller(fixer.topology, fixer.positions)
    n_protein = modeller.topology.getNumAtoms()
    modeller.add(lig.topology, lig_pos_nm * unit.nanometer)
    n_ligand = lig.topology.getNumAtoms()
    lig_residue = next(
        res
        for res in modeller.topology.residues()
        if any(n_protein <= atom.index < n_protein + n_ligand for atom in res.atoms())
    )

    solv_ff = app.ForceField(str(protein_ff), str(water_ff))
    solv_ff.loadFile(io.StringIO(_ligand_solvation_xml(lig, resname=lig_residue.name)))
    modeller.addSolvent(
        solv_ff,
        model=_water_keyword(water_ff),
        padding=float(padding_nm) * unit.nanometer,
        ionicStrength=float(ionic_strength_molar) * unit.molar,
        neutralize=True,
    )

    n_total = modeller.topology.getNumAtoms()
    vecs = modeller.topology.getPeriodicBoxVectors()
    box_nm = np.asarray(vecs.value_in_unit(unit.nanometer), dtype=np.float64)
    face_areas = np.linalg.norm(np.cross(box_nm, np.roll(box_nm, 1, axis=0)), axis=1)
    half_height = 0.5 * abs(float(np.linalg.det(box_nm))) / max(float(np.max(face_areas)), 1e-12)
    eff_cutoff = min(float(cutoff_nm), 0.9 * half_height)

    # Create exact AMBER protein + water/ion system on ligand-stripped topology
    ps_modeller = app.Modeller(modeller.topology, modeller.positions)
    ps_lig_res = next(
        res
        for res in ps_modeller.topology.residues()
        if any(n_protein <= atom.index < n_protein + n_ligand for atom in res.atoms())
    )
    ps_modeller.delete([ps_lig_res])
    base_ff = app.ForceField(str(protein_ff), str(water_ff))
    prot_solv_sys = base_ff.createSystem(
        ps_modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=eff_cutoff * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        removeCMMotion=False,
    )

    merged_sys = _merge_protein_solvent_and_ligand_systems(
        prot_solv_sys, lig.system, n_protein=n_protein, n_ligand=n_ligand, n_total=n_total
    )

    positions_qty = modeller.positions
    if minimize:
        integrator = mm.VerletIntegrator(0.001)
        try:
            plat = mm.Platform.getPlatformByName("CPU")
        except Exception:
            plat = mm.Platform.getPlatformByName("Reference")
        ctx = mm.Context(merged_sys, integrator, plat)
        try:
            ctx.setPositions(positions_qty)
            mm.LocalEnergyMinimizer.minimize(
                ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, int(max_minimize_iters)
            )
            positions_qty = ctx.getState(getPositions=True).getPositions()
        finally:
            del ctx
            del integrator

    merged_nb = next(f for f in merged_sys.getForces() if isinstance(f, mm.NonbondedForce))
    total_q = sum(
        merged_nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(n_total)
    )

    protein_indices = list(range(0, n_protein))
    ligand_indices = list(range(n_protein, n_protein + n_ligand))
    solvent_indices = list(range(n_protein + n_ligand, n_total))

    return PreparedComplex(
        system=merged_sys,
        topology=modeller.topology,
        positions_nm=np.asarray(positions_qty.value_in_unit(unit.nanometer), dtype=np.float64),
        protein_indices=protein_indices,
        ligand_indices=ligand_indices,
        solvent_indices=solvent_indices,
        ligand=lig,
        box_vectors_nm=box_nm,
        net_charge_e=float(total_q),
        metadata={
            "n_atoms": int(n_total),
            "n_protein": int(n_protein),
            "n_ligand": int(n_ligand),
            "n_solvent": int(len(solvent_indices)),
            "cutoff_nm": float(eff_cutoff),
            "ph": float(ph),
            "protein_ff": str(protein_ff),
            "water_ff": str(water_ff),
            "ligand_ff": str(ligand_ff),
            "minimized": bool(minimize),
        },
    )


__all__ = [
    "AtomMapping",
    "ParameterizedLigand",
    "PreparedComplex",
    "map_ligands_mcs",
    "parameterize_ligand_smiles",
    "prepare_protein_ligand_complex",
]
