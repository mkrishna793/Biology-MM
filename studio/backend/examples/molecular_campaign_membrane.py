"""Build an initially hydrated, unequilibrated periodic DPPC patch."""

from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
import parmed


SOURCE = Path(__file__).resolve().parents[3] / "wrappers/python/openmm/app/data/DPPC.pdb"


def make_fixture():
    """Return topology, lipid21/TIP3P reference system, AmberParm and positions in nm.

    Select whole molecules in a lateral tile by phosphorus or oxygen
    location. The new periodic box retains the source's hydrated thickness and
    area per lipid. Relax the new seams before AMBER serialization. This
    preparation preserves the original atom types and bonded parameters.
    """
    structure = app.PDBFile(str(SOURCE))
    positions = structure.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    box = np.asarray(structure.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    source_lengths = np.diag(box)
    lengths = source_lengths * [8**-0.5, 8**-0.5, 1.0]
    # A deterministic tile with eight lipids in each leaflet and few severe
    # cross-molecule overlaps at its new seams.
    shift = source_lengths * [4 / 12, 11 / 12, 0.0]

    keep_positions = []
    discard = []
    for residue in structure.topology.residues():
        atoms = list(residue.atoms())
        anchor_name = {"DPP": "P", "HOH": "O"}[residue.name]
        anchor = positions[next(atom.index for atom in atoms if atom.name == anchor_name)]
        canonical_anchor = (anchor - shift) % source_lengths
        if np.any(canonical_anchor[:2] >= lengths[:2]):
            discard.append(residue)
            continue
        delta = positions[[atom.index for atom in atoms]] - anchor
        delta -= source_lengths * np.rint(delta / source_lengths)
        keep_positions.extend(canonical_anchor + delta)

    modeller = app.Modeller(structure.topology, structure.positions)
    modeller.delete(discard)
    topology = modeller.topology
    topology.setPeriodicBoxVectors(tuple(mm.Vec3(*vector) for vector in np.diag(lengths)) * unit.nanometer)
    coordinates = np.asarray(keep_positions)
    forcefield = app.ForceField("amber19/lipid21.xml", "amber19/tip3p.xml")
    cutoff = min(1.0, 0.475 * min(lengths))
    system = forcefield.createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * unit.nanometer,
        constraints=None, rigidWater=False, removeCMMotion=False,
    )
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(coordinates)
    mm.LocalEnergyMinimizer.minimize(context, tolerance=20.0, maxIterations=100)
    state = context.getState(getPositions=True, getForces=True)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    if not np.isfinite(forces).all() or np.max(np.abs(forces)) > 1e4:
        raise RuntimeError("DPPC seed preparation left unresolved seam clashes")
    coordinates = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    parameterized = parmed.openmm.load_topology(topology, system, xyz=coordinates * unit.nanometer)
    for index, atom in enumerate(parameterized.atoms):
        atom.mass = system.getParticleMass(index).value_in_unit(unit.dalton)
    parm = parmed.amber.AmberParm.from_structure(parameterized)
    return topology, system, parm, coordinates
