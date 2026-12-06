"""Generate the small periodic ACE–ALA–NME campaign fixture.

OpenMM parameterizes the capped alanine and explicit water directly from its
Amber14 ff14SB and TIP3P XML files. ParmEd serializes that independent reference
model to the inputs used by Studio. The small box is for a reproducible
force-field and integration check.
"""

import random

import numpy as np
import openmm as mm
from openmm import app, unit
import parmed


FORCEFIELD_FILES = ("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
SEED = 23061
BOX_EDGE_NM = 1.55


def make_fixture():
    """Return topology, independent OpenMM system, AMBER model and q in nm."""
    topology = app.Topology()
    chain = topology.addChain("A")
    carbon, oxygen, nitrogen = (app.element.carbon, app.element.oxygen, app.element.nitrogen)
    sites = (
        ("ACE", [("CH3", carbon), ("C", carbon), ("O", oxygen)]),
        ("ALA", [("N", nitrogen), ("CA", carbon), ("CB", carbon), ("C", carbon), ("O", oxygen)]),
        ("NME", [("N", nitrogen), ("C", carbon)]),
    )
    for name, residue_atoms in sites:
        residue = topology.addResidue(name, chain)
        for atom_name, element in residue_atoms:
            topology.addAtom(atom_name, element, residue)
    atoms = list(topology.atoms())
    for left, right in ((0, 1), (1, 2), (1, 3), (3, 4), (4, 5), (4, 6), (6, 7), (6, 8), (8, 9)):
        topology.addBond(atoms[left], atoms[right])
    heavy_positions_nm = np.array([
        [-0.148, 0.018, 0.000], [0.000, 0.000, 0.000], [0.050, -0.110, 0.000],
        [0.072, 0.114, 0.000], [0.216, 0.133, 0.000], [0.264, 0.212, 0.121],
        [0.264, -0.012, 0.008], [0.203, -0.117, 0.019],
        [0.397, -0.017, 0.001], [0.475, -0.140, 0.009],
    ])

    forcefield = app.ForceField(*FORCEFIELD_FILES)
    modeller = app.Modeller(topology, heavy_positions_nm * unit.nanometer)
    saved_random = random.getstate()
    try:
        random.seed(SEED)
        # OpenMM's hydrogen definitions use C/H1/H2/H3 for this methyl cap.
        modeller.addHydrogens(forcefield, platform=mm.Platform.getPlatformByName("Reference"))
        nme_names = {"C": "CH3", "H1": "HH31", "H2": "HH32", "H3": "HH33"}
        for atom in modeller.topology.atoms():
            if atom.residue.name == "NME":
                atom.name = nme_names.get(atom.name, atom.name)
        modeller.addSolvent(
            forcefield, model="tip3p", boxSize=mm.Vec3(*([BOX_EDGE_NM] * 3)) * unit.nanometer,
            neutralize=False,
        )
    finally:
        random.setstate(saved_random)

    # Match Studio's authored PME cutoff for cells shorter than the 1 nm ceiling.
    cutoff_nm = 0.95 * (0.5 * BOX_EDGE_NM)
    source = forcefield.createSystem(
        modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff_nm * unit.nanometer,
        constraints=None, rigidWater=False, removeCMMotion=False,
    )
    q = modeller.positions.value_in_unit(unit.nanometer)
    structure = parmed.openmm.load_topology(modeller.topology, source, xyz=q * unit.nanometer)
    for index, atom in enumerate(structure.atoms):
        atom.mass = source.getParticleMass(index).value_in_unit(unit.dalton)
    parm = parmed.amber.AmberParm.from_structure(structure)
    return modeller.topology, source, parm, np.asarray(q, dtype=np.float64)
