"""Fixed-charge aqueous inputs for the molecular validation campaign.

The electrolyte uses flexible TIP3P water and the Joung–Cheatham Na/Cl
parameters shipped by OpenMM in ``amber14/tip3p.xml``. The separate neutral
tracer is the existing synthetic four-site torsional surrogate with a probe
and explicit scaled 1–4 interactions. It tests force-field plumbing and does
not represent a named compound or a fitted organic force field.
"""

import numpy as np
import openmm as mm
from openmm import app, unit as u
import parmed

from authored_amber_experiment import make_fixture


def water_ions_fixture():
    """Return topology, source OpenMM system, AMBER parameters, and positions in nm."""
    side_nm = 1.25
    rng = np.random.default_rng(2419)
    topology = app.Topology()
    chain = topology.addChain()
    topology.setPeriodicBoxVectors(tuple(mm.Vec3(*row) for row in np.eye(3) * side_nm) * u.nanometer)
    ions = {(0, 0, 0): ("NA", app.element.sodium), (2, 2, 2): ("CL", app.element.chlorine)}
    angle = np.deg2rad(104.52)
    water = 0.09572 * np.array([[0, 0, 0], [1, 0, 0], [np.cos(angle), np.sin(angle), 0]])
    positions = []
    for site in np.ndindex(4, 4, 4):
        center = (np.asarray(site) + 0.5) * (side_nm / 4) + rng.uniform(-0.012, 0.012, size=3)
        if site in ions:
            name, element = ions[site]
            topology.addAtom(name, element, topology.addResidue(name, chain))
            positions.append(center)
        else:
            residue = topology.addResidue("HOH", chain)
            oxygen = topology.addAtom("O", app.element.oxygen, residue)
            for name in ("H1", "H2"):
                topology.addBond(oxygen, topology.addAtom(name, app.element.hydrogen, residue))
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            rotation[:, 0] *= np.linalg.det(rotation)
            positions.extend(center + water @ rotation)
    coordinates = np.asarray(positions)
    reference = app.ForceField("amber14/tip3p.xml").createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=(0.475 * side_nm) * u.nanometer,
        constraints=None, rigidWater=False, removeCMMotion=False,
    )
    structure = parmed.openmm.load_topology(topology, reference, xyz=coordinates * u.nanometer)
    for i, atom in enumerate(structure.atoms):
        atom.mass = reference.getParticleMass(i).value_in_unit(u.dalton)
    parm = parmed.amber.AmberParm.from_structure(structure)
    return topology, reference, parm, coordinates


def neutral_tracer_fixture():
    """Return the synthetic torsional tracer and its independent OpenMM system."""
    parm, reference, _, positions, _ = make_fixture()
    return parm.topology, reference, parm, positions
