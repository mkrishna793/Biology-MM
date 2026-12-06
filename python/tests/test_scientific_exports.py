import io

import numpy as np
import pytest

from biology_mm.openff_amber_bridge import parameterize_openff_sage, export_amber_prmtop_inpcrd
from biology_mm.trajectory_io import write_pdb_topology


def _water():
    positions = np.array([[0.10, 0.10, 0.10], [0.20, 0.10, 0.10], [0.08, 0.19, 0.10]])
    return parameterize_openff_sage(
        positions, elements=["O", "H", "H"], atom_names=["O", "H1", "H2"],
        residue_names=["HOH"] * 3, bonds=[(0, 1), (0, 2)], box_nm=np.diag([2., 3., 4.]),
    )


def test_pdb_generated_names_distinguish_atoms_and_retain_element_columns():
    pdb = write_pdb_topology(np.zeros((4, 3)), elements=["Ar", "Ar", "O", "O"])
    records = [line for line in pdb.splitlines() if line.startswith("ATOM")]
    assert len({line[12:16].strip() for line in records}) == 4
    assert [line[76:78].strip().upper() for line in records] == ["AR", "AR", "O", "O"]


def test_amber_periodic_metadata_and_authored_angle_sections():
    topology, restart = export_amber_prmtop_inpcrd(_water())
    assert "%FLAG BOX_DIMENSIONS" in topology
    assert "%FLAG ATOMS_PER_MOLECULE" in topology
    assert "%FLAG ANGLE_FORCE_CONSTANT" in topology
    np.testing.assert_allclose([float(x) for x in restart.splitlines()[-1].split()], [20, 30, 40, 90, 90, 90])


def test_amber_roundtrip_in_openmm_and_parmed(tmp_path):
    openmm = pytest.importorskip("openmm")
    parmed = pytest.importorskip("parmed")
    from openmm import app, unit

    params = _water()
    prmtop_text, restart_text = export_amber_prmtop_inpcrd(params)
    prmtop = tmp_path / "water.prmtop"
    restart = tmp_path / "water.inpcrd"
    prmtop.write_text(prmtop_text)
    restart.write_text(restart_text)
    top = app.AmberPrmtopFile(str(prmtop))
    crd = app.AmberInpcrdFile(str(restart))
    assert [atom.name for atom in top.topology.atoms()] == ["O", "H1", "H2"]
    np.testing.assert_allclose(top.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer), params.box_nm, atol=1e-12)
    np.testing.assert_allclose(crd.positions.value_in_unit(unit.nanometer), params.positions_nm, atol=1e-8)
    np.testing.assert_allclose(crd.boxVectors.value_in_unit(unit.nanometer), params.box_nm, atol=1e-12)
    system = top.createSystem(nonbondedMethod=app.CutoffPeriodic, nonbondedCutoff=0.8 * unit.nanometer, rigidWater=False)
    forces = {type(force): force for force in system.getForces()}
    assert forces[openmm.HarmonicBondForce].getNumBonds() == 2
    assert forces[openmm.HarmonicAngleForce].getNumAngles() == 1
    _, _, _, theta0, ktheta = forces[openmm.HarmonicAngleForce].getAngleParameters(0)
    assert theta0.value_in_unit(unit.radian) == pytest.approx(params.angles[0][4])
    assert ktheta.value_in_unit(unit.kilojoule_per_mole / unit.radian**2) == pytest.approx(params.angles[0][3])
    amber = parmed.load_file(str(prmtop), xyz=str(restart))
    np.testing.assert_allclose(amber.box, [20, 30, 40, 90, 90, 90], atol=1e-9)
    np.testing.assert_allclose(amber.coordinates * 0.1, params.positions_nm, atol=1e-8)
    assert len(amber.bonds) == 2
    assert len(amber.angles) == 1


def test_openmm_pdb_two_argon_atoms_in_same_residue():
    pytest.importorskip("openmm")
    from openmm import app

    pdb = write_pdb_topology(np.array([[0., 0., 0.], [0.4, 0., 0.]]), elements=["Ar", "Ar"])
    loaded = app.PDBFile(io.StringIO(pdb))
    assert [atom.element.atomic_number for atom in loaded.topology.atoms()] == [18, 18]


def test_amber_rejects_cells_and_torsions_it_cannot_encode():
    params = _water()
    params.box_nm[1, 0] = 0.2
    with pytest.raises(ValueError, match="orthorhombic"):
        export_amber_prmtop_inpcrd(params)
    params.box_nm = None
    params.dihedrals = [(0, 1, 2, 3, 1.0, 1, 0.0)]
    with pytest.raises(ValueError, match="torsions"):
        export_amber_prmtop_inpcrd(params)


def test_nonperiodic_amber_preserves_distinct_lj_parameters_for_same_element(tmp_path):
    openmm = pytest.importorskip("openmm")
    from openmm import app, unit

    params = parameterize_openff_sage(
        np.array([[0., 0., 0.], [0.5, 0., 0.]]),
        elements=["Ar", "Ar"], atom_names=["AR1", "AR2"], bonds=[],
    )
    params.sigma_nm[:] = [0.31, 0.28]
    params.epsilon_kj_mol[:] = [0.4, 0.8]
    topology, _ = export_amber_prmtop_inpcrd(params)
    assert "%FLAG BOX_DIMENSIONS" not in topology
    path = tmp_path / "argon.prmtop"
    path.write_text(topology)
    top = app.AmberPrmtopFile(str(path))
    assert [atom.element.atomic_number for atom in top.topology.atoms()] == [18, 18]
    assert top.topology.getPeriodicBoxVectors() is None
    system = top.createSystem(nonbondedMethod=app.NoCutoff)
    lj = next(force for force in system.getForces() if isinstance(force, openmm.NonbondedForce))
    for i in range(2):
        _, sigma, epsilon = lj.getParticleParameters(i)
        assert sigma.value_in_unit(unit.nanometer) == pytest.approx(params.sigma_nm[i])
        assert epsilon.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(params.epsilon_kj_mol[i])
