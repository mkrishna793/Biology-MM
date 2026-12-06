"""Authored AMBER forces use the supplied parameters and boundary conditions."""

import json

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
parmed = pytest.importorskip("parmed")
from openmm import app, unit as u

from trium_studio.authored_amber import AuthoredAmberError, AuthoredAmberModel


def amber_pair(tmp_path, *, periodic, spring, velocities=None):
    topology = app.Topology()
    chain = topology.addChain()
    system = mm.System()
    bonds = mm.HarmonicBondForce()
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME if periodic else mm.NonbondedForce.NoCutoff)
    nonbonded.setCutoffDistance(0.8)
    if periodic:
        box = (mm.Vec3(2, 0, 0), mm.Vec3(0, 2, 0), mm.Vec3(0, 0, 2)) * u.nanometer
        topology.setPeriodicBoxVectors(box)
        system.setDefaultPeriodicBoxVectors(*box)
    positions = np.array([[0.1, 0.2, 0.3], [0.21, 0.2, 0.3], [1.15, 0.7, 0.8]])
    residue = topology.addResidue("TOY", chain)
    for i, (element, mass, charge) in enumerate(
        [(app.element.carbon, 12.0, 0.3), (app.element.hydrogen, 1.0, -0.1), (app.element.fluorine, 19.0, -0.2)]
    ):
        if i == 2:
            residue = topology.addResidue("TOY", chain)
        topology.addAtom(f"{element.symbol}{i + 1}", element, residue)
        system.addParticle(mass)
        nonbonded.addParticle(charge, 0.28, 0.5)
    atoms = list(topology.atoms())
    topology.addBond(atoms[0], atoms[1])
    bonds.addBond(0, 1, 0.1, spring)
    nonbonded.addException(0, 1, 0, 1, 0)
    system.addForce(bonds)
    system.addForce(nonbonded)

    source = parmed.openmm.load_topology(topology, system, xyz=positions * u.nanometer)
    for atom, mass in zip(source.atoms, [12.0, 1.0, 19.0]):
        atom.mass = mass
    parm = parmed.amber.AmberParm.from_structure(source)
    if velocities is not None:
        parm.velocities = np.asarray(velocities) * 10  # ParmEd stores Å/ps.
    parm.write_parm(str(tmp_path / "toy.prmtop"))
    parm.save(str(tmp_path / "toy.rst7"), format="rst7", overwrite=True)
    return (tmp_path / "toy.prmtop").read_bytes(), (tmp_path / "toy.rst7").read_bytes(), system


def reference(system, positions):
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    state = context.getState(getEnergy=True, getForces=True)
    return (
        state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
        state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer),
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_authored_force_and_energy_match_independently_constructed_system(tmp_path, periodic):
    energies = []
    for spring in [1200.0, 3600.0]:
        prmtop, rst7, system = amber_pair(tmp_path, periodic=periodic, spring=spring)
        model = AuthoredAmberModel.from_bytes(prmtop, rst7, rcut_nm=0.8 if periodic else None)
        try:
            assert model.prmtop_bytes == prmtop
            assert model.periodic == periodic
            assert model.n_atoms == 3
            assert model.platform_name == "Reference"
            assert model.nonbonded_method == ("PME" if periodic else "NoCutoff")
            assert model.velocities_nm_ps is None
            np.testing.assert_allclose(model.masses_dalton, [12, 1, 19])
            if periodic:
                np.testing.assert_allclose(model.box_nm, 2 * np.eye(3))
            other = model.positions_nm.copy()
            other[1, 0] += 0.03
            for positions in [model.positions_nm, other]:
                energy, forces = model.evaluate(positions, model.box_nm)
                expected_energy, expected_forces = reference(system, positions)
                assert energy == pytest.approx(expected_energy, abs=2e-6)
                np.testing.assert_allclose(forces, expected_forces, atol=2e-6)
            energies.append(energy)
        finally:
            model.close()
    assert energies[1] - energies[0] == pytest.approx(1.92, abs=2e-6)


def test_authored_minimization_decreases_energy_and_preserves_input(tmp_path):
    prmtop, rst7, reference_system = amber_pair(tmp_path, periodic=False, spring=1000)
    model = AuthoredAmberModel.from_bytes(prmtop, rst7)
    initial = model.positions_nm.copy()
    initial_energy, _ = model.evaluate(initial)
    try:
        optimized, energy, forces = model.minimize(initial, tolerance_kj_mol_nm=0.001)
        assert energy < initial_energy
        np.testing.assert_array_equal(initial, model.positions_nm)
        expected, expected_forces = reference(reference_system, optimized)
        np.testing.assert_allclose(energy, expected, atol=2e-6)
        np.testing.assert_allclose(forces, expected_forces, atol=2e-6)
        assert model.evaluate(initial)[0] == pytest.approx(initial_energy)
        for options in ({"max_iterations": 0}, {"max_iterations": 1.5}, {"tolerance_kj_mol_nm": float("nan")}):
            with pytest.raises(ValueError):
                model.minimize(initial, **options)
    finally:
        model.close()


def test_rejects_unsupported_inputs_and_changed_cell(tmp_path):
    prmtop, rst7, _ = amber_pair(tmp_path, periodic=True, spring=1000)
    with pytest.raises(AuthoredAmberError, match="cutoff"):
        AuthoredAmberModel.from_bytes(prmtop, rst7, rcut_nm=1.1)
    with pytest.raises(AuthoredAmberError, match="IPOL"):
        polarizable = prmtop.rsplit(b"%FLAG IPOL", 1)[0]
        AuthoredAmberModel.from_bytes(polarizable + b"%FLAG IPOL\n%FORMAT(1I8)\n       1\n", rst7)
    model = AuthoredAmberModel.from_bytes(prmtop, rst7)
    try:
        with pytest.raises(AuthoredAmberError, match="fixed"):
            model.evaluate(model.positions_nm, [2, 2, 2.1])
        with pytest.raises(AuthoredAmberError, match="positions"):
            model.evaluate(np.full((3, 3), np.nan))
    finally:
        model.close()


def test_authored_restart_velocity_preserved_in_nm_per_ps(tmp_path):
    velocities = np.array([[-0.2, 0.3, 0.3], [0.1, 0.2, 0.1], [0.0, 0.5, -0.7]])
    prmtop, rst7, _ = amber_pair(tmp_path, periodic=True, spring=2400, velocities=velocities)
    reference_velocities = app.AmberInpcrdFile(str(tmp_path / "toy.rst7")).velocities
    reference_velocities = reference_velocities.value_in_unit(u.nanometer / u.picosecond)
    model = AuthoredAmberModel.from_bytes(prmtop, rst7)
    try:
        np.testing.assert_allclose(model.velocities_nm_ps, reference_velocities, atol=1e-12)
        np.testing.assert_allclose(model.velocities_nm_ps, velocities, atol=2e-6)
        assert not model.velocities_nm_ps.flags.writeable
    finally:
        model.close()


@pytest.mark.parametrize("periodic,with_velocities", [(False, False), (True, False), (True, True)])
def test_authored_upload_and_verlet_step_match_reference(tmp_path, periodic, with_velocities):
    from fastapi.testclient import TestClient
    from trium_studio.app import create_app

    supplied_velocities = [[0.1, 0.2, 0.3], [-0.2, -0.1, 0.4], [0.7, 0.0, -0.1]]
    prmtop, rst7, system = amber_pair(
        tmp_path, periodic=periodic, spring=2400,
        velocities=supplied_velocities if with_velocities else None,
    )
    timestep = 0.0005
    if periodic:
        nonbonded = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
        nonbonded.setCutoffDistance(0.95)
    restart = app.AmberInpcrdFile(str(tmp_path / "toy.rst7"))
    expected_positions = np.asarray(restart.positions.value_in_unit(u.nanometer))
    initial_velocities = (
        np.asarray(restart.velocities.value_in_unit(u.nanometer / u.picosecond))
        if with_velocities else np.zeros((3, 3))
    )
    masses = np.array([12, 1, 19])[:, None]
    initial_energy, initial_force = reference(system, expected_positions)
    next_positions = expected_positions + timestep * initial_velocities + (0.5 * timestep**2) * initial_force / masses
    next_energy, next_force = reference(system, next_positions)
    next_velocities = initial_velocities + (0.5 * timestep) * (initial_force + next_force) / masses

    with TestClient(create_app()) as client:
        result = client.post(
            "/api/sessions/upload",
            params={"dt": timestep, "temperature": 0},
            files={
                "topology": ("toy.prmtop", prmtop),
                "coordinates": ("toy.rst7", rst7),
            },
        )
        assert result.status_code == 200, result.text
        uploaded = result.json()
        assert uploaded["num_atoms"] == 3
        assert uploaded["num_bonds"] == 1
        assert not uploaded["coords_synthesized"]
        assert uploaded["minimization"]["skipped"]
        base = f"/api/sessions/{uploaded['session_id']}"

        def assert_state(metrics, positions, forces, velocities, energy):
            atoms = [client.get(f"{base}/atom/{i}").json() for i in range(3)]
            np.testing.assert_allclose([atom["position_nm"] for atom in atoms], positions, atol=1e-9)
            np.testing.assert_allclose([atom["force"] for atom in atoms], forces, atol=2e-6)
            np.testing.assert_allclose([atom["velocity_nm_ps"] for atom in atoms], velocities, atol=1e-9)
            assert metrics["potential_energy"] == pytest.approx(energy, abs=2e-6)

        assert_state(uploaded["metrics"], expected_positions, initial_force, initial_velocities, initial_energy)
        cif = client.get(f"{base}/structure.cif")
        pdb = client.get(f"{base}/export/pdb")
        assert ("_cell.length_a" in cif.text) == periodic
        assert ("CRYST1" in pdb.text) == periodic
        result = client.post(f"{base}/step")
        assert result.status_code == 200, result.text
        assert_state(result.json(), next_positions, next_force, next_velocities, next_energy)

        result = client.post(f"{base}/scrub", json={"target_step": 0})
        assert result.status_code == 200, result.text
        assert_state(result.json()["metrics"], expected_positions, initial_force, initial_velocities, initial_energy)

        result = client.post(f"{base}/physics-params", json={"rcut": 0.3, "efield_z": 100.0})
        assert result.status_code == 409, result.text
        result = client.post(f"{base}/physics-params", json={"charge_scale": 0.0})
        assert result.status_code == 409, result.text
        for endpoint in ("steer", "physics-params"):
            result = client.post(f"{base}/{endpoint}", json={"temperature": 0.0})
            assert result.status_code == 200, result.text
        with client.websocket_connect(f"/ws/stream/{uploaded['session_id']}") as ws:
            def next_message(kind):
                for _ in range(32):
                    raw = ws.receive()
                    if "text" in raw:
                        message = json.loads(raw["text"])
                        if message.get("type") == kind:
                            return message
                pytest.fail(f"Missing WebSocket message of type {kind}")

            for _ in range(3):
                ws.receive_bytes()
            state = next_message("state")
            assert state["active_channel"] == "force-magnitude"
            ws.send_json({"type": "set_channel", "channel": "atomic-stress"})
            assert "unavailable" in next_message("error")["error"]
            ws.send_json({"type": "steer", "active_channel": "atomic-stress", "palette": "thermal-div"})
            assert "unavailable" in next_message("error")["error"]
            ws.send_json({"type": "pause"})
            state = next_message("state")
            assert state["active_channel"] == "force-magnitude"
            assert state["palette"] == "plasma"
        result = client.post(f"{base}/step")
        assert result.status_code == 200, result.text
        assert_state(result.json(), next_positions, next_force, next_velocities, next_energy)
