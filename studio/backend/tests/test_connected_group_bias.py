import numpy as np
from fastapi.testclient import TestClient

from biology_mm import AtomicSystem
from trium_studio.app import create_app
from trium_studio.engine_core import SimulationSession


def test_connected_restraint_uses_active_topology_and_updates_the_next_kick():
    positions = np.array([[0.84, 0.2, 0.3], [0.13, 0.2, 0.3], [0.41, 0.2, 0.3], [0.67, 0.2, 0.3]])
    masses = np.array([4.0, 7.0, 17.0, 11.0])
    system = AtomicSystem(
        positions=positions, masses=masses, charges=np.zeros(4), box_lengths=(1.0, 4.0, 4.0),
        names=["C"] * 4, bonds=[(0, 1), (1, 2), (2, 3)], units="md",
    )
    simulation = SimulationSession(system, dt=0.001, temperature=0, gamma=0, epsilon=np.zeros(4))
    unwrapped = np.array([0.84, 1.13, 1.41, 1.67])
    centered = unwrapped - np.average(unwrapped, weights=masses)
    radius = np.sqrt(np.average(centered**2, weights=masses))
    bias_force_x = -10 * (radius - 0.15) * (masses / masses.sum()) * centered / radius
    bias_energy = 5 * (radius - 0.15)**2

    app = create_app()
    with TestClient(app) as client:
        record = app.state.session_manager.register_session(simulation)
        base = f"/api/sessions/{record.session_id}"

        def atoms():
            return [client.get(f"{base}/atom/{index}").json() for index in range(4)]

        before = atoms()
        energy_before = client.get(f"{base}/metrics").json()["potential_energy"]
        configured = client.post(f"{base}/enhanced-sampling", json={
            "plumed_text": (
                "d: DISTANCE ATOMS=3,4\n"
                "hill: METAD ARG=d HEIGHT=0 SIGMA=0.1 PACE=1\n"
                "rg: GYRATION ATOMS=1,2,3,4\nRESTRAINT ARG=rg AT=0.15 KAPPA=10"
            ),
            "use_topology_bonds": True,
        })
        assert configured.status_code == 200, configured.text
        np.testing.assert_allclose(configured.json()["bias_energy_kj_mol"], bias_energy, atol=1e-13)
        actual = atoms()
        before_force = np.array([atom["force"] for atom in before])
        force = np.array([atom["force"] for atom in actual])
        np.testing.assert_allclose(force[:, 0] - before_force[:, 0], bias_force_x, atol=1e-12)
        np.testing.assert_allclose(force[:, 1:], before_force[:, 1:], atol=1e-12)
        np.testing.assert_allclose(client.get(f"{base}/metrics").json()["potential_energy"] - energy_before, bias_energy)

        disconnected = client.post(f"{base}/enhanced-sampling", json={
            "plumed_text": "rg: GYRATION ATOMS=1,3,4\nRESTRAINT ARG=rg AT=0.15 KAPPA=10",
            "use_topology_bonds": True,
        })
        assert disconnected.status_code == 400, disconnected.text
        np.testing.assert_array_equal([atom["force"] for atom in atoms()], force)

        result = client.post(f"{base}/step")
        assert result.status_code == 200, result.text
        observed = [atom["position_nm"] for atom in atoms()]
        velocity = np.array([atom["velocity_nm_ps"] for atom in before])
        expected = positions + 0.001 * velocity + 0.5e-6 * force / masses[:, None]
        np.testing.assert_allclose(observed, expected, atol=2e-12)

        # A nearest-image tie at the next drift must fail before advancing time.
        with simulation._lock:
            destination = simulation.positions.copy()
            destination[1] = destination[0] + [0.5, 0.0, 0.0]
            simulation.momenta[:] = (
                masses[:, None] * (destination - simulation.positions) / simulation.dt
                - 0.5 * simulation.dt * simulation.forces
            )
        last_state = atoms()
        metadynamics = simulation._enhanced_sampling.biases[0]
        hills_before = list(metadynamics._centers)
        assert len(hills_before) == 1
        assert metadynamics._last_deposit_step == 1
        scrub = client.post(f"{base}/scrub", json={"target_step": 0})
        assert scrub.status_code == 409, scrub.text
        rejected = client.post(f"{base}/step")
        assert rejected.status_code == 400, rejected.text
        assert metadynamics._centers == hills_before
        assert client.get(f"{base}/metrics").json()["step"] == 1
        now = atoms()
        for name in ("position_nm", "velocity_nm_ps", "force"):
            np.testing.assert_array_equal([atom[name] for atom in now], [atom[name] for atom in last_state])

        with simulation._lock:
            simulation.momenta.fill(0.0)
        retry = client.post(f"{base}/step")
        assert retry.status_code == 200, retry.text
        assert retry.json()["step"] == 2
        assert metadynamics._last_deposit_step == 2
