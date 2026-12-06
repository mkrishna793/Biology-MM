import numpy as np
import pytest
from fastapi.testclient import TestClient

from biology_mm import AtomicSystem, probe_hardware
from trium_studio.app import create_app
from trium_studio.engine_core import SimulationSession


BOX = 0.4 * np.array([17.0, 16.0, 16.0])
SIGMA = 0.34
EPSILON = 0.997
CUTOFF = 1.0
REST_LENGTH = 0.393
DT = 0.0002
HOST_COUNT = 4096
ENERGY_ATOL = 0.006
FORCE_ATOL = 6e-4


def _float64_reference(positions):
    """Evaluate every pair in bounded NumPy blocks, independent of the native tiles."""
    n = len(positions)
    columns = np.arange(n)
    s6_cut = (SIGMA / CUTOFF)**6
    u_cut = 4.0 * EPSILON * (s6_cut**2 - s6_cut)
    du_cut = 24.0 * EPSILON * (s6_cut - 2.0 * s6_cut**2) / CUTOFF
    energy = 0.0
    force = np.zeros_like(positions)
    for start in range(0, n, 64):
        rows = columns[start:start + 64]
        dr = positions[rows, None, :] - positions[None, :, :]
        dr -= BOX * np.rint(dr / BOX)
        r2 = np.einsum("ijk,ijk->ij", dr, dr)
        interacting = (rows[:, None] < columns) & (r2 < CUTOFF**2)
        if n > HOST_COUNT and rows[0] <= n - 2 <= rows[-1]:
            interacting[n - 2 - start, n - 1] = False
        i, j = np.nonzero(interacting)
        r = np.sqrt(r2[i, j])
        s6 = (SIGMA / r)**6
        energy += np.sum(4.0 * EPSILON * (s6**2 - s6) - u_cut - (r - CUTOFF) * du_cut)
        du = 24.0 * EPSILON * (s6 - 2.0 * s6**2) / r - du_cut
        pair_force = (-du / r)[:, None] * dr[i, j]
        np.add.at(force, rows[i], pair_force)
        np.add.at(force, j, -pair_force)

    if n > HOST_COUNT:
        bond = positions[-2] - positions[-1]
        bond -= BOX * np.rint(bond / BOX)
        r = np.linalg.norm(bond)
        stretch = r - REST_LENGTH
        energy += 6000.0 * stretch**2
        bond_force = -12000.0 * stretch * bond / r
        force[-2] += bond_force
        force[-1] -= bond_force
    return energy, force


def test_public_insertion_crosses_metal_csr_to_spatial_streaming():
    profile = probe_hardware()
    if not profile.has_gpu or profile.backend != "metal":
        pytest.skip("Apple Metal is unavailable")

    rng = np.random.default_rng(781)
    coordinates = 0.4 * (np.indices((17, 16, 16)).reshape(3, -1).T[:HOST_COUNT + 2] + 0.5)
    coordinates += rng.uniform(-0.004, 0.004, coordinates.shape)
    host_mass = 39.948
    guest_masses = np.array([20.0, 24.0])
    guest_velocities = np.array([[0.15, -0.10, 0.02], [-0.06, 0.04, -0.05]])
    host = AtomicSystem(
        positions=coordinates[:HOST_COUNT].copy(), masses=np.full(HOST_COUNT, host_mass),
        charges=np.zeros(HOST_COUNT), box_lengths=tuple(BOX), names=["Ar"] * HOST_COUNT,
        units="md",
    )
    session = SimulationSession(
        host, mode="metal_verlet", dt=DT, temperature=0.0, gamma=0.0,
        sigma=np.full(HOST_COUNT, SIGMA), epsilon=np.full(HOST_COUNT, EPSILON), rcut=CUTOFF,
    )
    app = create_app()
    with TestClient(app) as client:
        sid = app.state.session_manager.register_session(session).session_id
        url = f"/api/sessions/{sid}"
        pre_step = client.post(f"{url}/step", json={"n_steps": 1})
        assert pre_step.status_code == 200, pre_step.text
        plan = session._gpu_plan
        assert plan is not None and plan.using_gpu
        assert not plan.uses_streaming_tiles and plan.num_pairs > 0

        q = np.vstack((session.positions[:HOST_COUNT], coordinates[-2:]))
        p = np.vstack((session.momenta[:HOST_COUNT], guest_masses[:, None] * guest_velocities))
        masses = np.concatenate((np.full(HOST_COUNT, host_mass), guest_masses))
        inserted = client.post(f"{url}/molecules", json={
            "positions": coordinates[-2:].tolist(), "masses": guest_masses.tolist(),
            "atomic_numbers": [10, 10], "sigma": [SIGMA, SIGMA], "epsilon": [EPSILON, EPSILON],
            "velocities": guest_velocities.tolist(), "bonds": [[0, 1, REST_LENGTH]],
        })
        assert inserted.status_code == 200, inserted.text
        assert inserted.json()["inserted_atom_indices"] == [HOST_COUNT, HOST_COUNT + 1]
        assert session.n_real == len(q)
        assert session.step_count == 1
        plan = session._gpu_plan
        assert plan is not None and plan.using_gpu
        assert plan.uses_spatial_tiles and plan.uses_streaming_tiles
        assert plan.candidate_tile_pairs > 0 and plan.num_pairs == 0

        energy, force = _float64_reference(q)
        np.testing.assert_allclose(session.positions[:len(q)], q, atol=1e-12, rtol=0)
        np.testing.assert_allclose(session.momenta[:len(q)], p, atol=1e-12, rtol=0)
        np.testing.assert_allclose(session.forces[:len(q)], force, atol=FORCE_ATOL, rtol=0)
        assert inserted.json()["metrics"]["potential_energy"] == pytest.approx(energy, abs=ENERGY_ATOL)

        p_half = p + 0.5 * DT * force
        q_next = (q + DT * p_half / masses[:, None]) % BOX
        u_next, f_next = _float64_reference(q_next)
        p_next = p_half + 0.5 * DT * f_next
        stepped = client.post(f"{url}/step", json={"n_steps": 1})
        assert stepped.status_code == 200, stepped.text
        assert session.step_count == 2
        assert session.sim_time_ps == pytest.approx(2 * DT)
        np.testing.assert_allclose(session.positions[:len(q)], q_next, atol=2e-12, rtol=0)
        np.testing.assert_allclose(session.momenta[:len(q)], p_next, atol=4e-7, rtol=0)
        np.testing.assert_allclose(session.forces[:len(q)], f_next, atol=FORCE_ATOL, rtol=0)
        assert stepped.json()["potential_energy"] == pytest.approx(u_next, abs=ENERGY_ATOL)
