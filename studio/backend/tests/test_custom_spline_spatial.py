"""Studio periodic radial spline correctness and bounded candidate batches."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from biology_mm import AtomicSystem
from trium_studio._periodic_pairs import periodic_pair_batches
from trium_studio.app import create_app
from trium_studio.engine_core import CubicSplineRadialTable, SimulationSession


def _system(q, box, bonds=()):
    return AtomicSystem(
        positions=q,
        masses=np.full(len(q), 40.0),
        charges=np.zeros(len(q)),
        names=["Ar"] * len(q),
        bonds=list(bonds),
        box_lengths=box,
        units="md",
    )


def test_custom_physics_route_thin_periodic_box():
    box = (2.25, 11.2, 11.2)
    grid = np.indices((3, 23, 23)).reshape(3, -1).T
    q = 0.07 + grid * (0.75, 0.48, 0.48)
    q[1, 2] = q[0, 2] + 0.3
    q[::3, 0] += box[0]
    system = _system(q, box, bonds=[(0, 1)])
    session = SimulationSession(system, mode="unconfigured")
    app = create_app()
    with TestClient(app) as client:
        sid = app.state.session_manager.register_session(session).session_id
        response = client.post(
            f"/api/sessions/{sid}/custom-physics",
            json={"potential_expr": "sin(a * (r - r0))", "r_min": 0.1, "r_max": 1.0,
                  "n_points": 2048, "params": {"a": np.pi / 0.9, "r0": 0.1}},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        radii = np.asarray(result["r_grid"])
        a = np.pi / 0.9
        np.testing.assert_allclose(result["u_grid"], np.sin(a * (radii - 0.1)) + a * (radii - 1.0), atol=1e-8)
        np.testing.assert_allclose(result["force_grid"], -a * (np.cos(a * (radii - 0.1)) + 1.0), atol=1e-8)

    # Independent all-pairs orthorhombic reference and analytic force shift.
    i, j = np.triu_indices(len(q), 1)
    d = q[i] - q[j]
    d -= np.rint(d / box) * box
    r = np.linalg.norm(d, axis=1)
    keep = (r < 1.0) & ((i != 0) | (j != 1))
    i, j, d, r = i[keep], j[keep], d[keep], r[keep]
    a = np.pi / 0.9
    raw = a * (r - 0.1)
    u = np.sin(raw) + a * (r - 1.0)
    pair_f = ((-a * (np.cos(raw) + 1.0) / r)[:, None]) * d
    forces = np.zeros_like(q)
    np.add.at(forces, i, pair_f)
    np.add.at(forces, j, -pair_f)
    np.testing.assert_allclose(session.potential_energy, u.sum(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(session.forces[:len(q)], forces, atol=1e-8, rtol=0)
    np.testing.assert_allclose(session.virial, d.T @ pair_f, atol=3e-6, rtol=0)


def test_dense_cell_candidates_are_evaluated_in_bounded_batches(monkeypatch):
    sizes = []
    original = CubicSplineRadialTable.eval_array

    def collect_sizes(self, distances):
        sizes.append(len(distances))
        return original(self, distances)

    monkeypatch.setattr(CubicSplineRadialTable, "eval_array", collect_sizes)
    q = np.random.default_rng(27).uniform(0, 0.2, size=(400, 3))
    SimulationSession(_system(q, (4.0, 4.0, 4.0)), mode="custom_spline",
                      custom_expr="r**2", rcut=1.0)
    assert sum(sizes) == len(q) * (len(q) - 1) // 2
    assert max(sizes) <= 32768


@pytest.mark.parametrize("box", [
    np.diag([0.9, 2.25, 4.4]),
    np.diag([2.25, 2.25, 2.25]),
    np.array([[4.3, 0.8, 0.4], [0.0, 3.25, 0.7], [0.0, 0.0, 2.75]]),
])
def test_candidate_stencil_covers_fractional_mic_once(box):
    frac = np.random.default_rng(45).uniform(-1, 2, size=(120, 3))
    q = frac @ box.T
    inv = np.linalg.inv(box)
    pairs = [
        (min(a, b), max(a, b))
        for i, j in periodic_pair_batches(q, inv, 1.0)
        for a, b in zip(i, j)
    ]
    unique = set(pairs)
    assert all(i != j for i, j in pairs)
    assert len(pairs) == len(unique)
    i, j = np.triu_indices(len(q), 1)
    delta = frac[i] - frac[j]
    delta -= np.rint(delta)
    keep = np.linalg.norm(delta @ box.T, axis=1) <= 1.0
    assert set(zip(i[keep], j[keep])) <= unique
