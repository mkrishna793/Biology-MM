"""Unit & Physics Verification Tests for Biology-MM v3.0.0:
- Exact finite-difference gradient verification (< 1e-6 rel err) for:
    1. Harmonic 1-2 bonds
    2. Harmonic 1-3 angles
    3. Periodic 1-4 proper torsions (Blondel & Karplus)
    4. AMBER/OpenFF 1-4 scaled LJ + Coulomb nonbonded
    5. Fast OBC2 Generalized Born + ACE Nonpolar SASA Implicit Solvent
- Analytical Miyamoto-Kollman SETTLE rigid-water constraint accuracy
- Mass-conserving Hydrogen Mass Repartitioning (HMR) for 4 fs timesteps
- TryteTileFullAtomSession live integration with AMBER bonded + OBC2 GBSA + SETTLE
"""

from __future__ import annotations

import unittest
import numpy as np

from biology_mm.biomolecular_ff import (
    OBC2ImplicitSolvent,
    apply_hydrogen_mass_repartitioning,
    build_bonded_topology_from_bonds,
    eval_14_scaled_nonbonded,
    eval_harmonic_angles,
    eval_harmonic_bonds,
    eval_periodic_torsions,
    settle_positions,
)
from trium_studio.tryte_tiles import TryteTileFullAtomSession


def _max_rel_grad_err(fn, pos: np.ndarray, eps: float = 1e-6) -> float:
    _, f_an = fn(pos)
    f_num = np.zeros_like(pos)
    for i in range(pos.shape[0]):
        for d in range(3):
            pp = pos.copy(); pp[i, d] += eps
            pm = pos.copy(); pm[i, d] -= eps
            f_num[i, d] = -(fn(pp)[0] - fn(pm)[0]) / (2.0 * eps)
    scale = max(float(np.max(np.abs(f_an))), 1.0)
    return float(np.max(np.abs(f_an - f_num))) / scale


class TestBiomolecularFFv30(unittest.TestCase):
    def setUp(self) -> None:
        self.pos0 = np.array([
            [0.00, 0.00, 0.00],
            [0.145, 0.02, 0.01],
            [0.24, 0.14, 0.03],
            [0.37, 0.12, 0.11],
            [0.60, 0.50, 0.40],
            [0.68, 0.55, 0.40],
            [0.58, 0.58, 0.45],
        ], dtype=np.float64)
        self.z = np.array([7, 6, 6, 7, 8, 1, 1], dtype=np.int32)
        self.q = np.array([-0.42, 0.04, 0.59, -0.42, -0.834, 0.417, 0.417], dtype=np.float64)
        self.sig = np.array([0.325, 0.340, 0.340, 0.325, 0.315, 0.250, 0.250], dtype=np.float64)
        self.eps = np.array([0.71, 0.46, 0.46, 0.71, 0.64, 0.12, 0.12], dtype=np.float64)
        self.bonds = [(0, 1), (1, 2), (2, 3), (4, 5), (4, 6)]
        self.topo = build_bonded_topology_from_bonds(self.pos0, self.z, self.bonds)
        rng = np.random.default_rng(123)
        self.pos = self.pos0 + rng.normal(0.0, 0.015, size=self.pos0.shape)

    def test_exact_analytical_gradients_all_terms(self) -> None:
        t = self.topo
        self.assertEqual(t.summary()["n_bonds"], 5)
        self.assertEqual(t.summary()["n_angles"], 2)
        self.assertEqual(t.summary()["n_torsions"], 1)
        self.assertEqual(t.summary()["n_pairs_14"], 1)
        self.assertEqual(t.summary()["n_waters_settle"], 1)

        self.assertLess(_max_rel_grad_err(lambda p: eval_harmonic_bonds(p, t.bond_i, t.bond_j, t.bond_r0, t.bond_k), self.pos), 1e-6)
        self.assertLess(_max_rel_grad_err(lambda p: eval_harmonic_angles(p, t.angle_i, t.angle_j, t.angle_k, t.angle_theta0, t.angle_kf), self.pos), 1e-6)
        self.assertLess(_max_rel_grad_err(lambda p: eval_periodic_torsions(p, t.dih_i, t.dih_j, t.dih_k, t.dih_l, t.dih_kphi, t.dih_n, t.dih_phase), self.pos), 1e-6)
        self.assertLess(_max_rel_grad_err(lambda p: eval_14_scaled_nonbonded(p, t.pair14_i, t.pair14_j, self.sig, self.eps, self.q), self.pos), 1e-6)

        gbsa = OBC2ImplicitSolvent(self.z, self.q, salt_molar=0.15)
        self.assertLess(_max_rel_grad_err(lambda p: gbsa.evaluate(p)[:2], self.pos), 1e-6)

    def test_settle_exact_water_geometry_and_hmr_mass_conservation(self) -> None:
        settled = settle_positions(self.pos0, self.pos, self.topo.water_triples)
        self.assertAlmostEqual(float(np.linalg.norm(settled[5] - settled[4])), 0.09572, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(settled[6] - settled[4])), 0.09572, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(settled[6] - settled[5])), 0.15139, places=5)

        m_orig = np.array([14.007, 12.011, 12.011, 14.007, 15.999, 1.008, 1.008])
        m_hmr = apply_hydrogen_mass_repartitioning(m_orig, self.z, self.bonds, h_mass_target_amu=3.0)
        self.assertAlmostEqual(float(m_orig.sum()), float(m_hmr.sum()), places=10)
        self.assertAlmostEqual(float(m_hmr[5]), 3.0, places=6)

    def test_tryte_session_with_amber_bonded_and_obc2_gbsa(self) -> None:
        sim = TryteTileFullAtomSession(
            positions_nm=self.pos0.astype(np.float32),
            atomic_numbers=["N", "C", "C", "N", "O", "H", "H"],
            charges=self.q.astype(np.float32),
            bonds=self.bonds,
            implicit_solvent="obc2",
            temperature=300.0,
        )
        self.assertIsNotNone(sim._aa_bonded_topo)
        self.assertIsNotNone(sim._obc2_solvent)
        sim.minimize()
        m = sim.step(20)
        self.assertEqual(m["health_status"], "bounded")
        # Toggle implicit solvent off and back on cleanly
        off = sim.enable_implicit_solvent("none")
        self.assertFalse(off["active"])
        on = sim.enable_implicit_solvent("obc2", salt_molar=0.15)
        self.assertTrue(on["active"])


if __name__ == "__main__":
    unittest.main()
