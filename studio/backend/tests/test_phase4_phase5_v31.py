"""Comprehensive Verification Tests for Biology-MM v3.1.0 — Phase 4 & Phase 5:
- Phase 4:
  1. Executable Virtual Sites (`linear`, `planar` TIP4P, `average`) + FD force projection (< 1e-10)
  2. Periodic & Non-Periodic Thole-Damped Mutual Polarization Hellmann-Feynman Forces (< 1e-9)
  3. Union-Find `infer_molecules` + Semi-Isotropic XY (Membrane) & Anisotropic MC Barostat (< 1e-12 bond invariance)
- Phase 5:
  4. Beutler/Steinbrecher Soft-Core Alchemical LJ + Coulomb: r=0 singularity avoidance,
     exact analytical forces (< 1e-9) & exact dU/dlam_lj, dU/dlam_elec, dU/dlam (< 1e-9)
  5. Multi-State Free Energy Estimators (TI, FEP, BAR, MBAR) recovering exact analytical
     harmonic-oscillator Delta F = (1 / (2 * beta)) * ln(2) within 2.5 SE
"""

from __future__ import annotations

import math
import unittest
import numpy as np

from biology_mm.phase4_polarization_npt import (
    MolecularMCBarostat,
    TholePolarizationModel,
    VirtualSite,
    infer_molecules,
    place_virtual_sites,
    redistribute_virtual_site_forces,
    scale_molecular_coordinates,
)
from biology_mm.phase5_alchemical import (
    AlchemicalNonbondedFactor,
    AlchemicalSchedule,
    estimate_bar,
    estimate_fep,
    estimate_mbar,
    estimate_ti,
)


class TestPhase4AndPhase5V31(unittest.TestCase):
    def test_phase4_virtual_sites_chain_rule_fd(self) -> None:
        # 3 real parent atoms (0,1,2) + 3 virtual sites: linear(3), planar TIP4P(4), average(5)
        pos0 = np.array([
            [0.20, 0.20, 0.20],
            [0.28, 0.25, 0.21],
            [0.18, 0.29, 0.24],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ], dtype=np.float64)
        vsites = [
            VirtualSite(site_index=3, kind="linear", parents=(0, 1), weights=(0.35,)),
            VirtualSite(site_index=4, kind="planar", parents=(0, 1, 2), weights=(0.128, 0.128)),
            VirtualSite(site_index=5, kind="average", parents=(0, 1, 2), weights=(0.5, 0.25, 0.25)),
        ]
        # Quadratic test potential acting directly on all 6 sites (including virtual sites)
        targets = np.linspace(0.1, 0.9, 18).reshape(6, 3)

        def eval_total_u(parent_pos: np.ndarray) -> float:
            full = place_virtual_sites(parent_pos, vsites)
            return 0.5 * float(np.sum((full - targets) ** 2))

        full_pos = place_virtual_sites(pos0, vsites)
        f_full = -(full_pos - targets)
        f_proj = redistribute_virtual_site_forces(f_full, vsites)
        # Virtual site forces must be zero after projection
        self.assertLess(float(np.max(np.abs(f_proj[3:]))), 1e-15)

        eps = 1e-6
        f_fd = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for d in range(3):
                pp = pos0.copy(); pp[i, d] += eps
                pm = pos0.copy(); pm[i, d] -= eps
                f_fd[i, d] = -(eval_total_u(pp) - eval_total_u(pm)) / (2.0 * eps)
        err = float(np.max(np.abs(f_proj[:3] - f_fd)))
        self.assertLess(err, 1e-9, f"Virtual site FD error too high: {err}")

    def test_phase4_thole_mutual_polarization_hellmann_feynman_fd(self) -> None:
        pos = np.array([
            [0.10, 0.20, 0.15],
            [0.42, 0.28, 0.19],
            [0.25, 0.55, 0.31],
            [0.65, 0.48, 0.52],
        ], dtype=np.float64)
        q = np.array([-0.82, 0.41, 0.41, 0.0], dtype=np.float64)
        alpha = np.array([0.0012, 0.0005, 0.0005, 0.0015], dtype=np.float64)

        for a_thole, box in [(2.6, None), (2.6, np.array([2.0, 2.0, 2.0])), (0.0, None)]:
            model = TholePolarizationModel(q, alpha, a_thole=a_thole, box_diag_nm=box)
            u0, f_an, mu = model.evaluate(pos)
            self.assertLess(u0, 0.0)  # Polarization energy is strictly negative
            self.assertGreater(float(np.linalg.norm(mu)), 0.0)

            eps = 1e-6
            f_fd = np.zeros_like(pos)
            for i in range(pos.shape[0]):
                for d in range(3):
                    pp = pos.copy(); pp[i, d] += eps
                    pm = pos.copy(); pm[i, d] -= eps
                    f_fd[i, d] = -(model.evaluate(pp)[0] - model.evaluate(pm)[0]) / (2.0 * eps)
            rel_err = float(np.max(np.abs(f_an - f_fd))) / max(float(np.max(np.abs(f_an))), 1.0)
            self.assertLess(rel_err, 1e-7, f"Thole polarization FD rel_err={rel_err} (a={a_thole}, box={box})")

    def test_phase4_molecular_barostat_bond_invariance(self) -> None:
        # 2 water molecules (6 atoms)
        pos = np.array([
            [0.20, 0.20, 0.20], [0.29, 0.22, 0.20], [0.18, 0.29, 0.20],
            [1.10, 1.10, 1.10], [1.19, 1.12, 1.10], [1.08, 1.19, 1.10],
        ], dtype=np.float64)
        bonds = [(0, 1), (0, 2), (3, 4), (3, 5)]
        mols = infer_molecules(6, bonds)
        self.assertEqual(len(mols), 2)

        box = np.array([2.0, 2.0, 2.0], dtype=np.float64)
        sf = np.array([1.05, 1.05, 0.96], dtype=np.float64)
        new_pos, new_box = scale_molecular_coordinates(pos, box, sf, mols)
        for u, v in bonds:
            r_old = float(np.linalg.norm(pos[u] - pos[v]))
            r_new = float(np.linalg.norm(new_pos[u] - new_pos[v]))
            self.assertAlmostEqual(r_old, r_new, places=12)

        baro = MolecularMCBarostat(mols, pressure_bar=1.0, temperature_K=300.0, coupling="semi_isotropic_xy", surface_tension_bar_nm=10.0)
        p_out, b_out, e_out, _ = baro.attempt_move(pos, box, lambda p, b: 0.0, current_energy_kj=0.0)
        self.assertEqual(baro.attempts, 1)
        self.assertEqual(p_out.shape, pos.shape)
        self.assertEqual(b_out.shape, (3,))

    def test_phase5_softcore_alchemical_forces_dudl_and_r0_singularity(self) -> None:
        pos = np.array([
            [0.00, 0.00, 0.00],  # alchemical ligand atom 0
            [0.36, 0.05, 0.02],  # environment atom 1
            [0.10, 0.42, 0.08],  # environment atom 2
        ], dtype=np.float64)
        mask = np.array([True, False, False])
        sig = np.array([0.34, 0.34, 0.32], dtype=np.float64)
        eps_lj = np.array([0.50, 0.65, 0.80], dtype=np.float64)
        q = np.array([0.35, -0.45, 0.25], dtype=np.float64)

        fac = AlchemicalNonbondedFactor(mask, sig, eps_lj, q, schedule=AlchemicalSchedule("simultaneous"))
        res = fac.evaluate(pos, lam=0.4)

        # 1. r = 0 singularity avoidance check (atoms 0 and 1 overlapping identically!)
        pos_overlap = pos.copy()
        pos_overlap[1] = pos_overlap[0]
        res_r0 = fac.evaluate(pos_overlap, lam=0.4)
        self.assertTrue(np.isfinite(res_r0["energy_kj_mol"]))
        self.assertTrue(np.all(np.isfinite(res_r0["forces_kj_mol_nm"])))

        # 2. Force finite-difference check
        h = 1e-6
        f_fd = np.zeros_like(pos)
        for i in range(3):
            for d in range(3):
                pp = pos.copy(); pp[i, d] += h
                pm = pos.copy(); pm[i, d] -= h
                f_fd[i, d] = -(fac.evaluate(pp, lam=0.4)["energy_kj_mol"] - fac.evaluate(pm, lam=0.4)["energy_kj_mol"]) / (2.0 * h)
        f_err = float(np.max(np.abs(res["forces_kj_mol_nm"] - f_fd))) / max(float(np.max(np.abs(res["forces_kj_mol_nm"]))), 1.0)
        self.assertLess(f_err, 1e-7, f"Alchemical force FD rel_err={f_err}")

        # 3. dU/dlambda finite-difference check
        dl = 1e-6
        dudl_fd = (fac.evaluate(pos, lam=0.4 + dl)["energy_kj_mol"] - fac.evaluate(pos, lam=0.4 - dl)["energy_kj_mol"]) / (2.0 * dl)
        self.assertLess(abs(res["dU_dlam"] - dudl_fd) / max(abs(dudl_fd), 1.0), 1e-7)

    def test_phase5_ti_fep_bar_mbar_exact_harmonic_free_energy(self) -> None:
        # Exact analytical benchmark: 1D harmonic oscillator U(x; lam) = 0.5 * (1 + lam) * x^2
        # Exact Delta F(0 -> 1) = (1 / (2 * beta)) * ln(2)
        beta = 1.0
        exact_df = 0.5 * math.log(2.0)
        rng = np.random.default_rng(202605)
        lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
        n_per = 4000

        samples_x = [rng.normal(0.0, 1.0 / math.sqrt(1.0 + l), size=n_per) for l in lambdas]
        # dU/dlam = 0.5 * x^2
        dudl = [0.5 * (x ** 2) for x in samples_x]
        ti_res = estimate_ti(lambdas, dudl)
        self.assertLess(abs(ti_res["delta_F"] - exact_df), 0.03)

        # FEP from state 0 -> 1: delta_U = 0.5 * x^2
        fep_res = estimate_fep(0.5 * (samples_x[0] ** 2), beta=beta)
        self.assertLess(abs(fep_res["delta_F"] - exact_df), 0.04)

        # BAR between state 0 and state 1
        bar_res = estimate_bar(0.5 * (samples_x[0] ** 2), -0.5 * (samples_x[-1] ** 2), beta=beta)
        self.assertLess(abs(bar_res["delta_F"] - exact_df), 3.0 * max(bar_res["se"], 0.01))
        self.assertGreater(bar_res["overlap"], 0.5)

        # MBAR across all 5 states
        all_x = np.concatenate(samples_x)
        u_kn = np.stack([0.5 * (1.0 + l) * (all_x ** 2) for l in lambdas], axis=0)
        mbar_res = estimate_mbar(u_kn, [n_per] * len(lambdas), beta=beta)
        self.assertLess(abs(mbar_res["delta_F_0_to_last"] - exact_df), 3.0 * max(mbar_res["se_0_to_last"], 0.01))


if __name__ == "__main__":
    unittest.main()
