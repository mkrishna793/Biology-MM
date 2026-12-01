"""Comprehensive Verification Suite for Biology-MM v3.1.0 (Phase 6 & Isolated Phase 7 Quantum Plugin)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biology_mm.command_bus import TriumCommandBus, parse_trium_command
from biology_mm.drug_discovery import (
    boresch_restraint_free_energy_kj_mol,
    compute_mbar_and_overlap,
    dock_ligand_grid_mc_lbfgs,
    eval_beutler_softcore_alchemical,
    eval_constant_ph_titration,
)
from biology_mm.quantum_plugin import (
    QMODE_NONADIABATIC,
    QMODE_RPMD,
    QMODE_SPIN,
    QMODE_XTB,
    QuantumPlugin,
)
from biology_mm.structural_bio import (
    DensityMap3D,
    eval_differentiable_rscc,
    eval_mdff_tricubic_bspline,
    read_mrc_map,
    validate_stereochemistry,
    write_mrc_map,
)
from biology_mm.verified_io import read_ternary_delta_checkpoint, write_ternary_delta_checkpoint


def _rel_grad_err(fn, pos: np.ndarray, eps: float = 1e-6) -> float:
    _, f_an = fn(pos)
    f_num = np.zeros_like(pos)
    for i in range(pos.shape[0]):
        for d in range(3):
            pp = pos.copy(); pp[i, d] += eps
            pm = pos.copy(); pm[i, d] -= eps
            f_num[i, d] = -(fn(pp)[0] - fn(pm)[0]) / (2.0 * eps)
    scale = max(float(np.max(np.abs(f_an))), 1.0)
    return float(np.max(np.abs(f_an - f_num))) / scale


class TestPhase6AndPhase7(unittest.TestCase):
    def test_6_1_1_mrc_mdff_bspline_and_differentiable_rscc(self) -> None:
        # Build smooth synthetic 3D density map & verify MRC2014 round-trip
        xs = np.linspace(0.0, 1.0, 11)
        GX, GY, GZ = np.meshgrid(xs, xs, xs, indexing="ij")
        grid = np.exp(-((GX - 0.52) ** 2 + (GY - 0.48) ** 2 + (GZ - 0.50) ** 2) / 0.08)
        dmap = DensityMap3D(data=grid, voxel_size_nm=np.array([0.1, 0.1, 0.1]), origin_nm=np.zeros(3))
        dmap_rt = read_mrc_map(write_mrc_map(dmap))
        self.assertEqual(dmap_rt.shape, dmap.shape)
        self.assertLess(float(np.max(np.abs(dmap_rt.data - dmap.data))), 1e-6)

        pos = np.array([[0.45, 0.46, 0.52], [0.58, 0.51, 0.47]], dtype=np.float64)
        # Verify Tricubic C^2 B-spline MDFF analytical forces to < 1e-7
        err_mdff = _rel_grad_err(lambda p: eval_mdff_tricubic_bspline(p, dmap, kappa=80.0)[:2], pos)
        self.assertLess(err_mdff, 1e-7)

        # Verify 5-Gaussian Peng/Cromer-Mann differentiable RSCC analytical forces to < 1e-6
        z = np.array([6, 8], dtype=np.int32)
        rscc, u_rscc, _ = eval_differentiable_rscc(pos, z, dmap, resolution_nm=0.25)
        self.assertGreater(rscc, 0.3)
        err_rscc = _rel_grad_err(lambda p: (eval_differentiable_rscc(p, z, dmap, resolution_nm=0.25)[1], eval_differentiable_rscc(p, z, dmap, resolution_nm=0.25)[2]), pos)
        self.assertLess(err_rscc, 1e-6)

        # Verify stereochemistry validation
        st = validate_stereochemistry(pos, z, bonds=[(0, 1)], phi_psi_deg=[(-60.0, -45.0), (120.0, -120.0)])
        self.assertEqual(st["severe_clashes"], 0)
        self.assertEqual(st["ramachandran_outliers"], 1)

    def test_6_1_2_docking_fep_boresch_mbar_constant_ph(self) -> None:
        rec = np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.4, 0.7, 0.0], [0.4, 0.3, 0.7]])
        rec_q = np.array([0.4, -0.4, 0.2, -0.2])
        lig = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]])
        lig_q = np.array([-0.3, 0.3])
        poses = dock_ligand_grid_mc_lbfgs(rec, rec_q, lig, lig_q, pocket_center_nm=[0.4, 0.3, 0.2], n_mc_poses=64, top_k=3)
        self.assertEqual(len(poses), 3)
        self.assertLessEqual(poses[0].score_kj_mol, poses[-1].score_kj_mol)

        # Verify Beutler soft-core analytical forces AND exact dU/dlambda
        pos = np.array([[0.0, 0.0, 0.0], [0.31, 0.05, -0.02]], dtype=np.float64)
        pi, pj = np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)
        sig, eps = np.array([0.34, 0.34]), np.array([0.8, 0.8])
        lam = 0.42
        u0, _, dU_dlam_an = eval_beutler_softcore_alchemical(pos, pi, pj, sig, eps, lam)
        dl = 1e-6
        dU_dlam_num = (
            eval_beutler_softcore_alchemical(pos, pi, pj, sig, eps, lam + dl)[0]
            - eval_beutler_softcore_alchemical(pos, pi, pj, sig, eps, lam - dl)[0]
        ) / (2.0 * dl)
        self.assertLess(abs(dU_dlam_an - dU_dlam_num) / max(abs(dU_dlam_an), 1.0), 1e-7)
        err_f = _rel_grad_err(lambda p: eval_beutler_softcore_alchemical(p, pi, pj, sig, eps, lam)[:2], pos)
        self.assertLess(err_f, 1e-7)

        # Analytical Boresch 6-DOF free energy
        dg_b = boresch_restraint_free_energy_kj_mol(0.5, 1.5, 1.5, 4000.0, 40.0, 40.0, 40.0, 40.0, 40.0)
        self.assertTrue(np.isfinite(dg_b))

        # MBAR + overlap < 0.03 warning test (well-separated Gaussians trigger low_overlap_warning=True)
        rng = np.random.default_rng(1)
        x0 = rng.normal(0.0, 0.3, size=80)
        x1 = rng.normal(4.0, 0.3, size=80)
        xs = np.concatenate([x0, x1])
        u_kn = np.vstack([0.5 * ((xs - 0.0) / 0.3) ** 2, 0.5 * ((xs - 4.0) / 0.3) ** 2])
        mbar = compute_mbar_and_overlap(u_kn, [80, 80])
        self.assertTrue(mbar["low_overlap_warning"])
        self.assertLess(mbar["min_adjacent_overlap"], 0.03)

        # Constant-pH gradient check
        lam_p = np.array([0.35, 0.72])
        elec = np.array([1.2, -0.8])
        pka = np.array([4.0, 6.5])
        u_ph, f_ph = eval_constant_ph_titration(lam_p, elec, pH=7.0, pKa_ref=pka)
        for idx in range(2):
            lp = lam_p.copy(); lp[idx] += 1e-6
            lm = lam_p.copy(); lm[idx] -= 1e-6
            f_num = -(eval_constant_ph_titration(lp, elec, 7.0, pka)[0] - eval_constant_ph_titration(lm, elec, 7.0, pka)[0]) / 2e-6
            self.assertLess(abs(f_ph[idx] - f_num), 1e-6)

    def test_6_2_ternary_delta_checkpoint_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        ref = rng.uniform(0.0, 5.0, size=(5000, 3))
        cur = ref + rng.normal(0.0, 0.005, size=(5000, 3))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "step100.trium_ckpt"
            rep = write_ternary_delta_checkpoint(p, ref, cur, step=100, time_ps=0.2, n_trits_per_scalar=6)
            recon, meta = read_ternary_delta_checkpoint(p, ref)
            self.assertEqual(meta["step"], 100)
            self.assertGreater(rep["compression_ratio"], 8.0)
            self.assertLess(float(np.max(np.abs(recon - cur))), 1e-4)

    def test_6_3_unified_command_bus_and_trium_script(self) -> None:
        bus = TriumCommandBus()
        bus.register("run", lambda cmd, ctx: {"steps": int(cmd.args[0])})
        bus.register("steer", lambda cmd, ctx: {"temp": cmd.kwargs["temp"]})
        r1 = bus.dispatch("run 50", session_id="s1")
        r2 = bus.dispatch("steer temp=310.0", session_id="s1")
        self.assertEqual(r1["result"]["steps"], 50)
        self.assertEqual(r2["result"]["temp"], 310.0)
        script = bus.export_script("s1")
        self.assertIn("run 50", script)
        self.assertIn("steer temp=310.0", script)
        with self.assertRaises(ValueError):
            parse_trium_command("invalid_verb 123")

        from fastapi.testclient import TestClient
        from trium_studio.app import create_app

        client = TestClient(create_app())
        sess = client.post("/api/sessions", json={"preset_id": "biomolecular-complex"}).json()
        sid = sess["session_id"]
        c1 = client.post("/api/command", json={"session_id": sid, "command": "run 3"})
        self.assertEqual(c1.status_code, 200, c1.text)
        c2 = client.get(f"/api/sessions/{sid}/script.trium")
        self.assertEqual(c2.status_code, 200, c2.text)
        self.assertIn("run 3", c2.text)
        alc = client.post(
            f"/api/sessions/{sid}/alchemical-eval",
            json={"atom_indices": [0, 1, 2], "lambda": 0.5, "schedule": "staged_decouple"},
        )
        self.assertEqual(alc.status_code, 200, alc.text)
        self.assertEqual(alc.json()["n_alchemical_atoms"], 3)

    def test_7_isolated_rust_quantum_plugin_c_abi(self) -> None:
        from biology_mm.quantum_plugin import default_quantum_library_path

        lib_path = os.environ.get("TRIUM_QUANTUM_LIB") or str(default_quantum_library_path())
        if not lib_path or not Path(lib_path).is_file():
            self.skipTest("TRIUM_QUANTUM_LIB not built in this environment")

        # 7a: RPMD Cayley propagator & ZPE
        with QuantumPlugin.load(QMODE_RPMD, n_dof=16, temperature_k=300.0, dt_ps=0.0005, library_path=lib_path) as qp:
            qp.step_dof(100, 350_000.0, 0.0)
            obs = qp.get_observables()
            self.assertEqual(obs.step_count, 100)
            self.assertGreater(obs.zpe_or_kinetic_kj_mol, 15.0)

        # 7b: SCC-TB QM/MM embedded & exact momentum conservation
        with QuantumPlugin.load(QMODE_XTB, n_dof=3, library_path=lib_path) as qp:
            e, qf, mf = qp.eval_embedded(
                qm_pos_nm=np.array([[0.0, 0.0, 0.0], [0.096, 0.0, 0.0], [-0.024, 0.093, 0.0]]),
                qm_atomic_numbers=np.array([8, 1, 1], dtype=np.int32),
                mm_pos_nm=np.array([[0.35, 0.12, -0.05], [0.42, -0.18, 0.10]]),
                mm_charges=np.array([0.5, -0.5]),
            )
            self.assertTrue(np.isfinite(e))
            net_f = np.sum(qf, axis=0) + np.sum(mf, axis=0)
            self.assertLess(float(np.linalg.norm(net_f)), 1e-11)

        # 7c: MASH Bloch-sphere nonadiabatic unitarity
        with QuantumPlugin.load(QMODE_NONADIABATIC, n_dof=2, dt_ps=0.01, library_path=lib_path) as qp:
            qp.step_dof(200, 0.5, 1.0)
            obs = qp.get_observables()
            self.assertAlmostEqual(obs.secondary_observable, 1.0, places=10)

        # 7d: Radical-pair spin density matrix geomagnetic anisotropy
        with QuantumPlugin.load(QMODE_SPIN, n_dof=8, library_path=lib_path) as qp:
            qp.step_dof(400, 0.0, 50.0)
            s0 = qp.get_observables().primary_observable
            qp.step_dof(400, np.pi / 2.0, 50.0)
            s90 = qp.get_observables().primary_observable
            self.assertGreater(abs(s0 - s90), 0.01)


if __name__ == "__main__":
    unittest.main()
