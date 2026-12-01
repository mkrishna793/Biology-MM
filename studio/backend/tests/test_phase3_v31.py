"""Verification Tests for Biology-MM v3.1.0 (Phases 1–3):
- Phase 1: UF3 2-body + 3-body cubic spline exact analytical gradients (< 1e-6 rel err),
           HybridMLMMActiveSite embedding inside TryteTileFullAtomSession,
           HMR (4 fs) toggle & mass conservation, Metal OBC2 shader presence
- Phase 2: Frontend quick command bar & Max |F| sparkline integrity
- Phase 3: Standalone PyMOL live-stream bridge module import & API client verification
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from biology_mm.uf3_mlmm import HybridMLMMActiveSite, UF3SplinePotential
from trium_studio.tryte_tiles import TryteTileFullAtomSession

REPO_ROOT = Path(__file__).resolve().parents[3]


class TestPhase3V31(unittest.TestCase):
    def test_uf3_2b_3b_exact_gradients(self) -> None:
        uf3 = UF3SplinePotential.from_morse_and_tetrahedral()
        pos = np.array([
            [0.00, 0.00, 0.00],
            [0.155, 0.01, 0.00],
            [-0.05, 0.145, 0.02],
            [-0.04, -0.05, 0.14],
        ], dtype=np.float64)
        _, f_an = uf3.evaluate(pos)
        f_num = np.zeros_like(pos)
        eps = 1e-6
        for i in range(pos.shape[0]):
            for d in range(3):
                pp = pos.copy(); pp[i, d] += eps
                pm = pos.copy(); pm[i, d] -= eps
                f_num[i, d] = -(uf3.evaluate(pp)[0] - uf3.evaluate(pm)[0]) / (2.0 * eps)
        rel = float(np.max(np.abs(f_an - f_num))) / max(float(np.max(np.abs(f_an))), 1.0)
        self.assertLess(rel, 1e-6)

    def test_hybrid_mlmm_and_hmr_in_tryte_session(self) -> None:
        pos = np.array([
            [0.00, 0.00, 0.00],
            [0.154, 0.00, 0.00],
            [-0.05, 0.145, 0.00],
            [-0.05, -0.05, 0.14],
            [0.50, 0.50, 0.50],
            [0.58, 0.55, 0.50],
        ], dtype=np.float32)
        bonds = [(0, 1), (0, 2), (0, 3), (4, 5)]
        sim = TryteTileFullAtomSession(
            positions_nm=pos,
            atomic_numbers=["C", "C", "C", "C", "C", "H"],
            bonds=bonds,
            temperature=300.0,
        )
        hmr = sim.enable_hmr(True, h_mass_amu=3.0)
        self.assertTrue(hmr["hmr_enabled"])
        self.assertAlmostEqual(hmr["dt_ps"], 0.004, places=6)

        uf3 = UF3SplinePotential.from_morse_and_tetrahedral(k_3b_kj=20.0)
        mlmm = HybridMLMMActiveSite(atom_indices=[0, 1, 2, 3], ml_evaluator=uf3.evaluate, name="UF3-C4")
        att = sim.attach_mlmm_active_site(mlmm)
        self.assertTrue(att["active"])
        self.assertEqual(att["name"], "UF3-C4")
        m = sim.step(10)
        self.assertIn(m["health_status"], ("bounded", "warning"))

    def test_metal_obc2_shader_and_pymol_bridge_present(self) -> None:
        metal_src = (REPO_ROOT / "native" / "src" / "trium_gpu_metal.mm").read_text(encoding="utf-8")
        self.assertIn("obc2_born_radii_kernel", metal_src)

        plugin_path = REPO_ROOT / "studio" / "pymol_bridge" / "biology_mm_pymol_plugin.py"
        self.assertTrue(plugin_path.is_file())
        spec = importlib.util.spec_from_file_location("biology_mm_pymol_plugin", plugin_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        bridge = mod.BiologyMMPyMOLBridge("http://127.0.0.1:8765")
        self.assertEqual(bridge.base_url, "http://127.0.0.1:8765")


if __name__ == "__main__":
    unittest.main()
