"""ABI smoke checks, run explicitly for the experimental quantum workspace."""

import os
import unittest
from pathlib import Path

import numpy as np

from biology_mm.experimental.quantum import (
    QMODE_NONADIABATIC,
    QMODE_RPMD,
    QMODE_SCALAR_CHARGE,
    QMODE_SPIN,
    QuantumPlugin,
    default_quantum_library_path,
)


class TestExperimentalQuantumABI(unittest.TestCase):
    def test_experimental_rust_quantum_plugin_c_abi(self) -> None:
        lib_path = os.environ.get("TRIUM_QUANTUM_LIB") or str(default_quantum_library_path())
        if not lib_path or not Path(lib_path).is_file():
            self.skipTest("TRIUM_QUANTUM_LIB not built in this environment")

        # 7a: RPMD Cayley propagator & ZPE
        with QuantumPlugin.load(QMODE_RPMD, n_dof=16, temperature_k=300.0, dt_ps=0.0005, library_path=lib_path) as qp:
            qp.step_dof(100, 350_000.0, 0.0)
            obs = qp.get_observables()
            self.assertEqual(obs.step_count, 100)
            self.assertGreater(obs.zpe_or_kinetic_kj_mol, 15.0)

        # 7b: Scalar-charge embedding and momentum conservation
        with QuantumPlugin.load(QMODE_SCALAR_CHARGE, n_dof=3, library_path=lib_path) as qp:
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
