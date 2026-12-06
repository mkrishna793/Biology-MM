import unittest

import numpy as np

from biology_mm.native import GPUVerletPlan, probe_hardware


class MetalStreamedLJTests(unittest.TestCase):
    def test_batched_potential_at_tile_threshold(self):
        profile = probe_hardware()
        if not profile.has_gpu or profile.backend != "metal":
            self.skipTest("Apple Metal is unavailable")

        cutoff = 2.0
        distance = 1.1
        expected = 4 * (distance**-12 - distance**-6 - cutoff**-12 + cutoff**-6)
        for count in (4096, 4097):
            with self.subTest(count=count):
                q = np.zeros((count, 3))
                q[1, 0] = distance
                q[2:, 0] = 5.0 + 4.0 * np.arange(count - 2)
                epsilon = np.zeros(count)
                epsilon[:2] = 1.0

                with GPUVerletPlan(
                    q, np.ones(count), epsilon, rcut=cutoff, use_lfs=False, backend="metal"
                ) as plan:
                    self.assertTrue(plan.using_gpu)
                    self.assertEqual(plan.num_pairs, 1 if count == 4096 else 0)
                    result = plan.run_batched_steps(q, np.zeros_like(q), np.ones(count), 0.001, 0)
                    self.assertAlmostEqual(result["potential_energy"], expected, delta=2e-5)
                    self.assertAlmostEqual(result["total_energy"], expected, delta=2e-5)
                    self.assertEqual(result["kinetic_energy"], 0.0)
