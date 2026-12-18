import os
import unittest
import numpy as np

import jora
from jora.reference import solve


class ReferenceTest(unittest.TestCase):
    def test_tie_break_and_order(self):
        ids = np.array([12, 11, 10, 9, 8, 7, 6, 5])
        keep, coeff = solve(np.ones(8)/8, ids, np.eye(128))
        np.testing.assert_array_equal(keep, [5, 6, 7, 8])
        np.testing.assert_array_equal(coeff, np.ones(4)/8)

    def test_signed_non_native_destination(self):
        g = np.eye(128)
        g[8, 7] = g[7, 8] = -0.75
        keep, coeff = solve(np.ones(8)/8, np.arange(8), g, [0, 1, 2, 3, 1, 2, 3, 8])
        np.testing.assert_array_equal(keep, [0, 1, 2, 3, 8])
        self.assertAlmostEqual(coeff[-1], -0.75/8/1.00001)

    def test_stationarity_in_output_space(self):
        rng = np.random.default_rng(51)
        f = rng.normal(size=(128, 32))
        w = np.arange(1, 9) / 36
        keep, coeff = solve(w, np.arange(8), f @ f.T, [2, 1, 2, 0, 2, 19, 19, 19])
        np.testing.assert_array_equal(keep, [2, 1, 0, 19])
        grad = f[keep] @ (coeff @ f[keep] - w @ f[:8])
        grad += 1e-5 * (coeff - [w[2], w[1], w[0], 0])
        np.testing.assert_allclose(grad, 0, atol=1e-12)

    def test_no_removal(self):
        w = np.arange(1, 9) / 36
        keep, coeff = solve(w, np.arange(8), np.eye(128), np.arange(7, -1, -1))
        np.testing.assert_array_equal(coeff, w[keep])

    def test_invalid(self):
        for ids in [np.zeros(8, dtype=int), np.arange(121, 129)]:
            with self.assertRaises(ValueError):
                solve(np.ones(8), ids, np.eye(128))


@unittest.skipUnless(os.getenv("JORA_TEST_CUDA") == "1", "enable with JORA_TEST_CUDA=1")
class CudaTest(unittest.TestCase):
    def test_both_dispatchers(self):
        import torch
        rng = np.random.default_rng(42)
        f = rng.normal(size=(128, 64))
        g = (f @ f.T / 64).astype(np.float32)
        gpu = lambda x: torch.as_tensor(x, device="cuda")
        for n, pool, size in [(1, 32, 0), (33, 64, 0), (32, 32, 4),
                              (31, 32, 4), (32, 64, 4), (32, 32, 8), (7, 64, 1)]:
            ids = np.stack([rng.choice(128, 8, replace=False) for _ in range(n)]).astype(np.int32)
            w = rng.dirichlet(np.ones(8), n).astype(np.float32)
            w[0] = 0.125
            mapping = None
            kwargs = {}
            if size:
                mapping = np.tile(np.arange(8, dtype=np.int32) % size, (n, 1))
                kwargs = dict(mapped=gpu(mapping), folded=gpu(w))
            for row4 in (False, True):
                with self.subTest(n=n, pool=pool, size=size, row4=row4):
                    y = jora.route(gpu(w), gpu(ids), gpu(g), pool=pool,
                                   experimental_row4=row4, **kwargs)
                    self.assertEqual(y.flags.count_nonzero().item(), 0)
                    self.assertEqual(y.counts[int(bool(size)), 0].item(), n)
                    for i in range(n):
                        k, a = solve(w[i], ids[i], g, None if not size else mapping[i])
                        self.assertEqual(y.sizes[i].item(), len(k))
                        np.testing.assert_array_equal(y.ids[i, :len(k)].cpu(), k)
                        np.testing.assert_allclose(y.weights[i, :len(k)].cpu(), a,
                                                   atol=2e-5, rtol=1e-3)
                        self.assertTrue((y.ids[i, len(k):] == 128).all().item())
                        self.assertTrue((y.weights[i, len(k):] == 0).all().item())


if __name__ == "__main__":
    unittest.main()
