import math
import unittest
import warnings

import numpy as np

from similarity.descriptors import (
    DECISION_VARIANT, VARIANTS, cosine, diff_rms, profile, temporal_std, zscore,
    variant_v0_trial_centered,
)

FS = 90.9


class TestCosine(unittest.TestCase):
    def test_identical_is_one(self):
        rng = np.random.default_rng(0)
        v = rng.normal(size=56)
        self.assertAlmostEqual(cosine(v, v), 1.0, places=12)

    def test_positive_offset_vectors_high(self):
        # the documented pitfall: positive amplitudes are dominated by the offset
        rng = np.random.default_rng(1)
        u = 20 + rng.normal(size=56)
        v = 20 + rng.normal(size=56)
        self.assertGreater(cosine(u, v), 0.95)

    def test_zero_norm_nan_no_raise(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertTrue(math.isnan(cosine(np.zeros(56), np.ones(56))))
            self.assertTrue(math.isnan(cosine(np.ones(56), np.zeros(56))))
            self.assertTrue(math.isnan(cosine(np.full(56, np.nan), np.ones(56))))
            self.assertTrue(math.isnan(cosine(np.ones(3), np.ones(4))))
            self.assertTrue(math.isnan(cosine([], [])))

    def test_range(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            c = cosine(rng.normal(size=10), rng.normal(size=10))
            self.assertTrue(-1.0 <= c <= 1.0)
        self.assertAlmostEqual(cosine([1, 2, 3], [-1, -2, -3]), -1.0, places=12)


class TestZscore(unittest.TestCase):
    def test_zero_std_nan(self):
        z = zscore(np.full(56, 3.0))
        self.assertEqual(z.shape, (56,))
        self.assertTrue(np.all(np.isnan(z)))

    def test_scale_offset_invariance(self):
        rng = np.random.default_rng(3)
        u = rng.normal(size=56)
        v = rng.normal(size=56)
        base = cosine(zscore(u), zscore(v))
        self.assertAlmostEqual(cosine(zscore(5 * u + 100), zscore(0.1 * v - 7)), base,
                               places=10)
        self.assertAlmostEqual(np.mean(zscore(u)), 0.0, places=12)
        self.assertAlmostEqual(np.std(zscore(u)), 1.0, places=12)


class TestSegmentDescriptors(unittest.TestCase):
    def test_shapes_and_values(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(100, 56))
        np.testing.assert_allclose(temporal_std(X), X.std(axis=0))
        np.testing.assert_allclose(profile(X), X.mean(axis=0))
        np.testing.assert_allclose(diff_rms(X), np.sqrt((np.diff(X, axis=0) ** 2).mean(axis=0)))
        self.assertTrue(np.all(np.isnan(diff_rms(X[:1]))))


class TestVariants(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.T = int(round(4 * FS))
        pat = np.linspace(0.5, 1.5, 56)
        self.F = rng.normal(size=(self.T, 56)) * pat
        self.A = 20 + rng.normal(size=(1, 56)) + self.F
        c = self.T // 2
        self.P, self.Q = slice(0, c), slice(c, self.T)

    def test_trial_centered_is_minus_one(self):
        # n_P (p_P - mu) + n_Q (p_Q - mu) = 0 for a partition of the trial
        self.assertAlmostEqual(variant_v0_trial_centered(self.A, self.F, self.P, self.Q),
                               -1.0, places=10)
        P, Q = slice(0, 150), slice(150, self.T)   # unequal halves
        self.assertAlmostEqual(variant_v0_trial_centered(self.A, self.F, P, Q), -1.0,
                               places=10)

    def test_all_variants_finite_in_range(self):
        for name, fn in VARIANTS.items():
            v = fn(self.A, self.F, self.P, self.Q)
            self.assertIsInstance(v, float, name)
            self.assertTrue(np.isfinite(v), name)
            self.assertTrue(-1.0 - 1e-12 <= v <= 1.0 + 1e-12, name)

    def test_identical_segments_give_one(self):
        A2 = np.vstack([self.A[:180], self.A[:180]])
        F2 = np.vstack([self.F[:180], self.F[:180]])
        P, Q = slice(0, 180), slice(180, 360)
        for name in ("v0_raw_profile", "v0_raw_flat", "va_profile_pearson",
                     "vb_temporal_std", "vb_diff_rms", "vc_flat_centered",
                     "vd_corr_matrix", "ve_pc1"):
            self.assertAlmostEqual(VARIANTS[name](A2, F2, P, Q), 1.0, places=8, msg=name)

    def test_raw_profile_high_for_static(self):
        self.assertGreater(VARIANTS["v0_raw_profile"](self.A, self.F, self.P, self.Q), 0.99)

    def test_unequal_halves_flat(self):
        P, Q = slice(0, 181), slice(181, self.T)
        for name in ("v0_raw_flat", "vc_flat_centered"):
            self.assertTrue(np.isfinite(VARIANTS[name](self.A, self.F, P, Q)), name)

    def test_zero_variance_gives_nan(self):
        Z = np.zeros((self.T, 56))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertTrue(math.isnan(VARIANTS["vb_temporal_std"](Z + 20, Z, self.P, self.Q)))

    def test_decision_variant(self):
        self.assertEqual(DECISION_VARIANT, "vb_temporal_std")
        self.assertEqual(len(VARIANTS), 9)


if __name__ == "__main__":
    unittest.main()
