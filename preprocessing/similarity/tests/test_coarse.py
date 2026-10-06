import math
import unittest

import numpy as np

from similarity.coarse import coarse_stats
from similarity.config import SIMILARITY_CONFIG
from similarity.descriptors import VARIANTS

FS = 90.9


def noise_trial(seed, dur=4.0, fs=FS):
    rng = np.random.default_rng(seed)
    pat = np.linspace(0.5, 1.5, 56)
    rng.shuffle(pat)
    T = int(round(dur * fs))
    F = rng.normal(size=(T, 56)) * pat
    return rng, pat, F


class TestCoarse(unittest.TestCase):
    def test_keys(self):
        _, _, F = noise_trial(0)
        out = coarse_stats(20 + F, F, FS, SIMILARITY_CONFIG)
        for name in VARIANTS:
            for stat in ("half", "overlap_min", "thirds_min"):
                self.assertIn(f"{name}__{stat}", out)
        for k in ("s_half", "s_overlap_min", "s_thirds_min", "s_coarse", "energy_log_ratio"):
            self.assertIn(k, out)
        self.assertEqual(out["s_coarse"], out["s_overlap_min"])
        self.assertEqual(out["s_half"], out["vb_temporal_std__half"])
        self.assertEqual(out["overlap_centers_used"], [1.5, 2.0, 2.5])

    def test_coarse_statistic_selects(self):
        _, _, F = noise_trial(0)
        for stat in ("half", "overlap_min", "thirds_min"):
            cfg = dict(SIMILARITY_CONFIG, coarse_statistic=stat)
            out = coarse_stats(20 + F, F, FS, cfg)
            self.assertEqual(out["s_coarse"], out[f"s_{stat}"])

    def test_static_noise_high(self):
        for seed in range(5):
            _, _, F = noise_trial(seed)
            out = coarse_stats(20 + F, F, FS, SIMILARITY_CONFIG)
            self.assertGreater(out["s_half"], 0.5, seed)
            self.assertLess(out["energy_log_ratio"], 0.1, seed)

    def test_burst_lowers_overlap_min(self):
        for seed in range(5):
            rng, pat, F = noise_trial(seed)
            b0, b1 = int(round(1.2 * FS)), int(round(1.8 * FS))
            F[b0:b1] += rng.normal(size=(b1 - b0, 56)) * (2.0 - pat) * 2.0
            out = coarse_stats(20 + F, F, FS, SIMILARITY_CONFIG)
            self.assertLess(out["s_overlap_min"], out["s_half"], seed)
            self.assertLess(out["s_overlap_min"], 0.2, seed)
            self.assertGreater(out["energy_log_ratio"], 0.1, seed)

    def test_short_trial_skips_centers(self):
        _, _, F = noise_trial(0, dur=3.2)
        out = coarse_stats(20 + F, F, FS, SIMILARITY_CONFIG)
        self.assertEqual(out["overlap_centers_used"], [1.5, 2.0])
        self.assertTrue(np.isfinite(out["s_overlap_min"]))

        _, _, F = noise_trial(0, dur=2.2)
        out = coarse_stats(20 + F, F, FS, SIMILARITY_CONFIG)
        self.assertEqual(out["overlap_centers_used"], [])
        self.assertTrue(math.isnan(out["s_overlap_min"]))
        self.assertTrue(math.isnan(out["s_coarse"]))
        self.assertTrue(np.isfinite(out["s_half"]))

    def test_overlap_min_is_min_over_centers(self):
        rng, pat, F = noise_trial(3)
        A = 20 + F
        out = coarse_stats(A, F, FS, SIMILARITY_CONFIG)
        h = int(round(1.5 * FS))
        vals = []
        for c in (1.5, 2.0, 2.5):
            ci = int(round(c * FS))
            P, Q = slice(max(0, ci - h), ci), slice(ci, min(ci + h, len(F)))
            vals.append(VARIANTS["vb_temporal_std"](A, F, P, Q))
        self.assertAlmostEqual(out["s_overlap_min"], min(vals), places=12)

    def test_zero_signal_nan(self):
        T = int(round(4 * FS))
        F = np.zeros((T, 56))
        out = coarse_stats(F + 20, F, FS, SIMILARITY_CONFIG)
        self.assertTrue(math.isnan(out["s_coarse"]))
        self.assertTrue(math.isnan(out["s_half"]))


if __name__ == "__main__":
    unittest.main()
