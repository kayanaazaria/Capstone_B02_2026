import math
import unittest

import numpy as np

from similarity.config import SIMILARITY_CONFIG
from similarity.localize import fine_curves, localize_event

FS = 90.9
CFG = SIMILARITY_CONFIG
T_FINE = -0.25


def burst_trial(bursts, seed=0, dur=4.0, fs=FS):
    """White noise (fixed per-subcarrier std pattern) plus bursts given as
    (t0, t1, std) with a different subcarrier pattern."""
    rng = np.random.default_rng(seed)
    pat = np.linspace(0.5, 1.5, 56)
    rng.shuffle(pat)
    T = int(round(dur * fs))
    F = rng.normal(size=(T, 56)) * pat
    for t0, t1, amp in bursts:
        b0, b1 = int(round(t0 * fs)), int(round(t1 * fs))
        F[b0:b1] += rng.normal(size=(b1 - b0, 56)) * (2.0 - pat) * amp
    return F


def synthetic_curves(t, r_E, s_ref=None, T_sec=4.0, fs=FS):
    t = np.asarray(t, dtype=float)
    r_E = np.asarray(r_E, dtype=float)
    s_ref = np.zeros_like(t) if s_ref is None else np.asarray(s_ref, dtype=float)
    return {"t": t, "r_E": r_E, "s_ref": s_ref, "s_adj": np.full_like(t, np.nan),
            "V_base": 1.0, "V_tail": 1.0, "T": int(round(T_sec * fs)), "fs": fs,
            "flags": []}


class TestFineCurves(unittest.TestCase):
    def test_centers_non_integer_fs(self):
        fs = 89.4
        F = burst_trial([], dur=4.0, fs=fs)
        c = fine_curves(F, fs, CFG)
        n_w, n_h = round(0.4 * fs), round(0.1 * fs)
        starts = np.arange(0, len(F) - n_w + 1, n_h)
        np.testing.assert_array_equal(c["starts"], starts)
        np.testing.assert_allclose(c["t"], (starts + n_w / 2) / fs)
        self.assertEqual(len(c["r_E"]), len(starts))
        self.assertEqual(len(c["s_ref"]), len(starts))
        self.assertTrue(np.isnan(c["s_adj"][0]))
        self.assertTrue(np.all(np.isfinite(c["s_adj"][n_w // n_h:])))

    def test_step_offset_does_not_raise_r_E(self):
        # EMA-artifact guard: a constant offset without fluctuation adds no variance
        F = burst_trial([])
        step = int(round(2.0 * FS))
        F[step:] += 10.0
        c = fine_curves(F, FS, CFG)
        n_w = round(0.4 * FS)
        after = c["starts"] >= step
        self.assertTrue(after.any())
        self.assertLess(np.max(np.abs(c["r_E"][after])), 0.1)
        # a sum-of-squares energy would have flagged it
        b = F[round(0.1 * FS):round(0.6 * FS)]
        e_after = np.mean(F[step:step + n_w] ** 2) / np.mean(b ** 2)
        self.assertGreater(np.log10(e_after), 1.0)

    def test_baseline_zero(self):
        F = burst_trial([])
        F[:round(0.6 * FS)] = 0.0
        c = fine_curves(F, FS, CFG)
        self.assertIn("BASELINE_ZERO", c["flags"])
        self.assertTrue(np.all(np.isfinite(c["r_E"])))


class TestLocalize(unittest.TestCase):
    def test_burst_localized(self):
        for seed in range(5):
            F = burst_trial([(1.0, 1.8, 2.0)], seed=seed)
            loc = localize_event(fine_curves(F, FS, CFG), CFG, T_FINE)
            self.assertTrue(loc["segment_found"], seed)
            self.assertLess(abs(loc["onset"] - 1.0), 0.3 + 1e-9, seed)
            self.assertLess(abs(loc["offset"] - 1.8), 0.3 + 1e-9, seed)
            self.assertTrue(1.0 <= loc["peak"] <= 1.8, seed)
            self.assertTrue(loc["onset"] <= loc["peak"] <= loc["offset"], seed)
            self.assertGreaterEqual(loc["r_peak"], CFG["energy_floor_dex"])
            self.assertTrue(loc["sim_confirmed"], seed)
            self.assertLess(loc["s_ref_min"], T_FINE)
            self.assertTrue(np.isfinite(loc["onset_sim"]))
            self.assertNotIn("OFFSET_CAPPED", loc["flags"])
            self.assertNotIn("ONSET_AT_SEARCH_START", loc["flags"])

    def test_pure_noise_no_segment(self):
        for seed in range(5):
            loc = localize_event(fine_curves(burst_trial([], seed=seed), FS, CFG), CFG, T_FINE)
            self.assertFalse(loc["segment_found"], seed)
            self.assertFalse(loc["sim_confirmed"])
            self.assertTrue(math.isnan(loc["onset"]))
            self.assertTrue(math.isnan(loc["offset"]))
            self.assertTrue(math.isnan(loc["s_ref_min"]))
            self.assertTrue(np.isfinite(loc["r_peak"]))
            self.assertTrue(np.isfinite(loc["peak"]))
            self.assertTrue(np.isfinite(loc["s_ref_min_search"]))
            for f in ("ONSET_AT_SEARCH_START", "OFFSET_CAPPED"):
                self.assertNotIn(f, loc["flags"])

    def test_onset_at_search_start(self):
        F = burst_trial([(0.62, 1.4, 2.0)])
        loc = localize_event(fine_curves(F, FS, CFG), CFG, T_FINE)
        self.assertTrue(loc["segment_found"])
        self.assertIn("ONSET_AT_SEARCH_START", loc["flags"])
        self.assertEqual(loc["onset"], CFG["baseline_end_sec"])

    def test_baseline_contaminated(self):
        F = burst_trial([(0.15, 0.55, 2.0)])
        c = fine_curves(F, FS, CFG)
        self.assertIn("BASELINE_CONTAMINATED", c["flags"])
        loc = localize_event(c, CFG, T_FINE)
        self.assertIn("BASELINE_CONTAMINATED", loc["flags"])
        clean = fine_curves(burst_trial([]), FS, CFG)
        self.assertNotIn("BASELINE_CONTAMINATED", clean["flags"])

    def test_long_burst_capped(self):
        F = burst_trial([(1.0, 3.5, 2.0)])
        loc = localize_event(fine_curves(F, FS, CFG), CFG, T_FINE)
        self.assertIn("OFFSET_CAPPED", loc["flags"])
        self.assertLessEqual(loc["offset"] - loc["onset"], CFG["max_fall_duration_sec"] + 1e-9)
        self.assertTrue(loc["onset"] <= loc["peak"] <= loc["offset"])

    def test_cap_keeps_late_peak(self):
        # peak more than 1.5 s after the energy onset
        F = burst_trial([(1.0, 3.5, 2.0), (2.8, 3.0, 4.0)])
        c = fine_curves(F, FS, CFG)
        loc = localize_event(c, CFG, T_FINE)
        self.assertIn("OFFSET_CAPPED", loc["flags"])
        self.assertTrue(2.6 <= loc["peak"] <= 3.2)
        self.assertTrue(loc["onset"] <= loc["peak"] <= loc["offset"])
        self.assertLessEqual(loc["offset"] - loc["onset"], CFG["max_fall_duration_sec"] + 1e-9)
        # raw onset (before the cap) is more than 1.5 s before the peak
        level_on = max(CFG["energy_floor_dex"], CFG["onset_frac"] * loc["r_peak"])
        i_star = int(np.argmin(np.abs(c["t"] - loc["peak"])))
        j = i_star
        while j - 1 >= 0 and c["r_E"][j - 1] >= level_on:
            j -= 1
        self.assertGreater(loc["peak"] - c["t"][j], 1.5)

    def test_cap_math_synthetic(self):
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.where((t >= 0.8) & (t <= 3.0), 1.0, 0.0)
        r[np.argmin(np.abs(t - 2.8))] = 2.0
        loc = localize_event(synthetic_curves(t, r), CFG, T_FINE)
        self.assertIn("OFFSET_CAPPED", loc["flags"])
        self.assertAlmostEqual(loc["peak"], 2.8)
        self.assertAlmostEqual(loc["onset"], 2.8 - 0.75)       # max(0.8, 2.05)
        self.assertAlmostEqual(loc["offset"], 3.0)             # min(3.0, 3.55)

    def test_peak_only_in_search_region(self):
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.zeros_like(t)
        r[np.argmin(np.abs(t - 0.3))] = 5.0    # before 0.6 s: ignored
        r[np.argmin(np.abs(t - 1.5))] = 1.0
        loc = localize_event(synthetic_curves(t, r), CFG, T_FINE)
        self.assertAlmostEqual(loc["peak"], 1.5)
        self.assertAlmostEqual(loc["r_peak"], 1.0)

    def test_short_segment_expansion_keeps_span(self):
        # NIT 4: off-center short segment [1.0, 1.1], peak at 1.1
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.zeros_like(t)
        r[np.argmin(np.abs(t - 1.0))] = 0.8
        r[np.argmin(np.abs(t - 1.1))] = 1.0
        loc = localize_event(synthetic_curves(t, r), CFG, T_FINE)
        self.assertTrue(loc["segment_found"])
        self.assertAlmostEqual(loc["peak"], 1.1)
        self.assertAlmostEqual(loc["onset"], 0.95)    # min(1.0, 1.1 - 0.15)
        self.assertAlmostEqual(loc["offset"], 1.25)   # max(1.1, 1.1 + 0.15)
        self.assertLessEqual(loc["onset"], 1.0)
        self.assertGreaterEqual(loc["offset"], 1.1)

    def test_short_segment_clipped_to_trial(self):
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.zeros_like(t)
        r[-1] = 1.0                                  # peak at the last center 3.7
        loc = localize_event(synthetic_curves(t, r, T_sec=3.75), CFG, T_FINE)
        self.assertAlmostEqual(loc["offset"], round(3.75 * FS) / FS)
        self.assertAlmostEqual(loc["onset"], 3.7 - 0.15)

    def test_offset_hold_at_curve_end(self):
        # NIT 5: drop below level_off within the last 2 hops -> held
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.zeros_like(t)
        r[(t >= 2.9) & (t <= 3.5)] = 1.0
        r[np.argmin(np.abs(t - 3.0))] = 1.2
        loc = localize_event(synthetic_curves(t, r), CFG, T_FINE)
        self.assertAlmostEqual(loc["offset"], 3.5)   # t_{j-1}, j = 3.6 (2 hops to the end)

    def test_offset_never_low_is_last_center(self):
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.where(t >= 2.9, 1.0, 0.0)
        loc = localize_event(synthetic_curves(t, r), CFG, T_FINE)
        self.assertAlmostEqual(loc["offset"], t[-1])

    def test_offset_short_dip_ignored(self):
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.zeros_like(t)
        r[(t >= 1.0) & (t <= 1.8)] = 1.0
        r[np.argmin(np.abs(t - 1.3))] = 0.0          # 1-hop dip < offset_hold
        r[np.argmin(np.abs(t - 1.2))] = 1.5
        loc = localize_event(synthetic_curves(t, r), CFG, T_FINE)
        self.assertAlmostEqual(loc["offset"], 1.8)
        self.assertAlmostEqual(loc["onset"], 1.0)

    def test_sim_confirmation_strict(self):
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.where((t >= 1.0) & (t <= 1.6), 1.0, 0.0)
        s = np.where((t >= 1.0) & (t <= 1.6), T_FINE, 0.5)   # equal to T_fine: not below
        loc = localize_event(synthetic_curves(t, r, s), CFG, T_FINE)
        self.assertFalse(loc["sim_confirmed"])
        self.assertTrue(math.isnan(loc["onset_sim"]))
        s[np.argmin(np.abs(t - 1.2))] = T_FINE - 0.01
        loc = localize_event(synthetic_curves(t, r, s), CFG, T_FINE)
        self.assertTrue(loc["sim_confirmed"])
        self.assertAlmostEqual(loc["onset_sim"], 1.2)

    def test_all_nan_s_ref(self):
        t = np.round(np.arange(0.2, 3.8, 0.1), 10)
        r = np.where((t >= 1.0) & (t <= 1.6), 1.0, 0.0)
        loc = localize_event(synthetic_curves(t, r, np.full_like(t, np.nan)), CFG, T_FINE)
        self.assertIn("NAN_SIM", loc["flags"])
        self.assertTrue(loc["segment_found"])
        self.assertFalse(loc["sim_confirmed"])

    def test_zero_signal(self):
        F = np.zeros((int(round(4 * FS)), 56))
        loc = localize_event(fine_curves(F, FS, CFG), CFG, T_FINE)
        self.assertIn("BASELINE_ZERO", loc["flags"])
        self.assertIn("NAN_SIM", loc["flags"])
        self.assertFalse(loc["segment_found"])


if __name__ == "__main__":
    unittest.main()
