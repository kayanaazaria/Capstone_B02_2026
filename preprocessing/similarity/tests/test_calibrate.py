"""Calibration math on synthetic per-trial scores (SIMILARITY_DESIGN.md
section 11 test_calibrate). No data files needed."""
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from similarity import calibrate_threshold as cal
from similarity.config import SIMILARITY_CONFIG, data_fingerprint

CFG = dict(SIMILARITY_CONFIG)
S_STATIC = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
S_FALL = np.array([-0.5, -0.2, 0.0, 0.2])


def loo_dict(**rates):
    """{method: {"tpr", "fpr"}} from method=(tpr, fpr) keyword pairs."""
    return {m: {"tpr": t, "fpr": f} for m, (t, f) in rates.items()}


class TestCandidates(unittest.TestCase):
    def test_hand_computed_candidates(self):
        c = cal.threshold_candidates(S_STATIC, S_FALL, CFG)
        self.assertEqual(c["fixed"], 0.7)
        # percentile 5, linear: index 0.05 * 4 = 0.2 -> 0.1 + 0.2 * 0.2
        self.assertAlmostEqual(c["static_p5"], 0.14, places=12)
        # mean 0.5, std(ddof=1) sqrt(0.1)
        self.assertAlmostEqual(c["static_mean_k_std"], 0.5 - 2.0 * math.sqrt(0.1), places=12)
        # J max 0.8 at the cut between 0.2 (fall) and 0.3 (static)
        self.assertAlmostEqual(c["youden"], 0.25, places=12)

    def test_youden_is_midpoint_not_observed(self):
        T = cal.youden_midpoint(S_STATIC, S_FALL)
        self.assertNotIn(T, set(np.r_[S_STATIC, S_FALL].tolist()))
        rng = np.random.default_rng(3)
        for _ in range(20):
            a, b = rng.normal(0.5, 0.2, 10), rng.normal(0.0, 0.3, 40)
            T = cal.youden_midpoint(a, b)
            self.assertFalse(np.any(np.isclose(np.r_[a, b], T, rtol=0, atol=0)))

    def test_youden_ties_pick_lowest(self):
        # cuts -0.5 (J 0.5), 0.25 (J 0), 0.75 (J 0.5) -> lowest of the tied maxima
        self.assertAlmostEqual(cal.youden_midpoint([0.0, 1.0], [-1.0, 0.5]), -0.5)

    def test_youden_rates_equal_j_maximizing_pair(self):
        T = cal.youden_midpoint(S_STATIC, S_FALL)
        tpr, fpr = cal.rates(T, S_STATIC, S_FALL)
        self.assertEqual((tpr, fpr), (1.0, 0.2))
        s_all = np.unique(np.r_[S_STATIC, S_FALL])
        cuts = (s_all[:-1] + s_all[1:]) / 2
        J = [cal.rates(c, S_STATIC, S_FALL)[0] - cal.rates(c, S_STATIC, S_FALL)[1]
             for c in cuts]
        self.assertAlmostEqual(tpr - fpr, max(J))

    def test_youden_degenerate_is_nan(self):
        self.assertTrue(math.isnan(cal.youden_midpoint([0.3, 0.3], [0.3])))
        self.assertTrue(math.isnan(cal.youden_midpoint([0.3], [])))

    def test_nan_scores_dropped(self):
        c1 = cal.threshold_candidates(np.r_[S_STATIC, np.nan], np.r_[S_FALL, np.nan], CFG)
        c2 = cal.threshold_candidates(S_STATIC, S_FALL, CFG)
        self.assertEqual(c1, c2)

    def test_score_equal_to_T_is_not_changed(self):
        self.assertEqual(cal.rates(0.3, [0.3], [0.3]), (0.0, 0.0))
        self.assertFalse(bool(cal.below(np.array([0.3]), 0.3)[0]))
        self.assertTrue(bool(cal.below(np.array([0.2999]), 0.3)[0]))

    def test_nan_threshold_rates(self):
        tpr, fpr = cal.rates(float("nan"), S_STATIC, S_FALL)
        self.assertTrue(math.isnan(tpr) and math.isnan(fpr))
        self.assertFalse(cal.below(np.array([-1.0]), float("nan"))[0])


class TestLOO(unittest.TestCase):
    def test_loo_thresholds_change_only_where_expected(self):
        full = cal.threshold_candidates(S_STATIC, S_FALL, CFG)
        loo = cal.loo_thresholds(S_STATIC, S_FALL, CFG)
        self.assertEqual(len(loo["static"]), S_STATIC.size)
        self.assertEqual(len(loo["fall"]), S_FALL.size)
        for c in loo["static"] + loo["fall"]:
            self.assertEqual(c["fixed"], full["fixed"])
        for c in loo["fall"]:
            self.assertEqual(c["static_p5"], full["static_p5"])
            self.assertEqual(c["static_mean_k_std"], full["static_mean_k_std"])
        for c in loo["static"]:
            self.assertNotEqual(c["static_p5"], full["static_p5"])
            self.assertNotEqual(c["static_mean_k_std"], full["static_mean_k_std"])

    def test_loo_rates_fixed_equals_in_sample(self):
        loo = cal.loo_rates(S_STATIC, S_FALL, CFG)
        tpr, fpr = cal.rates(0.7, S_STATIC, S_FALL)
        self.assertEqual(loo["fixed"], {"tpr": tpr, "fpr": fpr})

    def test_loo_rates_hand_computed_static_p5(self):
        # held-out static 0.1: p5 of [.3,.5,.7,.9] = 0.33 -> 0.1 < 0.33 -> FP
        # other held-out statics: p5 <= 0.13 -> not below; falls all < 0.14
        loo = cal.loo_rates(S_STATIC, S_FALL, CFG)
        self.assertAlmostEqual(loo["static_p5"]["fpr"], 0.2)
        self.assertAlmostEqual(loo["static_p5"]["tpr"], 0.75)


class TestRecommendation(unittest.TestCase):
    CANDS = {"fixed": 0.7, "static_p5": 0.1, "youden": 0.05, "static_mean_k_std": -0.1}

    def test_highest_loo_tpr_among_eligible(self):
        loo = loo_dict(fixed=(1.0, 0.8), static_p5=(0.7, 0.1), youden=(0.8, 0.0),
                       static_mean_k_std=(0.6, 0.0))
        rec = cal.recommend(self.CANDS, loo, CFG)
        self.assertEqual(rec, {"method": "youden", "T": 0.05, "weak": False})

    def test_tie_order(self):
        loo = loo_dict(fixed=(0.8, 0.0), static_p5=(0.8, 0.1), youden=(0.8, 0.0),
                       static_mean_k_std=(0.8, 0.0))
        self.assertEqual(cal.recommend(self.CANDS, loo, CFG)["method"], "static_p5")
        loo["static_p5"]["fpr"] = 0.5
        self.assertEqual(cal.recommend(self.CANDS, loo, CFG)["method"], "static_mean_k_std")
        loo["static_mean_k_std"]["fpr"] = 0.5
        self.assertEqual(cal.recommend(self.CANDS, loo, CFG)["method"], "youden")
        loo["youden"]["fpr"] = 0.5
        self.assertEqual(cal.recommend(self.CANDS, loo, CFG)["method"], "fixed")

    def test_fpr_limit_inclusive(self):
        loo = loo_dict(fixed=(1.0, 0.8), static_p5=(0.9, 0.1), youden=(0.5, 0.0),
                       static_mean_k_std=(0.4, 0.0))
        self.assertEqual(cal.recommend(self.CANDS, loo, CFG)["method"], "static_p5")

    def test_weak_when_none_eligible(self):
        loo = loo_dict(fixed=(1.0, 0.8), static_p5=(0.9, 0.3), youden=(0.8, 0.2),
                       static_mean_k_std=(0.7, 0.2))
        rec = cal.recommend(self.CANDS, loo, CFG)
        self.assertTrue(rec["weak"])
        # lowest LOO FPR (0.2) tied between youden and mean-k-std: higher TPR wins
        self.assertEqual(rec["method"], "youden")

    def test_nan_youden_never_recommended(self):
        cands = dict(self.CANDS, youden=float("nan"))
        loo = loo_dict(fixed=(1.0, 0.8), static_p5=(0.5, 0.1), youden=(1.0, 0.0),
                       static_mean_k_std=(0.4, 0.0))
        self.assertEqual(cal.recommend(cands, loo, CFG)["method"], "static_p5")

    def test_supports_0_7(self):
        rec = {"method": "static_p5", "T": 0.1, "weak": False}
        ok = loo_dict(fixed=(0.86, 0.1), static_p5=(0.9, 0.1), youden=(0.8, 0.0),
                      static_mean_k_std=(0.6, 0.0))
        self.assertTrue(cal.supports_fixed(ok, rec, CFG))
        high_fpr = loo_dict(fixed=(1.0, 0.8), static_p5=(0.9, 0.1), youden=(0.8, 0.0),
                            static_mean_k_std=(0.6, 0.0))
        self.assertFalse(cal.supports_fixed(high_fpr, rec, CFG))
        low_tpr = loo_dict(fixed=(0.8, 0.0), static_p5=(0.9, 0.1), youden=(0.8, 0.0),
                           static_mean_k_std=(0.6, 0.0))
        self.assertFalse(cal.supports_fixed(low_tpr, rec, CFG))
        rec_fixed = {"method": "fixed", "T": 0.7, "weak": False}
        self.assertTrue(cal.supports_fixed(ok, rec_fixed, CFG))


class TestFineAndStatus(unittest.TestCase):
    def test_T_fine_uses_per_trial_minima(self):
        arrays = [np.array([0.5, -0.3, 0.2]), np.array([0.4, 0.1, 0.3])]
        T_fine, sefd = cal.fine_thresholds(arrays, [0.2, 0.5, 1.0], CFG)
        self.assertAlmostEqual(T_fine, -0.3 + 0.05 * 0.4)       # minima [-0.3, 0.1]
        pooled = float(np.percentile(np.concatenate(arrays), 5.0))
        self.assertNotAlmostEqual(T_fine, pooled)
        self.assertAlmostEqual(sefd, 0.9)                        # p90 of [0.2, 0.5, 1.0]

    def test_T_fine_ignores_nan(self):
        arrays = [np.array([np.nan, -0.3]), np.array([np.nan, np.nan]), np.array([0.1])]
        T_fine, _ = cal.fine_thresholds(arrays, [0.5], CFG)
        self.assertAlmostEqual(T_fine, -0.3 + 0.05 * 0.4)

    def test_predicted_status_counts_and_warn(self):
        outcomes = [("fall_forward", "OK", False), ("fall_forward", "REVIEW_NO_EVENT", True),
                    ("fall_sitting", "PARTIAL_FINE_ONLY", False),
                    ("fall_sitting", "REVIEW_NO_FALL_WINDOW", True)]
        buf = io.StringIO()
        with redirect_stdout(buf):
            psc = cal.predicted_status_counts(outcomes, CFG)
        self.assertIn("[WARN] 2/4 fall trials would be excluded (> max_fall_exclusion_frac)",
                      buf.getvalue())
        self.assertAlmostEqual(psc["excluded_frac"], 0.5)
        self.assertEqual(set(psc), {"fall_forward", "fall_sitting", "excluded_frac"})
        self.assertEqual(list(psc["fall_forward"]), list(cal.FALL_STATUS_KEYS))
        self.assertEqual(psc["fall_forward"]["OK"], 1)
        self.assertEqual(psc["fall_sitting"]["REVIEW_NO_FALL_WINDOW"], 1)

    def test_predicted_status_counts_no_warn_below_limit(self):
        outcomes = [("fall_forward", "OK", False)] * 7 + [("fall_forward", "REVIEW_NO_EVENT", True)]
        buf = io.StringIO()
        with redirect_stdout(buf):
            psc = cal.predicted_status_counts(outcomes, CFG)
        self.assertAlmostEqual(psc["excluded_frac"], 0.125)
        self.assertNotIn("[WARN]", buf.getvalue())

    def test_predicted_outcome_row12_and_policies(self):
        st, fl, exc = cal.predicted_outcome(
            "fall_forward", "PARTIAL_FINE_ONLY", ["RESCUE_ENERGY"],
            ["ambiguous", "postfall"], CFG)
        self.assertEqual((st, fl, exc), ("REVIEW_NO_FALL_WINDOW", [], True))
        st, fl, exc = cal.predicted_outcome("fall_forward", "OK", [], ["fall"], CFG)
        self.assertEqual((st, exc), ("OK", False))
        st, _, exc = cal.predicted_outcome("fall_forward", "PARTIAL_COARSE_ONLY", [],
                                           ["fall"], dict(CFG, partial_policy="review"))
        self.assertEqual((st, exc), ("PARTIAL_COARSE_ONLY", True))
        _, _, exc = cal.predicted_outcome("fall_forward", "REVIEW_NO_EVENT", [], None,
                                          dict(CFG, fall_review_policy="keep_all_as_fall"))
        self.assertFalse(exc)
        _, _, exc = cal.predicted_outcome("static", "STATIC_FLAGGED", ["ENERGY_EVENT"], None,
                                          dict(CFG, static_flag_policy="exclude"))
        self.assertTrue(exc)
        self.assertFalse(cal.predicted_outcome("walk", "ADL_REPORT_ONLY", [], None, CFG)[2])


class TestFingerprintAndAUC(unittest.TestCase):
    def test_data_fingerprint(self):
        keys = ["static/a.csv", "fall_forward/b.csv", "walk/c.csv"]
        fp = data_fingerprint(keys, [])
        self.assertEqual(fp, data_fingerprint(list(reversed(keys)), []))
        self.assertEqual(len(fp), 12)
        self.assertNotEqual(fp, data_fingerprint(keys + ["walk/d.csv"], []))
        self.assertNotEqual(fp, data_fingerprint(keys[:2], []))
        self.assertNotEqual(fp, data_fingerprint(keys, ["walk"]))
        self.assertEqual(data_fingerprint(keys, ["walk", "bend"]),
                         data_fingerprint(keys, ["bend", "walk"]))

    def test_bootstrap_auc(self):
        auc, lo, hi = cal.bootstrap_auc([0.5, 0.6, 0.7], [-0.1, 0.0, 0.1], 200, 42)
        self.assertEqual((auc, lo, hi), (1.0, 1.0, 1.0))
        rng = np.random.default_rng(0)
        neg, pos = rng.normal(0.5, 0.2, 10), rng.normal(0.1, 0.3, 40)
        r1 = cal.bootstrap_auc(neg, pos, 300, 42)
        r2 = cal.bootstrap_auc(neg, pos, 300, 42)
        self.assertEqual(r1, r2)
        self.assertTrue(r1[1] <= r1[0] <= r1[2])
        # sign=+1 for "higher is more fall-like" scores
        self.assertEqual(cal.bootstrap_auc([0.0, 0.1], [0.5, 0.6], 50, 1, sign=1.0)[0], 1.0)

    def test_summarize(self):
        s = cal.summarize([1.0, 2.0, 3.0, np.nan])
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["median"], 2.0)
        self.assertAlmostEqual(s["std"], 1.0)
        self.assertEqual(cal.summarize([])["n"], 0)


class TestCLIValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for c in ("static", "fall_forward", "walk"):
            (self.root / c).mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_exclude_classes_rules(self):
        cal.check_exclude_classes(self.root, ["fall_forward", "walk"])   # option (a)
        with self.assertRaises(ValueError):
            cal.check_exclude_classes(self.root, ["static"])
        with self.assertRaises(ValueError):
            cal.check_exclude_classes(self.root, ["nope"])

    def test_cli_rejects_static_exclusion(self):
        with redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                cal.main(["--data", str(self.root), "--out", str(self.root / "o"),
                          "--exclude-classes", "static"])
        self.assertNotEqual(cm.exception.code, 0)

    def test_not_enough_trials_is_fatal(self):
        def fake_trial(i, activity, s):
            return {"trial_id": i, "file": f"{activity}_{i}.csv", "activity": activity,
                    "meta": {"status": "OK", "fs": 90.9}, "n_windows": 11,
                    "coarse": {"s_coarse": s, f"vb_temporal_std__{CFG['coarse_statistic']}": s},
                    "curves": None}
        trials = ([fake_trial(i, "static", 0.5) for i in range(2)]
                  + [fake_trial(10 + i, "fall_forward", 0.0) for i in range(5)])
        buf = io.StringIO()
        with mock.patch.object(cal, "load_trials", return_value=trials), \
                mock.patch.object(cal, "analyze_trial", lambda tr, cfg: None), \
                redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                cal.main(["--data", str(self.root), "--out", str(self.root / "o")])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("[ERROR] not enough trials to calibrate", buf.getvalue())
        self.assertFalse((self.root / "o").exists())


if __name__ == "__main__":
    unittest.main()
