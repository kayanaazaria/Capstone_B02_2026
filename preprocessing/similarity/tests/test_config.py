import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from similarity.config import (
    ALLOWED_VALUES, FLAGS, HASH_KEYS, ROLES, SIMILARITY_CONFIG, STATUSES, THR_KEYS,
    THRESHOLDS_PATH, V1_CONSTANT_KEYS, V1_EQUIVALENT, config_hash, data_fingerprint,
    validate_config,
)
from similarity.relabel import load_thresholds

V1 = {"DC_EMA_TAU_SEC": 3.0, "BUTTER_ORDER": 4, "BUTTER_CUTOFF": 20.0,
      "WINDOW_SEC": 1.5, "STRIDE_SEC": 0.25}


def cfg(**over):
    c = dict(SIMILARITY_CONFIG)
    c["coarse_overlap_centers_sec"] = list(c["coarse_overlap_centers_sec"])
    c.update(over)
    return c


class TestConstants(unittest.TestCase):
    def test_hash_keys(self):
        self.assertEqual(len(HASH_KEYS), 20)
        self.assertEqual(len(set(HASH_KEYS)), 20)
        sim_keys = [k for k in HASH_KEYS if k not in V1_CONSTANT_KEYS]
        self.assertEqual(len(sim_keys), 15)
        for k in sim_keys:
            self.assertIn(k, SIMILARITY_CONFIG)
        for k in ("energy_floor_dex", "threshold_method", "bootstrap_n", "random_seed",
                  "plot_localization", "max_fall_exclusion_frac", "prefall_policy"):
            self.assertNotIn(k, HASH_KEYS)

    def test_closed_sets(self):
        self.assertEqual(len(STATUSES), 16)
        self.assertEqual(len(FLAGS), 9)
        self.assertEqual(ROLES, ("fall", "prefall", "postfall", "ambiguous", "full"))
        self.assertEqual(THR_KEYS, ("T_coarse", "threshold_method", "T_fine",
                                    "static_energy_flag_dex", "config_hash",
                                    "data_fingerprint", "exclude_classes"))

    def test_thresholds_path(self):
        self.assertTrue(THRESHOLDS_PATH.is_absolute())
        self.assertEqual(THRESHOLDS_PATH.parts[-3:],
                         ("similarity_results", "calibration", "thresholds.json"))
        self.assertEqual(THRESHOLDS_PATH.parents[2].name, "preprocessing")


class TestValidateConfig(unittest.TestCase):
    def test_default_valid(self):
        validate_config(cfg(), V1)

    def test_v1_equivalent_valid_and_hash_unchanged(self):
        eq = cfg(**V1_EQUIVALENT)
        validate_config(eq, V1)
        self.assertEqual(config_hash(eq, V1), config_hash(cfg(), V1))
        for k, v in V1_EQUIVALENT.items():
            self.assertIn(v, ALLOWED_VALUES[k])

    def test_missing_key_raises(self):
        for key in SIMILARITY_CONFIG:
            c = cfg()
            del c[key]
            with self.assertRaises(ValueError, msg=key) as cm:
                validate_config(c, V1)
            self.assertIn(key, str(cm.exception))

    def test_missing_v1_constant_raises(self):
        v1 = dict(V1)
        del v1["WINDOW_SEC"]
        with self.assertRaises(ValueError):
            validate_config(cfg(), v1)

    def test_invalid_values_raise(self):
        bad = [
            ("version", ""),
            ("descriptor", "raw"),
            ("coarse_statistic", "median"),
            ("coarse_overlap_centers_sec", []),
            ("coarse_overlap_centers_sec", [1.5, -1.0]),
            ("coarse_overlap_half_sec", 0.0),
            ("coarse_min_segment_sec", -1.0),
            ("threshold_method", "best"),
            ("fixed_threshold", 1.5),
            ("fixed_threshold", float("nan")),
            ("static_percentile", 0.0),
            ("static_percentile", 100.0),
            ("fine_sim_percentile", -5.0),
            ("static_energy_flag_percentile", 120.0),
            ("static_k_std", -1.0),
            ("max_static_fpr", 1.5),
            ("bootstrap_n", 0),
            ("bootstrap_n", 2.5),
            ("random_seed", "x"),
            ("sub_window_sec", 0.0),
            ("sub_hop_sec", 0.5),               # > sub_window_sec
            ("sub_hop_sec", -0.1),
            ("baseline_start_sec", 0.0),
            ("baseline_start_sec", 0.7),        # >= baseline_end_sec
            ("baseline_end_sec", 1.2),          # > 1.0
            ("energy_floor_dex", -0.1),
            ("onset_frac", 0.0),
            ("offset_frac", 1.1),
            ("offset_hold_sec", 0.0),
            ("min_fall_duration_sec", 0.0),
            ("min_fall_duration_sec", 1.6),     # > max_fall_duration_sec
            ("max_fall_duration_sec", 1.6),     # > WINDOW_SEC
            ("min_trial_sec", 0.0),
            ("fall_min_coverage", 0.0),
            ("fall_min_coverage", 1.2),
            ("fall_require_peak", 1),
            ("nonfall_max_overlap_sec", -0.1),
            ("prefall_policy", "keep"),
            ("prefall_label", ""),
            ("prefall_label", "fall_pre"),
            ("postfall_policy", "exclude"),
            ("postfall_label", "fallen"),
            ("postfall_label", "Fall_lying"),
            ("ambiguous_policy", "relabel"),
            ("fall_review_policy", "drop"),
            ("partial_policy", "exclude"),
            ("static_flag_policy", "drop"),
            ("plot_localization", "some"),
            ("max_fall_exclusion_frac", 1.5),
            ("max_fall_exclusion_frac", -0.1),
        ]
        for key, val in bad:
            with self.assertRaises(ValueError, msg=f"{key}={val!r}") as cm:
                validate_config(cfg(**{key: val}), V1)
            self.assertIn(key, str(cm.exception))

    def test_max_fall_vs_window_sec(self):
        validate_config(cfg(max_fall_duration_sec=1.5), V1)
        with self.assertRaises(ValueError):
            validate_config(cfg(), dict(V1, WINDOW_SEC=1.0))

    def test_fall_labels_raise(self):
        for key in ("prefall_label", "postfall_label"):
            with self.assertRaises(ValueError):
                validate_config(cfg(**{key: "fall_x"}), V1)


class TestHashes(unittest.TestCase):
    def test_hash_format(self):
        h = config_hash(cfg(), V1)
        self.assertEqual(len(h), 12)
        int(h, 16)

    def test_hash_key_changes_hash(self):
        base = config_hash(cfg(), V1)
        self.assertNotEqual(config_hash(cfg(sub_window_sec=0.5), V1), base)
        self.assertNotEqual(config_hash(cfg(coarse_statistic="half"), V1), base)
        self.assertNotEqual(config_hash(cfg(), dict(V1, BUTTER_CUTOFF=15.0)), base)

    def test_policy_key_does_not_change_hash(self):
        base = config_hash(cfg(), V1)
        for key, val in [("prefall_policy", "relabel"), ("energy_floor_dex", 0.5),
                         ("threshold_method", "fixed"), ("bootstrap_n", 10),
                         ("max_fall_exclusion_frac", 0.5), ("fall_min_coverage", 0.5)]:
            self.assertEqual(config_hash(cfg(**{key: val}), V1), base, key)

    def test_tuple_and_list_hash_equal(self):
        self.assertEqual(config_hash(cfg(coarse_overlap_centers_sec=(1.5, 2.0, 2.5)), V1),
                         config_hash(cfg(), V1))

    def test_data_fingerprint(self):
        a = data_fingerprint(["static/a.csv", "fall_forward/b.csv"], [])
        b = data_fingerprint(["fall_forward/b.csv", "static/a.csv"], [])
        self.assertEqual(a, b)
        self.assertEqual(len(a), 12)
        self.assertNotEqual(a, data_fingerprint(["static/a.csv"], []))
        self.assertNotEqual(a, data_fingerprint(["static/a.csv", "fall_forward/b.csv"],
                                                ["walk"]))
        self.assertEqual(data_fingerprint(["x/1.csv"], ["walk", "bend"]),
                         data_fingerprint(["x/1.csv"], ["bend", "walk"]))


class TestLoadThresholds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "thresholds.json"

    def tearDown(self):
        self.tmp.cleanup()

    def doc(self, c=None, **over):
        c = c or cfg()
        d = {
            "version": "sim_v1",
            "config_hash": config_hash(c, V1),
            "descriptor": "temporal_std",
            "coarse_statistic": c["coarse_statistic"],
            "candidates": {"fixed": 0.7, "static_p5": 0.089, "youden": 0.032,
                           "static_mean_k_std": -0.116},
            "loo": {},
            "recommended": {"method": "static_p5", "T": 0.089},
            "weak": False,
            "supports_0_7": False,
            "T_fine": -0.25,
            "static_energy_flag_dex": 0.9,
            "counts": {"static": 10, "fall": 40, "adl": 60, "nan": 0},
            "predicted_status_counts": {},
            "data_fingerprint": "abcdef012345",
            "exclude_classes": [],
            "caveats": [],
        }
        d.update(over)
        return d

    def write(self, d):
        with open(self.path, "w", encoding="utf-8") as f:
            if isinstance(d, str):
                f.write(d)
            else:
                json.dump(d, f)

    def load(self, c=None):
        buf = io.StringIO()
        with redirect_stdout(buf):
            thr = load_thresholds(self.path, c or cfg(), V1)
        return thr, buf.getvalue()

    def test_valid_auto(self):
        self.write(self.doc())
        thr, out = self.load()
        self.assertEqual(tuple(thr), THR_KEYS)
        self.assertAlmostEqual(thr["T_coarse"], 0.089)
        self.assertEqual(thr["threshold_method"], "auto")
        self.assertAlmostEqual(thr["T_fine"], -0.25)
        self.assertAlmostEqual(thr["static_energy_flag_dex"], 0.9)
        self.assertEqual(thr["data_fingerprint"], "abcdef012345")
        self.assertEqual(thr["exclude_classes"], [])
        self.assertEqual(out, "")

    def test_t_coarse_fixed(self):
        c = cfg(threshold_method="fixed")
        self.write(self.doc(c))
        thr, _ = self.load(c)
        self.assertEqual(thr["T_coarse"], 0.7)
        c = cfg(threshold_method="fixed", fixed_threshold=0.5)
        self.write(self.doc(c))   # fixed_threshold is hashed: rebuild the doc
        thr, _ = self.load(c)
        self.assertEqual(thr["T_coarse"], 0.5)

    def test_t_coarse_named(self):
        for method, val in [("youden", 0.032), ("static_mean_k_std", -0.116),
                            ("static_p5", 0.089)]:
            c = cfg(threshold_method=method)
            self.write(self.doc(c))
            thr, _ = self.load(c)
            self.assertAlmostEqual(thr["T_coarse"], val, msg=method)
            self.assertEqual(thr["threshold_method"], method)

    def test_named_method_missing_raises(self):
        d = self.doc()
        del d["candidates"]["youden"]
        self.write(d)
        with self.assertRaises(ValueError):
            self.load(cfg(threshold_method="youden"))

    def test_null_candidate_allowed_only_if_unused(self):
        d = self.doc()
        d["candidates"]["youden"] = None
        self.write(d)
        thr, _ = self.load()
        self.assertAlmostEqual(thr["T_coarse"], 0.089)
        with self.assertRaises(ValueError):
            self.load(cfg(threshold_method="youden"))

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError) as cm:
            self.load()
        self.assertIn("thresholds file not found", str(cm.exception))
        self.assertIn("run calibrate_threshold.py first", str(cm.exception))

    def test_hash_mismatch_raises(self):
        self.write(self.doc(config_hash="000000000000"))
        with self.assertRaises(ValueError) as cm:
            self.load()
        self.assertIn("stale calibration", str(cm.exception))
        # changing a hashed key after calibration also makes it stale
        self.write(self.doc())
        with self.assertRaises(ValueError):
            self.load(cfg(sub_hop_sec=0.05))

    def test_v1_equivalent_loads(self):
        self.write(self.doc())
        thr, _ = self.load(cfg(**V1_EQUIVALENT))
        self.assertAlmostEqual(thr["T_coarse"], 0.089)

    def test_invalid_files_raise(self):
        bad = []
        for key in ("config_hash", "coarse_statistic", "candidates", "recommended",
                    "T_fine", "static_energy_flag_dex"):
            d = self.doc()
            del d[key]
            bad.append((f"missing {key}", d))
        for key in ("method", "T"):
            d = self.doc()
            del d["recommended"][key]
            bad.append((f"missing recommended.{key}", d))
        bad += [
            ("stat mismatch", self.doc(coarse_statistic="half")),
            ("T out of range", self.doc(recommended={"method": "static_p5", "T": 1.5})),
            ("T_fine out of range", self.doc(T_fine=-2.0)),
            ("T_fine not number", self.doc(T_fine="x")),
            ("candidate out of range", self.doc(candidates={"fixed": 0.7, "static_p5": 3.0})),
            ("energy not finite", self.doc(static_energy_flag_dex=None)),
            ("bad method", self.doc(recommended={"method": "magic", "T": 0.1})),
            ("not object", []),
        ]
        for name, d in bad:
            self.write(d)
            with self.assertRaises(ValueError, msg=name) as cm:
                self.load()
            self.assertIn("invalid thresholds file", str(cm.exception), name)
        self.write("{not json")
        with self.assertRaises(ValueError) as cm:
            self.load()
        self.assertIn("invalid thresholds file", str(cm.exception))

    def test_missing_fingerprint_warns(self):
        d = self.doc()
        del d["data_fingerprint"]
        del d["exclude_classes"]
        self.write(d)
        thr, out = self.load()
        self.assertIsNone(thr["data_fingerprint"])
        self.assertEqual(thr["exclude_classes"], [])
        self.assertIn("[WARN] thresholds has no data_fingerprint", out)

    def test_invalid_cfg_raises(self):
        self.write(self.doc())
        with self.assertRaises(ValueError):
            self.load(cfg(prefall_policy="nope"))


if __name__ == "__main__":
    unittest.main()
