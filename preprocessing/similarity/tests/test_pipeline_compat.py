"""Integration checks of the v1 hooks on real CSVs (skipped without datasets/)."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import preprocess_pipeline_v1 as v1  # noqa: E402

from similarity.config import SIMILARITY_CONFIG, THR_KEYS, V1_EQUIVALENT  # noqa: E402
from similarity.relabel import TrialResult, relabel_trial  # noqa: E402

DATASETS = Path(__file__).resolve().parents[3] / "datasets"
CLASSES = ("static", "fall_forward", "walk")


def _first_csv(activity):
    csvs = sorted((DATASETS / activity).glob("*.csv"))
    return csvs[0] if csvs else None


@unittest.skipUnless(
    all(_first_csv(c) is not None for c in CLASSES) if DATASETS.is_dir() else False,
    "repo datasets/ folder with static, fall_forward and walk CSVs not found",
)
class TestPipelineCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = {}
        for activity in CLASSES:
            path = _first_csv(activity)
            with redirect_stdout(io.StringIO()):
                plain = v1.process_trial(path, activity)
                windows, meta = v1.process_trial(path, activity, return_meta=True)
            cls.trials[activity] = (path, plain, windows, meta)

    def test_window_start_indices_matches_make_windows(self):
        for activity, (_, _, _, meta) in self.trials.items():
            with self.subTest(activity=activity):
                F, fs = meta["filtered"], meta["fs"]
                starts, win_len = v1.window_start_indices(len(F), fs)
                windows, kept, dropped = v1.make_windows(F, fs)
                self.assertEqual(len(starts), len(windows))
                self.assertEqual(len(starts), 11)
                self.assertEqual(kept, 11)
                self.assertEqual(win_len, int(v1.WINDOW_SEC * fs))
                np.testing.assert_array_equal(starts, meta["window_starts"])
                self.assertEqual(win_len, meta["win_len"])

    def test_window_start_indices_empty_cases(self):
        starts, win_len = v1.window_start_indices(10, 90.9)
        self.assertEqual(len(starts), 0)
        self.assertEqual(win_len, 136)
        starts, win_len = v1.window_start_indices(1000, 1.0)   # win_len = 1 < 2
        self.assertEqual(len(starts), 0)

    def test_process_trial_same_windows_with_and_without_meta(self):
        for activity, (_, plain, windows, meta) in self.trials.items():
            with self.subTest(activity=activity):
                self.assertIsInstance(plain, list)
                self.assertEqual(meta["status"], "OK")
                self.assertEqual(len(plain), len(windows))
                for a, b in zip(plain, windows):
                    np.testing.assert_array_equal(a, b)
                for key in ("status", "fs", "interp", "filtered", "window_starts",
                            "win_len", "diag"):
                    self.assertIn(key, meta)

    def test_meta_interp_is_amplitude(self):
        for activity, (_, _, _, meta) in self.trials.items():
            with self.subTest(activity=activity):
                A = meta["interp"]
                self.assertEqual(A.shape, meta["filtered"].shape)
                self.assertTrue(np.all(A > 0))
                # filtered is DC-removed, so it is not the amplitude
                self.assertFalse(np.all(meta["filtered"] > 0))

    def test_relabel_v1_equivalent_on_real_trials(self):
        cfg = {**SIMILARITY_CONFIG, **V1_EQUIVALENT}
        thr = {"T_coarse": 0.1, "threshold_method": "auto", "T_fine": -0.25,
               "static_energy_flag_dex": 0.9, "config_hash": "000000000000",
               "data_fingerprint": None, "exclude_classes": []}
        self.assertEqual(tuple(thr), THR_KEYS)
        for tid, (activity, (path, _, windows, meta)) in enumerate(self.trials.items()):
            with self.subTest(activity=activity):
                with redirect_stdout(io.StringIO()):
                    res = relabel_trial(activity, meta, windows, cfg, thr,
                                        source_file=path.name, trial_id=tid)
                self.assertEqual(res.labels, [activity] * 11)
                self.assertEqual(len(res.windows), len(windows))
                for a, b in zip(res.windows, windows):
                    np.testing.assert_array_equal(a, b)


class TestWindowCountRows(unittest.TestCase):
    """v1._window_count_rows builds relabel/window_counts_before_after.csv."""

    @staticmethod
    def _rec(activity, roles, kept, excluded=False, gated=True):
        rows = [{"role": r, "kept": k} for r, k in zip(roles, kept)]
        res = TrialResult(labels=[activity] * sum(kept), window_rows=rows,
                          excluded=excluded)
        return {"activity": activity, "file": "x.csv", "gated": gated, "res": res}

    def test_counts_and_aggregate_rows(self):
        recs = [
            self._rec("fall_forward", ["ambiguous", "fall", "fall", "postfall"],
                      [False, True, True, False]),
            self._rec("fall_forward", ["fall", "postfall"], [False, False], excluded=True),
            self._rec("walk", ["full"] * 3, [True] * 3),
            {"activity": "walk", "file": "bad.csv", "gated": False, "res": TrialResult()},
        ]
        rows = {r["class"]: r for r in v1._window_count_rows(
            recs, {"fall_forward": 6, "walk": 3})}
        self.assertEqual(list(rows), ["fall_forward", "walk", "ALL_FALL", "ALL_NONFALL", "TOTAL"])
        ff = rows["fall_forward"]
        self.assertEqual((ff["n_trials"], ff["n_trials_gated"], ff["n_trials_kept"],
                          ff["n_trials_excluded"]), (2, 2, 1, 1))
        self.assertEqual((ff["windows_before"], ff["windows_after"], ff["n_dropped"]), (6, 2, 4))
        self.assertEqual((ff["n_fall"], ff["n_postfall"], ff["n_ambiguous"], ff["n_full"]),
                         (3, 2, 1, 0))
        w = rows["walk"]
        self.assertEqual((w["n_trials"], w["n_trials_gated"], w["windows_after"], w["n_full"]),
                         (2, 1, 3, 3))
        self.assertEqual(rows["ALL_FALL"]["windows_after"], 2)
        self.assertEqual(rows["ALL_NONFALL"]["windows_before"], 3)
        tot = rows["TOTAL"]
        self.assertEqual((tot["n_trials"], tot["windows_before"], tot["windows_after"],
                          tot["n_dropped"]), (4, 9, 5, 4))


if __name__ == "__main__":
    unittest.main()
