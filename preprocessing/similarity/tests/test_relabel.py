import io
import itertools
import unittest
from contextlib import contextmanager, redirect_stdout
from unittest import mock

import numpy as np

from similarity.config import (
    FALL_REVIEW_POLICIES, FLAGS, GATE_STATUSES, PARTIAL_POLICIES, ROLES,
    SIMILARITY_CONFIG, STATIC_FLAG_POLICIES, STATUSES, V1_EQUIVALENT,
    AMBIGUOUS_POLICIES, POSTFALL_POLICIES, PREFALL_POLICIES, validate_config,
)
from similarity.relabel import TrialResult, relabel_trial, trial_status, window_roles

FS = 90.9
V1 = {"DC_EMA_TAU_SEC": 3.0, "BUTTER_ORDER": 4, "BUTTER_CUTOFF": 20.0,
      "WINDOW_SEC": 1.5, "STRIDE_SEC": 0.25}
WIN_LEN = int(1.5 * FS)        # 136, as v1 make_windows
STRIDE = int(0.25 * FS)        # 22
CFG = dict(SIMILARITY_CONFIG)
V1EQ = {**SIMILARITY_CONFIG, **V1_EQUIVALENT}

LOC_COLS = ["trial_id", "file", "activity", "fs", "duration", "s_half", "s_overlap_min",
            "s_thirds_min", "s_coarse", "T_coarse", "coarse_changed", "energy_log_ratio",
            "r_peak", "t_peak", "onset", "offset", "onset_sim", "s_ref_min", "T_fine",
            "sim_confirmed", "status", "flags", "n_fall", "n_prefall", "n_postfall",
            "n_ambiguous", "n_kept"]
WIN_COLS = ["trial_id", "file", "activity", "window_idx", "start_sec", "end_sec",
            "coverage", "contains_peak", "role", "final_label", "kept"]
CURVE_COLS = ["trial_id", "file", "activity", "t_sec", "r_E_dex", "s_ref", "s_adj"]


def thr(**over):
    t = {"T_coarse": 0.1, "threshold_method": "auto", "T_fine": -0.25,
         "static_energy_flag_dex": 0.9, "config_hash": "000000000000",
         "data_fingerprint": None, "exclude_classes": []}
    t.update(over)
    return t


def v1_starts(T):
    return np.arange(0, T - WIN_LEN + 1, STRIDE, dtype=np.int64)


def signal(bursts=(), seed=0, dur=4.0, zero=False):
    rng = np.random.default_rng(seed)
    pat = np.linspace(0.5, 1.5, 56)
    rng.shuffle(pat)
    T = int(round(dur * FS))
    if zero:
        return np.zeros((T, 56))
    F = rng.normal(size=(T, 56)) * pat
    for t0, t1, amp in bursts:
        b0, b1 = int(round(t0 * FS)), int(round(t1 * FS))
        F[b0:b1] += rng.normal(size=(b1 - b0, 56)) * (2.0 - pat) * amp
    return F


def make_trial(F, starts=None, tag=0.0):
    """(meta, windows) as process_trial(..., return_meta=True) would return."""
    starts = v1_starts(len(F)) if starts is None else np.asarray(starts, dtype=np.int64)
    meta = {"status": "OK", "fs": FS, "interp": 20.0 + F, "filtered": F,
            "window_starts": starts, "win_len": WIN_LEN, "diag": {}}
    windows = [np.full((150, 56), tag + k) for k in range(len(starts))]
    return meta, windows


def run(activity, meta, windows, cfg=CFG, t=None, trial_id=0, name="x.csv"):
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = relabel_trial(activity, meta, windows, cfg, t or thr(),
                            source_file=name, trial_id=trial_id)
    res._out = buf.getvalue()
    return res


@contextmanager
def fixed_similarity(s_coarse, loc):
    """Replace coarse/fine/localize with fixed outputs."""
    coarse = {"s_half": s_coarse, "s_overlap_min": s_coarse, "s_thirds_min": s_coarse,
              "s_coarse": s_coarse, "energy_log_ratio": 0.5}
    t = np.arange(0.2, 3.8, 0.1)
    curves = {"t": t, "r_E": np.zeros_like(t), "s_ref": np.zeros_like(t),
              "s_adj": np.zeros_like(t), "flags": []}
    full = {"onset": np.nan, "peak": np.nan, "offset": np.nan, "r_peak": 1.0,
            "s_ref_min": np.nan, "s_ref_min_search": np.nan, "onset_sim": np.nan,
            "segment_found": False, "sim_confirmed": False, "flags": []}
    full.update(loc)
    with mock.patch("similarity.relabel.coarse_stats", return_value=coarse), \
            mock.patch("similarity.relabel.fine_curves", return_value=curves), \
            mock.patch("similarity.relabel.localize_event", return_value=full):
        yield


# Mixed-role segment: roles P A F F F F F F A Po Po on the v1 grid
MIXED_LOC = {"onset": 1.6, "offset": 2.1, "peak": 1.85, "segment_found": True,
             "sim_confirmed": True, "s_ref_min": -0.5}
MIXED_ROLES = ["prefall", "ambiguous"] + ["fall"] * 6 + ["ambiguous", "postfall", "postfall"]


class TestWindowRoles(unittest.TestCase):
    def test_worked_example(self):
        starts = v1_starts(int(round(4 * FS)))
        self.assertEqual(len(starts), 11)
        roles = window_roles(starts, WIN_LEN, FS, (0.9, 2.0), 1.3, CFG)
        self.assertEqual(roles, ["ambiguous"] + ["fall"] * 5 + ["ambiguous"] * 2
                         + ["postfall"] * 3)
        self.assertEqual((roles.count("fall"), roles.count("ambiguous"),
                          roles.count("postfall")), (5, 3, 3))

    def test_mixed_roles_fixture(self):
        starts = v1_starts(int(round(4 * FS)))
        self.assertEqual(window_roles(starts, WIN_LEN, FS, (1.6, 2.1), 1.85, CFG), MIXED_ROLES)

    def test_precedence_fall_over_prefall(self):
        # window 0 = [0, 1.496): cov 0.32 >= 0.2, peak inside, and we <= onset + 0.1
        cfg = dict(CFG, fall_min_coverage=0.2)
        roles = window_roles([0], WIN_LEN, FS, (1.4, 1.7), 1.45, cfg)
        self.assertEqual(roles, ["fall"])
        self.assertEqual(window_roles([0], WIN_LEN, FS, (1.4, 1.7), 1.45, CFG), ["prefall"])

    def test_peak_half_open(self):
        we = WIN_LEN / FS
        # t_peak == we is outside the half-open window
        self.assertNotEqual(window_roles([0], WIN_LEN, FS, (0.5, 1.0), we, CFG), ["fall"])
        self.assertEqual(window_roles([0], WIN_LEN, FS, (0.5, 1.0), we - 1e-6, CFG), ["fall"])
        cfg = dict(CFG, fall_require_peak=False)
        self.assertEqual(window_roles([0], WIN_LEN, FS, (0.5, 1.0), we, cfg), ["fall"])


class TestTrialStatus(unittest.TestCase):
    def setUp(self):
        self.meta = {"status": "OK", "fs": FS, "filtered": np.zeros((364, 56))}
        self.short = {"status": "OK", "fs": FS, "filtered": np.zeros((200, 56))}

    def loc(self, found=True, sim=False, r_peak=0.5, flags=()):
        return {"segment_found": found, "sim_confirmed": sim, "r_peak": r_peak,
                "flags": list(flags)}

    def st(self, activity, s_coarse=0.5, meta=None, **loc):
        return trial_status(activity, meta or self.meta, {"s_coarse": s_coarse},
                            self.loc(**loc), thr(), CFG)

    def test_row1_gate(self):
        for g in GATE_STATUSES:
            for act in ("fall_forward", "static", "walk"):
                self.assertEqual(trial_status(act, {"status": g}, None, None, thr(), CFG),
                                 (g, []))

    def test_row2_too_short_precedence(self):
        self.assertEqual(self.st("fall_forward", meta=self.short, found=False)[0],
                         "REVIEW_TOO_SHORT")
        self.assertEqual(trial_status("static", self.short, None, None, thr(), CFG),
                         ("REVIEW_TOO_SHORT", []))

    def test_row3_error_before_class_rules(self):
        for act in ("fall_forward", "static", "walk"):
            self.assertEqual(trial_status(act, self.meta, None, None, thr(), CFG),
                             ("ERROR_SIMILARITY", []))
            self.assertEqual(trial_status(act, self.meta, {"s_coarse": 0.0}, None, thr(), CFG)[0],
                             "ERROR_SIMILARITY")

    def test_rows_4_to_8(self):
        self.assertEqual(self.st("fall_forward", s_coarse=-0.5, found=False)[0],
                         "REVIEW_NO_EVENT")                                     # row 4
        self.assertEqual(self.st("fall_forward", s_coarse=-0.5, sim=True), ("OK", []))
        self.assertEqual(self.st("fall_forward", s_coarse=-0.5),
                         ("PARTIAL_COARSE_ONLY", []))                           # row 6
        self.assertEqual(self.st("fall_forward", sim=True),
                         ("PARTIAL_FINE_ONLY", ["RESCUE_SIM"]))                 # row 7
        self.assertEqual(self.st("fall_forward", r_peak=0.9),
                         ("PARTIAL_FINE_ONLY", ["RESCUE_ENERGY"]))
        self.assertEqual(self.st("fall_forward", sim=True, r_peak=2.0),
                         ("PARTIAL_FINE_ONLY", ["RESCUE_SIM", "RESCUE_ENERGY"]))
        self.assertEqual(self.st("fall_forward"), ("REVIEW_NO_EVENT", []))     # row 8

    def test_rows_9_to_11(self):
        self.assertEqual(self.st("static", s_coarse=-0.5),
                         ("STATIC_FLAGGED", ["LOW_COARSE_SIM"]))                # row 9
        self.assertEqual(self.st("static", r_peak=1.0), ("STATIC_FLAGGED", ["ENERGY_EVENT"]))
        self.assertEqual(self.st("static", s_coarse=-0.5, r_peak=1.0),
                         ("STATIC_FLAGGED", ["LOW_COARSE_SIM", "ENERGY_EVENT"]))
        self.assertEqual(self.st("static"), ("STATIC_OK", []))                 # row 10
        self.assertEqual(self.st("static", found=False), ("STATIC_OK", []))
        self.assertEqual(self.st("walk", s_coarse=-0.9, r_peak=3.0, flags=["OFFSET_CAPPED"]),
                         ("ADL_REPORT_ONLY", ["OFFSET_CAPPED"]))               # row 11

    def test_strict_and_nonstrict_comparisons(self):
        # s == T_coarse is not changed; r_peak == static_energy_flag_dex counts
        self.assertEqual(self.st("static", s_coarse=0.1), ("STATIC_OK", []))
        self.assertEqual(self.st("static", r_peak=0.9)[0], "STATIC_FLAGGED")

    def test_nan_coarse(self):
        self.assertEqual(self.st("static", s_coarse=float("nan")), ("STATIC_OK", ["NAN_SIM"]))
        self.assertEqual(self.st("fall_forward", s_coarse=float("nan"), sim=True),
                         ("PARTIAL_FINE_ONLY", ["NAN_SIM", "RESCUE_SIM"]))

    def test_rescue_flags_exact(self):
        for changed, sim, energy in itertools.product([False, True], repeat=3):
            status, flags = self.st("fall_forward", s_coarse=-0.5 if changed else 0.5,
                                    sim=sim, r_peak=1.0 if energy else 0.5)
            self.assertEqual("RESCUE_SIM" in flags, status == "PARTIAL_FINE_ONLY" and sim)
            self.assertEqual("RESCUE_ENERGY" in flags, status == "PARTIAL_FINE_ONLY" and energy)
            self.assertIn(status, STATUSES)


class TestRelabelTrial(unittest.TestCase):
    def test_columns_and_types(self):
        meta, wins = make_trial(signal([(1.0, 1.8, 2.0)]))
        res = run("fall_forward", meta, wins, trial_id=7, name="a.csv")
        self.assertIsInstance(res, TrialResult)
        for c in LOC_COLS:
            self.assertIn(c, res.report_row)
        self.assertEqual(len(res.window_rows), 11)
        for r in res.window_rows:
            self.assertEqual(list(r), WIN_COLS)
            self.assertIn(r["role"], ROLES)
        self.assertGreater(len(res.curve_rows), 0)
        self.assertEqual(list(res.curve_rows[0]), CURVE_COLS)
        self.assertEqual(res.report_row["trial_id"], 7)
        self.assertEqual(res.report_row["file"], "a.csv")
        self.assertEqual(res.report_row["n_kept"], len(res.labels))
        self.assertEqual(len(res.windows), len(res.labels))
        self.assertEqual(len(res.roles), len(res.labels))
        self.assertEqual(len(res.start_sec), len(res.labels))

    def test_ok_default_policy(self):
        meta, wins = make_trial(signal([(1.0, 1.8, 2.0)]))
        res = run("fall_forward", meta, wins)
        self.assertEqual(res.status, "OK")
        self.assertGreater(len(res.labels), 0)
        self.assertLess(len(res.labels), 11)
        self.assertTrue(all(r == "fall" for r in res.roles))
        self.assertTrue(all(lab == "fall_forward" for lab in res.labels))
        # kept windows stay in v1 order
        idx = [int(w[0, 0]) for w in res.windows]
        self.assertEqual(idx, sorted(idx))
        self.assertEqual(res.start_sec, [meta["window_starts"][i] / FS for i in idx])
        kept_rows = [r for r in res.window_rows if r["kept"]]
        self.assertEqual([r["window_idx"] for r in kept_rows], idx)

    def test_gate_failure(self):
        res = run("fall_forward", {"status": "REJECTED_DURATION"}, [])
        self.assertEqual(res.status, "REJECTED_DURATION")
        self.assertEqual((res.windows, res.labels, res.window_rows, res.curve_rows),
                         ([], [], [], []))
        self.assertFalse(res.excluded)
        self.assertEqual(res.report_row["status"], "REJECTED_DURATION")
        self.assertEqual(res.report_row["n_kept"], 0)

    def test_error_similarity(self):
        meta, wins = make_trial(signal([(1.0, 1.8, 2.0)]))
        with mock.patch("similarity.relabel.coarse_stats", side_effect=RuntimeError("boom")):
            res = run("fall_forward", meta, wins, name="e.csv")
            self.assertIn("[ERROR] e.csv failed at stage 'similarity:coarse': boom", res._out)
            self.assertEqual(res.status, "ERROR_SIMILARITY")
            self.assertEqual(res.labels, [])
            self.assertTrue(res.excluded)
            self.assertTrue(np.isnan(res.report_row["s_coarse"]))
            for act, lab in (("static", "static"), ("walk", "walk")):
                r = run(act, meta, wins)
                self.assertEqual(r.status, "ERROR_SIMILARITY")
                self.assertEqual(r.labels, [lab] * 11)
                self.assertEqual(r.roles, ["full"] * 11)

    def test_too_short(self):
        meta, wins = make_trial(signal([(1.0, 1.8, 2.0)], dur=2.5))
        res = run("fall_forward", meta, wins, name="s.csv")
        self.assertEqual(res.status, "REVIEW_TOO_SHORT")
        self.assertIn("[WARN] s.csv", res._out)
        self.assertEqual(res.labels, [])
        r = run("walk", meta, wins)
        self.assertEqual(r.status, "REVIEW_TOO_SHORT")
        self.assertEqual(r.labels, ["walk"] * len(wins))

    def test_no_fall_window_override(self):
        meta, wins = make_trial(signal([(2.6, 3.4, 2.0)]), starts=[0, 22, 44])
        res = run("fall_forward", meta, wins, t=thr(T_coarse=1.0, T_fine=1.0))
        self.assertEqual(res.status, "REVIEW_NO_FALL_WINDOW")
        self.assertEqual(res.labels, [])
        self.assertTrue(res.excluded)
        self.assertEqual([r["role"] for r in res.window_rows], ["prefall"] * 3)
        # row 12 overrides PARTIAL_FINE_ONLY too, and RESCUE flags go with it
        res = run("fall_forward", meta, wins,
                  t=thr(T_coarse=-1.0, T_fine=1.0, static_energy_flag_dex=0.0))
        self.assertEqual(res.status, "REVIEW_NO_FALL_WINDOW")
        self.assertNotIn("RESCUE_SIM", res.flags)

    def test_status_fixtures_real_signals(self):
        burst = signal([(1.0, 1.8, 2.0)])
        cases = [
            ("fall_forward", burst, thr(), "OK"),
            ("fall_forward", burst, thr(T_fine=-1.0), "PARTIAL_COARSE_ONLY"),
            ("fall_forward", burst, thr(T_coarse=-1.0, T_fine=1.0), "PARTIAL_FINE_ONLY"),
            ("fall_forward", signal(), thr(), "REVIEW_NO_EVENT"),
            ("static", signal(), thr(), "STATIC_OK"),
            ("static", burst, thr(), "STATIC_FLAGGED"),
            ("walk", burst, thr(), "ADL_REPORT_ONLY"),
        ]
        for act, F, t, expected in cases:
            meta, wins = make_trial(F)
            self.assertEqual(run(act, meta, wins, t=t).status, expected, (act, expected))

    def test_every_flag_produced(self):
        seen = set()
        fixtures = [
            ("fall_forward", signal(zero=True), thr()),                    # NAN_SIM, BASELINE_ZERO
            ("fall_forward", signal([(0.15, 0.55, 2.0)]), thr()),          # BASELINE_CONTAMINATED
            ("fall_forward", signal([(0.62, 1.4, 2.0)]), thr()),           # ONSET_AT_SEARCH_START
            ("fall_forward", signal([(1.0, 3.5, 2.0)]), thr()),            # OFFSET_CAPPED
            ("fall_forward", signal([(1.0, 1.8, 2.0)]),
             thr(T_coarse=-1.0, T_fine=1.0, static_energy_flag_dex=0.0)),  # RESCUE_*
            ("static", signal([(1.0, 1.8, 2.0)]),
             thr(static_energy_flag_dex=0.0)),                             # LOW_COARSE_SIM, ENERGY_EVENT
            ("walk", signal([(1.0, 1.8, 2.0)]), thr()),
            ("static", signal(), thr()),
        ]
        for act, F, t in fixtures:
            meta, wins = make_trial(F)
            res = run(act, meta, wins, t=t)
            self.assertTrue(set(res.flags) <= set(FLAGS), res.flags)
            self.assertEqual(res.report_row["flags"], ";".join(res.flags))
            seen |= set(res.flags)
        self.assertEqual(seen, set(FLAGS))

    def test_nan_warnings_once(self):
        meta, wins = make_trial(signal(zero=True))
        res = run("fall_forward", meta, wins, name="z.csv")
        self.assertEqual(res._out.count("[WARN] z.csv: NaN similarity"), 1)
        self.assertEqual(res._out.count("zero baseline variance"), 1)
        self.assertIn("[FLAG] z.csv: REVIEW_NO_EVENT", res._out)

    def test_review_statuses_follow_fall_review_policy(self):
        full_meta, full_wins = make_trial(signal([(1.0, 1.8, 2.0)]))
        short_meta, short_wins = make_trial(signal(dur=2.5))
        nf_meta, nf_wins = make_trial(signal([(2.6, 3.4, 2.0)]), starts=[0, 22, 44])
        for policy in FALL_REVIEW_POLICIES:
            cfg = dict(CFG, fall_review_policy=policy)
            results = {}
            with fixed_similarity(0.5, {"segment_found": False}):
                results["REVIEW_NO_EVENT"] = (run("fall_back", full_meta, full_wins, cfg), 11)
            results["REVIEW_TOO_SHORT"] = (run("fall_back", short_meta, short_wins, cfg),
                                           len(short_wins))
            results["REVIEW_NO_FALL_WINDOW"] = (
                run("fall_back", nf_meta, nf_wins, cfg, t=thr(T_coarse=1.0, T_fine=1.0)), 3)
            with mock.patch("similarity.relabel.fine_curves", side_effect=ValueError("x")):
                results["ERROR_SIMILARITY"] = (run("fall_back", full_meta, full_wins, cfg), 11)
            for status, (res, n) in results.items():
                self.assertEqual(res.status, status)
                if policy == "exclude":
                    self.assertEqual(res.labels, [], status)
                    self.assertTrue(res.excluded, status)
                    self.assertEqual(len(res.window_rows), n)
                    self.assertFalse(any(r["kept"] for r in res.window_rows))
                else:
                    self.assertEqual(res.labels, ["fall_back"] * n, status)
                    self.assertEqual(res.roles, ["full"] * n, status)
                    self.assertFalse(res.excluded)

    def test_every_policy_combination(self):
        meta, wins = make_trial(signal([(1.0, 1.8, 2.0)]))
        keys = ["prefall_policy", "postfall_policy", "ambiguous_policy", "partial_policy",
                "fall_review_policy", "static_flag_policy"]
        values = [PREFALL_POLICIES, POSTFALL_POLICIES, AMBIGUOUS_POLICIES, PARTIAL_POLICIES,
                  FALL_REVIEW_POLICIES, STATIC_FLAG_POLICIES]
        n_combos = 0
        for combo in itertools.product(*values):
            cfg = dict(CFG, **dict(zip(keys, combo)))
            validate_config(cfg, V1)
            n_combos += 1

            def seg_expected(activity):
                labels, roles = [], []
                for r in MIXED_ROLES:
                    if r == "fall":
                        lab = activity
                    else:
                        pol = cfg[f"{r}_policy"]
                        lab = (None if pol == "drop" else activity if pol == "keep_fall"
                               else cfg[f"{r}_label"])
                    if lab is not None:
                        labels.append(lab)
                        roles.append(r)
                return labels, roles

            # OK fall trial
            with fixed_similarity(-0.5, MIXED_LOC):
                res = run("fall_forward", meta, wins, cfg)
            self.assertEqual(res.status, "OK")
            self.assertEqual((res.labels, res.roles), seg_expected("fall_forward"), combo)
            for lab, role in zip(res.labels, res.roles):
                if role in ("prefall", "postfall") and cfg[f"{role}_policy"] == "relabel":
                    self.assertFalse(lab.startswith("fall"))
                if lab.startswith("fall_"):
                    self.assertTrue(role == "fall" or cfg[f"{role}_policy"] == "keep_fall")

            # PARTIAL_COARSE_ONLY fall trial
            with fixed_similarity(-0.5, dict(MIXED_LOC, sim_confirmed=False)):
                res = run("fall_forward", meta, wins, cfg)
            self.assertEqual(res.status, "PARTIAL_COARSE_ONLY")
            if cfg["partial_policy"] == "use_segment":
                self.assertEqual((res.labels, res.roles), seg_expected("fall_forward"), combo)
            elif cfg["fall_review_policy"] == "exclude":
                self.assertEqual(res.labels, [], combo)
                self.assertTrue(res.excluded)
            else:
                self.assertEqual(res.labels, ["fall_forward"] * 11, combo)
                self.assertEqual(res.roles, ["full"] * 11, combo)

            # flagged static trial
            with fixed_similarity(-0.5, MIXED_LOC):
                res = run("static", meta, wins, cfg)
            self.assertEqual(res.status, "STATIC_FLAGGED")
            if cfg["static_flag_policy"] == "exclude":
                self.assertEqual(res.labels, [])
                self.assertTrue(res.excluded)
            else:
                self.assertEqual(res.labels, ["static"] * 11)
                self.assertEqual(res.roles, ["full"] * 11)

            # ADL trial
            with fixed_similarity(-0.5, MIXED_LOC):
                res = run("walk", meta, wins, cfg)
            self.assertEqual(res.labels, ["walk"] * 11)
        self.assertEqual(n_combos, 144)

    def test_v1_equivalent_mixed_set(self):
        burst = signal([(1.0, 1.8, 2.0)])
        trials = [
            ("fall_forward", make_trial(burst, tag=100), thr(), "OK", None),
            ("fall_backward", make_trial(burst, tag=200), thr(T_fine=-1.0),
             "PARTIAL_COARSE_ONLY", None),
            ("fall_sideways", make_trial(burst, tag=300), thr(T_coarse=-1.0, T_fine=1.0),
             "PARTIAL_FINE_ONLY", None),
            ("fall_sitting", make_trial(signal(seed=3), tag=400), thr(),
             "REVIEW_NO_EVENT", None),
            ("fall_forward", make_trial(signal([(2.6, 3.4, 2.0)]), starts=[0, 22, 44], tag=500),
             thr(T_coarse=1.0, T_fine=1.0), "REVIEW_NO_FALL_WINDOW", None),
            ("fall_backward", make_trial(burst, tag=600), thr(), "ERROR_SIMILARITY", "error"),
            ("fall_forward", make_trial(signal(dur=2.5), tag=700), thr(), "REVIEW_TOO_SHORT",
             None),
            ("static", make_trial(burst, tag=800), thr(), "STATIC_FLAGGED", None),
            ("static", make_trial(signal(seed=4), tag=900), thr(), "STATIC_OK", None),
            ("walk", make_trial(burst, tag=1000), thr(), "ADL_REPORT_ONLY", None),
            ("bend", ({"status": "TOO_FEW_ROWS"}, []), thr(), "TOO_FEW_ROWS", None),
        ]
        X, y, tid, X_ref, y_ref, tid_ref = [], [], [], [], [], []
        for i, (act, (meta, wins), t, expected, mode) in enumerate(trials):
            if mode == "error":
                with mock.patch("similarity.relabel.localize_event",
                                side_effect=RuntimeError("boom")):
                    res = run(act, meta, wins, V1EQ, t=t, trial_id=i)
            else:
                res = run(act, meta, wins, V1EQ, t=t, trial_id=i)
            self.assertEqual(res.status, expected, act)
            X += res.windows
            y += res.labels
            tid += [i] * len(res.labels)
            X_ref += wins
            y_ref += [act] * len(wins)
            tid_ref += [i] * len(wins)
        self.assertTrue(np.array_equal(np.array(y), np.array(y_ref)))
        self.assertTrue(np.array_equal(np.array(tid), np.array(tid_ref)))
        self.assertTrue(np.array_equal(np.stack(X), np.stack(X_ref)))


if __name__ == "__main__":
    unittest.main()
