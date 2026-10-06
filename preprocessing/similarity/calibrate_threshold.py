#!/usr/bin/env python3
"""
calibrate_threshold.py — calibrate the similarity thresholds (sim_v1)
=====================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Implements SIMILARITY_DESIGN.md section 6: every cosine variant x
{half, overlap_min, thirds_min} per trial, ROC/AUC (stratified bootstrap
CI), threshold candidates (fixed 0.7, static p5, Youden midpoint,
static mean - k*std) with in-sample and leave-one-trial-out TPR/FPR, the
deterministic recommendation, the verdict on 0.7, the fine thresholds
(T_fine, static_energy_flag_dex) and the predicted per-trial status.

Trials are loaded with the v1 pipeline's own process_trial(...,
return_meta=True), so similarity is computed on exactly the signal the
model sees.

Usage:
    python preprocessing/similarity/calibrate_threshold.py --data ./datasets --out ./preprocessing/similarity_results/calibration [--exclude-classes ...]
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

_PREPROCESSING = Path(__file__).resolve().parents[1]
for _p in (_PREPROCESSING, _PREPROCESSING / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from similarity.coarse import coarse_stats  # noqa: E402
from similarity.config import (  # noqa: E402
    CANDIDATE_METHODS, COARSE_STATISTICS, FALL_REVIEW_STATUSES, SIMILARITY_CONFIG,
    V1_CONSTANT_KEYS, config_hash, data_fingerprint, validate_config,
)
from similarity.descriptors import DECISION_VARIANT, VARIANTS  # noqa: E402
from similarity.localize import fine_curves, localize_event  # noqa: E402
from similarity.relabel import (  # noqa: E402
    SEGMENT_STATUSES, is_fall_class, trial_duration_sec, trial_status, window_roles,
)

_TOL = 1e-9
# Tie order of the recommendation rule (section 6 step 5): static-anchored
# thresholds first, because they do not reuse the fall labels being cleaned.
TIE_ORDER = ("static_p5", "static_mean_k_std", "youden", "fixed")
FALL_STATUS_KEYS = ("OK", "PARTIAL_COARSE_ONLY", "PARTIAL_FINE_ONLY", "REVIEW_NO_EVENT",
                    "REVIEW_NO_FALL_WINDOW", "REVIEW_TOO_SHORT", "ERROR_SIMILARITY")
FINE_STATUS_KEYS = FALL_STATUS_KEYS + ("STATIC_OK", "STATIC_FLAGGED", "ADL_REPORT_ONLY")
SUMMARY_COLS = ("n", "mean", "std", "min", "p5", "p25", "median", "p75", "max")


# ── Pure calibration math (unit-tested without files) ───────
def _clean(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    return a[np.isfinite(a)]


def _is_finite(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(x)


def youden_midpoint(s_static, s_fall):
    """Cut between two observed scores maximizing TPR - FPR under s < T
    (section 6 step 3, ties -> lowest T). NaN with < 2 distinct scores."""
    s_static, s_fall = _clean(s_static), _clean(s_fall)
    if s_static.size == 0 or s_fall.size == 0:
        return float("nan")
    s_all = np.unique(np.r_[s_static, s_fall])
    if s_all.size < 2:
        return float("nan")
    cuts = (s_all[:-1] + s_all[1:]) / 2
    J = np.array([(s_fall < T).mean() - (s_static < T).mean() for T in cuts])
    return float(cuts[int(np.argmax(J))])


def threshold_candidates(s_static, s_fall, cfg):
    """The four candidates of section 6 step 3 (NaN when undefined)."""
    s_static, s_fall = _clean(s_static), _clean(s_fall)
    p5 = float(np.percentile(s_static, cfg["static_percentile"])) if s_static.size \
        else float("nan")
    mks = (float(np.mean(s_static) - cfg["static_k_std"] * np.std(s_static, ddof=1))
           if s_static.size >= 2 else float("nan"))
    return {
        "fixed": float(cfg["fixed_threshold"]),
        "static_p5": p5,
        "youden": youden_midpoint(s_static, s_fall),
        "static_mean_k_std": mks,
    }


def below(s, T):
    """Strict s < T per element; a NaN threshold classifies nothing as changed."""
    s = np.asarray(s, dtype=np.float64)
    if not _is_finite(T):
        return np.zeros(s.shape, dtype=bool)
    return s < T


def rates(T, s_static, s_fall):
    """(TPR, FPR) under strict s < T. NaN for an undefined T or empty class."""
    s_static, s_fall = _clean(s_static), _clean(s_fall)
    if not _is_finite(T):
        return float("nan"), float("nan")
    tpr = float(np.mean(s_fall < T)) if s_fall.size else float("nan")
    fpr = float(np.mean(s_static < T)) if s_static.size else float("nan")
    return tpr, fpr


def loo_thresholds(s_static, s_fall, cfg):
    """Candidates recomputed without each held-out trial.
    Returns {"static": [cands without static i], "fall": [cands without fall j]}."""
    s_static, s_fall = _clean(s_static), _clean(s_fall)
    out = {"static": [], "fall": []}
    for i in range(s_static.size):
        out["static"].append(threshold_candidates(np.delete(s_static, i), s_fall, cfg))
    for j in range(s_fall.size):
        out["fall"].append(threshold_candidates(s_static, np.delete(s_fall, j), cfg))
    return out


def loo_rates(s_static, s_fall, cfg):
    """Leave-one-trial-out TPR/FPR per candidate (section 6 step 4)."""
    s_static, s_fall = _clean(s_static), _clean(s_fall)
    thr = loo_thresholds(s_static, s_fall, cfg)
    out = {}
    for m in CANDIDATE_METHODS:
        fp = [bool(below(s_static[i], thr["static"][i][m])) for i in range(s_static.size)]
        tp = [bool(below(s_fall[j], thr["fall"][j][m])) for j in range(s_fall.size)]
        out[m] = {
            "tpr": float(np.mean(tp)) if tp else float("nan"),
            "fpr": float(np.mean(fp)) if fp else float("nan"),
        }
    return out


def recommend(candidates, loo, cfg):
    """Section 6 step 5. Returns {"method", "T", "weak"}.

    Among finite candidates with LOO FPR <= max_static_fpr pick the highest
    LOO TPR (ties: TIE_ORDER). If none qualifies, pick the lowest LOO FPR
    (ties: higher LOO TPR, then TIE_ORDER) and set weak.
    """
    usable = [m for m in TIE_ORDER
              if _is_finite(candidates.get(m)) and _is_finite(loo[m]["fpr"])
              and _is_finite(loo[m]["tpr"])]
    if not usable:
        raise ValueError("no usable threshold candidate")
    eligible = [m for m in usable if loo[m]["fpr"] <= cfg["max_static_fpr"] + _TOL]
    if eligible:
        best = max(loo[m]["tpr"] for m in eligible)
        method = next(m for m in eligible if loo[m]["tpr"] >= best - _TOL)
        weak = False
    else:
        low = min(loo[m]["fpr"] for m in usable)
        tied = [m for m in usable if loo[m]["fpr"] <= low + _TOL]
        best = max(loo[m]["tpr"] for m in tied)
        method = next(m for m in tied if loo[m]["tpr"] >= best - _TOL)
        weak = True
    return {"method": method, "T": float(candidates[method]), "weak": weak}


def supports_fixed(loo, recommended, cfg):
    """Section 6 step 6: the fixed value (0.7) meets the FPR limit and its
    LOO TPR is within 0.05 of the recommended candidate."""
    f = loo["fixed"]
    r = loo[recommended["method"]]
    if not (_is_finite(f["fpr"]) and _is_finite(f["tpr"]) and _is_finite(r["tpr"])):
        return False
    return bool(f["fpr"] <= cfg["max_static_fpr"] + _TOL
                and r["tpr"] - f["tpr"] <= 0.05 + _TOL)


def per_trial_min(s_ref_arrays):
    """nanmin per trial (NaN for empty/all-NaN arrays)."""
    out = []
    for a in s_ref_arrays:
        a = _clean(a)
        out.append(float(a.min()) if a.size else float("nan"))
    return np.asarray(out, dtype=np.float64)


def fine_thresholds(static_s_ref_search, static_r_peak, cfg):
    """Section 6 step 7. static_s_ref_search: one array per static trial with
    s_ref over the whole search region; static_r_peak: per-static-trial r_peak.
    T_fine is a percentile of the per-trial minima (not of pooled sub-windows)."""
    mins = _clean(per_trial_min(static_s_ref_search))
    peaks = _clean(static_r_peak)
    T_fine = float(np.percentile(mins, cfg["fine_sim_percentile"])) if mins.size \
        else float("nan")
    sefd = float(np.percentile(peaks, cfg["static_energy_flag_percentile"])) if peaks.size \
        else float("nan")
    return T_fine, sefd


def predicted_outcome(activity, status, flags, roles, cfg):
    """Row 12 and the exclusion decision under cfg policies, mirroring
    relabel.relabel_trial. roles: geometric window roles (None without a
    segment). Returns (status, flags, excluded)."""
    flags = list(flags)
    if is_fall_class(activity):
        review = status in FALL_REVIEW_STATUSES
        if status in SEGMENT_STATUSES:
            if status != "OK" and cfg["partial_policy"] == "review":
                review = True
            elif roles is None or "fall" not in roles:
                status = "REVIEW_NO_FALL_WINDOW"
                flags = [f for f in flags if f not in ("RESCUE_SIM", "RESCUE_ENERGY")]
                review = True
        excluded = bool(review and cfg["fall_review_policy"] == "exclude")
        return status, flags, excluded
    if activity == "static":
        return status, flags, bool(status == "STATIC_FLAGGED"
                                   and cfg["static_flag_policy"] == "exclude")
    return status, flags, False


def predicted_status_counts(fall_outcomes, cfg):
    """fall_outcomes: [(activity, status, excluded)] for gated fall trials.
    Returns {subtype: {status: count}, "excluded_frac": float} and prints the
    section 6 step 7 WARN above max_fall_exclusion_frac."""
    out = {}
    for activity in sorted({a for a, _, _ in fall_outcomes}):
        counts = {s: 0 for s in FALL_STATUS_KEYS}
        for a, s, _ in fall_outcomes:
            if a == activity:
                counts[s] = counts.get(s, 0) + 1
        out[activity] = counts
    n = len(fall_outcomes)
    n_exc = sum(1 for _, _, e in fall_outcomes if e)
    frac = n_exc / n if n else 0.0
    out["excluded_frac"] = float(frac)
    if frac > cfg["max_fall_exclusion_frac"]:
        print(f"[WARN] {n_exc}/{n} fall trials would be excluded (> max_fall_exclusion_frac) "
              f"-- inspect fine_summary.csv / localization plots before training")
    return out


def _auc(y, score):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def bootstrap_auc(s_neg, s_pos, n_boot, seed, sign=-1.0):
    """AUC of score = sign * s (positives = falls) with a 95% CI from a
    bootstrap stratified within each class. Returns (auc, lo, hi)."""
    s_neg, s_pos = _clean(s_neg), _clean(s_pos)
    if s_neg.size == 0 or s_pos.size == 0:
        return float("nan"), float("nan"), float("nan")
    y = np.r_[np.zeros(s_neg.size), np.ones(s_pos.size)]
    auc = _auc(y, sign * np.r_[s_neg, s_pos])
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        neg = s_neg[rng.integers(0, s_neg.size, s_neg.size)]
        pos = s_pos[rng.integers(0, s_pos.size, s_pos.size)]
        boots[b] = _auc(y, sign * np.r_[neg, pos])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def summarize(values):
    """n, mean, std (ddof=1), min, p5, p25, median, p75, max of finite values."""
    a = _clean(values)
    if a.size == 0:
        return {"n": 0, **{k: float("nan") for k in SUMMARY_COLS[1:]}}
    p5, p25, med, p75 = np.percentile(a, [5, 25, 50, 75])
    return {"n": int(a.size), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if a.size > 1 else float("nan"),
            "min": float(a.min()), "p5": float(p5), "p25": float(p25),
            "median": float(med), "p75": float(p75), "max": float(a.max())}


# ── Data loading (imports v1 lazily) ────────────────────────
def _v1():
    import preprocess_pipeline_v1 as v1
    return v1


def v1_constants(v1=None):
    v1 = v1 or _v1()
    return {k: getattr(v1, k) for k in V1_CONSTANT_KEYS}


def check_exclude_classes(data_root, exclude_classes):
    """NIT 6 option (a): fall_* allowed, static refused, unknown folder refused."""
    names = {p.name for p in Path(data_root).iterdir() if p.is_dir()}
    for c in exclude_classes:
        if c == "static":
            raise ValueError("--exclude-classes must not contain 'static' "
                             "(static anchors the thresholds)")
        if c not in names:
            raise ValueError(f"--exclude-classes: no folder '{c}' under {data_root}")


def load_trials(data_root, exclude_classes):
    """Iterate the dataset exactly like v1 main(): sorted folders, sorted CSVs,
    trial_counter incremented once per CSV (excluded folders are skipped
    without incrementing). Returns [dict(trial_id, file, activity, meta)]."""
    v1 = _v1()
    trials = []
    trial_counter = 0
    for activity_dir in sorted(Path(data_root).iterdir()):
        if not activity_dir.is_dir():
            continue
        activity = activity_dir.name
        if activity in exclude_classes:
            print(f"[{activity}] SKIPPED (--exclude-classes)")
            continue
        csvs = sorted(activity_dir.glob("*.csv"))
        print(f"[{activity}] {len(csvs)} trial file(s)")
        for csv_path in csvs:
            windows, meta = v1.process_trial(csv_path, activity, return_meta=True)
            trials.append({"trial_id": trial_counter, "file": csv_path.name,
                           "activity": activity, "meta": meta,
                           "n_windows": len(windows)})
            trial_counter += 1
    return trials


def analyze_trial(tr, cfg):
    """Coarse stats and fine curves for one gated trial. Sets tr['coarse'],
    tr['curves'] (None when not computed) and tr['sim_error']."""
    tr["coarse"] = tr["curves"] = None
    tr["sim_error"] = False
    meta = tr["meta"]
    if meta["status"] != "OK":
        return
    dur = trial_duration_sec(meta)
    if not (_is_finite(dur) and dur >= cfg["min_trial_sec"]):
        print(f"    [WARN] {tr['file']}: duration {dur:.2f}s < min_trial_sec "
              f"{cfg['min_trial_sec']}s, similarity not computed")
        return
    substage = "coarse"
    try:
        F = np.asarray(meta["filtered"], dtype=np.float64)
        A = np.asarray(meta["interp"], dtype=np.float64)
        tr["coarse"] = coarse_stats(A, F, meta["fs"], cfg)
        substage = "fine"
        tr["curves"] = fine_curves(F, meta["fs"], cfg)
    except Exception as e:
        print(f"    [ERROR] {tr['file']} failed at stage 'similarity:{substage}': {e}")
        tr["coarse"] = tr["curves"] = None
        tr["sim_error"] = True


def _group(activity):
    if activity == "static":
        return "static"
    return "fall" if is_fall_class(activity) else "adl"


def _search_mask(curves, cfg):
    return np.asarray(curves["t"]) >= cfg["baseline_end_sec"] - _TOL


# ── CLI ─────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="Calibrate sim_v1 similarity thresholds.")
    ap.add_argument("--data", required=True, help="dataset/ root (one folder per activity)")
    ap.add_argument("--out", required=True, help="output folder (calibration/)")
    ap.add_argument("--exclude-classes", nargs="*", default=[],
                    help="activity folders to skip (fall_* allowed, static refused)")
    args = ap.parse_args(argv)

    data_root = Path(args.data)
    out_dir = Path(args.out)
    if not data_root.is_dir():
        ap.error(f"--data: not a directory: {data_root}")
    try:
        check_exclude_classes(data_root, args.exclude_classes)
    except ValueError as e:
        ap.error(str(e))
    exclude = sorted(set(args.exclude_classes))

    cfg = dict(SIMILARITY_CONFIG)
    v1c = v1_constants()
    try:
        validate_config(cfg, v1c)
    except ValueError as e:
        print(f"[ERROR] invalid SIMILARITY_CONFIG: {e}")
        sys.exit(1)
    chash = config_hash(cfg, v1c)
    stat_key = cfg["coarse_statistic"]

    from similarity import reporting   # matplotlib only when actually running

    # 1. load + per-trial similarity
    trials = load_trials(data_root, exclude)
    print(f"[INFO] computing similarity for {len(trials)} trial(s)")
    for tr in trials:
        analyze_trial(tr, cfg)
    gated = [tr for tr in trials if tr["meta"]["status"] == "OK"]

    def s_of(tr, variant, stat):
        c = tr["coarse"]
        return float(c[f"{variant}__{stat}"]) if c is not None else float("nan")

    n_nan = sum(1 for tr in gated if not _is_finite(s_of(tr, DECISION_VARIANT, stat_key)))
    if n_nan:
        print(f"[WARN] {n_nan} gated trial(s) have NaN/missing s_coarse; dropped from calibration")
    groups = {g: [tr for tr in gated if _group(tr["activity"]) == g
                  and _is_finite(s_of(tr, DECISION_VARIANT, stat_key))]
              for g in ("static", "fall", "adl")}
    counts = {g: len(v) for g, v in groups.items()}
    counts["nan"] = n_nan
    print(f"[INFO] calibration trials: {counts}")
    if counts["static"] < 3 or counts["fall"] < 3:
        print("[ERROR] not enough trials to calibrate")
        sys.exit(1)

    classes = sorted({tr["activity"] for tr in gated})
    fall_classes = [c for c in classes if is_fall_class(c)]
    adl_classes = [c for c in classes if _group(c) == "adl"]

    def scores(variant, stat, pred):
        return np.array([s_of(tr, variant, stat) for tr in gated if pred(tr["activity"])])

    # 2-4. per variant x statistic: summaries, ROC/AUC, candidates, LOO
    per_trial_rows, by_class_rows, roc_rows, cand_rows = [], [], [], []
    all_cands = {}
    roc_curves = {}
    variants = list(VARIANTS)
    for tr in trials:
        row = {"trial_id": tr["trial_id"], "file": tr["file"], "activity": tr["activity"],
               "fs": tr["meta"].get("fs"), "status_v1": tr["meta"]["status"]}
        for v in variants:
            for st in COARSE_STATISTICS:
                row[f"{v}__{st}"] = s_of(tr, v, st)
        row["energy_log_ratio"] = (tr["coarse"]["energy_log_ratio"]
                                   if tr["coarse"] is not None else float("nan"))
        per_trial_rows.append(row)

    from sklearn.metrics import roc_curve
    n_auc = (len(variants) * len(COARSE_STATISTICS) + 1) * 2
    print(f"[INFO] bootstrap AUC: {n_auc} AUCs x {cfg['bootstrap_n']} resamples")
    for v in variants:
        roc_curves[v] = {}
        for st in COARSE_STATISTICS:
            for c in classes + ["ALL_FALL"]:
                pred = (is_fall_class if c == "ALL_FALL" else (lambda a, c=c: a == c))
                by_class_rows.append({"class": c, "variant": v, "statistic": st,
                                      **summarize(scores(v, st, pred))})
            s_static = _clean(scores(v, st, lambda a: a == "static"))
            s_fall = _clean(scores(v, st, is_fall_class))
            s_nonfall = _clean(scores(v, st, lambda a: not is_fall_class(a)))
            for comp, neg in (("static_vs_fall", s_static), ("nonfall_vs_fall", s_nonfall)):
                auc, lo, hi = bootstrap_auc(neg, s_fall, cfg["bootstrap_n"], cfg["random_seed"])
                roc_rows.append({"variant": v, "statistic": st, "comparison": comp,
                                 "auc": auc, "ci_low": lo, "ci_high": hi,
                                 "n_neg": int(neg.size), "n_pos": int(s_fall.size)})

            cands = threshold_candidates(s_static, s_fall, cfg)
            loo = loo_rates(s_static, s_fall, cfg)
            all_cands[(v, st)] = (cands, loo)
            points = {}
            for m in CANDIDATE_METHODS:
                T = cands[m]
                tpr, fpr = rates(T, s_static, s_fall)
                points[m] = (fpr, tpr)
                row = {"variant": v, "statistic": st,
                       "is_decision": bool(v == DECISION_VARIANT and st == stat_key),
                       "candidate": m, "T": T, "tpr": tpr, "fpr": fpr,
                       "loo_tpr": loo[m]["tpr"], "loo_fpr": loo[m]["fpr"]}
                for fc in fall_classes:
                    row[f"tpr_{fc}"] = rates(T, [], scores(v, st, lambda a, fc=fc: a == fc))[0]
                for ac in adl_classes:
                    row[f"below_{ac}"] = rates(T, [], scores(v, st, lambda a, ac=ac: a == ac))[0]
                cand_rows.append(row)
            y = np.r_[np.zeros(s_static.size), np.ones(s_fall.size)]
            fpr_c, tpr_c, _ = roc_curve(y, -np.r_[s_static, s_fall])
            auc_sf = next(r["auc"] for r in roc_rows if r["variant"] == v
                          and r["statistic"] == st and r["comparison"] == "static_vs_fall")
            roc_curves[v][st] = {"fpr": fpr_c, "tpr": tpr_c, "auc": auc_sf, "points": points}
        print(f"    [INFO] {v}: done")

    # energy log ratio (report only; higher = more fall-like)
    e_of = {tr["trial_id"]: (tr["coarse"]["energy_log_ratio"] if tr["coarse"] is not None
                             else float("nan")) for tr in gated}
    e_static = _clean([e_of[tr["trial_id"]] for tr in gated if tr["activity"] == "static"])
    e_fall = _clean([e_of[tr["trial_id"]] for tr in gated if is_fall_class(tr["activity"])])
    e_nonfall = _clean([e_of[tr["trial_id"]] for tr in gated
                        if not is_fall_class(tr["activity"])])
    for comp, neg in (("static_vs_fall", e_static), ("nonfall_vs_fall", e_nonfall)):
        auc, lo, hi = bootstrap_auc(neg, e_fall, cfg["bootstrap_n"], cfg["random_seed"],
                                    sign=1.0)
        roc_rows.append({"variant": "energy_log_ratio", "statistic": "half",
                         "comparison": comp, "auc": auc, "ci_low": lo, "ci_high": hi,
                         "n_neg": int(neg.size), "n_pos": int(e_fall.size)})
    for c in classes + ["ALL_FALL"]:
        vals = [e_of[tr["trial_id"]] for tr in gated
                if (is_fall_class(tr["activity"]) if c == "ALL_FALL" else tr["activity"] == c)]
        by_class_rows.append({"class": c, "variant": "energy_log_ratio", "statistic": "half",
                              **summarize(vals)})

    # 5-6. decision statistic: recommendation and verdict on 0.7
    cands, loo = all_cands[(DECISION_VARIANT, stat_key)]
    rec = recommend(cands, loo, cfg)
    sup = supports_fixed(loo, rec, cfg)
    print(f"[INFO] candidates ({DECISION_VARIANT}, {stat_key}): "
          + ", ".join(f"{m}={cands[m]:.4f}" for m in CANDIDATE_METHODS))
    print("[INFO] LOO: " + ", ".join(f"{m} tpr={loo[m]['tpr']:.3f} fpr={loo[m]['fpr']:.3f}"
                                     for m in CANDIDATE_METHODS))
    print(f"[INFO] recommended: {rec['method']} T={rec['T']:.4f} weak={rec['weak']} "
          f"supports_0_7={sup}")
    if rec["weak"]:
        print(f"[WARN] no candidate meets LOO FPR <= {cfg['max_static_fpr']}; "
              f"recommendation is weak")

    method = cfg["threshold_method"]
    T_coarse = (rec["T"] if method == "auto" else
                float(cfg["fixed_threshold"]) if method == "fixed" else float(cands[method]))

    # 7. fine thresholds from static, then localize every trial
    static_tr = [tr for tr in gated if tr["activity"] == "static" and tr["curves"] is not None]
    static_search = [np.asarray(tr["curves"]["s_ref"])[_search_mask(tr["curves"], cfg)]
                     for tr in static_tr]
    static_peak = [localize_event(tr["curves"], cfg, None)["r_peak"] for tr in static_tr]
    T_fine, sefd = fine_thresholds(static_search, static_peak, cfg)
    if not (_is_finite(T_fine) and _is_finite(sefd)):
        print("[ERROR] could not derive T_fine / static_energy_flag_dex from static trials")
        sys.exit(1)
    print(f"[INFO] T_fine={T_fine:.4f}  static_energy_flag_dex={sefd:.4f}")

    gated_keys = [f"{tr['activity']}/{tr['file']}" for tr in gated]
    fingerprint = data_fingerprint(gated_keys, exclude)
    thr = {"T_coarse": T_coarse, "threshold_method": method, "T_fine": T_fine,
           "static_energy_flag_dex": sefd, "config_hash": chash,
           "data_fingerprint": fingerprint, "exclude_classes": exclude}

    fine_rows, fall_outcomes = [], []
    for tr in gated:
        meta = tr["meta"]
        loc = localize_event(tr["curves"], cfg, T_fine) if tr["curves"] is not None else None
        status, flags = trial_status(tr["activity"], meta, tr["coarse"], loc, thr, cfg)
        roles = None
        if loc is not None and loc["segment_found"]:
            roles = window_roles(meta["window_starts"], meta["win_len"], meta["fs"],
                                 (loc["onset"], loc["offset"]), loc["peak"], cfg)
        status, flags, excluded = predicted_outcome(tr["activity"], status, flags, roles, cfg)
        if is_fall_class(tr["activity"]):
            fall_outcomes.append((tr["activity"], status, excluded))
        lo = loc or {}
        c = tr["coarse"] or {}
        fine_rows.append({
            "trial_id": tr["trial_id"], "file": tr["file"], "activity": tr["activity"],
            "fs": meta["fs"], "duration": trial_duration_sec(meta),
            "s_coarse": c.get("s_coarse", float("nan")),
            "coarse_changed": bool(_is_finite(c.get("s_coarse"))
                                   and c["s_coarse"] < T_coarse),
            "r_peak": lo.get("r_peak", float("nan")), "t_peak": lo.get("peak", float("nan")),
            "onset": lo.get("onset", float("nan")), "offset": lo.get("offset", float("nan")),
            "onset_sim": lo.get("onset_sim", float("nan")),
            "s_ref_min": lo.get("s_ref_min", float("nan")),
            "s_ref_min_search": lo.get("s_ref_min_search", float("nan")),
            "segment_found": bool(lo.get("segment_found", False)),
            "sim_confirmed": bool(lo.get("sim_confirmed", False)),
            "status": status, "flags": ";".join(flags), "excluded": excluded,
            "n_fall_windows": roles.count("fall") if roles is not None else 0,
        })
    psc = predicted_status_counts(fall_outcomes, cfg)
    print(f"[INFO] predicted fall excluded_frac={psc['excluded_frac']:.3f}")

    # fine_summary.csv: per class (+ ALL_FALL)
    summary_rows = []
    for c in classes + ["ALL_FALL"]:
        rows = [r for r in fine_rows
                if (is_fall_class(r["activity"]) if c == "ALL_FALL" else r["activity"] == c)]
        if not rows:
            continue
        arr = lambda k: np.array([r[k] for r in rows], dtype=np.float64)  # noqa: E731
        dur = arr("offset") - arr("onset")
        d_on = np.abs(arr("onset") - arr("onset_sim"))
        srow = {"class": c, "n": len(rows),
                "share_segment_found": float(np.mean([r["segment_found"] for r in rows])),
                "share_sim_confirmed": float(np.mean([r["sim_confirmed"] for r in rows])),
                "share_r_peak_ge_flag": float(np.mean(
                    [_is_finite(r["r_peak"]) and r["r_peak"] >= sefd for r in rows]))}
        for name, a in (("r_peak", arr("r_peak")), ("s_ref_min", arr("s_ref_min")),
                        ("onset", arr("onset")), ("offset", arr("offset")),
                        ("duration", dur)):
            fa = _clean(a)
            srow[f"{name}_median"] = float(np.median(fa)) if fa.size else float("nan")
            srow[f"{name}_min"] = float(fa.min()) if fa.size else float("nan")
            srow[f"{name}_max"] = float(fa.max()) if fa.size else float("nan")
        fd = _clean(d_on)
        srow["median_abs_onset_minus_onset_sim"] = float(np.median(fd)) if fd.size \
            else float("nan")
        for s in FINE_STATUS_KEYS:
            srow[f"n_{s}"] = sum(1 for r in rows if r["status"] == s)
        srow["n_RESCUE_SIM"] = sum(1 for r in rows if "RESCUE_SIM" in r["flags"].split(";"))
        srow["n_RESCUE_ENERGY"] = sum(1 for r in rows
                                      if "RESCUE_ENERGY" in r["flags"].split(";"))
        srow["n_excluded"] = sum(1 for r in rows if r["excluded"])
        summary_rows.append(srow)

    # 8. thresholds.json
    thresholds = {
        "version": cfg["version"],
        "config_hash": chash,
        "descriptor": cfg["descriptor"],
        "coarse_statistic": stat_key,
        "candidates": {m: cands[m] for m in CANDIDATE_METHODS},
        "loo": {m: {"tpr": loo[m]["tpr"], "fpr": loo[m]["fpr"]} for m in CANDIDATE_METHODS},
        "recommended": {"method": rec["method"], "T": rec["T"]},
        "weak": rec["weak"],
        "supports_0_7": sup,
        "T_fine": T_fine,
        "static_energy_flag_dex": sefd,
        "counts": counts,
        "predicted_status_counts": psc,
        "data_fingerprint": fingerprint,
        "exclude_classes": exclude,
        "caveats": [
            f"Thresholds are calibrated on the same trials they are applied to "
            f"({counts['static']} static, {counts['fall']} fall); LOO only refits the "
            f"threshold, descriptor and sub-window parameters were chosen on the same data.",
            "With ~10 static trials the 5th percentile is essentially the smallest one or two "
            "values and FPR moves in steps of about 0.1; bootstrap CIs are wide.",
            "T_fine and static_energy_flag_dex are in-sample only (no LOO).",
            "Thresholds are specific to this room and TX/RX placement; re-run "
            "calibrate_threshold.py whenever data is added or the setup changes.",
        ],
    }

    # write reports
    out_dir.mkdir(parents=True, exist_ok=True)
    reporting.write_csv(per_trial_rows, out_dir / "coarse_similarity_per_trial.csv")
    reporting.write_csv(by_class_rows, out_dir / "coarse_similarity_by_class.csv",
                        columns=("class", "variant", "statistic") + SUMMARY_COLS)
    reporting.write_csv(roc_rows, out_dir / "roc_auc.csv")
    reporting.write_csv(cand_rows, out_dir / "threshold_candidates.csv")
    reporting.write_csv(summary_rows, out_dir / "fine_summary.csv")
    reporting.write_csv(fine_rows, out_dir / "fine_per_trial.csv")
    reporting.write_json(thresholds, out_dir / "thresholds.json")
    print(f"[SAVED] {out_dir / 'thresholds.json'}")
    print(f"[SAVED] {out_dir}: coarse_similarity_per_trial.csv, coarse_similarity_by_class.csv, "
          f"roc_auc.csv, threshold_candidates.csv, fine_summary.csv, fine_per_trial.csv")

    plots = out_dir / "plots"
    for v in variants:
        values = {st: {c: scores(v, st, lambda a, c=c: a == c) for c in classes}
                  for st in COARSE_STATISTICS}
        cand_lines = {st: all_cands[(v, st)][0] for st in COARSE_STATISTICS}
        reporting.plot_similarity_boxplot(plots / f"similarity_boxplot_{v}.png", values,
                                          cand_lines, f"{v}: per-class cosine similarity")
        reporting.plot_roc(plots / f"roc_{v}.png", roc_curves[v],
                           f"{v}: static vs fall (score = -s)")
    print(f"[SAVED] {plots}")
    return thresholds


if __name__ == "__main__":
    main()
