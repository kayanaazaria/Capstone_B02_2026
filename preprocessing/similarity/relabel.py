"""Trial status, window roles and relabeling (SIMILARITY_DESIGN.md sections 6
step 9, 7 and 9). The only place labels are created in similarity mode."""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .coarse import coarse_stats
from .config import (
    CANDIDATE_METHODS, FALL_REVIEW_STATUSES, FLAGS, THR_KEYS,
    config_hash, validate_config,
)
from .localize import fine_curves, localize_event

SEGMENT_STATUSES = ("OK", "PARTIAL_COARSE_ONLY", "PARTIAL_FINE_ONLY")

REASONS = {
    "TOO_FEW_ROWS": "v1 gate: too few valid rows",
    "INTERP_FAILED": "v1 gate: interpolation failed",
    "REJECTED_DURATION": "v1 gate: captured duration too long",
    "REJECTED_SAMPLE_RATE": "v1 gate: real sample rate too low",
    "NO_WINDOWS": "v1 gate: produced 0 windows",
    "ERROR": "v1 gate: processing error",
    "REVIEW_TOO_SHORT": "trial shorter than min_trial_sec: similarity not computed",
    "ERROR_SIMILARITY": "exception inside the similarity stage",
    "REVIEW_NO_EVENT": "no localized event: coarse unchanged and fine event weak/unconfirmed",
    "OK": "coarse change and similarity-confirmed fine event",
    "PARTIAL_COARSE_ONLY": "coarse change but fine event not similarity-confirmed",
    "PARTIAL_FINE_ONLY": "coarse unchanged but fine event rescued (similarity and/or energy)",
    "REVIEW_NO_FALL_WINDOW": "localized segment but no window qualifies as fall",
    "STATIC_FLAGGED": "static recording shows change (low coarse similarity and/or energy event)",
    "STATIC_OK": "static recording unchanged",
    "ADL_REPORT_ONLY": "ADL: similarity is report-only",
}


# ── Thresholds ──────────────────────────────────────────────
def _invalid(reason):
    return ValueError(f"invalid thresholds file: {reason}")


def _cos_value(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) \
            or not -1.0 <= x <= 1.0:
        raise _invalid(f"{name} must be a finite cosine value in [-1, 1], got {x!r}")
    return float(x)


def load_thresholds(path, cfg, v1_constants):
    """Load and validate thresholds.json, check the config hash and resolve
    T_coarse (section 6 step 9). Returns a dict with exactly THR_KEYS.

    Raises FileNotFoundError / ValueError with the section 9 messages (the
    caller prints them with an [ERROR] prefix and exits).
    """
    validate_config(cfg, v1_constants)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"thresholds file not found: {path} -- run calibrate_threshold.py first"
        )
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise _invalid(f"cannot parse JSON ({e})") from e
    if not isinstance(data, dict):
        raise _invalid("top level must be a JSON object")

    for key in ("config_hash", "coarse_statistic", "candidates", "recommended",
                "T_fine", "static_energy_flag_dex"):
        if key not in data:
            raise _invalid(f"missing key '{key}'")
    rec = data["recommended"]
    if not isinstance(rec, dict):
        raise _invalid("'recommended' must be an object")
    for key in ("method", "T"):
        if key not in rec:
            raise _invalid(f"missing key 'recommended.{key}'")
    cands = data["candidates"]
    if not isinstance(cands, dict):
        raise _invalid("'candidates' must be an object")

    if data["coarse_statistic"] != cfg["coarse_statistic"]:
        raise _invalid(
            f"coarse_statistic '{data['coarse_statistic']}' does not match "
            f"config '{cfg['coarse_statistic']}'"
        )

    # Candidates: finite cosines, except that a degenerate candidate (e.g.
    # Youden with < 2 distinct scores) may be null/NaN as long as it is not
    # the one selected below.
    for name, v in cands.items():
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        _cos_value(v, f"candidates.{name}")
    if rec["method"] not in CANDIDATE_METHODS:
        raise _invalid(f"recommended.method must be one of {CANDIDATE_METHODS}, "
                       f"got {rec['method']!r}")
    rec_T = _cos_value(rec["T"], "recommended.T")
    T_fine = _cos_value(data["T_fine"], "T_fine")
    sefd = data["static_energy_flag_dex"]
    if isinstance(sefd, bool) or not isinstance(sefd, (int, float)) or not math.isfinite(sefd):
        raise _invalid(f"static_energy_flag_dex must be finite, got {sefd!r}")

    expected = config_hash(cfg, v1_constants)
    if data["config_hash"] != expected:
        raise ValueError(
            f"stale calibration (hash {data['config_hash']}!={expected}) "
            f"-- re-run calibrate_threshold.py"
        )

    method = cfg["threshold_method"]
    if method == "auto":
        T_coarse = rec_T
    elif method == "fixed":
        T_coarse = float(cfg["fixed_threshold"])
    else:
        if method not in cands:
            raise _invalid(f"threshold_method '{method}' not in candidates")
        T_coarse = _cos_value(cands[method], f"candidates.{method}")

    fp = data.get("data_fingerprint")
    if fp is None:
        print("[WARN] thresholds has no data_fingerprint")
    excl = data.get("exclude_classes", [])
    if not isinstance(excl, list):
        raise _invalid("exclude_classes must be a list")

    thr = {
        "T_coarse": float(T_coarse),
        "threshold_method": method,
        "T_fine": T_fine,
        "static_energy_flag_dex": float(sefd),
        "config_hash": data["config_hash"],
        "data_fingerprint": fp,
        "exclude_classes": [str(c) for c in excl],
    }
    assert tuple(thr) == THR_KEYS
    return thr


# ── Status ──────────────────────────────────────────────────
def is_fall_class(activity):
    return activity.startswith("fall_")


def _sorted_flags(flags):
    s = set(flags)
    unknown = s - set(FLAGS)
    if unknown:
        raise ValueError(f"unknown flags: {sorted(unknown)}")
    return [f for f in FLAGS if f in s]


def _finite(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(x)


def coarse_changed(coarse, thr):
    """Strict s_coarse < T_coarse; NaN counts as not changed."""
    s = coarse.get("s_coarse") if coarse else None
    return bool(_finite(s) and s < thr["T_coarse"])


def trial_duration_sec(meta):
    fs = meta.get("fs")
    sig = meta.get("filtered")
    if sig is None:
        sig = meta.get("interp")
    if sig is None or not _finite(fs) or fs <= 0:
        return float("nan")
    return len(sig) / fs


def trial_status(activity, meta, coarse, loc, thr, cfg):
    """Rows 1-11 of the section 7 status table, first match wins.

    `coarse` / `loc` are the coarse_stats / localize_event dicts. Passing
    None for either (with a gate-OK, long-enough trial) means the similarity
    stage raised, i.e. row 3 (ERROR_SIMILARITY).
    """
    # row 1
    if meta.get("status") != "OK":
        return meta.get("status"), []
    # row 2
    dur = trial_duration_sec(meta)
    if not (_finite(dur) and dur >= cfg["min_trial_sec"]):
        return "REVIEW_TOO_SHORT", []
    # row 3
    if coarse is None or loc is None:
        return "ERROR_SIMILARITY", []

    flags = list(loc.get("flags", []))
    if not _finite(coarse.get("s_coarse")):
        flags.append("NAN_SIM")
    changed = coarse_changed(coarse, thr)
    r_peak = loc.get("r_peak")
    energy = bool(_finite(r_peak) and r_peak >= thr["static_energy_flag_dex"])
    sim = bool(loc.get("sim_confirmed"))

    if is_fall_class(activity):
        if not loc.get("segment_found"):                     # row 4
            return "REVIEW_NO_EVENT", _sorted_flags(flags)
        if changed and sim:                                   # row 5
            return "OK", _sorted_flags(flags)
        if changed:                                           # row 6
            return "PARTIAL_COARSE_ONLY", _sorted_flags(flags)
        if sim or energy:                                     # row 7
            if sim:
                flags.append("RESCUE_SIM")
            if energy:
                flags.append("RESCUE_ENERGY")
            return "PARTIAL_FINE_ONLY", _sorted_flags(flags)
        return "REVIEW_NO_EVENT", _sorted_flags(flags)        # row 8

    if activity == "static":
        if changed or energy:                                 # row 9
            if changed:
                flags.append("LOW_COARSE_SIM")
            if energy:
                flags.append("ENERGY_EVENT")
            return "STATIC_FLAGGED", _sorted_flags(flags)
        return "STATIC_OK", _sorted_flags(flags)              # row 10

    return "ADL_REPORT_ONLY", _sorted_flags(flags)            # row 11


# ── Window roles ────────────────────────────────────────────
def window_geometry(starts, win_len, fs, seg, t_peak):
    """(ws, we, coverage, contains_peak) arrays for half-open windows
    [s_k/fs, (s_k+L)/fs) against the closed segment seg = (onset, offset)."""
    starts = np.asarray(starts, dtype=np.float64)
    ws = starts / fs
    we = (starts + win_len) / fs
    onset, offset = float(seg[0]), float(seg[1])
    inter = np.clip(np.minimum(we, offset) - np.maximum(ws, onset), 0.0, None)
    cov = inter / (offset - onset)
    peak_in = (ws <= t_peak) & (t_peak < we)
    return ws, we, cov, peak_in


def window_roles(starts, win_len, fs, seg, t_peak, cfg):
    """Role per v1 window: fall -> prefall -> postfall -> ambiguous, first
    match wins (section 7)."""
    ws, we, cov, peak_in = window_geometry(starts, win_len, fs, seg, t_peak)
    onset, offset = float(seg[0]), float(seg[1])
    m = cfg["nonfall_max_overlap_sec"]
    roles = []
    for k in range(len(ws)):
        if cov[k] >= cfg["fall_min_coverage"] and (not cfg["fall_require_peak"] or peak_in[k]):
            roles.append("fall")
        elif we[k] <= onset + m:
            roles.append("prefall")
        elif ws[k] >= offset - m:
            roles.append("postfall")
        else:
            roles.append("ambiguous")
    return roles


# ── Relabeling ──────────────────────────────────────────────
@dataclass
class TrialResult:
    windows: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    roles: list = field(default_factory=list)
    start_sec: list = field(default_factory=list)
    status: str = ""
    flags: list = field(default_factory=list)
    excluded: bool = False
    report_row: dict = field(default_factory=dict)
    window_rows: list = field(default_factory=list)
    curve_rows: list = field(default_factory=list)


def _f(x):
    """Builtin float (NaN for None / non-finite)."""
    if x is None:
        return float("nan")
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _policy_label(role, activity, cfg):
    """Label for a window of a segment-labeled fall trial, or None to drop."""
    if role == "fall":
        return activity
    if role == "prefall":
        p = cfg["prefall_policy"]
        return None if p == "drop" else (cfg["prefall_label"] if p == "relabel" else activity)
    if role == "postfall":
        p = cfg["postfall_policy"]
        return None if p == "drop" else (cfg["postfall_label"] if p == "relabel" else activity)
    if role == "ambiguous":
        return None if cfg["ambiguous_policy"] == "drop" else activity
    raise ValueError(f"unknown role {role!r}")


def relabel_trial(activity, meta, windows, cfg, thr, *, source_file, trial_id):
    """Compute similarity, status and window roles for one trial and apply the
    policies. Called for every CSV, including gate failures (meta status !=
    'OK', windows [])."""
    windows = list(windows)
    status_in = meta.get("status")
    is_fall = is_fall_class(activity)
    fs = meta.get("fs")
    coarse = curves = loc = None
    seg_roles = None          # geometric roles, when a segment exists
    geom = None

    if status_in == "OK":
        starts = np.asarray(meta["window_starts"], dtype=np.int64)
        win_len = int(meta["win_len"])
        if len(starts) != len(windows):
            raise ValueError(
                f"{source_file}: {len(windows)} windows but {len(starts)} window_starts"
            )
    else:
        starts = np.zeros(0, dtype=np.int64)
        win_len = 0
        windows = []

    dur = trial_duration_sec(meta)
    status, flags = None, []

    if status_in != "OK":
        status, flags = trial_status(activity, meta, None, None, thr, cfg)
    elif not (_finite(dur) and dur >= cfg["min_trial_sec"]):
        print(f"    [WARN] {source_file}: duration {dur:.2f}s < min_trial_sec "
              f"{cfg['min_trial_sec']}s, similarity not computed")
        status, flags = trial_status(activity, meta, None, None, thr, cfg)
    else:
        substage = "coarse"
        try:
            F = np.asarray(meta["filtered"], dtype=np.float64)
            A = np.asarray(meta["interp"], dtype=np.float64)
            coarse = coarse_stats(A, F, fs, cfg)
            substage = "fine"
            curves = fine_curves(F, fs, cfg)
            substage = "localize"
            loc = localize_event(curves, cfg, thr["T_fine"])
            substage = "status"
            status, flags = trial_status(activity, meta, coarse, loc, thr, cfg)
            if loc["segment_found"]:
                substage = "roles"
                seg = (loc["onset"], loc["offset"])
                geom = window_geometry(starts, win_len, fs, seg, loc["peak"])
                seg_roles = window_roles(starts, win_len, fs, seg, loc["peak"], cfg)
        except Exception as e:
            print(f"    [ERROR] {source_file} failed at stage 'similarity:{substage}': {e}")
            coarse = curves = loc = None
            seg_roles = geom = None
            status, flags = trial_status(activity, meta, None, None, thr, cfg)

    if "NAN_SIM" in flags:
        print(f"    [WARN] {source_file}: NaN similarity")
    if "BASELINE_ZERO" in flags:
        print(f"    [WARN] {source_file}: zero baseline variance, clamped to eps")

    # ── Apply row 12 and the policies ────────────────────────
    n = len(windows)
    labels = [None] * n           # None = dropped
    out_roles = ["full"] * n
    excluded = False

    if status_in != "OK":
        pass
    elif is_fall:
        review = status in FALL_REVIEW_STATUSES
        if status in SEGMENT_STATUSES:
            if status != "OK" and cfg["partial_policy"] == "review":
                review = True
            elif "fall" not in seg_roles:                    # row 12
                status = "REVIEW_NO_FALL_WINDOW"
                flags = [f for f in flags if f not in ("RESCUE_SIM", "RESCUE_ENERGY")]
                review = True
            else:
                out_roles = list(seg_roles)
                labels = [_policy_label(r, activity, cfg) for r in seg_roles]
        if review:
            if cfg["fall_review_policy"] == "keep_all_as_fall":
                labels = [activity] * n
            else:
                excluded = True
                if seg_roles is not None:
                    out_roles = list(seg_roles)
    elif activity == "static":
        if status == "STATIC_FLAGGED" and cfg["static_flag_policy"] == "exclude":
            excluded = True
        else:
            labels = ["static"] * n
    else:
        labels = [activity] * n

    keep = [lab is not None for lab in labels]
    start_all = [float(s) / fs for s in starts] if n else []
    res = TrialResult(
        windows=[w for w, k in zip(windows, keep) if k],
        labels=[lab for lab in labels if lab is not None],
        roles=[r for r, k in zip(out_roles, keep) if k],
        start_sec=[s for s, k in zip(start_all, keep) if k],
        status=status,
        flags=list(flags),
        excluded=excluded,
    )

    if status_in == "OK" and (is_fall or activity == "static") \
            and (status not in ("OK", "STATIC_OK") or flags):
        print(f"    [FLAG] {source_file}: {status} {';'.join(flags)}")

    # ── Report rows ──────────────────────────────────────────
    file_name = str(source_file)
    if n:
        if geom is not None:
            ws, we, cov, peak_in = geom
        else:
            ws = np.asarray(start_all)
            we = (starts + win_len) / fs
            cov = np.full(n, np.nan)
            peak_in = np.zeros(n, dtype=bool)
        for k in range(n):
            res.window_rows.append({
                "trial_id": int(trial_id), "file": file_name, "activity": activity,
                "window_idx": k, "start_sec": float(ws[k]), "end_sec": float(we[k]),
                "coverage": float(cov[k]), "contains_peak": bool(peak_in[k]),
                "role": out_roles[k], "final_label": labels[k] if keep[k] else "",
                "kept": bool(keep[k]),
            })

    if curves is not None:
        for i in range(len(curves["t"])):
            res.curve_rows.append({
                "trial_id": int(trial_id), "file": file_name, "activity": activity,
                "t_sec": float(curves["t"][i]), "r_E_dex": float(curves["r_E"][i]),
                "s_ref": float(curves["s_ref"][i]), "s_adj": float(curves["s_adj"][i]),
            })

    row_roles = [r["role"] for r in res.window_rows]
    c = coarse or {}
    lo = loc or {}
    res.report_row = {
        "trial_id": int(trial_id), "file": file_name, "activity": activity,
        "fs": _f(fs), "duration": _f(dur),
        "s_half": _f(c.get("s_half")), "s_overlap_min": _f(c.get("s_overlap_min")),
        "s_thirds_min": _f(c.get("s_thirds_min")), "s_coarse": _f(c.get("s_coarse")),
        "T_coarse": _f(thr["T_coarse"]),
        "coarse_changed": coarse_changed(coarse, thr) if coarse is not None else None,
        "energy_log_ratio": _f(c.get("energy_log_ratio")),
        "r_peak": _f(lo.get("r_peak")), "t_peak": _f(lo.get("peak")),
        "onset": _f(lo.get("onset")), "offset": _f(lo.get("offset")),
        "onset_sim": _f(lo.get("onset_sim")), "s_ref_min": _f(lo.get("s_ref_min")),
        "T_fine": _f(thr["T_fine"]),
        "sim_confirmed": bool(lo["sim_confirmed"]) if loc is not None else None,
        "status": status, "flags": ";".join(flags),
        "n_windows": n,
        "n_fall": row_roles.count("fall"), "n_prefall": row_roles.count("prefall"),
        "n_postfall": row_roles.count("postfall"),
        "n_ambiguous": row_roles.count("ambiguous"), "n_full": row_roles.count("full"),
        "n_kept": len(res.labels), "excluded": excluded,
    }
    return res
