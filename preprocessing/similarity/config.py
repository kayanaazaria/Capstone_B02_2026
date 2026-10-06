"""Shared config for similarity-based labeling (sim_v1).

Change parameters here, not in individual scripts. This module never
imports the v1 pipeline: callers pass the v1 constants in explicitly
(see SIMILARITY_DESIGN.md section 6 step 8).
"""
import hashlib
import json
import math
from pathlib import Path

SIMILARITY_CONFIG = {
    "version": "sim_v1",
    # representation
    "descriptor": "temporal_std",
    # coarse
    "coarse_statistic": "overlap_min",          # "half" | "overlap_min" | "thirds_min"
    "coarse_overlap_centers_sec": [1.5, 2.0, 2.5],
    "coarse_overlap_half_sec": 1.5,
    "coarse_min_segment_sec": 1.0,
    # threshold selection
    "threshold_method": "auto",                 # "auto" | "fixed" | "static_p5" | "youden" | "static_mean_k_std"
    "fixed_threshold": 0.7,
    "static_percentile": 5.0,
    "static_k_std": 2.0,
    "max_static_fpr": 0.10,
    "bootstrap_n": 2000,
    "random_seed": 42,
    # fine localization
    "sub_window_sec": 0.4,
    "sub_hop_sec": 0.1,
    "baseline_start_sec": 0.1,
    "baseline_end_sec": 0.6,
    "energy_floor_dex": 0.3,
    "onset_frac": 0.3,
    "offset_frac": 0.3,
    "offset_hold_sec": 0.3,
    "min_fall_duration_sec": 0.3,
    "max_fall_duration_sec": 1.5,
    "fine_sim_percentile": 5.0,
    "static_energy_flag_percentile": 90.0,
    "min_trial_sec": 3.0,
    # labeling / slicing
    "fall_min_coverage": 0.6,
    "fall_require_peak": True,
    "nonfall_max_overlap_sec": 0.1,
    "prefall_policy": "drop",                   # "drop" | "relabel" | "keep_fall"
    "prefall_label": "prefall_static",
    "postfall_policy": "drop",                  # "drop" | "relabel" | "keep_fall"
    "postfall_label": "postfall_lying",
    "ambiguous_policy": "drop",                 # "drop" | "keep_fall"
    "fall_review_policy": "exclude",            # "exclude" | "keep_all_as_fall"
    "partial_policy": "use_segment",            # "use_segment" | "review" (-> fall_review_policy)
    "static_flag_policy": "keep",               # "keep" | "exclude"
    # reporting
    "plot_localization": "falls_and_flagged",   # "falls_and_flagged" | "all" | "none"
    "max_fall_exclusion_frac": 0.15,            # WARN threshold only, not hashed
}

# v1 processing constants that change the signal or the window grid.
V1_CONSTANT_KEYS = (
    "DC_EMA_TAU_SEC", "BUTTER_ORDER", "BUTTER_CUTOFF", "WINDOW_SEC", "STRIDE_SEC",
)

# Keys that change calibrated thresholds (section 6 step 8). Labeling-only,
# reporting-only and threshold_method keys are deliberately left out.
HASH_KEYS = (
    "descriptor", "coarse_statistic", "coarse_overlap_centers_sec",
    "coarse_overlap_half_sec", "coarse_min_segment_sec", "fixed_threshold",
    "static_percentile", "static_k_std", "max_static_fpr", "sub_window_sec",
    "sub_hop_sec", "baseline_start_sec", "baseline_end_sec",
    "fine_sim_percentile", "static_energy_flag_percentile",
) + V1_CONSTANT_KEYS

# v1-equivalent ablation (section 7): every gated trial keeps all its v1
# windows with the folder label. Only unhashed policy keys are touched.
V1_EQUIVALENT = dict(prefall_policy="keep_fall", postfall_policy="keep_fall",
                     ambiguous_policy="keep_fall", fall_review_policy="keep_all_as_fall",
                     partial_policy="use_segment", static_flag_policy="keep")

# The in-memory thresholds contract (PLAN.md NIT 1). relabel.load_thresholds
# returns exactly these keys; trial_status / relabel_trial read only these.
THR_KEYS = (
    "T_coarse", "threshold_method", "T_fine", "static_energy_flag_dex",
    "config_hash", "data_fingerprint", "exclude_classes",
)

# ── Closed sets ─────────────────────────────────────────────
GATE_STATUSES = (
    "TOO_FEW_ROWS", "INTERP_FAILED", "REJECTED_DURATION",
    "REJECTED_SAMPLE_RATE", "NO_WINDOWS", "ERROR",
)
FALL_REVIEW_STATUSES = (
    "REVIEW_TOO_SHORT", "ERROR_SIMILARITY", "REVIEW_NO_EVENT", "REVIEW_NO_FALL_WINDOW",
)
STATUSES = GATE_STATUSES + (
    "REVIEW_TOO_SHORT", "ERROR_SIMILARITY", "REVIEW_NO_EVENT", "OK",
    "PARTIAL_COARSE_ONLY", "PARTIAL_FINE_ONLY", "REVIEW_NO_FALL_WINDOW",
    "STATIC_FLAGGED", "STATIC_OK", "ADL_REPORT_ONLY",
)
FLAGS = (
    "NAN_SIM", "BASELINE_ZERO", "BASELINE_CONTAMINATED", "ONSET_AT_SEARCH_START",
    "OFFSET_CAPPED", "RESCUE_SIM", "RESCUE_ENERGY", "LOW_COARSE_SIM", "ENERGY_EVENT",
)
ROLES = ("fall", "prefall", "postfall", "ambiguous", "full")

DESCRIPTORS = ("temporal_std",)
COARSE_STATISTICS = ("half", "overlap_min", "thirds_min")
CANDIDATE_METHODS = ("fixed", "static_p5", "youden", "static_mean_k_std")
THRESHOLD_METHODS = ("auto",) + CANDIDATE_METHODS
PREFALL_POLICIES = ("drop", "relabel", "keep_fall")
POSTFALL_POLICIES = ("drop", "relabel", "keep_fall")
AMBIGUOUS_POLICIES = ("drop", "keep_fall")
FALL_REVIEW_POLICIES = ("exclude", "keep_all_as_fall")
PARTIAL_POLICIES = ("use_segment", "review")
STATIC_FLAG_POLICIES = ("keep", "exclude")
PLOT_LOCALIZATION = ("falls_and_flagged", "all", "none")

ALLOWED_VALUES = {
    "descriptor": DESCRIPTORS,
    "coarse_statistic": COARSE_STATISTICS,
    "threshold_method": THRESHOLD_METHODS,
    "prefall_policy": PREFALL_POLICIES,
    "postfall_policy": POSTFALL_POLICIES,
    "ambiguous_policy": AMBIGUOUS_POLICIES,
    "fall_review_policy": FALL_REVIEW_POLICIES,
    "partial_policy": PARTIAL_POLICIES,
    "static_flag_policy": STATIC_FLAG_POLICIES,
    "plot_localization": PLOT_LOCALIZATION,
}

THRESHOLDS_PATH = (
    Path(__file__).resolve().parents[1]
    / "similarity_results" / "calibration" / "thresholds.json"
)


# ── Validation ──────────────────────────────────────────────
def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _num(cfg, key):
    """Return cfg[key] as a finite float or raise ValueError naming the key."""
    v = cfg[key]
    if not _is_number(v) or not math.isfinite(v):
        raise ValueError(f"{key} must be a finite number, got {v!r}")
    return float(v)


def _positive(cfg, key):
    v = _num(cfg, key)
    if v <= 0:
        raise ValueError(f"{key} must be > 0, got {v!r}")
    return v


def _in_range(cfg, key, lo, hi, lo_open=False, hi_open=False):
    v = _num(cfg, key)
    if (v < lo or (lo_open and v == lo)) or (v > hi or (hi_open and v == hi)):
        lb = "(" if lo_open else "["
        rb = ")" if hi_open else "]"
        raise ValueError(f"{key} must be in {lb}{lo}, {hi}{rb}, got {v!r}")
    return v


def validate_config(cfg, v1_constants):
    """Check every section 9 rule. Raises ValueError naming the bad key."""
    for key in SIMILARITY_CONFIG:
        if key not in cfg:
            raise ValueError(f"missing config key: {key}")
    for key in V1_CONSTANT_KEYS:
        if key not in v1_constants:
            raise ValueError(f"missing v1 constant: {key}")

    if not isinstance(cfg["version"], str) or not cfg["version"]:
        raise ValueError(f"version must be a non-empty str, got {cfg['version']!r}")

    for key, allowed in ALLOWED_VALUES.items():
        if cfg[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, got {cfg[key]!r}")

    # coarse
    centers = cfg["coarse_overlap_centers_sec"]
    if (not isinstance(centers, (list, tuple)) or len(centers) == 0
            or not all(_is_number(c) and math.isfinite(c) and c > 0 for c in centers)):
        raise ValueError(
            f"coarse_overlap_centers_sec must be a non-empty list of numbers > 0, got {centers!r}"
        )
    _positive(cfg, "coarse_overlap_half_sec")
    _positive(cfg, "coarse_min_segment_sec")

    # threshold selection
    _in_range(cfg, "fixed_threshold", -1.0, 1.0)
    for key in ("static_percentile", "fine_sim_percentile", "static_energy_flag_percentile"):
        _in_range(cfg, key, 0.0, 100.0, lo_open=True, hi_open=True)
    k = _num(cfg, "static_k_std")
    if k < 0:
        raise ValueError(f"static_k_std must be >= 0, got {k!r}")
    _in_range(cfg, "max_static_fpr", 0.0, 1.0)
    bn = cfg["bootstrap_n"]
    if not isinstance(bn, int) or isinstance(bn, bool) or bn < 1:
        raise ValueError(f"bootstrap_n must be an int >= 1, got {bn!r}")
    seed = cfg["random_seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"random_seed must be an int, got {seed!r}")

    # fine localization: durations
    for key in ("sub_window_sec", "sub_hop_sec", "baseline_start_sec", "baseline_end_sec",
                "offset_hold_sec", "min_fall_duration_sec", "max_fall_duration_sec",
                "min_trial_sec"):
        _positive(cfg, key)
    if cfg["sub_hop_sec"] > cfg["sub_window_sec"]:
        raise ValueError(
            f"sub_hop_sec ({cfg['sub_hop_sec']}) must be <= sub_window_sec ({cfg['sub_window_sec']})"
        )
    if not cfg["baseline_start_sec"] < cfg["baseline_end_sec"]:
        raise ValueError(
            f"baseline_start_sec ({cfg['baseline_start_sec']}) must be < "
            f"baseline_end_sec ({cfg['baseline_end_sec']})"
        )
    if cfg["baseline_end_sec"] > 1.0:
        raise ValueError(f"baseline_end_sec must be <= 1.0, got {cfg['baseline_end_sec']!r}")
    window_sec = v1_constants["WINDOW_SEC"]
    if cfg["min_fall_duration_sec"] > cfg["max_fall_duration_sec"]:
        raise ValueError(
            f"min_fall_duration_sec ({cfg['min_fall_duration_sec']}) must be <= "
            f"max_fall_duration_sec ({cfg['max_fall_duration_sec']})"
        )
    if cfg["max_fall_duration_sec"] > window_sec:
        raise ValueError(
            f"max_fall_duration_sec ({cfg['max_fall_duration_sec']}) must be <= "
            f"WINDOW_SEC ({window_sec})"
        )
    e = _num(cfg, "energy_floor_dex")
    if e < 0:
        raise ValueError(f"energy_floor_dex must be >= 0, got {e!r}")

    # fractions
    for key in ("onset_frac", "offset_frac", "fall_min_coverage"):
        _in_range(cfg, key, 0.0, 1.0, lo_open=True)

    # labeling
    if not isinstance(cfg["fall_require_peak"], bool):
        raise ValueError(f"fall_require_peak must be a bool, got {cfg['fall_require_peak']!r}")
    n = _num(cfg, "nonfall_max_overlap_sec")
    if n < 0:
        raise ValueError(f"nonfall_max_overlap_sec must be >= 0, got {n!r}")
    for key in ("prefall_label", "postfall_label"):
        lab = cfg[key]
        if not isinstance(lab, str) or not lab:
            raise ValueError(f"{key} must be a non-empty str, got {lab!r}")
        if lab.lower().startswith("fall"):
            raise ValueError(f"{key} must not start with 'fall', got {lab!r}")

    # reporting
    _in_range(cfg, "max_fall_exclusion_frac", 0.0, 1.0)


# ── Hashes ──────────────────────────────────────────────────
def _sha12(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def config_hash(cfg, v1_constants):
    """First 12 hex of sha256 over the HASH_KEYS subset (section 6 step 8)."""
    sub = {}
    for key in HASH_KEYS:
        src = v1_constants if key in V1_CONSTANT_KEYS else cfg
        if key not in src:
            raise ValueError(f"missing config key for hash: {key}")
        v = src[key]
        sub[key] = list(v) if isinstance(v, tuple) else v
    return _sha12(json.dumps(sub, sort_keys=True))


def data_fingerprint(trial_keys, exclude_classes):
    """First 12 hex of sha256 over the sorted '<activity>/<file>' keys of the
    gated, non-excluded trials plus the sorted exclude list."""
    payload = {
        "trials": sorted(trial_keys),
        "exclude_classes": sorted(exclude_classes),
    }
    return _sha12(json.dumps(payload))
