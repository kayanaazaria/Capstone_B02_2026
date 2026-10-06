"""Coarse per-recording similarity (SIMILARITY_DESIGN.md section 4)."""
import numpy as np

from .descriptors import DECISION_VARIANT, VARIANTS

EPS = 1e-12
STATS = ("half", "overlap_min", "thirds_min")


def _nanmin(values):
    vals = [v for v in values if np.isfinite(v)]
    return float(min(vals)) if vals else float("nan")


def half_segments(T):
    c = T // 2
    return slice(0, c), slice(c, T)


def overlap_segments(T, fs, cfg):
    """[(center_sec, P, Q)] for every center whose both sides are at least
    coarse_min_segment_sec long after clipping to [0, T)."""
    h = int(round(cfg["coarse_overlap_half_sec"] * fs))
    n_min = int(round(cfg["coarse_min_segment_sec"] * fs))
    out = []
    for c_sec in cfg["coarse_overlap_centers_sec"]:
        ci = int(round(c_sec * fs))
        p0, p1 = max(0, ci - h), min(ci, T)
        q0, q1 = max(ci, 0), min(ci + h, T)
        if p1 - p0 < n_min or q1 - q0 < n_min:
            continue
        out.append((float(c_sec), slice(p0, p1), slice(q0, q1)))
    return out


def thirds_segments(T):
    b1, b2 = T // 3, (2 * T) // 3
    return slice(0, b1), slice(b1, b2), slice(b2, T)


def energy_log_ratio(F, P, Q):
    """log10(max(e_P, e_Q) / min(e_P, e_Q)) with e = mean F^2 (eps-clamped)."""
    with np.errstate(all="ignore"):
        e_p = max(float(np.mean(F[P] ** 2)) if F[P].size else 0.0, EPS)
        e_q = max(float(np.mean(F[Q] ** 2)) if F[Q].size else 0.0, EPS)
    return float(np.log10(max(e_p, e_q) / min(e_p, e_q)))


def coarse_stats(A, F, fs, cfg):
    """Every variant x {half, overlap_min, thirds_min} as '<variant>__<stat>',
    plus s_half / s_overlap_min / s_thirds_min for the decision variant,
    s_coarse (the configured coarse_statistic), energy_log_ratio and
    overlap_centers_used (centers that survived the minimum-length rule)."""
    A = np.asarray(A, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    T = len(F)

    P_half, Q_half = half_segments(T)
    overlaps = overlap_segments(T, fs, cfg)
    T1, T2, T3 = thirds_segments(T)

    out = {}
    for name, fn in VARIANTS.items():
        out[f"{name}__half"] = float(fn(A, F, P_half, Q_half))
        out[f"{name}__overlap_min"] = _nanmin([fn(A, F, P, Q) for _, P, Q in overlaps])
        out[f"{name}__thirds_min"] = _nanmin([fn(A, F, T1, T2), fn(A, F, T2, T3)])

    out["s_half"] = out[f"{DECISION_VARIANT}__half"]
    out["s_overlap_min"] = out[f"{DECISION_VARIANT}__overlap_min"]
    out["s_thirds_min"] = out[f"{DECISION_VARIANT}__thirds_min"]
    out["s_coarse"] = out[f"s_{cfg['coarse_statistic']}"]
    out["energy_log_ratio"] = energy_log_ratio(F, P_half, Q_half)
    out["overlap_centers_used"] = [c for c, _, _ in overlaps]
    return out
