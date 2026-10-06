"""Fine localization of the fall event (SIMILARITY_DESIGN.md section 5,
PLAN.md NIT 4 and NIT 5)."""
import numpy as np

from .descriptors import cosine, temporal_std, zscore

EPS = 1e-12
TAIL_SEC = 0.5
_TOL = 1e-9   # float tolerance when comparing center times


def _V(F_seg):
    """mean_k var_t F[S, k] (ddof=0); mean removed inside the segment."""
    if F_seg.shape[0] == 0:
        return float("nan")
    return float(np.mean(np.var(F_seg, axis=0)))


def _desc(F_seg):
    return zscore(temporal_std(F_seg))


def fine_curves(F, fs, cfg):
    """Energy and similarity curves over sub-windows of length sub_window_sec
    and hop sub_hop_sec.

    Returns dict(t, starts, r_E, s_ref, s_adj, V_base, V_tail, T, fs, flags).
    flags may contain BASELINE_ZERO and BASELINE_CONTAMINATED.
    """
    F = np.asarray(F, dtype=np.float64)
    T = len(F)
    n_w = int(round(cfg["sub_window_sec"] * fs))
    n_h = max(1, int(round(cfg["sub_hop_sec"] * fs)))
    starts = np.arange(0, T - n_w + 1, n_h, dtype=np.int64) if n_w >= 1 and T >= n_w \
        else np.zeros(0, dtype=np.int64)
    t = (starts + n_w / 2) / fs

    b0 = int(round(cfg["baseline_start_sec"] * fs))
    b1 = int(round(cfg["baseline_end_sec"] * fs))
    B = F[b0:b1]
    V_base = _V(B)
    desc_B = _desc(B)

    flags = []
    if not np.isfinite(V_base) or V_base < EPS:
        flags.append("BASELINE_ZERO")
    V_base_c = max(V_base, EPS) if np.isfinite(V_base) else EPS

    n_tail = int(round(TAIL_SEC * fs))
    V_tail = _V(F[max(0, T - n_tail):])
    V_tail_c = max(V_tail, EPS) if np.isfinite(V_tail) else EPS
    if np.log10(V_base_c / V_tail_c) > cfg["energy_floor_dex"]:
        flags.append("BASELINE_CONTAMINATED")

    r_E = np.empty(len(starts))
    s_ref = np.empty(len(starts))
    s_adj = np.empty(len(starts))
    for i, s in enumerate(starts):
        S = F[s:s + n_w]
        r_E[i] = np.log10(max(_V(S), EPS) / V_base_c)
        d = _desc(S)
        s_ref[i] = cosine(d, desc_B)
        s_adj[i] = cosine(d, _desc(F[s - n_w:s])) if s - n_w >= 0 else np.nan

    return {
        "t": t, "starts": starts, "r_E": r_E, "s_ref": s_ref, "s_adj": s_adj,
        "V_base": V_base, "V_tail": V_tail, "T": T, "fs": float(fs),
        "flags": flags,
    }


def _nanmin_or_nan(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or np.all(np.isnan(x)):
        return float("nan")
    return float(np.nanmin(x))


def localize_event(curves, cfg, T_fine):
    """Localize one dominant event around the energy peak (section 5 steps 1-8).

    Returns dict(onset, peak, offset, r_peak, s_ref_min, s_ref_min_search,
    onset_sim, segment_found, sim_confirmed, flags). When no segment is
    found, onset/offset/s_ref_min are NaN, peak/r_peak are still reported.
    s_ref_min_search is nanmin(s_ref) over the whole search region (the
    per-static-trial statistic T_fine is calibrated on).
    """
    t = np.asarray(curves["t"], dtype=np.float64)
    r_E = np.asarray(curves["r_E"], dtype=np.float64)
    s_ref = np.asarray(curves["s_ref"], dtype=np.float64)
    duration = curves["T"] / curves["fs"]
    floor = cfg["energy_floor_dex"]
    T_fine = float("nan") if T_fine is None else float(T_fine)

    flags = list(curves.get("flags", []))
    out = {
        "onset": float("nan"), "peak": float("nan"), "offset": float("nan"),
        "r_peak": float("nan"), "s_ref_min": float("nan"),
        "s_ref_min_search": float("nan"), "onset_sim": float("nan"),
        "segment_found": False, "sim_confirmed": False, "flags": flags,
    }

    # 1. search region
    search = np.flatnonzero(t >= cfg["baseline_end_sec"] - _TOL)
    if search.size == 0 or np.all(np.isnan(s_ref[search])):
        flags.append("NAN_SIM")
    if search.size == 0:
        return out

    out["s_ref_min_search"] = _nanmin_or_nan(s_ref[search])
    below = search[s_ref[search] < T_fine] if np.isfinite(T_fine) else np.zeros(0, int)
    if below.size:
        out["onset_sim"] = float(t[below[0]])

    # 2. peak
    rs = r_E[search]
    if np.all(np.isnan(rs)):
        return out
    i_star = int(search[int(np.nanargmax(rs))])
    r_peak = float(r_E[i_star])
    t_peak = float(t[i_star])
    out["r_peak"], out["peak"] = r_peak, t_peak
    if not r_peak >= floor:
        return out

    # 3. levels
    level_on = max(floor, cfg["onset_frac"] * r_peak)
    level_off = max(floor, cfg["offset_frac"] * r_peak)
    s0 = int(search[0])
    n = len(t)

    # 4. onset: walk backward while r_E >= level_on
    j = i_star
    while j - 1 >= s0 and r_E[j - 1] >= level_on:
        j -= 1
    if j == s0:
        onset = float(cfg["baseline_end_sec"])
        flags.append("ONSET_AT_SEARCH_START")
    else:
        onset = float(t[j])

    # 5. offset: first j where r_E < level_off holds for offset_hold hops;
    #    a below-level run that reaches the curve end counts as held (NIT 5)
    n_hold = max(1, int(round(cfg["offset_hold_sec"] / cfg["sub_hop_sec"])))
    offset = float(t[n - 1])
    j = i_star + 1
    while j < n:
        if r_E[j] < level_off:
            k = j
            while k < n and r_E[k] < level_off and k - j < n_hold:
                k += 1
            if k - j >= n_hold or k == n:
                offset = float(t[j - 1])
                break
            j = k
        else:
            j += 1

    # 6. duration limits
    D = cfg["max_fall_duration_sec"]
    d = cfg["min_fall_duration_sec"]
    if offset - onset > D + _TOL:
        onset2 = max(onset, t_peak - D / 2)
        offset = min(offset, onset2 + D)
        onset = onset2
        flags.append("OFFSET_CAPPED")
    elif offset - onset < d - _TOL:
        # NIT 4: expand around the peak but keep the original span
        onset2 = max(0.0, min(onset, t_peak - d / 2))
        offset = min(duration, max(offset, t_peak + d / 2))
        onset = onset2

    out["onset"], out["offset"] = onset, offset
    out["segment_found"] = True

    # 7. similarity confirmation over centers in the closed segment
    in_seg = (t >= onset - _TOL) & (t <= offset + _TOL)
    s_ref_min = _nanmin_or_nan(s_ref[in_seg])
    out["s_ref_min"] = s_ref_min
    out["sim_confirmed"] = bool(np.isfinite(s_ref_min) and np.isfinite(T_fine)
                                and s_ref_min < T_fine)
    return out
