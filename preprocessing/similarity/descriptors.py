"""Segment descriptors and cosine-similarity variants (SIMILARITY_DESIGN.md section 3).

Pure numpy. A is the interpolated amplitude [T, 56] (before DC removal),
F is the v1 filtered signal [T, 56] (what make_windows slices). P and Q are
`slice` row ranges. Every variant returns a float in [-1, 1] or NaN.
"""
import warnings

import numpy as np


def _quiet(fn):
    """Run fn with numpy/RuntimeWarnings silenced (degenerate segments give NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(all="ignore"):
            return fn()


def cosine(u, v):
    """u.v / (|u||v|) as a float. NaN on a zero/non-finite norm or a size
    mismatch. Never raises."""
    try:
        u = np.asarray(u, dtype=np.float64).ravel()
        v = np.asarray(v, dtype=np.float64).ravel()
        if u.size == 0 or u.size != v.size:
            return float("nan")

        def _c():
            nu = np.linalg.norm(u)
            nv = np.linalg.norm(v)
            if not (np.isfinite(nu) and np.isfinite(nv)) or nu == 0 or nv == 0:
                return float("nan")
            c = float(np.dot(u, v) / (nu * nv))
            if not np.isfinite(c):
                return float("nan")
            return float(min(1.0, max(-1.0, c)))

        return _quiet(_c)
    except Exception:
        return float("nan")


def zscore(v):
    """(v - mean) / std across elements (ddof=0). NaN vector if std == 0."""
    v = np.asarray(v, dtype=np.float64)

    def _z():
        sd = np.std(v)
        if v.size == 0 or not np.isfinite(sd) or sd == 0:
            return np.full(v.shape, np.nan)
        return (v - np.mean(v)) / sd

    return _quiet(_z)


def temporal_std(F_seg):
    """Per-subcarrier std over time (ddof=0): sigma_k(S)."""
    return _quiet(lambda: np.std(np.asarray(F_seg, dtype=np.float64), axis=0))


def profile(A_seg):
    """Per-subcarrier mean over time."""
    return _quiet(lambda: np.mean(np.asarray(A_seg, dtype=np.float64), axis=0))


def diff_rms(A_seg):
    """Per-subcarrier RMS of the first difference over time. NaN if < 2 rows."""
    A_seg = np.asarray(A_seg, dtype=np.float64)
    if A_seg.shape[0] < 2:
        return np.full(A_seg.shape[1:], np.nan)
    return _quiet(lambda: np.sqrt(np.mean(np.diff(A_seg, axis=0) ** 2, axis=0)))


def _common_rows(X, P, Q):
    """X[P], X[Q] truncated to the same number of rows (flattened variants
    need equal-length vectors; halves can differ by one sample)."""
    a, b = X[P], X[Q]
    n = min(len(a), len(b))
    return a[:n], b[:n]


def _triu_corr(X):
    def _c():
        C = np.corrcoef(X, rowvar=False)
        return C[np.triu_indices(C.shape[0], k=1)]
    return _quiet(_c)


def _pc1(X):
    def _p():
        Xc = X - X.mean(axis=0)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        return vt[0]
    if X.shape[0] < 2:
        return np.full(X.shape[1], np.nan)
    try:
        return _quiet(_p)
    except np.linalg.LinAlgError:
        return np.full(X.shape[1], np.nan)


# ── Variants (one per section 3 row) ────────────────────────
def variant_v0_raw_profile(A, F, P, Q):
    return cosine(profile(A[P]), profile(A[Q]))


def variant_v0_raw_flat(A, F, P, Q):
    a, b = _common_rows(A, P, Q)
    return cosine(a, b)


def variant_v0_trial_centered(A, F, P, Q):
    mu = profile(A)
    return cosine(profile(A[P]) - mu, profile(A[Q]) - mu)


def variant_va_profile_pearson(A, F, P, Q):
    return cosine(zscore(profile(A[P])), zscore(profile(A[Q])))


def variant_vb_temporal_std(A, F, P, Q):
    return cosine(zscore(temporal_std(F[P])), zscore(temporal_std(F[Q])))


def variant_vb_diff_rms(A, F, P, Q):
    return cosine(zscore(diff_rms(A[P])), zscore(diff_rms(A[Q])))


def variant_vc_flat_centered(A, F, P, Q):
    a, b = _common_rows(F, P, Q)
    if len(a) == 0:
        return float("nan")
    return cosine(a - a.mean(axis=0), b - b.mean(axis=0))


def variant_vd_corr_matrix(A, F, P, Q):
    return cosine(_triu_corr(A[P]), _triu_corr(A[Q]))


def variant_ve_pc1(A, F, P, Q):
    c = cosine(_pc1(A[P]), _pc1(A[Q]))
    return float(abs(c)) if np.isfinite(c) else float("nan")


VARIANTS = {
    "v0_raw_profile": variant_v0_raw_profile,
    "v0_raw_flat": variant_v0_raw_flat,
    "v0_trial_centered": variant_v0_trial_centered,
    "va_profile_pearson": variant_va_profile_pearson,
    "vb_temporal_std": variant_vb_temporal_std,
    "vb_diff_rms": variant_vb_diff_rms,
    "vc_flat_centered": variant_vc_flat_centered,
    "vd_corr_matrix": variant_vd_corr_matrix,
    "ve_pc1": variant_ve_pc1,
}

DECISION_VARIANT = "vb_temporal_std"
