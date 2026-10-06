"""CSV/JSON writers and matplotlib plots for the similarity stage
(SIMILARITY_DESIGN.md section 10).

Writers let exceptions propagate (a report that cannot be written is fatal,
section 9). Plot functions never raise: they print
`[WARN] plot failed for <file>: <e>` and return False.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROLE_COLORS = {
    "fall": "tab:red",
    "prefall": "tab:blue",
    "postfall": "tab:green",
    "ambiguous": "tab:orange",
    "full": "tab:gray",
}
CANDIDATE_STYLES = {
    "fixed": ("black", "--"),
    "static_p5": ("tab:blue", "-"),
    "youden": ("tab:purple", "-."),
    "static_mean_k_std": ("tab:green", ":"),
}


# ── Writers ─────────────────────────────────────────────────
def to_builtin(obj):
    """Recursively convert numpy scalars/arrays to builtins. Non-finite
    floats become None so the JSON output stays strict."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_builtin(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.str_):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2)
    return path


def write_csv(rows, path, columns=None):
    """rows: list of dicts or a DataFrame. columns fixes the column order
    (missing keys become empty cells)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if columns is not None:
        df = df.reindex(columns=list(columns))
    df.to_csv(path, index=False)
    return path


# ── Plots ───────────────────────────────────────────────────
def _plot_guard(fn):
    def wrapper(path, *args, **kwargs):
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fn(path, *args, **kwargs)
            return True
        except Exception as e:
            print(f"[WARN] plot failed for {path}: {e}")
            return False
        finally:
            plt.close("all")
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def _finite(values):
    a = np.asarray(values, dtype=np.float64)
    return a[np.isfinite(a)]


@_plot_guard
def plot_similarity_boxplot(path, values, candidates, title):
    """Per-class distributions for one variant.

    values: {statistic: {class: 1-D array}}; candidates: {statistic:
    {method: T}} drawn as horizontal lines (NaN/None skipped).
    """
    stats = list(values)
    fig, axes = plt.subplots(len(stats), 1, figsize=(11, 3.6 * len(stats)),
                             squeeze=False)
    for ax, stat in zip(axes[:, 0], stats):
        classes = list(values[stat])
        data = [_finite(values[stat][c]) for c in classes]
        ax.boxplot(data, showfliers=False)
        for i, d in enumerate(data, start=1):
            jitter = np.linspace(-0.12, 0.12, len(d)) if len(d) > 1 else np.zeros(len(d))
            ax.scatter(i + jitter, d, s=10, alpha=0.6, color="k", zorder=3)
        ax.set_xticks(range(1, len(classes) + 1))
        ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8)
        for method, T in (candidates.get(stat) or {}).items():
            if T is None or not np.isfinite(T):
                continue
            color, ls = CANDIDATE_STYLES.get(method, ("gray", "-"))
            ax.axhline(T, color=color, linestyle=ls, linewidth=1,
                       label=f"{method} = {T:.3f}")
        ax.set_ylabel(f"cosine ({stat})")
        ax.grid(axis="y", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="lower right")
    axes[0, 0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


@_plot_guard
def plot_roc(path, curves, title):
    """Static-vs-fall ROC per statistic (score = -s) with candidate
    operating points.

    curves: {statistic: {"fpr": arr, "tpr": arr, "auc": float,
    "points": {method: (fpr, tpr)}}}.
    """
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for stat, c in curves.items():
        auc = c.get("auc")
        label = f"{stat} (AUC {auc:.3f})" if auc is not None and np.isfinite(auc) else stat
        line, = ax.plot(c["fpr"], c["tpr"], label=label)
        for method, (fx, ty) in (c.get("points") or {}).items():
            if fx is None or ty is None or not (np.isfinite(fx) and np.isfinite(ty)):
                continue
            marker = {"fixed": "x", "static_p5": "o", "youden": "s",
                      "static_mean_k_std": "^"}.get(method, "d")
            ax.scatter([fx], [ty], marker=marker, color=line.get_color(), s=36, zorder=3)
    for method, marker in (("fixed", "x"), ("static_p5", "o"), ("youden", "s"),
                           ("static_mean_k_std", "^")):
        ax.scatter([], [], marker=marker, color="gray", label=method)
    ax.plot([0, 1], [0, 1], color="lightgray", linestyle="--", linewidth=1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("FPR (static with s < T)")
    ax.set_ylabel("TPR (falls with s < T)")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


@_plot_guard
def plot_localization(path, curves, loc, window_rows, title,
                      T_fine=None, energy_floor=None):
    """Per-trial localization plot: r_E and s_ref vs time, onset/peak/offset
    lines and one bar per v1 window colored by role (hatched = dropped).

    curves: fine_curves dict (t, r_E, s_ref, s_adj); loc: localize_event
    dict or None; window_rows: TrialResult.window_rows.
    """
    t = np.asarray(curves["t"], dtype=np.float64)
    fig, (ax_e, ax_s, ax_w) = plt.subplots(
        3, 1, figsize=(9, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [2, 2, 1.4]},
    )
    ax_e.plot(t, curves["r_E"], color="tab:red", label="r_E (dex)")
    if energy_floor is not None:
        ax_e.axhline(energy_floor, color="gray", linestyle=":", linewidth=1,
                     label=f"energy floor {energy_floor:g}")
    ax_e.set_ylabel("r_E [dex]")
    ax_s.plot(t, curves["s_ref"], color="tab:blue", label="s_ref")
    if "s_adj" in curves:
        ax_s.plot(t, curves["s_adj"], color="tab:cyan", linestyle="--",
                  linewidth=0.8, label="s_adj")
    if T_fine is not None and np.isfinite(T_fine):
        ax_s.axhline(T_fine, color="gray", linestyle=":", linewidth=1,
                     label=f"T_fine {T_fine:.3f}")
    ax_s.set_ylabel("cosine")
    ax_s.set_ylim(-1.05, 1.05)

    if loc is not None:
        for key, color, ls in (("onset", "k", "--"), ("peak", "tab:red", "-"),
                               ("offset", "k", "--")):
            v = loc.get(key)
            if v is not None and np.isfinite(v):
                for ax in (ax_e, ax_s, ax_w):
                    ax.axvline(v, color=color, linestyle=ls, linewidth=1)
        on, off = loc.get("onset"), loc.get("offset")
        if on is not None and off is not None and np.isfinite(on) and np.isfinite(off):
            for ax in (ax_e, ax_s):
                ax.axvspan(on, off, color="tab:red", alpha=0.08)

    for i, row in enumerate(window_rows):
        role = row.get("role", "full")
        kept = bool(row.get("kept", True))
        ax_w.barh(i, row["end_sec"] - row["start_sec"], left=row["start_sec"],
                  height=0.8, color=ROLE_COLORS.get(role, "gray"),
                  alpha=0.85 if kept else 0.3, hatch=None if kept else "//",
                  edgecolor="k", linewidth=0.3)
    role_handles = [Patch(facecolor=c, edgecolor="k", linewidth=0.3, label=r)
                    for r, c in ROLE_COLORS.items()]
    role_handles.append(Patch(facecolor="white", edgecolor="k", hatch="//",
                              linewidth=0.3, label="dropped"))
    ax_w.set_yticks([])
    ax_w.set_ylabel("windows")
    ax_w.set_xlabel("time [s]")
    ax_w.legend(handles=role_handles, fontsize=7, loc="upper right", ncol=3)

    for ax in (ax_e, ax_s, ax_w):
        if ax is not ax_w and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)
    ax_e.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
