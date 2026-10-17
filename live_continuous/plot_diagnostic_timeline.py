"""Plot model scores, event annotations, and window quality for one session.

Example:
    python -m live_continuous.plot_diagnostic_timeline \
        --predictions data_sessions/room/session/predictions_seed2026.csv \
        --events data_sessions/room/session/events.csv

The PNG is written beside the prediction CSV unless --output is supplied.
Requires matplotlib on the computer where the plot is generated.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EVENT_COLORS = {
    "fall": ("#e53935", 0.19),
    "getting_up": ("#fb8c00", 0.16),
    "got_up": ("#8e24aa", 0.45),
}
OTHER_EVENT_COLOR = ("#78909c", 0.09)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Prediction CSV produced by live_continuous.run")
    parser.add_argument("--events", type=Path, required=True,
                        help="Session events CSV with event_type,start_sec,end_sec")
    parser.add_argument("--output", type=Path,
                        help="PNG path (default: beside predictions as *_timeline.png)")
    args = parser.parse_args()

    predictions = read_csv(args.predictions)
    events = read_csv(args.events)
    if not predictions:
        parser.error(f"No prediction rows in {args.predictions}")

    required = {"start_sec", "end_sec", "quality", "probability"}
    missing = required - set(predictions[0])
    if missing:
        parser.error(f"Prediction CSV is missing columns: {', '.join(sorted(missing))}")

    fig, (score_ax, quality_ax) = plt.subplots(
        2, 1, figsize=(16, 8), sharex=True,
        gridspec_kw={"height_ratios": [4, 1]},
    )
    score_ax.set_title("Model scores and packet quality")

    score_series = [
        ("probability", "primary model", "#1565c0"),
        ("comparison_probability", "comparison model", "#ef6c00"),
    ]
    for field, label, color in score_series:
        if field not in predictions[0]:
            continue
        points = [
            (float(row["end_sec"]), float(row[field]))
            for row in predictions
            if row["quality"] == "ok" and row.get(field, "") not in ("", "None")
        ]
        if points:
            xs, ys = zip(*points)
            score_ax.plot(xs, ys, label=label, linewidth=1.2, alpha=0.9, color=color)

    score_ax.axhline(0.5, color="black", linestyle="--", linewidth=1,
                     label="0.5 threshold")
    for event in events:
        try:
            start = float(event["start_sec"])
            end = float(event["end_sec"])
            kind = event["event_type"].strip().lower()
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid event row {event}: {exc}")

        if kind == "got_up":
            score_ax.axvline(start, color=EVENT_COLORS[kind][0], linewidth=1, alpha=0.45)
            continue
        color, alpha = EVENT_COLORS.get(kind, OTHER_EVENT_COLOR)
        score_ax.axvspan(start, end, color=color, alpha=alpha, linewidth=0)
        if end - start > 0.65:
            score_ax.text((start + end) / 2, 0.025, kind.replace("_", " "),
                          rotation=90, ha="center", va="bottom", fontsize=7,
                          color="#263238", alpha=0.8)

    score_ax.set_ylabel("Fall score")
    score_ax.set_ylim(0, 1.02)
    score_ax.grid(True, alpha=0.2)
    score_ax.legend(loc="upper left", ncol=3, fontsize=9)

    times = [float(row["end_sec"]) for row in predictions]
    scoreable = [row["quality"] == "ok" for row in predictions]
    quality_ax.scatter(
        times,
        [int(valid) for valid in scoreable],
        c=["#2e7d32" if valid else "#b0bec5" for valid in scoreable],
        s=9,
        marker="|",
    )
    quality_ax.set_yticks([0, 1], ["blocked", "scoreable"])
    quality_ax.set_xlabel("Seconds from first CSI packet")
    quality_ax.set_xlim(0, max(times))
    quality_ax.grid(True, axis="x", alpha=0.2)
    quality_ax.set_title(
        "Window quality (gray = blocked by packet rate or packet gap)",
        loc="left", fontsize=9,
    )

    fig.tight_layout()
    output = args.output or args.predictions.with_name(
        f"{args.predictions.stem.replace('predictions_', '')}_timeline.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Timeline saved: {output}")


if __name__ == "__main__":
    main()
