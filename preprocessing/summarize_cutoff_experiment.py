#!/usr/bin/env python3
"""Validate and summarize completed 10/15/20 Hz CNN-GRU experiments."""

import argparse
import json
from pathlib import Path


INVARIANT_MANIFEST_KEYS = [
    "active_phase_selection",
    "window_selection",
    "n_windows",
    "filtered_window_shape",
    "class_counts",
    "butter_order",
    "dc_ema_tau_sec",
    "expected_trial_sec",
    "window_sec",
    "stride_sec",
]


def keyed_paths(values, argument):
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{argument} entries must use CUTOFF=PATH")
        cutoff_text, path_text = value.split("=", 1)
        cutoff = float(cutoff_text)
        if cutoff in result:
            raise ValueError(f"Duplicate {argument} cutoff: {cutoff:g}")
        result[cutoff] = Path(path_text)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result",
        action="append",
        required=True,
        metavar="CUTOFF=PATH",
        help="completed run_comparison JSON; repeat once per cutoff",
    )
    parser.add_argument(
        "--manifest",
        action="append",
        required=True,
        metavar="CUTOFF=PATH",
        help="matching preprocessing manifest; repeat once per cutoff",
    )
    parser.add_argument("--method", default="all_56_channels")
    parser.add_argument("--signal-report", type=Path)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-markdown", type=Path, required=True)
    return parser.parse_args()


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def metric_block(method_result, scope):
    fold_summary = method_result["fold_mean_summary"][scope]
    all_runs_key = (
        "window_summary_all_runs"
        if scope == "window_metrics"
        else "trial_event_summary_all_runs"
    )
    all_runs = method_result[all_runs_key]
    result = {}
    for key in ["accuracy", "fall_precision", "fall_recall", "fall_f1"]:
        item = fold_summary[key]
        result[key] = {
            "mean": item["mean"],
            "std_across_folds": item["std_across_folds"],
            "fold_means": item["fold_means"],
            "range_across_folds": max(item["fold_means"]) - min(item["fold_means"]),
        }
    for key in [
        "total_true_negative",
        "total_false_positive",
        "total_false_negative",
        "total_true_positive",
    ]:
        result[key] = all_runs[key]
    return result


def activity_summary(method_result):
    grouped = {}
    for fold in method_result["folds"]:
        for run in fold["runs"]:
            if "trial_predictions" not in run:
                raise ValueError(
                    "Result lacks trial_predictions; rerun it with the current "
                    "preprocessing/run_comparison.py"
                )
            for item in run["trial_predictions"]:
                group = grouped.setdefault(
                    item["activity"],
                    {
                        "true_label": item["true_label"],
                        "evaluations": 0,
                        "correct": 0,
                        "predicted_fall": 0,
                    },
                )
                if group["true_label"] != item["true_label"]:
                    raise ValueError(
                        f"Activity {item['activity']} has mixed trial labels"
                    )
                group["evaluations"] += 1
                group["correct"] += int(
                    item["predicted_label"] == item["true_label"]
                )
                group["predicted_fall"] += item["predicted_label"]

    result = {}
    for activity, group in sorted(grouped.items()):
        if group["true_label"] == 1:
            rate_name = "fall_recall"
            rate = group["predicted_fall"] / group["evaluations"]
            errors = group["evaluations"] - group["predicted_fall"]
        else:
            rate_name = "false_alarm_rate"
            rate = group["predicted_fall"] / group["evaluations"]
            errors = group["predicted_fall"]
        result[activity] = {
            **group,
            rate_name: rate,
            "errors": errors,
        }
    return result


def fmt(value):
    return f"{value:.3f}"


def markdown_report(payload):
    lines = [
        "# Butterworth cutoff comparison",
        "",
        "Generated only after verifying that preprocessing invariants, model "
        "settings, and grouped fold assignments match across candidates.",
        "",
        "## Window-level held-out results",
        "",
        "| Cutoff | Accuracy | Fall precision | Fall recall | Fall F1 | "
        "Recall fold SD | F1 fold SD | FP | FN |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cutoff_text, candidate in payload["candidates"].items():
        metrics = candidate["window_metrics"]
        lines.append(
            f"| {float(cutoff_text):g} Hz | "
            f"{fmt(metrics['accuracy']['mean'])} | "
            f"{fmt(metrics['fall_precision']['mean'])} | "
            f"{fmt(metrics['fall_recall']['mean'])} | "
            f"{fmt(metrics['fall_f1']['mean'])} | "
            f"{fmt(metrics['fall_recall']['std_across_folds'])} | "
            f"{fmt(metrics['fall_f1']['std_across_folds'])} | "
            f"{metrics['total_false_positive']} | "
            f"{metrics['total_false_negative']} |"
        )

    lines.extend(
        [
            "",
            "## Trial-event held-out results",
            "",
            "| Cutoff | Accuracy | Fall precision | Fall recall | Fall F1 | "
            "Recall fold SD | F1 fold SD | FP | FN |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cutoff_text, candidate in payload["candidates"].items():
        metrics = candidate["trial_event_metrics"]
        lines.append(
            f"| {float(cutoff_text):g} Hz | "
            f"{fmt(metrics['accuracy']['mean'])} | "
            f"{fmt(metrics['fall_precision']['mean'])} | "
            f"{fmt(metrics['fall_recall']['mean'])} | "
            f"{fmt(metrics['fall_f1']['mean'])} | "
            f"{fmt(metrics['fall_recall']['std_across_folds'])} | "
            f"{fmt(metrics['fall_f1']['std_across_folds'])} | "
            f"{metrics['total_false_positive']} | "
            f"{metrics['total_false_negative']} |"
        )

    lines.extend(["", "## Fold-by-fold fall recall and F1", ""])
    fold_count = payload["validation"]["fold_count"]
    header = "| Cutoff | " + " | ".join(
        f"Fold {fold} recall / F1" for fold in range(1, fold_count + 1)
    ) + " |"
    divider = "| ---: | " + " | ".join("---:" for _ in range(fold_count)) + " |"
    lines.extend([header, divider])
    for cutoff_text, candidate in payload["candidates"].items():
        recall = candidate["window_metrics"]["fall_recall"]["fold_means"]
        f1 = candidate["window_metrics"]["fall_f1"]["fold_means"]
        cells = " | ".join(
            f"{recall[index]:.3f} / {f1[index]:.3f}"
            for index in range(fold_count)
        )
        lines.append(f"| {float(cutoff_text):g} Hz | {cells} |")

    if payload.get("signal_summary"):
        lines.extend(
            [
                "",
                "## Fall-transient preservation versus 20 Hz",
                "",
                "| Cutoff | Median event energy | Minimum event energy | "
                "Median peak | Minimum peak | Median correlation | Max peak shift |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cutoff_text, item in payload["signal_summary"].items():
            lines.append(
                f"| {float(cutoff_text):g} Hz | "
                f"{item['median_event_energy_vs_baseline_pct']:.2f}% | "
                f"{item['minimum_event_energy_vs_baseline_pct']:.2f}% | "
                f"{item['median_event_peak_rms_vs_baseline_pct']:.2f}% | "
                f"{item['minimum_event_peak_rms_vs_baseline_pct']:.2f}% | "
                f"{item['median_event_correlation_with_baseline']:.4f} | "
                f"{item['maximum_absolute_peak_time_shift_sec']:.4f} s |"
            )

    lines.extend(
        [
            "",
            "## Trial-event behavior by activity",
            "",
            "Each held-out trial appears once per training seed. Fall rows show "
            "recall; non-fall rows show the trial false-alarm rate.",
            "",
            "| Cutoff | Activity | True label | Evaluations | Rate | Errors |",
            "| ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for cutoff_text, candidate in payload["candidates"].items():
        for activity, item in candidate["trial_activity_summary"].items():
            rate = item.get("fall_recall", item.get("false_alarm_rate"))
            lines.append(
                f"| {float(cutoff_text):g} Hz | {activity} | "
                f"{item['true_label']} | {item['evaluations']} | "
                f"{rate:.3f} | {item['errors']} |"
            )

    lines.extend(
        [
            "",
            "## Selection rule",
            "",
            "Prefer the lowest cutoff that preserves fall transients, does not "
            "materially increase false negatives, and performs consistently in "
            "each held-out fold. Do not select from mean F1 alone. A small mean "
            "gain accompanied by larger fold variation is inconclusive.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    args = parse_args()
    result_paths = keyed_paths(args.result, "--result")
    manifest_paths = keyed_paths(args.manifest, "--manifest")
    if set(result_paths) != set(manifest_paths):
        raise ValueError("--result and --manifest must contain the same cutoffs")

    cutoffs = sorted(result_paths)
    manifests = {cutoff: load_json(manifest_paths[cutoff]) for cutoff in cutoffs}
    results = {cutoff: load_json(result_paths[cutoff]) for cutoff in cutoffs}
    for cutoff in cutoffs:
        recorded = float(manifests[cutoff]["butter_cutoff_hz"])
        if recorded != cutoff:
            raise ValueError(
                f"{manifest_paths[cutoff]} records {recorded:g} Hz, expected {cutoff:g}"
            )
        if results[cutoff].get("status") != "complete":
            raise ValueError(f"Incomplete result: {result_paths[cutoff]}")
        if args.method not in results[cutoff]["methods"]:
            raise ValueError(f"{args.method} absent from {result_paths[cutoff]}")

    reference_cutoff = cutoffs[0]
    reference_manifest = manifests[reference_cutoff]
    reference_result = results[reference_cutoff]
    for cutoff in cutoffs[1:]:
        for key in INVARIANT_MANIFEST_KEYS:
            if manifests[cutoff].get(key) != reference_manifest.get(key):
                raise ValueError(f"Manifest mismatch for {key}: {reference_cutoff:g} vs {cutoff:g}")
        if results[cutoff]["config"] != reference_result["config"]:
            raise ValueError(f"Model config differs: {reference_cutoff:g} vs {cutoff:g} Hz")
        if results[cutoff]["fold_assignments"] != reference_result["fold_assignments"]:
            raise ValueError(f"Fold assignments differ: {reference_cutoff:g} vs {cutoff:g} Hz")
        for key in ["usable_windows", "excluded_ambiguous", "input_shape", "trials"]:
            if results[cutoff]["data"][key] != reference_result["data"][key]:
                raise ValueError(f"Result data mismatch for {key}")

    candidates = {}
    for cutoff in cutoffs:
        method_result = results[cutoff]["methods"][args.method]
        candidates[str(cutoff)] = {
            "manifest": str(manifest_paths[cutoff].resolve()),
            "model_result": str(result_paths[cutoff].resolve()),
            "window_metrics": metric_block(method_result, "window_metrics"),
            "trial_event_metrics": metric_block(
                method_result, "trial_event_metrics"
            ),
            "trial_activity_summary": activity_summary(method_result),
        }

    signal_summary = None
    if args.signal_report:
        signal_payload = load_json(args.signal_report)
        if sorted(float(value) for value in signal_payload["summary"]) != cutoffs:
            raise ValueError("Signal report cutoffs do not match model cutoffs")
        signal_summary = signal_payload["summary"]

    payload = {
        "validation": {
            "cutoffs_hz": cutoffs,
            "method": args.method,
            "preprocessing_invariants_match": True,
            "model_configs_match": True,
            "fold_assignments_match": True,
            "fold_count": int(reference_result["config"]["folds"]),
            "training_seeds": reference_result["config"]["training_seeds"],
        },
        "candidates": candidates,
        "signal_summary": signal_summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.out_markdown.write_text(markdown_report(payload), encoding="utf-8")
    print("Verified matching preprocessing invariants, model config, and folds.")
    print(f"Saved: {args.out_json}")
    print(f"Saved: {args.out_markdown}")


if __name__ == "__main__":
    main()
