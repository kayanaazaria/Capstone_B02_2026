"""Replay the fixed seven-session set with cutoff-matched frozen models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parents[1]
SESSIONS = (
    ("lab_n208/2026-10-17_person_m_continuous_02",
     "data_sessions/lab_n208/2026-10-17_person_m_continuous_02/csi_live_20261017_141631.csv"),
    ("lab_n208/2026-10-24_person_m_continuous_01",
     "data_sessions/lab_n208/2026-10-24_person_m_continuous_01/csi_live_norm_20261024_152751.csv"),
    ("lab_n208/2026-10-24_person_m_continuous_02",
     "data_sessions/lab_n208/2026-10-24_person_m_continuous_02/csi_live_20261024_153058.csv"),
    ("office_room/2026-10-26_person_fk_continuous_03",
     "data_sessions/office_room/2026-10-26_person_fk_continuous_03/csi_live_20261026_173438.csv"),
    ("office_room/2026-10-26_person_fn_continuous_04",
     "data_sessions/office_room/2026-10-26_person_fn_continuous_04/csi_live_20261026_174503.csv"),
    ("office_room/2026-10-26_person_m_continuous_01",
     "data_sessions/office_room/2026-10-26_person_m_continuous_01/csi_live_20261026_170612.csv"),
    ("office_room/2026-10-9_person_m_continuous",
     "data_sessions/office_room/2026-10-9_person_m_continuous/realtime_record_20261009_155342_ruangan.csv"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def resolve_session_paths() -> dict[str, dict[str, Path]]:
    result = {}
    for session_name, csv_relative in SESSIONS:
        csv_path = ROOT / csv_relative
        events_path = csv_path.parent / "events.csv"
        if not csv_path.is_file() or not events_path.is_file():
            raise FileNotFoundError(
                f"Required CSI or event annotation missing for {session_name}"
            )
        result[session_name] = {
            "csv_path": csv_path,
            "events_path": events_path,
        }
    return result


def run_checked(command: list[str]) -> None:
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    if completed.returncode:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n"
            f"{completed.stdout}\n{completed.stderr}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True,
                        help="Contains cutoff10/seed_<n>, cutoff15/seed_<n>, cutoff20/seed_<n>")
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for replay files and comparison JSON")
    parser.add_argument("--cutoffs", type=float, nargs="+", default=[10, 15, 20])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 12345, 2026])
    parser.add_argument("--threshold", type=float, default=0.48)
    parser.add_argument("--cooldown-sec", type=float, default=4.0)
    parser.add_argument("--detection-delay-sec", type=float, default=2.0)
    parser.add_argument("--min-rate-hz", type=float, default=30.0)
    parser.add_argument("--max-gap-sec", type=float, default=0.15)
    return parser.parse_args()


def metric_totals(reports: list[dict]) -> dict:
    totals = {
        "fall_events": 0,
        "detected_fall_events": 0,
        "false_alarms": 0,
        "nonfall_hours": 0.0,
        "quality_blocked_windows": 0,
        "scored_windows": 0,
        "window_confusion": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
    }
    for report in reports:
        totals["fall_events"] += report["fall_events"]
        totals["detected_fall_events"] += report["detected_fall_events"]
        totals["false_alarms"] += report["false_alarms"]
        totals["nonfall_hours"] += report["nonfall_hours"]
        totals["quality_blocked_windows"] += report["quality_blocked_windows"]
        totals["scored_windows"] += report["scored_windows"]
        for key in totals["window_confusion"]:
            totals["window_confusion"][key] += report["window_confusion"][key]
    confusion = totals["window_confusion"]
    tp, fp, tn, fn = (confusion[key] for key in ("tp", "fp", "tn", "fn"))
    totals.update({
        "event_recall": (
            totals["detected_fall_events"] / totals["fall_events"]
            if totals["fall_events"] else None
        ),
        "false_alarms_per_nonfall_hour": (
            totals["false_alarms"] / totals["nonfall_hours"]
            if totals["nonfall_hours"] else None
        ),
        "window_accuracy": (
            (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else None
        ),
        "window_precision": tp / (tp + fp) if tp + fp else None,
        "window_recall": tp / (tp + fn) if tp + fn else None,
        "window_f1": (
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        ),
    })
    return totals


def summary_across_seeds(seed_rows: list[dict]) -> dict:
    keys = (
        "event_recall",
        "false_alarms_per_nonfall_hour",
        "window_accuracy",
        "window_precision",
        "window_recall",
        "window_f1",
    )
    summary = {}
    for key in keys:
        values = [row[key] for row in seed_rows if row[key] is not None]
        summary[key] = {
            "mean": mean(values) if values else None,
            "population_std": pstdev(values) if len(values) > 1 else (
                0.0 if values else None
            ),
            "values_by_seed": {
                str(row["seed"]): row[key] for row in seed_rows
            },
        }
    return summary


def main() -> None:
    args = parse_args()
    if (
        not args.cutoffs
        or any(not 0 < cutoff < 50 for cutoff in args.cutoffs)
        or len(set(args.cutoffs)) != len(args.cutoffs)
    ):
        raise ValueError("Cutoffs and seeds must be nonempty and cutoffs unique")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique")
    if not 0 < args.threshold < 1:
        raise ValueError("Threshold must be between zero and one")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")

    artifact_root = args.artifact_root.resolve()
    output = args.output.resolve()
    session_inputs = resolve_session_paths()
    session_hashes = {
        session_name: sha256(inputs["csv_path"])
        for session_name, inputs in session_inputs.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    records = []
    cutoff_results = []
    reference_training = None
    reference_split = None
    reference_sources = None
    reference_split_hash = None

    for cutoff in args.cutoffs:
        per_seed = []
        for seed in args.seeds:
            artifact = artifact_root / f"cutoff{cutoff:g}" / f"seed_{seed}"
            manifest_path = artifact / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Missing artifact manifest: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            actual_cutoff = float(
                manifest["preprocessing"]["butterworth_cutoff_hz"]
            )
            if not math.isclose(actual_cutoff, cutoff):
                raise ValueError(
                    f"{artifact}: manifest cutoff {actual_cutoff} does not match "
                    f"requested {cutoff}"
                )
            training = manifest.get("training")
            split = manifest.get("split")
            provenance = manifest.get("training_provenance")
            if not training or not split or not provenance:
                raise ValueError(
                    f"{artifact}: missing training/split provenance; export "
                    "the model from the matched multiroom training run"
                )
            if int(training["random_seed"]) != seed:
                raise ValueError(f"{artifact}: training seed does not match its directory")
            normalized_training = dict(training)
            normalized_training.pop("random_seed")
            sources = sorted(
                (source["room"], source["person"])
                for source in provenance["sources"]
            )
            split_hash = provenance["split_assignments_sha256"]
            if reference_training is None:
                reference_training = normalized_training
                reference_split = split
                reference_sources = sources
                reference_split_hash = split_hash
            elif (
                normalized_training != reference_training
                or split != reference_split
                or sources != reference_sources
                or split_hash != reference_split_hash
            ):
                raise ValueError(
                    "Sweep models do not share identical training settings, "
                    "source sessions, and trial split"
                )
            model_hash = sha256(artifact / manifest["weights_file"])
            if model_hash != manifest["weights_sha256"]:
                raise ValueError(f"{artifact}: model weight SHA-256 mismatch")

            seed_reports = []
            for session_name, _ in SESSIONS:
                inputs = session_inputs[session_name]
                csv_path = inputs["csv_path"]
                events_path = inputs["events_path"]
                safe_name = session_name.replace("/", "__")
                run_dir = output / f"cutoff{cutoff:g}" / f"seed_{seed}"
                prediction_path = run_dir / f"{safe_name}_predictions.csv"
                event_report_path = run_dir / f"{safe_name}_events.json"
                run_dir.mkdir(parents=True, exist_ok=True)

                run_checked([
                    sys.executable, "-m", "live_continuous.run",
                    "--replay", str(csv_path),
                    "--model", str(artifact),
                    "--output", str(prediction_path),
                    "--threshold", str(args.threshold),
                    "--cooldown-sec", str(args.cooldown_sec),
                    "--min-rate-hz", str(args.min_rate_hz),
                    "--max-gap-sec", str(args.max_gap_sec),
                    "--norm-mode", "none",
                ])
                sidecar_path = prediction_path.with_suffix(".run.json")
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if (
                    sidecar["model_sha256"] != model_hash
                    or not math.isclose(
                        float(sidecar["butterworth_cutoff_hz"]), cutoff
                    )
                    or not math.isclose(
                        float(sidecar["threshold"]), args.threshold
                    )
                    or not math.isclose(
                        float(sidecar["cooldown_sec"]), args.cooldown_sec
                    )
                    or not math.isclose(
                        float(sidecar["min_rate_hz"]), args.min_rate_hz
                    )
                    or not math.isclose(
                        float(sidecar["max_gap_sec"]), args.max_gap_sec
                    )
                    or sidecar["norm_mode"] != "none"
                ):
                    raise ValueError(
                        f"{sidecar_path}: replay model or fixed parameters mismatch"
                    )
                run_checked([
                    sys.executable, "-m", "live_continuous.score_events",
                    "--predictions", str(prediction_path),
                    "--events", str(events_path),
                    "--threshold", str(args.threshold),
                    "--cooldown-sec", str(args.cooldown_sec),
                    "--detection-delay-sec", str(args.detection_delay_sec),
                    "--output", str(event_report_path),
                ])
                report = json.loads(event_report_path.read_text(encoding="utf-8"))
                report_record = {
                    "session": session_name,
                    "source_csv": display_path(csv_path),
                    "source_csv_sha256": session_hashes[session_name],
                    "events_csv": display_path(events_path),
                    "event_report": display_path(event_report_path),
                    "prediction_csv": display_path(prediction_path),
                    "prediction_csv_sha256": sha256(prediction_path),
                    "run_metadata": sidecar,
                    **report,
                }
                seed_reports.append(report_record)
                records.append({
                    "cutoff_hz": cutoff,
                    "seed": seed,
                    "model_path": display_path(artifact),
                    "model_weights_sha256": model_hash,
                    **report_record,
                })
                print(
                    f"{cutoff:g} Hz seed {seed}: {session_name} "
                    f"{report['detected_fall_events']}/{report['fall_events']} falls, "
                    f"{report['false_alarms']} false alarms"
                )

            aggregate = metric_totals(seed_reports)
            per_seed.append({
                "seed": seed,
                "model_path": display_path(artifact),
                "model_weights_sha256": model_hash,
                "training": training,
                "split": split,
                "training_provenance": provenance,
                "best_validation_results": manifest.get("training_results", {}),
                **aggregate,
                "sessions": seed_reports,
            })
        cutoff_results.append({
            "cutoff_hz": cutoff,
            "seeds": per_seed,
            "mean_and_std_across_seeds": summary_across_seeds(per_seed),
        })

    baseline = next(
        (result for result in cutoff_results if math.isclose(result["cutoff_hz"], 10)),
        None,
    )
    if baseline:
        metric_names = (
            "event_recall",
            "false_alarms_per_nonfall_hour",
            "window_accuracy",
            "window_precision",
            "window_recall",
            "window_f1",
        )
        baseline_metrics = baseline["mean_and_std_across_seeds"]
        for result in cutoff_results:
            result["mean_delta_vs_10_hz"] = {}
            for name in metric_names:
                current = result["mean_and_std_across_seeds"][name]["mean"]
                reference = baseline_metrics[name]["mean"]
                result["mean_delta_vs_10_hz"][name] = (
                    current - reference
                    if current is not None and reference is not None
                    else None
                )

    comparison = {
        "schema_version": 1,
        "evaluation": "retrospective repeated evaluation on the same seven sessions used in the group report",
        "not_an_independent_test_set": True,
        "training_data": (
            "The four all_rooms_revised training sources, reprocessed at each "
            "cutoff; train/validation split is by complete trial."
        ),
        "configuration": {
            "cutoffs_hz": args.cutoffs,
            "training_seeds": args.seeds,
            "threshold": args.threshold,
            "normalization_mode": "none",
            "cooldown_sec": args.cooldown_sec,
            "detection_delay_sec": args.detection_delay_sec,
            "min_rate_hz": args.min_rate_hz,
            "max_gap_sec": args.max_gap_sec,
            "sessions": [name for name, _ in SESSIONS],
            "scoring": "score_events.py reconstructs alarms from probabilities and fixed threshold",
            "matched_training_settings": reference_training,
            "trial_split": reference_split,
            "training_sessions": reference_sources,
            "split_assignments_sha256": reference_split_hash,
            "delta_convention": (
                "Per-metric cutoff mean minus 10 Hz mean; a positive "
                "false-alarms-per-hour delta is worse."
            ),
        },
        "cutoffs": cutoff_results,
        "runs": records,
        "limitations": [
            "The seven-session subset and its original result were already examined; these results are retrospective, not independent confirmation.",
            "Do not choose a cutoff or threshold based on these seven sessions and then describe them as untouched test data.",
            "The cutoff comparison retrains the model for each cutoff using identical sources, split seed, training seeds, and model settings.",
        ],
    }
    report_path = output / "final_comparison.json"
    report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"Saved final comparison: {report_path}")


if __name__ == "__main__":
    main()
