"""Replay a CSI CSV or run the same detector from a serial connected ESP."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .model import NumpyFallModel
from .packets import CAPTURE_FIELDS, capture_row, parse_csi_line, read_csv, unwrap_timestamps
from .stream import StreamPreprocessor

DEFAULT_MODEL = Path("live_continuous/artifacts/all_rooms_revised/seed_2026")
PREDICTION_FIELDS = ("start_us", "end_us", "start_sec", "end_sec", "quality",
                     "real_rate_hz", "max_gap_sec", "mean_rssi", "probability",
                     "comparison_probability", "above_threshold", "alarm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", type=Path, help="CSI CSV with timestamp_us and sc_000..055")
    source.add_argument("--serial-port", help="Direct ESP serial port, e.g. COM4 or /dev/ttyUSB0")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--compare-model", type=Path, help="Optional seed 12345 artifact")
    parser.add_argument("--output", type=Path, required=True, help="Prediction and quality CSV")
    parser.add_argument("--capture", type=Path, help="Save every parsed live packet to a replayable CSV")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--fs-hz", type=float, help="Override startup median packet rate for parity checks")
    parser.add_argument("--startup-sec", type=float, default=2.0)
    parser.add_argument("--min-rate-hz", type=float, default=30.0)
    parser.add_argument("--max-gap-sec", type=float, default=0.15)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--alarm", action="store_true", help="Enable console alarm messages")
    parser.add_argument("--cooldown-sec", type=float, default=4.0)
    args = parser.parse_args()
    if args.capture and not args.serial_port:
        parser.error("--capture is only for serial input; replay source is already a CSV")
    if not 0 < args.threshold < 1 or args.cooldown_sec < 0:
        parser.error("threshold must be between 0 and 1 and cooldown must be nonnegative")

    primary = NumpyFallModel(args.model)
    comparator = NumpyFallModel(args.compare_model) if args.compare_model else None
    if comparator and comparator.manifest["preprocessing"] != primary.manifest["preprocessing"]:
        raise ValueError("Models use different preprocessing")
    stream = StreamPreprocessor(fs_hz=args.fs_hz, startup_sec=args.startup_sec,
                                min_rate_hz=args.min_rate_hz, max_gap_sec=args.max_gap_sec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
    session = {"source": str(args.replay or args.serial_port), "model": str(args.model),
               "model_sha256": primary.manifest["weights_sha256"],
               "compare_model": str(args.compare_model) if comparator else None,
               "threshold": args.threshold, "alarm_enabled": args.alarm,
               "cooldown_sec": args.cooldown_sec, "min_rate_hz": args.min_rate_hz,
               "max_gap_sec": args.max_gap_sec, "startup_sec": args.startup_sec,
               "fs_hz_override": args.fs_hz}
    args.output.with_suffix(".run.json").write_text(json.dumps(session, indent=2), encoding="utf-8")

    serial_handle = None
    if args.serial_port:
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("Install pyserial on the capture machine for --serial-port") from exc
        serial_handle = serial.Serial(args.serial_port, args.baud, timeout=1)
        def packets():
            while True:
                raw = serial_handle.readline().decode("utf-8", errors="ignore")
                packet = parse_csi_line(raw)
                if packet is not None:
                    yield packet
        packet_source = packets()
    else:
        packet_source = read_csv(args.replay)

    total = scored = invalid = alarms = 0
    origin_us = None
    last_alarm_us = None
    capture_handle = None
    try:
        with args.output.open("w", newline="", encoding="utf-8") as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=PREDICTION_FIELDS)
            writer.writeheader()
            if args.capture:
                capture_handle = args.capture.open("w", newline="", encoding="utf-8")
                capture_writer = csv.DictWriter(capture_handle, fieldnames=CAPTURE_FIELDS)
                capture_writer.writeheader()
            for packet in unwrap_timestamps(packet_source):
                if origin_us is None:
                    origin_us = packet.timestamp_us
                if capture_handle:
                    capture_writer.writerow(capture_row(packet))
                    capture_handle.flush()
                windows = stream.push(packet)
                for window in windows:
                    total += 1
                    probability = primary.probability(window.values) if window.valid else None
                    comparison = comparator.probability(window.values) if comparator and window.valid else None
                    scored += window.valid
                    invalid += not window.valid
                    above = bool(window.valid and probability >= args.threshold)
                    fire = bool(args.alarm and above and
                                (last_alarm_us is None or
                                 window.end_us - last_alarm_us >= args.cooldown_sec * 1e6))
                    if fire:
                        alarms += 1
                        last_alarm_us = window.end_us
                        print(f"ALARM t={(window.end_us-origin_us)/1e6:.2f}s p={probability:.3f}", flush=True)
                    writer.writerow({"start_us": window.start_us, "end_us": window.end_us,
                                    "start_sec": round((window.start_us-origin_us)/1e6, 6),
                                    "end_sec": round((window.end_us-origin_us)/1e6, 6),
                                    "quality": window.reason,
                                    "real_rate_hz": round(window.real_rate_hz, 3),
                                    "max_gap_sec": round(window.max_gap_sec, 6),
                                    "mean_rssi": window.mean_rssi,
                                    "probability": probability,
                                    "comparison_probability": comparison,
                                    "above_threshold": above, "alarm": fire})
                    output_handle.flush()
    except KeyboardInterrupt:
        print("Stopped by operator; output files are flushed.")
    finally:
        if serial_handle:
            serial_handle.close()
        if capture_handle:
            capture_handle.close()
    print(f"Packets rejected={stream.rejected_packets}; windows={total}, scored={scored}, "
          f"quality_blocked={invalid}, alarms={alarms}; output={args.output}")


if __name__ == "__main__":
    main()
