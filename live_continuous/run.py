"""Replay a CSI CSV or run the same detector from a serial connected ESP."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import numpy as np

try:
    from .loader import load_model
    from .packets import CAPTURE_FIELDS, capture_row, parse_csi_line, read_csv, unwrap_timestamps
    from .stream import StreamPreprocessor
except ImportError:
    from loader import load_model
    from packets import CAPTURE_FIELDS, capture_row, parse_csi_line, read_csv, unwrap_timestamps
    from stream import StreamPreprocessor

DEFAULT_MODEL = Path("live_continuous/artifacts/norm_running_global/cnn_gru")
PREDICTION_FIELDS = ("start_us", "end_us", "start_sec", "end_sec", "quality",
                     "real_rate_hz", "max_gap_sec", "mean_rssi", "probability",
                     "comparison_probability", "p2p", "pc1_ratio", "dyn_threshold",
                     "above_threshold", "alarm", "suppressed_by")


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
    parser.add_argument("--threshold", type=float, default=0.70, help="Base probability threshold (default: 0.70)")
    parser.add_argument("--alarm", action="store_true", help="Enable console alarm messages")
    parser.add_argument("--cooldown-sec", type=float, default=7.0, help="Jeda waktu antar alarm (default: 7.0s)")
    parser.add_argument("--pca-gate", type=float, default=0.88, help="Maksimal rasio variansi PC1 global (default: 0.88)")
    parser.add_argument("--cfar-alpha", type=float, default=0.80, help="Bobot adaptif radar CFAR (default: 0.80)")
    parser.add_argument("--cfar-win-sec", type=float, default=6.0, help="Jendela background noise CFAR (default: 6.0s)")
    parser.add_argument("--min-p2p", type=float, default=10.5, help="Ambang bawah benturan fisik P2P (default: 10.5)")
    parser.add_argument("--norm-mode", choices=["running_global", "startup_global", "none"], default=None,
                        help="Mode normalisasi amplitudo: running_global | startup_global | none (default: otomatis dari manifest model atau running_global)")
    parser.add_argument("--a-ref", type=float, default=None,
                        help="Target skala amplitudo referensi A_ref (default: otomatis dari manifest model atau 20.0)")
    args = parser.parse_args()
    if args.capture and not args.serial_port:
        parser.error("--capture is only for serial input; replay source is already a CSV")
    if not 0 < args.threshold < 1 or args.cooldown_sec < 0:
        parser.error("threshold must be between 0 and 1 and cooldown must be nonnegative")

    primary = load_model(args.model)
    comparator = load_model(args.compare_model) if args.compare_model else None
    if comparator and comparator.manifest.get("preprocessing") != primary.manifest.get("preprocessing"):
        raise ValueError("Models use different preprocessing")

    # Resolusi konfigurasi normalisasi: CLI flag > manifest model > default running_global
    manifest_norm = primary.manifest.get("norm_mode")
    norm_mode = args.norm_mode if args.norm_mode is not None else (manifest_norm if manifest_norm else "running_global")
    manifest_aref = primary.manifest.get("a_ref", 20.0)
    a_ref = args.a_ref if args.a_ref is not None else float(manifest_aref)
    preprocessing = primary.manifest.get("preprocessing", {})
    butter_cutoff_hz = float(preprocessing.get("butterworth_cutoff_hz", 10.0))

    stream = StreamPreprocessor(fs_hz=args.fs_hz, startup_sec=args.startup_sec,
                                min_rate_hz=args.min_rate_hz, max_gap_sec=args.max_gap_sec,
                                norm_mode=norm_mode, a_ref=a_ref,
                                butter_cutoff_hz=butter_cutoff_hz)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
    session = {"source": str(args.replay or args.serial_port), "model": str(args.model),
               "model_sha256": primary.manifest["weights_sha256"],
               "butterworth_cutoff_hz": butter_cutoff_hz,
               "compare_model": str(args.compare_model) if comparator else None,
               "norm_mode": norm_mode, "a_ref": a_ref,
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

    total = scored = invalid = alarms = suppressed_count = 0
    origin_us = None
    last_alarm_us = None
    p2p_history = collections.deque()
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

                    end_sec = round((window.end_us - origin_us) / 1e6, 6) if origin_us else 0.0
                    p2p_val = float(np.ptp(window.values)) if window.valid else 0.0
                    pc1_ratio = 0.0
                    dyn_thr = args.threshold
                    suppressed_by = ""

                    if window.valid:
                        mu = np.mean(window.values, axis=0)
                        _, s, _ = np.linalg.svd(window.values - mu, full_matrices=False)
                        pc1_ratio = float((s[0]**2) / max(np.sum(s**2), 1e-6))

                        p2p_history.append((end_sec, p2p_val))
                        while p2p_history and (end_sec - p2p_history[0][0]) > (args.cfar_win_sec + 2.0):
                            p2p_history.popleft()

                        if args.cfar_alpha > 0.0:
                            bg_p2ps = [p for (t, p) in p2p_history if (end_sec - args.cfar_win_sec) <= t <= (end_sec - 1.0)]
                            if bg_p2ps:
                                bg_mean = np.mean(bg_p2ps)
                                dyn_thr = args.threshold + args.cfar_alpha * min(max((bg_mean - 8.0) / 10.0, 0.0), 0.25)

                        # Cascaded DSP Safety Gates (CFAR, PCA Gate, P2P Floor, Cooldown):
                        # Logika rekayasa: Probabilitas model dan metrik fisik dievaluasi bersamaan
                        # agar peristiwa alarm palsu yang ditekan dapat diaudit secara forensik
                        # (kolom 'suppressed_by' dan 'dyn_threshold' tercatat di file CSV).
                        # Sinyal keputusan alarm akhir (above/alarm) 100% diblokir jika salah satu
                        # gerbang penekan di bawah terpicu (suppressed_by != "").
                        if probability is not None and probability >= args.threshold:
                            if probability < dyn_thr:
                                suppressed_by = "cfar_shield"
                            elif pc1_ratio > args.pca_gate:
                                suppressed_by = "pca_gate"
                            elif p2p_val < args.min_p2p:
                                suppressed_by = "p2p_floor"
                            elif last_alarm_us is not None and (window.end_us - last_alarm_us) < (args.cooldown_sec * 1e6):
                                suppressed_by = "cooldown"

                    above = bool(window.valid and probability is not None and probability >= dyn_thr and suppressed_by == "")
                    if above:
                        alarms += 1
                        last_alarm_us = window.end_us
                        if args.alarm:
                            print(f"[ALARM] t={end_sec:.2f}s p={probability:.3f} (th_dyn={dyn_thr:.2f}, p2p={p2p_val:.1f}, pc1={pc1_ratio:.2f})", flush=True)
                    elif suppressed_by:
                        suppressed_count += 1

                    writer.writerow({"start_us": window.start_us, "end_us": window.end_us,
                                    "start_sec": round((window.start_us-origin_us)/1e6, 6) if origin_us else 0.0,
                                    "end_sec": end_sec,
                                    "quality": window.reason,
                                    "real_rate_hz": round(window.real_rate_hz, 3),
                                    "max_gap_sec": round(window.max_gap_sec, 6),
                                    "mean_rssi": window.mean_rssi,
                                    "probability": probability,
                                    "comparison_probability": comparison,
                                    "p2p": round(p2p_val, 2),
                                    "pc1_ratio": round(pc1_ratio, 3),
                                    "dyn_threshold": round(dyn_thr, 3),
                                    "above_threshold": above,
                                    "alarm": above,
                                    "suppressed_by": suppressed_by})
                    output_handle.flush()
    except KeyboardInterrupt:
        print("Stopped by operator; output files are flushed.")
    finally:
        if serial_handle:
            serial_handle.close()
        if capture_handle:
            capture_handle.close()
    print(f"Packets rejected={stream.rejected_packets}; windows={total}, scored={scored}, "
          f"quality_blocked={invalid}, alarms={alarms}, suppressed_false_alarms={suppressed_count}; output={args.output}")


if __name__ == "__main__":
    main()
