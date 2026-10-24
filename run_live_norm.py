#!/usr/bin/env python3
"""
=============================================================================
run_live_norm.py — [FILE 2] Live Fall Detector DENGAN Normalisasi & Model Baru
=============================================================================
File ini menjalankan pipeline BARU dengan Normalisasi Rentang Amplitudo yang
bisa diubah-ubah (`--norm-mode running_global` atau `startup_global`), serta
model terbaru yang juga bisa diubah-ubah (`--variant`):
  --variant svm     -> SVM-RBF Normalized (Default, Win F1 0.798, Recall 100%)
  --variant rf      -> Random Forest Normalized (Precision 92.9%, False Alarm Terendah)
  --variant cnn     -> 1D-CNN Normalized (Juara Cross-Room Unseen F1 0.636)
  --variant cnngru  -> CNN-GRU Normalized
  --variant bigru   -> CNN-BiGRU Normalized
=============================================================================
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import glob
import multiprocessing as mp
import platform
import queue
import signal
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from live_continuous.loader import load_model
from live_continuous.stream import StreamPreprocessor
from live_continuous.packets import (
    CHANNEL_ORDER, Packet, capture_row, CAPTURE_FIELDS, unwrap_timestamps
)
from run_live_legacy import auto_detect_serial_port, serial_ingest_process, PREDICTION_FIELDS

NORM_VARIANT_MAP = {
    "svm":    "svm",
    "rf":     "rf",
    "cnn":    "cnn_only",
    "cnngru": "cnn_gru",
    "bigru":  "bigru",
}


def resolve_norm_model_dir(norm_mode: str, variant: str) -> Path:
    sub = NORM_VARIANT_MAP[variant]
    if norm_mode == "startup_global":
        cand = Path(f"live_continuous/artifacts/norm_startup_global/{sub}")
        if cand.exists():
            return cand
    return Path(f"live_continuous/artifacts/norm_running_global/{sub}")


def main():
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    default_port = auto_detect_serial_port()
    default_capture = Path(f"data_sessions/captures/csi_live_norm_{timestamp_str}.csv")
    default_output = Path(f"data_sessions/predictions/pred_live_norm_{timestamp_str}.csv")

    parser = argparse.ArgumentParser(description="[FILE 2] Live Fall Detector DENGAN Normalisasi Amplitudo & Model Baru")
    parser.add_argument("--port", "-p", type=str, default=default_port, help=f"Port serial ESP32 (default: {default_port})")
    parser.add_argument("--baud", "-b", type=int, default=921600, help="Baud rate (default: 921600)")
    parser.add_argument("--norm-mode", "-n", choices=["running_global", "startup_global"], default="running_global",
                        help="Pilih metode normalisasi amplitudo: running_global | startup_global (default: running_global)")
    parser.add_argument("--variant", "-v", choices=list(NORM_VARIANT_MAP.keys()), default="svm",
                        help="Pilih varian model baru: svm | rf | cnn | cnngru | bigru (default: svm)")
    parser.add_argument("--model", "-m", type=Path, default=None, help="Override path folder artefak model secara manual")
    parser.add_argument("--a-ref", type=float, default=20.0, help="Target skala amplitudo referensi A_ref (default: 20.0)")
    parser.add_argument("--threshold", "-t", type=float, default=0.70, help="Ambang batas probabilitas alarm (default: 0.70)")
    parser.add_argument("--cooldown", type=float, default=4.0, help="Jeda waktu antar alarm dalam detik (default: 4.0)")
    parser.add_argument("--capture", "-c", type=Path, default=default_capture, help="Path file capture CSV")
    parser.add_argument("--no-capture", action="store_true", help="Jangan simpan data mentah CSV")
    parser.add_argument("--output", "-o", type=Path, default=default_output, help="Path file output prediksi CSV")
    args = parser.parse_args()

    model_dir = args.model if args.model is not None else resolve_norm_model_dir(args.norm_mode, args.variant)
    if not model_dir.exists():
        print(f"[ERROR] Folder model tidak ditemukan: {model_dir}")
        sys.exit(1)

    print("=" * 78)
    print(">>> [FILE 2] LIVE FALL DETECTOR — MODE NORMALISASI AMPLITUDO (MODEL BARU)")
    print("=" * 78)
    print(f"[*] Port Serial    : {args.port} (Baud: {args.baud})")
    print(f"[*] Norm Amplitudo : {args.norm_mode.upper()} (A_ref = {args.a_ref:.1f})")
    print(f"[*] Varian Model   : {args.variant.upper()} ({model_dir.as_posix()})")
    print(f"[*] Threshold      : {args.threshold:.2f} | Cooldown: {args.cooldown:.1f}s")
    print(f"[*] Raw Capture    : {'Disabled' if args.no_capture else str(args.capture)}")
    print(f"[*] Output Prediksi: {args.output}")
    print("=" * 78)

    packet_queue = mp.Queue(maxsize=1500)
    stats_queue = mp.Queue(maxsize=100)
    stop_event = mp.Event()

    ingest_proc = mp.Process(
        target=serial_ingest_process,
        args=(args.port, args.baud, packet_queue, stats_queue, stop_event),
        name="SerialIngestProcess"
    )
    ingest_proc.daemon = True
    ingest_proc.start()

    stop_requested = False
    def sig_handler(sig, frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\n[!] Ctrl+C diterima. Menyelesaikan paket terakhir...")
        else:
            sys.exit(0)
    signal.signal(signal.SIGINT, sig_handler)

    def packet_generator():
        while not stop_requested and not stop_event.is_set():
            try:
                ts_us, seq, rssi, amp = packet_queue.get(timeout=0.2)
                yield Packet(ts_us, seq, rssi, amp)
            except queue.Empty:
                continue

    model = load_model(model_dir)
    stream = StreamPreprocessor(
        startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15,
        norm_mode=args.norm_mode, a_ref=args.a_ref
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    capture_writer = None
    capture_f = None
    if not args.no_capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        capture_f = args.capture.open("w", newline="", encoding="utf-8", buffering=65536)
        capture_writer = csv.DictWriter(capture_f, fieldnames=CAPTURE_FIELDS)
        capture_writer.writeheader()

    total_packets = total_windows = scored_windows = invalid_windows = alarm_count = 0
    origin_us = last_alarm_us = None

    try:
        with args.output.open("w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=PREDICTION_FIELDS)
            writer.writeheader()
            for packet in unwrap_timestamps(packet_generator()):
                total_packets += 1
                if origin_us is None:
                    origin_us = packet.timestamp_us
                    print("[+] Paket pertama diterima! Mengunci baseline & kalibrasi amplitudo (2 detik)...")

                windows = stream.push(packet)
                for w in windows:
                    total_windows += 1
                    prob = model.probability(w.values) if w.valid else None
                    scored_windows += w.valid
                    invalid_windows += not w.valid

                    above = bool(w.valid and prob is not None and prob >= args.threshold)
                    fire = bool(above and (last_alarm_us is None or (w.end_us - last_alarm_us) >= (args.cooldown * 1e6)))
                    if fire:
                        alarm_count += 1
                        last_alarm_us = w.end_us
                        t_sec_alarm = (w.end_us - origin_us) / 1e6
                        print(
                            f"\n🚨 [ALARM #{alarm_count}] Terdeteksi Jatuh! | Waktu: {t_sec_alarm:6.1f}s | "
                            f"Model: {args.variant.upper()} ({args.norm_mode.upper()}) | Prob: {prob:.4f} (Threshold: {args.threshold:.2f})"
                        )

                    t_sec = (w.end_us - origin_us) / 1e6
                    base_mean = float(np.mean(stream.baseline)) if stream.baseline is not None else 0.0
                    rssi_s = f"{w.mean_rssi:.0f}dBm" if w.mean_rssi is not None else "--"
                    prob_s = f"{prob:.2f}" if prob is not None else " -- "
                    print(
                        f"[{t_sec:6.1f}s | {w.real_rate_hz:5.1f}Hz | {rssi_s:>6s} | Base:{base_mean:4.1f}] "
                        f"[{args.variant.upper()}-{args.norm_mode[:3].upper()}: {prob_s}] | Total Alarm: {alarm_count:<3d}   ",
                        end="\r", flush=True
                    )

                    writer.writerow({
                        "start_us": w.start_us, "end_us": w.end_us,
                        "start_sec": round((w.start_us - origin_us) / 1e6, 6),
                        "end_sec": round(t_sec, 6),
                        "quality": w.reason, "real_rate_hz": round(w.real_rate_hz, 3),
                        "max_gap_sec": round(w.max_gap_sec, 6), "mean_rssi": w.mean_rssi,
                        "probability": round(prob, 4) if prob is not None else "",
                        "above_threshold": above, "alarm": fire,
                    })

                if capture_writer:
                    capture_writer.writerow(capture_row(packet))
                    if total_packets % 100 == 0:
                        capture_f.flush()
    except KeyboardInterrupt:
        print("\n[!] Dihentikan oleh operator (Ctrl+C).")
    finally:
        stop_event.set()
        if capture_f:
            capture_f.close()
        ingest_proc.terminate()
        ingest_proc.join(timeout=2.0)

    print(f"\n[SELESAI] Total Paket: {total_packets} | Window: {scored_windows} | Total Alarm ({args.variant.upper()} - {args.norm_mode}): {alarm_count}")
    print(f"Prediksi tersimpan di: {args.output}")


if __name__ == "__main__":
    main()
