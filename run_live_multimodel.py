#!/usr/bin/env python3
"""
=============================================================================
run_live_multimodel.py — [FILE 3] Concurrent Multi-Model Live Fall Detector
                         (5 Model Lama [NONE] vs 5 Model Baru [NORMALIZED])
=============================================================================
Menjalankan evaluasi real-time serentak untuk membandingkan langsung:
  1. KELIMA MODEL LAMA (Tanpa Normalisasi Amplitudo / norm_mode="none")
  2. KELIMA MODEL BARU (Dengan Normalisasi Amplitudo / running_global atau startup_global)
secara berdampingan pada stream paket CSI yang sama persis!

Opsi mode (`--set`):
  --set both  (Default: jalankan 5 Model Lama + 5 Model Baru sekaligus = 10 model)
  --set new   (Hanya 5 Model Baru dengan normalisasi amplitudo)
  --set old   (Hanya 5 Model Lama tanpa normalisasi amplitudo)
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
from datetime import datetime
import multiprocessing as mp
import queue
import signal
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from live_continuous.loader import load_model
from live_continuous.packets import (
    CAPTURE_FIELDS,
    Packet,
    capture_row,
    unwrap_timestamps,
)
from live_continuous.stream import StreamPreprocessor
from run_live_legacy import auto_detect_serial_port, serial_ingest_process


OLD_MODELS_CFG = [
    {"id": "old_cnngru", "name": "CNN-GRU", "path": Path("live_continuous/artifacts/allrooms_pw20_final/seed_2026")},
    {"id": "old_cnn",    "name": "CNN",     "path": Path("live_continuous/artifacts/cnn_aug_allrooms/seed_2026")},
    {"id": "old_bigru",  "name": "BiGRU",   "path": Path("live_continuous/artifacts/bigru_allrooms/seed_12345")},
    {"id": "old_rf",     "name": "RF",      "path": Path("live_continuous/artifacts/rf_allrooms")},
    {"id": "old_svm",    "name": "SVM",     "path": Path("live_continuous/artifacts/svm_rbf_allrooms")},
]


def get_new_models_cfg(norm_mode: str) -> list[dict]:
    folder = "norm_startup_global" if norm_mode == "startup_global" else "norm_running_global"
    base = Path("live_continuous/artifacts") / folder
    return [
        {"id": "new_cnngru", "name": "CNN-GRU", "path": base / "cnn_gru"},
        {"id": "new_cnn",    "name": "CNN",     "path": base / "cnn_only"},
        {"id": "new_bigru",  "name": "BiGRU",   "path": base / "bigru"},
        {"id": "new_rf",     "name": "RF",      "path": base / "rf"},
        {"id": "new_svm",    "name": "SVM",     "path": base / "svm"},
    ]


def format_group_boxes(models_list: list[dict], probs: dict[str, float | None], thresh: float) -> tuple[str, int]:
    boxes = []
    n_active = 0
    for m in models_list:
        p = probs.get(m["id"])
        if p is None:
            boxes.append(f"[{m['name']}: -- ]")
        else:
            is_hi = p >= thresh
            if is_hi:
                n_active += 1
            flag = "🚨" if is_hi else " "
            boxes.append(f"[{m['name']}:{p:.2f}{flag}]")
    return "".join(boxes), n_active


def main():
    default_port = auto_detect_serial_port()
    parser = argparse.ArgumentParser(description="[FILE 3] Multi-Model Live Fall Detector (5 Old + 5 New Concurrent)")
    parser.add_argument("--port", "-p", default=default_port, help=f"Port serial ESP32 (default: {default_port})")
    parser.add_argument("--baud", "-b", type=int, default=921600, help="Baud rate (default: 921600)")
    parser.add_argument("--set", "-s", choices=["both", "new", "old"], default="both",
                        help="Pilih grup model: both (5 Lama + 5 Baru) | new (5 Baru) | old (5 Lama) (default: both)")
    parser.add_argument("--norm-mode", "-n", choices=["running_global", "startup_global"], default="running_global",
                        help="Mode normalisasi untuk grup model BARU (default: running_global)")
    parser.add_argument("--threshold", "-t", type=float, default=0.70, help="Ambang batas probabilitas alarm (default: 0.70)")
    parser.add_argument("--cooldown", type=float, default=4.0, help="Cooldown alarm per model dalam detik (default: 4.0)")
    parser.add_argument("--capture", "-c", type=Path, help="Custom capture CSV path")
    parser.add_argument("--no-capture", action="store_true", help="Jangan simpan capture CSV")
    parser.add_argument("--output", "-o", type=Path, help="Custom multi-model predictions CSV path")
    args = parser.parse_args()

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.capture is None:
        args.capture = Path(f"data_sessions/captures/csi_live_multimodel_{ts_tag}.csv")
    if args.output is None:
        args.output = Path(f"data_sessions/predictions/pred_multimodel_{ts_tag}.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    run_old = args.set in ("both", "old")
    run_new = args.set in ("both", "new")

    print("=" * 92)
    print(">>> [FILE 3] MULTI-MODEL LIVE FALL DETECTOR (KOMPARASI MODEL LAMA vs MODEL BARU)")
    print("=" * 92)
    print(f"[*] Port Serial    : {args.port} @ {args.baud} baud")
    print(f"[*] Mode Evaluasi  : {args.set.upper()} | Norm Model Baru: {args.norm_mode.upper()} (A_ref=20.0)")
    print(f"[*] Ambang Batas   : {args.threshold:.2f} | Cooldown: {args.cooldown:.1f}s")
    print(f"[*] File Prediksi  : {args.output}")
    if not args.no_capture:
        print(f"[*] File Capture   : {args.capture}")

    old_models = []
    new_models = []

    if run_old:
        print("\n[*] Memuat 5 Model LAMA (Tanpa Normalisasi / NONE):")
        for mcfg in OLD_MODELS_CFG:
            m = load_model(mcfg["path"])
            old_models.append({**mcfg, "model_obj": m, "last_alarm_us": None, "alarm_count": 0})
            print(f"  [OLD] {mcfg['name']:<8} <- {mcfg['path'].as_posix()}")

    if run_new:
        print(f"\n[*] Memuat 5 Model BARU (Normalisasi {args.norm_mode.upper()}):")
        for mcfg in get_new_models_cfg(args.norm_mode):
            m = load_model(mcfg["path"])
            new_models.append({**mcfg, "model_obj": m, "last_alarm_us": None, "alarm_count": 0})
            print(f"  [NEW] {mcfg['name']:<8} <- {mcfg['path'].as_posix()}")

    stream_old = StreamPreprocessor(startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15, norm_mode="none") if run_old else None
    stream_new = StreamPreprocessor(startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15, norm_mode=args.norm_mode, a_ref=20.0) if run_new else None

    packet_queue = mp.Queue(maxsize=1500)
    stats_queue = mp.Queue(maxsize=100)
    stop_event = mp.Event()

    capture_writer = None
    capture_f = None
    if not args.no_capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        capture_f = args.capture.open("w", newline="", encoding="utf-8", buffering=65536)
        capture_writer = csv.DictWriter(capture_f, fieldnames=CAPTURE_FIELDS)
        capture_writer.writeheader()

    ingest_proc = mp.Process(
        target=serial_ingest_process,
        args=(args.port, args.baud, packet_queue, stats_queue, stop_event),
        daemon=True,
    )
    ingest_proc.start()
    print("\n[+] Proses Serial Ingestion aktif di background!")
    print("[*] Menunggu data CSI pertama dari ESP32...")

    stop_requested = False
    def handle_sigint(sig, frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\n[!] Ctrl+C diterima. Menyelesaikan paket terakhir...")
    signal.signal(signal.SIGINT, handle_sigint)

    def packet_iter():
        while not stop_requested and not stop_event.is_set():
            try:
                ts_us, seq, rssi, amp = packet_queue.get(timeout=0.2)
                yield Packet(timestamp_us=ts_us, seq=seq, rssi=rssi, amp=amp)
            except queue.Empty:
                continue

    active_all = old_models + new_models
    pred_fields = ["start_us", "end_us", "start_sec", "end_sec", "quality", "real_rate_hz", "mean_rssi", "carrier_base_mean"]
    for m in active_all:
        pred_fields.extend([f"prob_{m['id']}", f"alarm_{m['id']}"])

    origin_us = None
    total_packets = 0
    total_windows = 0

    try:
        with args.output.open("w", newline="", encoding="utf-8") as pred_f:
            pred_writer = csv.DictWriter(pred_f, fieldnames=pred_fields)
            pred_writer.writeheader()

            for pkt in unwrap_timestamps(packet_iter()):
                total_packets += 1
                if origin_us is None:
                    origin_us = pkt.timestamp_us
                    print("[+] Paket pertama diterima! Mengunci baseline & kalibrasi (2 detik)...")

                if capture_writer is not None:
                    capture_writer.writerow(capture_row(pkt))
                    if total_packets % 100 == 0:
                        capture_f.flush()

                wins_old = stream_old.push(pkt) if stream_old is not None else []
                wins_new = stream_new.push(pkt) if stream_new is not None else []
                n_wins = max(len(wins_old), len(wins_new))

                for idx in range(n_wins):
                    total_windows += 1
                    w_ref = wins_new[idx] if idx < len(wins_new) else wins_old[idx]
                    t_sec = (w_ref.end_us - origin_us) / 1e6
                    start_sec = (w_ref.start_us - origin_us) / 1e6
                    base_stream = stream_new if stream_new is not None else stream_old
                    base_mean = float(np.mean(base_stream.baseline)) if (base_stream and base_stream.baseline is not None) else 0.0

                    row = {
                        "start_us": w_ref.start_us,
                        "end_us": w_ref.end_us,
                        "start_sec": round(start_sec, 4),
                        "end_sec": round(t_sec, 4),
                        "quality": w_ref.reason,
                        "real_rate_hz": round(w_ref.real_rate_hz, 2),
                        "mean_rssi": round(w_ref.mean_rssi, 1) if w_ref.mean_rssi is not None else "",
                        "carrier_base_mean": round(base_mean, 2),
                    }

                    probs_map: dict[str, float | None] = {}

                    if run_old and idx < len(wins_old):
                        wo = wins_old[idx]
                        for m in old_models:
                            if wo.valid:
                                p = float(m["model_obj"].probability(wo.values))
                                probs_map[m["id"]] = p
                                is_hi = p >= args.threshold
                                fire = is_hi and (m["last_alarm_us"] is None or (wo.end_us - m["last_alarm_us"]) >= args.cooldown * 1e6)
                                if fire:
                                    m["last_alarm_us"] = wo.end_us
                                    m["alarm_count"] += 1
                                row[f"prob_{m['id']}"] = round(p, 4)
                                row[f"alarm_{m['id']}"] = int(fire)
                            else:
                                probs_map[m["id"]] = None
                                row[f"prob_{m['id']}"] = ""
                                row[f"alarm_{m['id']}"] = 0

                    if run_new and idx < len(wins_new):
                        wn = wins_new[idx]
                        for m in new_models:
                            if wn.valid:
                                p = float(m["model_obj"].probability(wn.values))
                                probs_map[m["id"]] = p
                                is_hi = p >= args.threshold
                                fire = is_hi and (m["last_alarm_us"] is None or (wn.end_us - m["last_alarm_us"]) >= args.cooldown * 1e6)
                                if fire:
                                    m["last_alarm_us"] = wn.end_us
                                    m["alarm_count"] += 1
                                row[f"prob_{m['id']}"] = round(p, 4)
                                row[f"alarm_{m['id']}"] = int(fire)
                            else:
                                probs_map[m["id"]] = None
                                row[f"prob_{m['id']}"] = ""
                                row[f"alarm_{m['id']}"] = 0

                    pred_writer.writerow(row)
                    pred_f.flush()

                    rssi_s = f"{w_ref.mean_rssi:.0f}dB" if w_ref.mean_rssi is not None else "--"
                    if args.set == "both":
                        old_str, n_old = format_group_boxes(old_models, probs_map, args.threshold)
                        new_str, n_new = format_group_boxes(new_models, probs_map, args.threshold)
                        print(
                            f"[{t_sec:5.1f}s|{w_ref.real_rate_hz:4.0f}Hz|{rssi_s}|B:{base_mean:4.1f}] "
                            f"OLD({n_old}/5):{old_str} || NEW({n_new}/5):{new_str}  ",
                            end="\r", flush=True
                        )
                    elif args.set == "new":
                        new_str, n_new = format_group_boxes(new_models, probs_map, args.threshold)
                        print(
                            f"[{t_sec:5.1f}s | {w_ref.real_rate_hz:4.1f}Hz | {rssi_s} | Base:{base_mean:4.1f}] "
                            f"NEW({n_new}/5): {new_str}   ",
                            end="\r", flush=True
                        )
                    else:
                        old_str, n_old = format_group_boxes(old_models, probs_map, args.threshold)
                        print(
                            f"[{t_sec:5.1f}s | {w_ref.real_rate_hz:4.1f}Hz | {rssi_s}] "
                            f"OLD({n_old}/5): {old_str}   ",
                            end="\r", flush=True
                        )

    finally:
        stop_event.set()
        if capture_f is not None:
            capture_f.close()
        ingest_proc.terminate()
        ingest_proc.join(timeout=1.0)

    print("\n\n" + "=" * 75)
    print("          RINGKASAN SESI LIVE MULTI-MODEL (LAMA vs BARU)")
    print("=" * 75)
    print(f"Total Paket CSI Diterima : {total_packets}")
    print(f"Total Window Dievaluasi  : {total_windows}")
    if run_old and run_new:
        print("\nPerbandingan Jumlah Alarm Dipicu (Cooldown 4.0s):")
        print(f"  {'Arsitektur':<12} | {'Model LAMA (NONE)':<22} | {f'Model BARU ({args.norm_mode.upper()})':<25}")
        print("  " + "-" * 65)
        for mo, mn in zip(old_models, new_models):
            print(f"  {mo['name']:<12} | {mo['alarm_count']:>4d} alarm dipicu      | {mn['alarm_count']:>4d} alarm dipicu")
    else:
        for m in active_all:
            print(f"  * {m['id']:<12} ({m['name']}) : {m['alarm_count']} alarm dipicu")
    print("=" * 75)
    print(f"[SUCCESS] Hasil prediksi tersimpan di : {args.output.resolve()}")
    if not args.no_capture:
        print(f"[SUCCESS] Rekaman mentah CSI di        : {args.capture.resolve()}")


if __name__ == "__main__":
    main()
