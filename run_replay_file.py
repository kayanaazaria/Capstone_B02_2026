#!/usr/bin/env python3
"""
=============================================================================
run_replay_file.py — Fall Detection Replay dari File Rekaman CSV
=============================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02
Model: 56-channel CNN-GRU (Causal EMA + Butterworth 10Hz, Seed 2026)

Membaca data rekaman CSV (default: realtime_record_20261009_155342.csv)
dan menjalankan pipeline deteksi jatuh kontinu persis seperti di hardware live.
=============================================================================
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# Pastikan encoding UTF-8 aman di terminal Windows maupun Linux
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Import modul internal live_continuous
from live_continuous.model import NumpyFallModel
from live_continuous.stream import StreamPreprocessor
from live_continuous.packets import read_csv, unwrap_timestamps

DEFAULT_MODEL_DIR = Path("live_continuous/artifacts/cutoff10/seed_2026")
CANDIDATE_FILES = [
    Path("realtime_record_20261009_155342.csv"),
    Path("dataset_baru/dataset_realtime/fall_detector_project/realtime_record_20261009_155342.csv"),
]

PREDICTION_FIELDS = (
    "start_us", "end_us", "start_sec", "end_sec", "quality",
    "real_rate_hz", "max_gap_sec", "mean_rssi", "probability",
    "above_threshold", "alarm"
)


def find_default_csv() -> Path:
    for candidate in CANDIDATE_FILES:
        if candidate.exists():
            return candidate
    return CANDIDATE_FILES[0]


def main():
    parser = argparse.ArgumentParser(description="Replay Fall Detector dari file CSV rekaman")
    parser.add_argument(
        "--input", "-i", type=Path, default=find_default_csv(),
        help=f"Path file CSV CSI rekaman (default: {find_default_csv()})"
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("data_sessions/predictions/pred_replay_20261009_155342.csv"),
        help="Path file output hasil prediksi CSV"
    )
    parser.add_argument(
        "--model", "-m", type=Path, default=DEFAULT_MODEL_DIR,
        help="Path folder artefak model weights"
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.5,
        help="Ambang batas probabilitas alarm (default: 0.5)"
    )
    parser.add_argument(
        "--cooldown", type=float, default=4.0,
        help="Jeda waktu antar alarm dalam detik (default: 4.0)"
    )
    parser.add_argument(
        "--realtime", action="store_true",
        help="Simulasikan pemutaran kecepatan nyata (1x real-time clock)"
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"[ERROR] File input tidak ditemukan: {args.input}")
        print("Silakan tentukan path file dengan opsi: --input <path_file.csv>")
        sys.exit(1)

    if not args.model.exists():
        print(f"[ERROR] Folder model tidak ditemukan: {args.model}")
        sys.exit(1)

    print("=" * 70)
    print(">>> REPLAY CSI FALL DETECTOR (OFFLINE REPLAY)")
    print("=" * 70)
    print(f"[*] Input File     : {args.input}")
    print(f"[*] Output CSV     : {args.output}")
    print(f"[*] Model          : {args.model}")
    print(f"[*] Threshold      : {args.threshold:.2f}")
    print(f"[*] Cooldown       : {args.cooldown:.1f} detik")
    print(f"[*] Mode Kecepatan : {'1x Real-Time (Disimulasikan)' if args.realtime else 'Fast Replay (Maksimum CPU)'}")
    print("=" * 70)

    # 1. Inisialisasi Model & Preprocessor
    model = NumpyFallModel(args.model)
    stream = StreamPreprocessor(startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # 2. Baca paket CSI
    packet_source = read_csv(args.input)

    total_packets = 0
    total_windows = 0
    scored_windows = 0
    invalid_windows = 0
    alarm_count = 0
    origin_us = None
    last_alarm_us = None
    last_status_print_sec = 0.0

    start_wall_time = time.time()
    last_packet_time_us = None

    try:
        with args.output.open("w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=PREDICTION_FIELDS)
            writer.writeheader()

            for packet in unwrap_timestamps(packet_source):
                total_packets += 1
                if origin_us is None:
                    origin_us = packet.timestamp_us
                    last_packet_time_us = packet.timestamp_us

                # Jika mode --realtime diaktifkan, beri sleep sesuai selisih timestamp
                if args.realtime and last_packet_time_us is not None:
                    delta_us = packet.timestamp_us - last_packet_time_us
                    if 0 < delta_us < 200_000:
                        time.sleep(delta_us / 1e6)
                last_packet_time_us = packet.timestamp_us

                windows = stream.push(packet)
                for w in windows:
                    total_windows += 1
                    prob = model.probability(w.values) if w.valid else None
                    scored_windows += w.valid
                    invalid_windows += not w.valid

                    above = bool(w.valid and prob is not None and prob >= args.threshold)
                    fire = bool(
                        above and (
                            last_alarm_us is None or
                            (w.end_us - last_alarm_us) >= (args.cooldown * 1e6)
                        )
                    )

                    t_sec = (w.end_us - origin_us) / 1e6

                    if fire:
                        alarm_count += 1
                        last_alarm_us = w.end_us
                        print(
                            f"\n[ALARM JATUH] t={t_sec:6.2f}s | "
                            f"Probabilitas: {prob:.3f} ({prob*100:5.1f}%) | "
                            f"Rate: {w.real_rate_hz:5.1f} Hz | Quality: {w.reason}"
                        )

                    # Cetak status berkala tiap 5 detik waktu stream
                    if t_sec - last_status_print_sec >= 5.0:
                        last_status_print_sec = t_sec
                        print(
                            f"[STATUS] t={t_sec:6.1f}s | Paket: {total_packets:5d} | "
                            f"Window: {scored_windows:4d} (Invalid: {invalid_windows}) | "
                            f"Total Alarm: {alarm_count}",
                            end="\r" if not fire else "",
                            flush=True
                        )

                    writer.writerow({
                        "start_us": w.start_us,
                        "end_us": w.end_us,
                        "start_sec": round((w.start_us - origin_us) / 1e6, 6),
                        "end_sec": round((w.end_us - origin_us) / 1e6, 6),
                        "quality": w.reason,
                        "real_rate_hz": round(w.real_rate_hz, 3),
                        "max_gap_sec": round(w.max_gap_sec, 6),
                        "mean_rssi": w.mean_rssi,
                        "probability": round(prob, 4) if prob is not None else "",
                        "above_threshold": above,
                        "alarm": fire,
                    })

    except KeyboardInterrupt:
        print("\n[!] Dihentikan oleh pengguna (Ctrl+C).")

    elapsed_wall = time.time() - start_wall_time
    stream_duration_sec = ((last_packet_time_us - origin_us) / 1e6) if (last_packet_time_us and origin_us) else 0.0

    print("\n" + "=" * 70)
    print(">>> RINGKASAN HASIL REPLAY")
    print("=" * 70)
    print(f"Durasi Data CSI   : {stream_duration_sec:.2f} detik")
    print(f"Waktu Eksekusi    : {elapsed_wall:.2f} detik")
    print(f"Total Paket       : {total_packets}")
    print(f"Paket Ditolak     : {stream.rejected_packets}")
    print(f"Total Window      : {total_windows} (Scored: {scored_windows}, Blocked Quality: {invalid_windows})")
    print(f"Total Alarm Jatuh : {alarm_count}")
    print(f"Output Disimpan Di: {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
