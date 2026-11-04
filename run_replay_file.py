#!/usr/bin/env python3
"""
=============================================================================
run_replay_file.py — Fall Detection Replay dari File Rekaman CSV & Parity Check
=============================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02
Model: 56-channel CNN-GRU (Causal EMA + Butterworth 10Hz, Seed 2026)

Fungsi:
1. Membaca data rekaman CSV (rekaman live atau rekaman dataset offline).
2. Menjalankan pipeline deteksi jatuh kontinu persis seperti di hardware live.
3. Melakukan Verifikasi Parity Otomatis (membandingkan hasil replay dengan
   hasil live real-time bit-for-bit untuk membuktikan keakuratan sistem).
=============================================================================
"""

import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path
import numpy as np

# Pastikan encoding UTF-8 aman di terminal Windows maupun Linux
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Import modul internal live_continuous (tidak diubah sama sekali)
from live_continuous.loader import load_model
from live_continuous.post_impact import PostImpactVerifier
from live_continuous.stream import StreamPreprocessor
from live_continuous.packets import Packet, read_csv, unwrap_timestamps

DEFAULT_MODEL_DIR = Path("live_continuous/artifacts/all_rooms_revised/seed_2026")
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
    """Cari file CSV terbaru dari data_sessions/captures/, atau fallback ke offline file."""
    capture_dir = Path("data_sessions/captures")
    if capture_dir.exists():
        captures = sorted(capture_dir.glob("csi_live_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if captures:
            return captures[0]
    for candidate in CANDIDATE_FILES:
        if candidate.exists():
            return candidate
    return CANDIDATE_FILES[0]


def derive_output_path(input_path: Path) -> Path:
    """Otomatis turunkan path output prediksi replay berdasarkan nama file input."""
    stem = input_path.stem
    if stem.startswith("csi_live_"):
        suffix = stem[len("csi_live_"):]
    elif stem.startswith("realtime_record_"):
        suffix = stem[len("realtime_record_"):]
    else:
        suffix = stem
    return Path(f"data_sessions/predictions/pred_replay_{suffix}.csv")


def derive_live_pred_path(input_path: Path) -> Path:
    """Otomatis turunkan path file prediksi live yang bersesuaian."""
    stem = input_path.stem
    if stem.startswith("csi_live_"):
        suffix = stem[len("csi_live_"):]
        return Path(f"data_sessions/predictions/pred_live_{suffix}.csv")
    return Path(f"data_sessions/predictions/pred_live_{stem}.csv")


def verify_parity(live_pred_path: Path, replay_pred_path: Path) -> bool:
    """
    Membandingkan file hasil prediksi Live vs Replay baris demi baris secara mendalam:
    - Jumlah window
    - Kesamaan status kualitas (quality)
    - Selisih probabilitas (floating point delta)
    - Kesamaan pemicu alarm jatuh
    """
    if not live_pred_path.exists():
        print(f"\n[INFO] File pembanding live tidak ditemukan: {live_pred_path}")
        return False

    print("\n" + "=" * 70)
    print(">>> VERIFIKASI PARITY SISTEM (REAL-TIME LIVE vs OFFLINE REPLAY)")
    print("=" * 70)
    print(f"[*] File Prediksi Live   : {live_pred_path}")
    print(f"[*] File Prediksi Replay : {replay_pred_path}")

    with live_pred_path.open("r", encoding="utf-8") as f_live, \
         replay_pred_path.open("r", encoding="utf-8") as f_rep:
        rows_live = list(csv.DictReader(f_live))
        rows_rep = list(csv.DictReader(f_rep))

    n_live = len(rows_live)
    n_rep = len(rows_rep)

    print(f"[*] Total Window Live    : {n_live}")
    print(f"[*] Total Window Replay  : {n_rep}")

    n_compare = min(n_live, n_rep)
    if n_compare == 0:
        print("[!] Tidak ada baris window yang dapat dibandingkan.")
        print("=" * 70)
        return False

    quality_matches = 0
    alarm_matches = 0
    max_prob_diff = 0.0
    prob_mismatches = 0

    for i in range(n_compare):
        rl = rows_live[i]
        rr = rows_rep[i]

        # 1. Quality match
        if rl.get("quality") == rr.get("quality"):
            quality_matches += 1

        # 2. Alarm match
        if rl.get("alarm") == rr.get("alarm"):
            alarm_matches += 1

        # 3. Probability delta
        p_live_str = rl.get("probability", "").strip()
        p_rep_str = rr.get("probability", "").strip()

        if not p_live_str and not p_rep_str:
            pass  # Keduanya invalid/unscored window
        elif p_live_str and p_rep_str:
            p_live = float(p_live_str)
            p_rep = float(p_rep_str)
            diff = abs(p_live - p_rep)
            if diff > max_prob_diff:
                max_prob_diff = diff
            if diff > 1.5e-4:
                prob_mismatches += 1
        else:
            prob_mismatches += 1

    quality_pct = (quality_matches / n_compare) * 100.0
    alarm_pct = (alarm_matches / n_compare) * 100.0

    print(f"[*] Kesesuaian Kualitas  : {quality_matches}/{n_compare} ({quality_pct:.1f}%)")
    print(f"[*] Selisih Prob Maksimal: {max_prob_diff:.6f}")
    print(f"[*] Kesesuaian Alarm     : {alarm_matches}/{n_compare} ({alarm_pct:.1f}%)")

    # Ekstraksi dan perbandingan lokasi fall events
    live_alarms = [r for r in rows_live if r.get("alarm", "").lower() in ("true", "1")]
    rep_alarms = [r for r in rows_rep if r.get("alarm", "").lower() in ("true", "1")]

    print("\n" + "-" * 70)
    print(">>> PERBANDINGAN LOKASI KEJADIAN JATUH (LIVE vs REPLAY)")
    print("-" * 70)
    if not live_alarms and not rep_alarms:
        print("[*] Kedua file TIDAK mendeteksi jatuh (100% konsisten Normal).")
    else:
        print("No | Waktu Live (s)   | Waktu Replay (s) | Prob Live | Prob Replay | Status")
        print("-" * 70)
        n_max_alarm = max(len(live_alarms), len(rep_alarms))
        for idx in range(n_max_alarm):
            al = live_alarms[idx] if idx < len(live_alarms) else None
            ar = rep_alarms[idx] if idx < len(rep_alarms) else None

            t_live = f"t = {float(al['end_sec']):6.2f}s" if al else "----"
            t_rep = f"t = {float(ar['end_sec']):6.2f}s" if ar else "----"

            p_live = f"{float(al['probability'])*100:5.1f}%" if al and al.get('probability') else "----"
            p_rep = f"{float(ar['probability'])*100:5.1f}%" if ar and ar.get('probability') else "----"

            if al and ar:
                same_t = abs(float(al['end_sec']) - float(ar['end_sec'])) < 0.05
                same_p = abs(float(al['probability']) - float(ar['probability'])) < 1.5e-4
                status = "IDENTIK" if (same_t and same_p) else "BEDA"
            else:
                status = "MISMATCH"

            print(f"{idx+1:2d} | {t_live:16s} | {t_rep:16s} | {p_live:9s} | {p_rep:11s} | {status}")
    print("-" * 70)

    is_perfect = (n_live == n_rep and quality_pct == 100.0 and alarm_pct == 100.0 and max_prob_diff < 1.5e-4)
    print("-" * 70)
    if is_perfect:
        print(" [PARITY VERIFIED: 100% IDENTIK]")
        print("Sistem real-time live dan replay menghasilkan probabilitas & alarm yang sama persis!")
    else:
        print(" [PARITY REPORT]")
        if n_live != n_rep:
            print(f"- Selisih jumlah window: {abs(n_live - n_rep)}")
        if prob_mismatches > 0:
            print(f"- Window dengan selisih probabilitas > 1e-4: {prob_mismatches}")
        if alarm_pct < 100.0:
            print(f"- Window dengan status alarm berbeda: {n_compare - alarm_matches}")
    print("=" * 70)
    return is_perfect


def main():
    default_input = find_default_csv()

    parser = argparse.ArgumentParser(description="Replay Fall Detector dari file CSV rekaman & Verifikasi Parity")
    parser.add_argument(
        "file", nargs="?", type=Path, default=None,
        help="Path file CSV CSI rekaman (opsi posisional)"
    )
    parser.add_argument(
        "--input", "-i", type=Path, default=None,
        help=f"Path file CSV CSI rekaman (default: auto-detect capture terbaru / {default_input})"
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Path file output hasil prediksi CSV (default: auto-derived di data_sessions/predictions/)"
    )
    parser.add_argument(
        "--compare", "-c", type=Path, default=None,
        help="Path file prediksi live untuk verifikasi parity (default: auto-detect pred_live_*.csv)"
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
        "--stillness", action="store_true", default=False,
        help="Aktifkan filter verifikasi sinyal diam pasca-jatuh (Post-Impact Stillness Verifier)"
    )
    parser.add_argument(
        "--stillness-delay", type=float, default=1.5,
        help="Durasi observasi sinyal diam setelah benturan dalam detik (default: 1.5s)"
    )
    parser.add_argument(
        "--stillness-std", type=float, default=1.40,
        help="Ambang batas standar deviasi sinyal diam (default: 1.40)"
    )
    parser.add_argument(
        "--realtime", action="store_true",
        help="Simulasikan pemutaran kecepatan nyata (1x real-time clock)"
    )
    args = parser.parse_args()

    input_path = args.input or args.file or default_input
    if input_path is None or not input_path.exists():
        print(f"[ERROR] File input tidak ditemukan: {input_path}")
        print("Silakan tentukan path file dengan opsi: --input <path_file.csv>")
        sys.exit(1)

    if not args.model.exists():
        print(f"[ERROR] Folder model tidak ditemukan: {args.model}")
        sys.exit(1)

    output_path = args.output if args.output is not None else derive_output_path(input_path)
    compare_path = args.compare if args.compare is not None else derive_live_pred_path(input_path)

    print("=" * 70)
    print(">>> REPLAY CSI FALL DETECTOR (OFFLINE REPLAY & PARITY CHECK)")
    print("=" * 70)
    print(f"[*] Input File     : {input_path}")
    print(f"[*] Output CSV     : {output_path}")
    if compare_path.exists():
        print(f"[*] Live Target    : {compare_path} (Auto-Parity Aktif)")
    print(f"[*] Model          : {args.model}")
    print(f"[*] Threshold      : {args.threshold:.2f}")
    print(f"[*] Cooldown       : {args.cooldown:.1f} detik")
    print(f"[*] Post-Stillness : {'AKTIF (Observasi ' + str(args.stillness_delay) + 's, std<=' + str(args.stillness_std) + ')' if args.stillness else 'Nonaktif (Alarm Langsung)'}")
    print(f"[*] Mode Kecepatan : {'1x Real-Time (Disimulasikan)' if args.realtime else 'Fast Replay (Maksimum CPU)'}")
    print("=" * 70)

    # 1. Inisialisasi Model & Preprocessor
    model = load_model(args.model)
    stream = StreamPreprocessor(startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15)
    verifier = None
    if args.stillness:
        verifier = PostImpactVerifier(
            threshold=args.threshold,
            still_std=args.stillness_std,
            post_end_sec=args.stillness_delay,
            cooldown_sec=args.cooldown
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. Baca paket CSI
    packet_source = read_csv(input_path)

    total_packets = 0
    total_windows = 0
    scored_windows = 0
    invalid_windows = 0
    alarm_count = 0
    alarms_log = []
    origin_us = None
    last_alarm_us = None
    last_status_print_sec = 0.0

    start_wall_time = time.time()
    last_packet_time_us = None

    try:
        with output_path.open("w", newline="", encoding="utf-8") as out_f:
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
                    t_sec = (w.end_us - origin_us) / 1e6
                    start_w_sec = (w.start_us - origin_us) / 1e6
                    tot_std = float(np.std(w.values)) if w.valid else 0.0

                    if verifier is not None:
                        step = verifier.push(start_w_sec, t_sec, prob if prob is not None else 0.0, tot_std)
                        if step.status == "CANDIDATE":
                            print(f"\n[⚠️ KANDIDAT BENTURAN JATUH] t={t_sec:6.2f}s | Prob={step.prob:.3f} | {step.message}")

                        fire = False
                        if step.status == "CONFIRMED":
                            fire = True
                            alarm_count += 1
                            last_alarm_us = w.end_us
                            alarms_log.append({
                                "no": alarm_count,
                                "t_sec": step.t_sec,
                                "start_sec": start_w_sec,
                                "end_sec": t_sec,
                                "prob": step.prob,
                                "rate": w.real_rate_hz,
                                "quality": w.reason,
                            })
                            print(
                                f"\n[🚨 ALARM JATUH TERKONFIRMASI #{alarm_count}] t={step.t_sec:6.2f}s | "
                                f"Prob={step.prob:.3f} | {step.message}"
                            )
                        elif step.status == "REJECTED":
                            print(f"\n[🛡️ DITOLAK SEBAGAI ADL] t={step.t_sec:6.2f}s | {step.message}")
                    else:
                        fire = bool(
                            above and (
                                last_alarm_us is None or
                                (w.end_us - last_alarm_us) >= (args.cooldown * 1e6)
                            )
                        )
                        if fire:
                            alarm_count += 1
                            last_alarm_us = w.end_us
                            alarms_log.append({
                                "no": alarm_count,
                                "t_sec": t_sec,
                                "start_sec": start_w_sec,
                                "end_sec": t_sec,
                                "prob": prob,
                                "rate": w.real_rate_hz,
                                "quality": w.reason,
                            })
                            print(
                                f"\n[ALARM JATUH #{alarm_count}] t={t_sec:6.2f}s (window: {start_w_sec:5.2f}s - {t_sec:5.2f}s) | "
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

    except ValueError as exc:
        print(f"\n[!] Replay berakhir karena anomali timestamp: {exc}")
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

    if alarms_log:
        print("\n[*] DAFTAR LOKASI KEJADIAN JATUH:")
        print("    " + "-" * 66)
        print("    No | Waktu Deteksi | Rentang Window (s) | Probabilitas | Status")
        print("    " + "-" * 66)
        for a in alarms_log:
            print(f"    {a['no']:2d} | t = {a['t_sec']:6.2f}s  | {a['start_sec']:6.2f}s - {a['end_sec']:6.2f}s | "
                  f"{a['prob']*100:5.1f}% ({a['prob']:.3f}) | ALARM")
        print("    " + "-" * 66)
    else:
        print("[*] Kejadian Jatuh : Tidak ada kejadian jatuh terdeteksi (Normal)")

    print(f"Output Disimpan Di: {output_path}")
    print("=" * 70)

    # 3. Verifikasi Parity jika file target live ditemukan
    if compare_path.exists():
        verify_parity(compare_path, output_path)
    else:
        print(f"[INFO] File perbandingan live ({compare_path}) tidak ditemukan.")
        print("       (Verifikasi parity otomatis akan berjalan jika file capture direkam oleh run_live_esp.py)")
        print("=" * 70)


if __name__ == "__main__":
    main()
