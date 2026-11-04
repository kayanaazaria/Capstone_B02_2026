#!/usr/bin/env python3
"""
=============================================================================
run_live_esp.py — Fall Detection Real-Time dari ESP32 Serial (Multiprocess Architecture)
=============================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02
Model: 56-channel CNN-GRU (Causal EMA + Butterworth 10Hz, Seed 2026)

Arsitektur 2 Proses Terisolasi (Zero GIL Contention):
  - PROSES A (Serial Reader & Parser):
    Menyerap data UART secara chunked (8KB) ke dalam bytearray.
    Parsing CSI menjadi format Packet (ts_us, seq, rssi, amp).
    Menghitung statistik Rx Rate, Seq Gaps, dan RSSI langsung di sumber hulu.
    Mengirimkan paket bersih ke IPC Queue.
    * Memiliki GIL sendiri di CPU Core terpisah, bebas dari beban model! *

  - PROSES B (Main Detection Engine):
    Membaca IPC Queue.
    Menjalankan StreamPreprocessor (EMA kausal, Butterworth 10Hz) & NumpyFallModel.
    Menampilkan status live multi-metrik real-time.
=============================================================================
"""

import os
# Batasi OpenBLAS / MKL agar tidak membuka worker thread pool yang mengganggu reader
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

# Pastikan encoding UTF-8 aman di terminal Windows maupun Linux
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

# Import modul internal live_continuous (tidak diubah sama sekali)
# load_model memilih backend yang tepat (CNN-GRU / SVM / RF / CNN-only / BiGRU)
# berdasarkan manifest.json di folder artefak, sehingga --model bisa menunjuk
# ke artefak model apa pun tanpa mengubah kode.
from live_continuous.loader import load_model
from live_continuous.markers import MarkerRecorder, MarkerServer
from live_continuous.post_impact import PostImpactVerifier
from live_continuous.stream import StreamPreprocessor
from live_continuous.packets import (
    CHANNEL_ORDER, Packet, capture_row, CAPTURE_FIELDS, unwrap_timestamps
)

DEFAULT_MODEL_DIR = Path("live_continuous/artifacts/all_rooms_revised/seed_2026")
PREDICTION_FIELDS = (
    "start_us", "end_us", "start_sec", "end_sec", "quality",
    "real_rate_hz", "max_gap_sec", "mean_rssi", "probability",
    "above_threshold", "alarm"
)


def auto_detect_serial_port() -> str:
    """Mendeteksi port serial ESP32 secara otomatis pada Linux / Windows."""
    system = platform.system()
    if system == "Linux":
        candidates = ["/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyUSB0", "/dev/ttyUSB1"]
        for p in candidates:
            if os.path.exists(p):
                return p
        matches = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
        if matches:
            return matches[0]
        return "/dev/ttyACM0"
    elif system == "Windows":
        return "COM4"
    return "/dev/ttyACM0"


# ═══════════════════════════════════════════════════════════════════════════
# PROSES A: SERIAL INGESTION & PARSER (Berjalan di Core CPU Mandiri)
# ═══════════════════════════════════════════════════════════════════════════
def serial_ingest_process(port: str, baud: int, packet_queue: mp.Queue, stats_queue: mp.Queue, stop_event: mp.Event):
    """
    Proses mandiri khusus I/O serial dan parsing CSI.
    Bebas dari GIL proses inferensi utama, menjamin UART tidak pernah starvation.
    """
    try:
        import serial
    except ImportError:
        print("[ERROR] pyserial belum terpasang.")
        return

    print(f"[*] [Process A] Membuka port serial {port} @ {baud}...")
    try:
        ser = serial.Serial(port, baud, timeout=1.0)
        if hasattr(ser, "set_buffer_size"):
            try:
                ser.set_buffer_size(rx_size=131072)
            except Exception:
                pass
        try:
            ser.dtr = True
            ser.rts = True
        except Exception:
            pass
        ser.reset_input_buffer()
        print(f"[+] [Process A] Port serial {port} berhasil dibuka!")
    except Exception as e:
        print(f"[ERROR] [Process A] Gagal membuka port serial: {e}")
        return

    _CHANNEL_ORDER_ARR = np.array(list(CHANNEL_ORDER), dtype=np.intp)
    buffer = bytearray()
    last_seq = None
    seq_gaps = 0
    pkt_ok = 0
    pkt_bad = 0
    queue_dropped = 0
    last_rssi = None
    last_stat_time = time.time()

    while not stop_event.is_set():
        try:
            waiting = getattr(ser, "in_waiting", 1)
            chunk = ser.read(min(waiting if waiting > 0 else 1, 8192))
            if not chunk:
                continue
            buffer.extend(chunk)

            while b"\n" in buffer:
                line_end = buffer.find(b"\n")
                line_bytes = buffer[:line_end]
                del buffer[:line_end + 1]

                line = line_bytes.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                if line.startswith("CSI_STATS,") or line.startswith("[ESP]"):
                    continue
                if "CSI_DATA" not in line or "[" not in line or "]" not in line:
                    pkt_bad += 1
                    continue

                try:
                    left = line.index("[")
                    right = line.rindex("]")
                    parts = line[:left].rstrip(',"').split(",")
                    if len(parts) < 14:
                        pkt_bad += 1
                        continue

                    # Parsing string array bersih tanpa DeprecationWarning
                    raw_str = line[left + 1:right].strip()
                    vals = [float(x) for x in raw_str.split(",") if x]
                    if len(vals) != 128:
                        pkt_bad += 1
                        continue

                    raw = np.array(vals, dtype=np.float64)
                    if not np.isfinite(raw).all():
                        pkt_bad += 1
                        continue
                    amp = np.hypot(raw[::2], raw[1::2])[_CHANNEL_ORDER_ARR]

                    ts_us = int(parts[9])
                    seq = int(parts[1]) if parts[1] else None
                    rssi = float(parts[3]) if parts[3] else None
                    if rssi is not None:
                        last_rssi = rssi

                    pkt_ok += 1
                    if seq is not None:
                        if last_seq is not None:
                            diff = (seq - last_seq - 1) % 65536
                            if 0 < diff < 1000:
                                seq_gaps += diff
                        last_seq = seq

                    # Kirim tuple data ke Main Process
                    try:
                        packet_queue.put_nowait((ts_us, seq, rssi, amp))
                    except queue.Full:
                        try:
                            packet_queue.get_nowait()
                            queue_dropped += 1
                        except queue.Empty:
                            pass
                        packet_queue.put_nowait((ts_us, seq, rssi, amp))

                except Exception:
                    pkt_bad += 1

            now = time.time()
            if now - last_stat_time >= 1.0:
                dt = now - last_stat_time
                rx_rate = pkt_ok / dt
                drop_pct = (100.0 * seq_gaps / max(pkt_ok + seq_gaps, 1))
                try:
                    stats_queue.put_nowait((rx_rate, drop_pct, seq_gaps, pkt_ok, pkt_bad, queue_dropped, last_rssi))
                except queue.Full:
                    pass
                pkt_ok = 0
                seq_gaps = 0
                pkt_bad = 0
                last_stat_time = now

        except Exception as e:
            print(f"[ERROR Serial Ingest] {e}")
            time.sleep(0.05)

    ser.close()
    print("[*] [Process A] Serial reader ditutup dengan aman.")


# ═══════════════════════════════════════════════════════════════════════════
# PROSES B: DETECTION ENGINE & FILTERING (Main Process)
# ═══════════════════════════════════════════════════════════════════════════
def main():
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    default_port = auto_detect_serial_port()
    default_capture = Path(f"data_sessions/captures/csi_live_{timestamp_str}.csv")
    default_output = Path(f"data_sessions/predictions/pred_live_{timestamp_str}.csv")

    parser = argparse.ArgumentParser(description="Live Real-Time Fall Detector dari ESP32 Serial (Multiprocess)")
    parser.add_argument(
        "--port", "-p", type=str, default=default_port,
        help=f"Port serial ESP32 (default: {default_port})"
    )
    parser.add_argument(
        "--baud", "-b", type=int, default=921600,
        help="Baud rate komunikasi serial (default: 921600)"
    )
    parser.add_argument(
        "--capture", "-c", type=Path, default=default_capture,
        help=f"Path file penyimpanan data mentah CSI (default: {default_capture})"
    )
    parser.add_argument(
        "--no-capture", action="store_true",
        help="Jangan simpan data mentah CSV (hanya tampilkan deteksi, lebih hemat I/O)"
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=default_output,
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
    parser.add_argument("--marker-port", type=int,
                        help="Enable a network activity marker server on this TCP port")
    parser.add_argument("--marker-bind", default="127.0.0.1",
                        help="Marker server bind address; use 0.0.0.0 for another laptop")
    parser.add_argument("--marker-events", type=Path,
                        help="New events.csv path; detailed log is written beside it")
    args = parser.parse_args()

    if args.marker_port is not None:
        if not 1 <= args.marker_port <= 65535:
            parser.error("--marker-port must be between 1 and 65535")
        if args.marker_events is None:
            parser.error("--marker-events is required with --marker-port")
        if args.no_capture:
            parser.error("Activity markers require a raw CSI capture; remove --no-capture")
    elif args.marker_events is not None:
        parser.error("--marker-events requires --marker-port")
    if args.marker_events is not None:
        marker_log_path = args.marker_events.with_name(args.marker_events.stem + ".markers.csv")
        if args.marker_events.exists() or marker_log_path.exists():
            parser.error("Marker files already exist; choose a new session or move the old files")
        if args.marker_events in {args.capture, args.output} or marker_log_path in {args.capture, args.output}:
            parser.error("Capture, predictions, and marker files need distinct paths")

    if not args.model.exists():
        print(f"[ERROR] Folder model tidak ditemukan: {args.model}")
        sys.exit(1)

    print("=" * 70)
    print(">>> LIVE REAL-TIME CSI FALL DETECTOR (MULTIPROCESS ARCHITECTURE)")
    print("=" * 70)
    print(f"[*] Port Serial    : {args.port} (Baud: {args.baud})")
    print(f"[*] Raw Capture    : {'Disabled' if args.no_capture else str(args.capture)}")
    print(f"[*] Output Prediksi: {args.output}")
    print(f"[*] Model          : {args.model}")
    print(f"[*] Threshold      : {args.threshold:.2f}")
    print(f"[*] Cooldown       : {args.cooldown:.1f} detik")
    print(f"[*] Post-Stillness : {'AKTIF (Observasi ' + str(args.stillness_delay) + 's, std<=' + str(args.stillness_std) + ')' if args.stillness else 'Nonaktif (Alarm Langsung)'}")
    print("=" * 70)

    # 1. Buat IPC Queue dan Sinkronisasi Antar-Proses
    packet_queue = mp.Queue(maxsize=1500)
    stats_queue = mp.Queue(maxsize=100)
    stop_event = mp.Event()

    # 2. Spawn Proses A (Serial Ingestion & Parsing)
    ingest_proc = mp.Process(
        target=serial_ingest_process,
        args=(args.port, args.baud, packet_queue, stats_queue, stop_event),
        name="SerialIngestProcess"
    )
    ingest_proc.daemon = True
    ingest_proc.start()
    print("[+] Proses A (Serial Ingestion) aktif di Core terpisah!")
    print("[*] Menunggu data CSI pertama...")

    stop_requested = False
    def sig_handler(sig, frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\n[!] Ctrl+C diterima. Menyelesaikan paket terakhir dengan rapi...")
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

    # 3. Inisialisasi Model & StreamPreprocessor
    # load_model membaca manifest.json dan mengembalikan backend yang cocok.
    model = load_model(args.model)
    print(f"[*] Tipe Model     : {model.manifest.get('model_type', 'cnn_gru')}")
    stream = StreamPreprocessor(startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    verifier = None
    if args.stillness:
        verifier = PostImpactVerifier(
            threshold=args.threshold,
            still_std=args.stillness_std,
            post_end_sec=args.stillness_delay,
            cooldown_sec=args.cooldown
        )

    capture_writer = None
    capture_f = None
    if not args.no_capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        capture_f = args.capture.open("w", newline="", encoding="utf-8", buffering=65536)
        capture_writer = csv.DictWriter(capture_f, fieldnames=CAPTURE_FIELDS)
        capture_writer.writeheader()

    total_packets = 0
    total_windows = 0
    scored_windows = 0
    invalid_windows = 0
    alarm_count = 0
    alarms_log = []
    origin_us = None
    last_alarm_us = None
    start_wall_time = time.time()
    last_packet_time_us = None

    # Status stats
    latest_rx_hz = 0.0
    latest_drop_pct = 0.0
    latest_queue_dropped = 0
    latest_rssi = None
    last_status_wall_time = time.time()
    marker_recorder = None
    marker_server = None

    try:
        if args.marker_port is not None:
            marker_recorder = MarkerRecorder(args.marker_events, marker_log_path)
            marker_server = MarkerServer(args.marker_bind, args.marker_port, marker_recorder)
            marker_server.start()
            print(f"\n[*] Activity marker server: {args.marker_bind}:{args.marker_port}")
            print(f"[*] Activity events: {args.marker_events}; audit log: {marker_log_path}")
        with args.output.open("w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=PREDICTION_FIELDS)
            writer.writeheader()

            for packet in unwrap_timestamps(packet_generator()):
                total_packets += 1
                if origin_us is None:
                    origin_us = packet.timestamp_us
                    print("[+] Paket pertama diterima! Memulai estimasi sampling rate (2 detik)...")
                if marker_recorder is not None:
                    marker_recorder.update_packet(packet.timestamp_us, packet.seq)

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
                                f"\n[🚨 ALARM JATUH #{alarm_count}] t={t_sec:6.2f}s (window: {start_w_sec:5.2f}s - {t_sec:5.2f}s) | "
                                f"Probabilitas: {prob:.3f} ({prob*100:5.1f}%) | "
                                f"Rate: {w.real_rate_hz:5.1f} Hz | Quality: {w.reason}"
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

                if capture_writer:
                    capture_writer.writerow(capture_row(packet))
                    if total_packets % 100 == 0:
                        capture_f.flush()

                # Cek update statistik dari Process A
                while not stats_queue.empty():
                    try:
                        rx_hz, drop_pct, seq_gaps, pkt_ok, pkt_bad, q_drop, rssi_val = stats_queue.get_nowait()
                        latest_rx_hz = rx_hz
                        latest_drop_pct = drop_pct
                        latest_queue_dropped = q_drop
                        if rssi_val is not None:
                            latest_rssi = rssi_val
                    except queue.Empty:
                        break

                now_wall = time.time()
                if now_wall - last_status_wall_time >= 1.0:
                    last_status_wall_time = now_wall
                    stream_t = ((last_packet_time_us - origin_us) / 1e6) if origin_us else 0.0
                    q_size = packet_queue.qsize()

                    last_win_rate = windows[-1].real_rate_hz if windows else (stream.fs_hz or 0.0)
                    last_win_quality = windows[-1].reason if windows else "init"
                    last_win_gap = windows[-1].max_gap_sec if windows else 0.0
                    rssi_str = f"{latest_rssi:.0f}dBm" if latest_rssi is not None else "--"
                    still_status = ""
                    if verifier is not None:
                        if verifier._cand_last_end is not None:
                            still_status = " | Stillness:OBSERVING"
                        else:
                            still_status = " | Stillness:IDLE"

                    print(
                        f"[STATUS] t={stream_t:5.1f}s | "
                        f"Rx:{latest_rx_hz:4.1f}Hz (SeqDrop:{latest_drop_pct:4.1f}%) | "
                        f"RSSI:{rssi_str}"
                        f"{still_status} | "
                        f"Stream:{last_win_rate:4.1f}Hz (gap:{last_win_gap*1000:3.0f}ms) | "
                        f"Win:{scored_windows} (blk:{invalid_windows},{last_win_quality}) | "
                        f"Q:{q_size:3d} (Drop:{latest_queue_dropped}) | "
                        f"Alarms:{alarm_count}",
                        end="\r",
                        flush=True
                    )
                    if capture_f:
                        capture_f.flush()
                    out_f.flush()

    except ValueError as exc:
        print(f"\n[!] Sesi berakhir karena anomali timestamp / ESP reset: {exc}")
    except KeyboardInterrupt:
        print("\n[!] Dihentikan oleh operator (Ctrl+C).")
    finally:
        stop_event.set()
        if marker_server is not None:
            marker_server.shutdown()
            marker_server.server_close()
        if marker_recorder is not None:
            if marker_recorder.active is not None:
                print(f"\n[!] Unfinished marker: {marker_recorder.active['event_type']}; check the marker log")
            marker_recorder.close()
        if capture_f:
            capture_f.close()
        ingest_proc.terminate()
        ingest_proc.join(timeout=2.0)

    elapsed_wall = time.time() - start_wall_time
    stream_duration_sec = ((last_packet_time_us - origin_us) / 1e6) if (last_packet_time_us and origin_us) else 0.0

    print("\n" + "=" * 70)
    print(">>> RINGKASAN SESI LIVE CSI")
    print("=" * 70)
    print(f"Durasi Stream CSI : {stream_duration_sec:.2f} detik")
    print(f"Waktu Berjalan    : {elapsed_wall:.2f} detik")
    print(f"Total Paket CSI   : {total_packets}")
    print(f"Paket Ditolak Fltr: {stream.rejected_packets}")
    print(f"Paket Drop Antrean: {latest_queue_dropped}")
    print(f"Total Window      : {total_windows} (Scored: {scored_windows}, Blocked Quality: {invalid_windows})")
    print(f"Total Alarm Jatuh : {alarm_count}")

    if alarms_log:
        print("\n[*] DAFTAR LOKASI KEJADIAN JATUH:")
        print("    " + "-" * 66)
        print("    No | Waktu Deteksi | Rentang Window (s) | Probabilitas | Quality")
        print("    " + "-" * 66)
        for a in alarms_log:
            print(f"    {a['no']:2d} | t = {a['t_sec']:6.2f}s  | {a['start_sec']:6.2f}s - {a['end_sec']:6.2f}s | "
                  f"{a['prob']*100:5.1f}% ({a['prob']:.3f}) | {a['quality']}")
        print("    " + "-" * 66)
    else:
        print("[*] Kejadian Jatuh : Tidak ada kejadian jatuh terdeteksi (Normal)")

    if not args.no_capture:
        print(f"File Raw Capture  : {args.capture}")
    print(f"File Prediksi     : {args.output}")
    print("=" * 70)

    if not args.no_capture and total_packets > 0:
        print("\n>>> CARA VERIFIKASI PARITY (OFFLINE REPLAY):")
        print("Jalankan perintah ini untuk memutar ulang rekaman & memverifikasi hasil 100% identik:")
        print(f"  python3 run_replay_file.py --input {args.capture}")
        print("=" * 70)


if __name__ == "__main__":
    main()
