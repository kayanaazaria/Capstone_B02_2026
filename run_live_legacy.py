#!/usr/bin/env python3
"""
=============================================================================
run_live_legacy.py — [FILE 1] Live Fall Detector TANPA Normalisasi (Model Lama)
=============================================================================
File ini menjalankan pipeline LAMA (norm_mode="none") menggunakan model-model
sebelum normalisasi amplitudo, namun memudahkan Anda mengganti varian model
lama menggunakan flag `--variant`:
  --variant cnngru  -> live_continuous/artifacts/all_rooms_revised/seed_2026
  --variant cnn     -> live_continuous/artifacts/cnn_aug_allrooms/seed_2026
  --variant bigru   -> live_continuous/artifacts/bigru_allrooms/seed_12345
  --variant rf      -> live_continuous/artifacts/rf_allrooms
  --variant svm     -> live_continuous/artifacts/svm_rbf_allrooms
  --variant lab     -> live_continuous/artifacts/all_rooms_model/seed_42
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
from live_continuous.markers import MarkerRecorder, MarkerServer
from live_continuous.stream import StreamPreprocessor
from live_continuous.packets import (
    CHANNEL_ORDER, Packet, capture_row, CAPTURE_FIELDS, unwrap_timestamps
)

LEGACY_VARIANTS = {
    "cnngru": Path("live_continuous/artifacts/all_rooms_revised/seed_2026"),
    "cnn":    Path("live_continuous/artifacts/cnn_aug_allrooms/seed_2026"),
    "bigru":  Path("live_continuous/artifacts/bigru_allrooms/seed_12345"),
    "rf":     Path("live_continuous/artifacts/rf_allrooms"),
    "svm":    Path("live_continuous/artifacts/svm_rbf_allrooms"),
    "lab":    Path("live_continuous/artifacts/all_rooms_model/seed_42"),
}

PREDICTION_FIELDS = (
    "start_us", "end_us", "start_sec", "end_sec", "quality",
    "real_rate_hz", "max_gap_sec", "mean_rssi", "probability",
    "above_threshold", "alarm"
)

_CHANNEL_ORDER_ARR = np.array(CHANNEL_ORDER, dtype=np.intp)


def auto_detect_serial_port() -> str:
    system = platform.system()
    if system == "Linux":
        for p in ["/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyUSB0", "/dev/ttyUSB1"]:
            if os.path.exists(p):
                return p
        matches = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
        if matches:
            return matches[0]
        return "/dev/ttyACM0"
    elif system == "Windows":
        return "COM13"
    return "/dev/ttyACM0"


def serial_ingest_process(port: str, baud: int, packet_queue: mp.Queue, stats_queue: mp.Queue, stop_event: mp.Event):
    try:
        import serial
    except ImportError:
        print("[FATAL] pyserial belum terinstal.")
        stop_event.set()
        return

    try:
        ser = serial.Serial(port=port, baudrate=baud, timeout=0.05)
        ser.dtr = True
        ser.rts = True
        ser.reset_input_buffer()
    except Exception as e:
        print(f"[FATAL] Gagal membuka port serial {port}: {e}")
        stop_event.set()
        return

    buf = bytearray()
    last_seq = None
    pkt_ok = 0
    pkt_bad = 0
    seq_gaps = 0
    queue_dropped = 0
    last_rssi = None
    last_stat_time = time.time()

    while not stop_event.is_set():
        try:
            chunk = ser.read(8192)
            if chunk:
                buf.extend(chunk)
                while True:
                    nl_idx = buf.find(b"\n")
                    if nl_idx == -1:
                        break
                    raw_line = bytes(buf[:nl_idx])
                    del buf[:nl_idx + 1]

                    if b"CSI_DATA" not in raw_line:
                        continue
                    try:
                        line_str = raw_line.decode("ascii", errors="ignore").strip()
                        b_start = line_str.find("[")
                        b_end = line_str.rfind("]")
                        if b_start == -1 or b_end == -1 or b_end <= b_start:
                            pkt_bad += 1
                            continue
                        meta_part = line_str[:b_start].rstrip(', "')
                        fields = meta_part.split(",")
                        if len(fields) < 10:
                            pkt_bad += 1
                            continue

                        seq = int(fields[1])
                        rssi = float(fields[3])
                        ts_us = int(fields[9])

                        iq_str = line_str[b_start + 1:b_end].strip()
                        iq_vals = np.fromstring(iq_str, dtype=np.float32, sep=",")
                        if iq_vals.size != 128:
                            pkt_bad += 1
                            continue

                        i_vals = iq_vals[0::2]
                        q_vals = iq_vals[1::2]
                        amp64 = np.hypot(i_vals, q_vals)
                        amp56 = amp64[_CHANNEL_ORDER_ARR].astype(np.float64)

                        if last_seq is not None:
                            diff = seq - last_seq
                            if 1 < diff < 1000:
                                seq_gaps += (diff - 1)
                        last_seq = seq
                        last_rssi = rssi
                        pkt_ok += 1

                        try:
                            packet_queue.put_nowait((ts_us, seq, rssi, amp56))
                        except queue.Full:
                            try:
                                packet_queue.get_nowait()
                                queue_dropped += 1
                            except queue.Empty:
                                pass
                            packet_queue.put_nowait((ts_us, seq, rssi, amp56))
                    except Exception:
                        pkt_bad += 1

            now = time.time()
            if now - last_stat_time >= 1.0:
                dt = now - last_stat_time
                rx_hz = pkt_ok / dt
                total_expected = pkt_ok + seq_gaps
                drop_pct = (100.0 * seq_gaps / total_expected) if total_expected > 0 else 0.0
                try:
                    stats_queue.put_nowait((rx_hz, drop_pct, seq_gaps, pkt_ok, pkt_bad, queue_dropped, last_rssi))
                except queue.Full:
                    pass
                pkt_ok = 0
                seq_gaps = 0
                pkt_bad = 0
                last_stat_time = now
        except Exception as e:
            time.sleep(0.05)

    ser.close()


def main():
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    default_port = auto_detect_serial_port()
    default_capture = Path(f"data_sessions/captures/csi_live_legacy_{timestamp_str}.csv")
    default_output = Path(f"data_sessions/predictions/pred_live_legacy_{timestamp_str}.csv")

    parser = argparse.ArgumentParser(description="[FILE 1] Live Fall Detector TANPA Normalisasi (Model Lama)")
    parser.add_argument("--port", "-p", type=str, default=default_port, help=f"Port serial ESP32 (default: {default_port})")
    parser.add_argument("--baud", "-b", type=int, default=921600, help="Baud rate (default: 921600)")
    parser.add_argument("--variant", "-v", choices=list(LEGACY_VARIANTS.keys()), default="cnngru",
                        help="Pilih varian model lama: cnngru | cnn | bigru | rf | svm | lab (default: cnngru)")
    parser.add_argument("--model", "-m", type=Path, default=None, help="Override path folder artefak model secara manual")
    parser.add_argument("--threshold", "-t", type=float, default=0.70, help="Ambang batas probabilitas alarm (default: 0.70)")
    parser.add_argument("--cooldown", type=float, default=4.0, help="Jeda waktu antar alarm dalam detik (default: 4.0)")
    parser.add_argument("--capture", "-c", type=Path, default=default_capture, help="Path file capture CSV")
    parser.add_argument("--no-capture", action="store_true", help="Jangan simpan data mentah CSV")
    parser.add_argument("--output", "-o", type=Path, default=default_output, help="Path file output prediksi CSV")
    parser.add_argument("--marker-port", type=int, help="Port TCP marker server")
    parser.add_argument("--marker-bind", default="127.0.0.1", help="Bind IP marker server")
    parser.add_argument("--marker-events", type=Path, help="Path events.csv untuk marker")
    args = parser.parse_args()

    model_dir = args.model if args.model is not None else LEGACY_VARIANTS[args.variant]
    if not model_dir.exists():
        print(f"[ERROR] Folder model tidak ditemukan: {model_dir}")
        sys.exit(1)

    print("=" * 75)
    print(">>> [FILE 1] LIVE FALL DETECTOR — MODE LAMA (TANPA NORMALISASI AMPLITUDO)")
    print("=" * 75)
    print(f"[*] Port Serial    : {args.port} (Baud: {args.baud})")
    print(f"[*] Varian Model   : {args.variant.upper()} ({model_dir.as_posix()})")
    print(f"[*] Norm Amplitudo : NONE (Original DC Removal: sample - baseline)")
    print(f"[*] Threshold      : {args.threshold:.2f} | Cooldown: {args.cooldown:.1f}s")
    print(f"[*] Raw Capture    : {'Disabled' if args.no_capture else str(args.capture)}")
    print(f"[*] Output Prediksi: {args.output}")
    print("=" * 75)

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
    stream = StreamPreprocessor(startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15, norm_mode="none")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    capture_writer = None
    capture_f = None
    if not args.no_capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        capture_f = args.capture.open("w", newline="", encoding="utf-8", buffering=65536)
        capture_writer = csv.DictWriter(capture_f, fieldnames=CAPTURE_FIELDS)
        capture_writer.writeheader()

    total_packets = total_windows = scored_windows = invalid_windows = alarm_count = 0
    origin_us = last_alarm_us = last_packet_time_us = None
    latest_rx_hz = latest_drop_pct = 0.0
    latest_queue_dropped = 0
    latest_rssi = None
    last_status_wall_time = time.time()
    last_prob = 0.0

    try:
        with args.output.open("w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=PREDICTION_FIELDS)
            writer.writeheader()
            for packet in unwrap_timestamps(packet_generator()):
                total_packets += 1
                if origin_us is None:
                    origin_us = packet.timestamp_us
                    print("[+] Paket pertama diterima! Mengunci sampling baseline (2 detik)...")
                last_packet_time_us = packet.timestamp_us

                windows = stream.push(packet)
                for w in windows:
                    total_windows += 1
                    prob = model.probability(w.values) if w.valid else None
                    if prob is not None:
                        last_prob = prob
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
                            f"Model: {args.variant.upper()} | Prob: {prob:.4f} (Threshold: {args.threshold:.2f})"
                        )

                    t_sec = (w.end_us - origin_us) / 1e6
                    rssi_s = f"{w.mean_rssi:.0f}dBm" if w.mean_rssi is not None else "--"
                    prob_s = f"{prob:.2f}" if prob is not None else " -- "
                    print(
                        f"[{t_sec:6.1f}s | {w.real_rate_hz:5.1f}Hz | {rssi_s:>6s}] "
                        f"[{args.variant.upper()}: {prob_s}] | Total Alarm: {alarm_count:<3d}   ",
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

                while not stats_queue.empty():
                    try:
                        rx_hz, drop_pct, _, _, _, q_drop, rssi_val = stats_queue.get_nowait()
                        latest_rx_hz, latest_drop_pct, latest_queue_dropped = rx_hz, drop_pct, q_drop
                        if rssi_val is not None:
                            latest_rssi = rssi_val
                    except queue.Empty:
                        break
    except KeyboardInterrupt:
        print("\n[!] Dihentikan oleh operator (Ctrl+C).")
    finally:
        stop_event.set()
        if capture_f:
            capture_f.close()
        ingest_proc.terminate()
        ingest_proc.join(timeout=2.0)

    print(f"\n[SELESAI] Total Paket: {total_packets} | Window: {scored_windows} | Total Alarm ({args.variant.upper()}): {alarm_count}")
    print(f"Prediksi tersimpan di: {args.output}")


if __name__ == "__main__":
    main()
