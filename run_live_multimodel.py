"""Multi-Model Live Real-Time Fall Detector dari ESP32 Serial.

Menjalankan 5 varian model sekaligus secara simultan pada laptop:
  1. CNN-GRU (allrooms seed 2026)
  2. CNN-only (aug allrooms seed 2026)
  3. CNN-BiGRU (allrooms seed 12345)
  4. Random Forest (allrooms)
  5. SVM-RBF (allrooms)
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

# Pastikan stdout UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from live_continuous.loader import load_model
from live_continuous.markers import MarkerRecorder, MarkerServer
from live_continuous.packets import (
    CHANNEL_ORDER,
    CAPTURE_FIELDS,
    Packet,
    capture_row,
    unwrap_timestamps,
)
from live_continuous.stream import StreamPreprocessor

MODELS_CONFIG_NORM = [
    {
        "id": "cnngru",
        "name": "CNN-GRU",
        "path": Path("live_continuous/artifacts/norm_running_global/cnn_gru"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "cnn_only",
        "name": "CNN",
        "path": Path("live_continuous/artifacts/norm_running_global/cnn_only"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "bigru",
        "name": "BiGRU",
        "path": Path("live_continuous/artifacts/norm_running_global/bigru"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "rf",
        "name": "RF",
        "path": Path("live_continuous/artifacts/norm_running_global/rf"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "svm",
        "name": "SVM",
        "path": Path("live_continuous/artifacts/norm_running_global/svm"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
]

MODELS_CONFIG_LEGACY = [
    {
        "id": "cnngru",
        "name": "CNN-GRU",
        "path": Path("live_continuous/artifacts/allrooms_pw20_final/seed_2026"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "cnn_only",
        "name": "CNN",
        "path": Path("live_continuous/artifacts/cnn_aug_allrooms/seed_2026"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "bigru",
        "name": "BiGRU",
        "path": Path("live_continuous/artifacts/bigru_allrooms/seed_12345"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "rf",
        "name": "RF",
        "path": Path("live_continuous/artifacts/rf_allrooms"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
    {
        "id": "svm",
        "name": "SVM",
        "path": Path("live_continuous/artifacts/svm_rbf_allrooms"),
        "thresh": 0.70,
        "cooldown": 4.0,
    },
]


def serial_ingest_process(
    port: str,
    baud: int,
    packet_queue: mp.Queue,
    stats_queue: mp.Queue,
    stop_event: mp.Event,
):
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
        stop_event.set()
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

                    raw_str = line[left + 1:right].strip()
                    vals = [float(x) for x in raw_str.split(",") if x]
                    if len(vals) != 128:
                        pkt_bad += 1
                        continue

                    raw = np.array(vals, dtype=np.float64)
                    if not np.isfinite(raw).all():
                        pkt_bad += 1
                        continue
                    amp = np.hypot(raw[::2], raw[1::2])[_CHANNEL_ORDER_ARR].astype(np.float32)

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
            time.sleep(0.01)

    ser.close()
    print("[*] [Process A] Serial reader ditutup dengan aman.")


def main():
    parser = argparse.ArgumentParser(description="Multi-Model Live Fall Detector (5 Models Concurrent)")
    parser.add_argument("--port", "-p", default="COM13", help="Port serial ESP32 (default: COM13)")
    parser.add_argument("--baud", "-b", type=int, default=921600, help="Baud rate (default: 921600)")
    parser.add_argument("--threshold", "-t", type=float, default=0.70, help="Ambang batas probabilitas alarm (default: 0.70)")
    parser.add_argument("--norm-mode", default="running_global", choices=["running_global", "startup_global", "none"], help="Mode normalisasi amplitudo (default: running_global)")
    parser.add_argument("--capture", "-c", type=Path, help="Custom capture CSV path")
    parser.add_argument("--no-capture", action="store_true", help="Jangan simpan capture CSV")
    parser.add_argument("--output", "-o", type=Path, help="Custom multi-model predictions CSV path")
    parser.add_argument("--marker-port", type=int, help="Port server marker aktivitas TCP")
    parser.add_argument("--marker-bind", default="127.0.0.1", help="Bind IP server marker")
    parser.add_argument("--marker-events", type=Path, help="Path events.csv untuk marker")
    args = parser.parse_args()

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.capture is None:
        args.capture = Path(f"data_sessions/captures/csi_live_multimodel_{ts_tag}.csv")
    if args.output is None:
        args.output = Path(f"data_sessions/predictions/pred_multimodel_{ts_tag}.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print("      MULTI-MODEL LIVE REAL-TIME FALL DETECTOR (5 MODEL CONCURRENT)")
    print("=" * 85)
    print(f"[*] Port Serial    : {args.port} @ {args.baud} baud")
    print(f"[*] Mode Norm Amp  : {args.norm_mode.upper()} (A_ref = 20.0)")
    print(f"[*] Ambang Batas   : {args.threshold:.2f} (Alarm dipicu jika prob >= {args.threshold:.2f})")
    print(f"[*] File Prediksi  : {args.output}")
    if not args.no_capture:
        print(f"[*] File Capture   : {args.capture}")

    active_models_cfg = MODELS_CONFIG_LEGACY if args.norm_mode == "none" else MODELS_CONFIG_NORM
    # Memuat kelima model dengan threshold yang ditentukan
    print("\n[*] Memuat 5 varian model artefak...")
    loaded_models = []
    for mcfg in active_models_cfg:
        if not mcfg["path"].exists():
            print(f"[FATAL] Artefak tidak ditemukan: {mcfg['path']}")
            sys.exit(1)
        m = load_model(mcfg["path"])
        thresh = args.threshold if args.threshold is not None else mcfg["thresh"]
        loaded_models.append({
            **mcfg,
            "thresh": thresh,
            "model_obj": m,
            "last_alarm_us": None,
            "alarm_count": 0,
        })
        print(f"  [+] {mcfg['name']:<10} loaded ({type(m).__name__}) | Thresh: {thresh:.2f} | {mcfg['path'].as_posix()}")

    stream = StreamPreprocessor(startup_sec=2.0, min_rate_hz=30.0, max_gap_sec=0.15, norm_mode=args.norm_mode, a_ref=20.0)

    packet_queue = mp.Queue(maxsize=1000)
    stats_queue = mp.Queue(maxsize=10)
    stop_event = mp.Event()

    capture_writer = None
    capture_f = None
    if not args.no_capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        capture_f = args.capture.open("w", newline="", encoding="utf-8", buffering=65536)
        capture_writer = csv.DictWriter(capture_f, fieldnames=CAPTURE_FIELDS)
        capture_writer.writeheader()

    marker_recorder = None
    marker_server = None
    if args.marker_port is not None:
        marker_log_path = args.marker_events.with_name(args.marker_events.stem + ".markers.csv")
        marker_recorder = MarkerRecorder(args.marker_events, marker_log_path)
        marker_server = MarkerServer(args.marker_bind, args.marker_port, marker_recorder)
        marker_server.start()
        print(f"[*] Marker Server aktif di {args.marker_bind}:{args.marker_port}")

    ingest_proc = mp.Process(
        target=serial_ingest_process,
        args=(args.port, args.baud, packet_queue, stats_queue, stop_event),
        daemon=True,
    )
    ingest_proc.start()
    print("[+] Proses Serial Ingestion aktif di Core terpisah!")
    print("[*] Menunggu data CSI pertama dari ESP32...")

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

    # Setup CSV output fields
    csv_fields = ["start_sec", "end_sec", "quality", "rssi"]
    for m in loaded_models:
        csv_fields.extend([f"prob_{m['id']}", f"alarm_{m['id']}"])
    csv_fields.extend(["consensus_votes", "consensus_alarm"])

    t0 = None
    total_packets = 0
    total_windows = 0
    cur_hz = 0.0
    cur_rssi = -70

    try:
        with open(args.output, "w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=csv_fields)
            writer.writeheader()

            for pkt in unwrap_timestamps(packet_generator()):
                total_packets += 1
                if t0 is None:
                    t0 = pkt.timestamp_us
                    print("[+] Paket pertama diterima! Mengunci sampling baseline (2 detik)...")

                if capture_writer is not None:
                    capture_writer.writerow(capture_row(pkt))

                if marker_recorder is not None:
                    marker_recorder.update_packet(pkt.timestamp_us, pkt.seq)

                while not stats_queue.empty():
                    try:
                        rx_rate, drop_pct, gaps, ok_n, bad_n, q_drop, r_val = stats_queue.get_nowait()
                        cur_hz = rx_rate
                        if r_val is not None:
                            cur_rssi = int(r_val)
                    except queue.Empty:
                        break

                windows = stream.push(pkt)
                for w in windows:
                    total_windows += 1
                    start_sec = (w.start_us - t0) / 1_000_000.0
                    end_sec = (w.end_us - t0) / 1_000_000.0

                    row_dict = {
                        "start_sec": f"{start_sec:.2f}",
                        "end_sec": f"{end_sec:.2f}",
                        "quality": w.reason if not w.valid else "ok",
                        "rssi": cur_rssi,
                    }

                    votes = 0
                    boxes_display = []
                    alarms_this_win = []

                    if not w.valid:
                        for m in loaded_models:
                            row_dict[f"prob_{m['id']}"] = "0.0000"
                            row_dict[f"alarm_{m['id']}"] = "0"
                            boxes_display.append(f"[{m['name']}: -- ]")
                        row_dict["consensus_votes"] = "0"
                        row_dict["consensus_alarm"] = "0"
                        writer.writerow(row_dict)
                        status_line = f"[{end_sec:5.1f}s | {cur_hz:4.1f}Hz | {cur_rssi:3d}dBm] " + " ".join(boxes_display)
                        print(f"{status_line:<110}", end="\r", flush=True)
                        continue

                    # Evaluasi kelima model
                    for m in loaded_models:
                        prob = float(m["model_obj"].probability(w.values))
                        is_above = prob >= m["thresh"]
                        is_alarm = False
                        if is_above:
                            votes += 1
                            if m["last_alarm_us"] is None or (w.end_us - m["last_alarm_us"]) >= m["cooldown"] * 1_000_000:
                                is_alarm = True
                                m["last_alarm_us"] = w.end_us
                                m["alarm_count"] += 1
                                alarms_this_win.append((m["name"], prob))

                        row_dict[f"prob_{m['id']}"] = f"{prob:.4f}"
                        row_dict[f"alarm_{m['id']}"] = "1" if is_alarm else "0"

                        # Tampilan kotak per model dengan badge alarm di samping angka
                        alarm_badge = "🚨" if is_above else "  "
                        boxes_display.append(f"[{m['name']}:{prob:4.2f}{alarm_badge}]")

                    consensus_alarm = 1 if len(alarms_this_win) >= 2 else 0
                    row_dict["consensus_votes"] = str(votes)
                    row_dict["consensus_alarm"] = str(consensus_alarm)
                    writer.writerow(row_dict)

                    # Tampilan kompak 1 baris yang ter-refresh di tempat (tanpa baris baru)
                    boxes_str = " ".join(boxes_display)
                    consensus_tag = f" 🚨({votes}/5)" if votes > 0 else "      "
                    status_line = f"[{end_sec:5.1f}s | {cur_hz:4.1f}Hz | {cur_rssi:3d}dBm] {boxes_str}{consensus_tag}"
                    print(f"{status_line:<110}", end="\r", flush=True)

    except KeyboardInterrupt:
        print("\n[!] Dihentikan oleh user (Ctrl+C).")
    finally:
        stop_event.set()
        if marker_server is not None:
            marker_server.shutdown()
            marker_server.server_close()
        if marker_recorder is not None:
            marker_recorder.close()
        if capture_f:
            capture_f.close()
        ingest_proc.terminate()

        print("\n" + "=" * 70)
        print("          RINGKASAN SESI LIVE MULTI-MODEL")
        print("=" * 70)
        print(f"Ambang Batas Alarm (Threshold) : {args.threshold:.2f}")
        print(f"Total Paket CSI Diterima       : {total_packets}")
        print(f"Total Window Dievaluasi        : {total_windows}")
        print("\nRekap Alarm per Model:")
        for m in loaded_models:
            print(f"  * {m['name']:<10} : {m['alarm_count']} alarm dipicu")
        print("=" * 70)
        print(f"[SUCCESS] Hasil prediksi tersimpan di : {args.output.resolve()}")
        if not args.no_capture:
            print(f"[SUCCESS] Rekaman mentah CSI di        : {args.capture.resolve()}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
