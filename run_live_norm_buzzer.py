#!/usr/bin/env python3
"""
=============================================================================
run_live_norm_buzzer.py — Live Fall Detector DENGAN Normalisasi & Alarm Buzzer
=============================================================================
Fitur:
  1. Pipeline Deteksi Jatuh Real-time (CSI Live + Normalisasi Amplitudo).
  2. Integrasi Alarm Buzzer GPIO Orange Pi (Pin PC1 / GPIO 65 atau PI16/PC16 / GPIO 272).
  3. Non-blocking / Asinkron: Buzzer berbunyi di background thread tanpa mengganggu
     kecepatan stream paket CSI (50-100 Hz) dan inferensi model ML.
  4. Mode Uji Mandiri (`--test-buzzer`): Verifikasi rangkaian kabel buzzer langsung
     tanpa menunggu deteksi jatuh.
=============================================================================
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import collections
import csv
import glob
import json
import multiprocessing as mp
import platform
import queue
import signal
import sys
import threading
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from live_continuous.loader import load_model
from live_continuous.stream import StreamPreprocessor
from live_continuous.post_impact import PostImpactVerifier
from live_continuous.packets import (
    CHANNEL_ORDER, Packet, capture_row, CAPTURE_FIELDS, unwrap_timestamps
)
from run_live_legacy import auto_detect_serial_port, serial_ingest_process, PREDICTION_FIELDS

# Mapping SoC Pin ke Linux GPIO Allwinner H2+ (Orange Pi Zero LTS) & Allwinner H616/H618 (Orange Pi Zero 3)
# Rumus: (Port_Index * 32) + Pin_Number [PA=0, PB=1, PC=2, PD=3, PE=4, PF=5, PG=6, PH=7, PI=8]
ORANGE_PI_PIN_MAP = {
    # --- Orange Pi Zero LTS / Allwinner H2+ (Header 26-pin) ---
    "PA7": 7,       # Pin Fisik 12 (PA07) -> GPIO 7 [REKOMENDASI UTAMA]
    "PA07": 7,
    "PA6": 6,       # Pin Fisik 7 (PA06 / PWM1) -> GPIO 6
    "PA06": 6,
    "PA10": 10,     # Pin Fisik 26 (PA10) -> GPIO 10
    "PA1": 1,       # Pin Fisik 11 (PA01) -> GPIO 1
    "PA01": 1,
    "PA0": 0,       # Pin Fisik 8 (PA00) -> GPIO 0
    "PA00": 0,
    "PA2": 2,       # Pin Fisik 22 (PA02) -> GPIO 2
    "PA02": 2,
    "PA3": 3,       # Pin Fisik 15 (PA03) -> GPIO 3
    "PA03": 3,
    "PA12": 12,     # Pin Fisik 3 (PA12 / I2C0_SDA) -> GPIO 12
    "PA11": 11,     # Pin Fisik 5 (PA11 / I2C0_SCL) -> GPIO 11
    "PA18": 18,     # Pin Fisik 18 (PA18) -> GPIO 18
    "PA19": 19,     # Pin Fisik 16 (PA19) -> GPIO 19

    # --- Orange Pi Zero 3 / Allwinner H616/H618 (Header 13-pin / 26-pin) ---
    "PC1": 65,      # 2*32 + 1 = 65 (Khusus OPi Zero 3 Pin 9 pada header 13-pin)
    "PI16": 272,    # 8*32 + 16 = 272 (Khusus OPi Zero 3 Pin 10)
    "PC16": 272,    # Alias umum
    "PI6": 262,     # 8*32 + 6 = 262 (Khusus OPi Zero 3 Pin 11)
}


class BuzzerController:
    """
    Pengendali Buzzer Non-Blocking untuk Orange Pi (Linux sysfs GPIO)
    Mendukung Orange Pi Zero LTS 512MB (Allwinner H2+) & Orange Pi Zero 3 (Allwinner H618).
    Aman dijalankan di Linux maupun mode simulasi di Windows/Mac.
    """
    def __init__(self, pin_name_or_num="PA7", active_low=False, enabled=True):
        self.enabled = enabled
        self.active_low = active_low
        self.is_linux = sys.platform.startswith("linux")
        self._lock = threading.Lock()
        self._beeping = False

        if isinstance(pin_name_or_num, int):
            self.gpio_num = pin_name_or_num
            self.pin_label = f"GPIO{self.gpio_num}"
        else:
            clean_name = str(pin_name_or_num).strip().upper()
            if clean_name in ORANGE_PI_PIN_MAP:
                self.gpio_num = ORANGE_PI_PIN_MAP[clean_name]
                self.pin_label = f"{clean_name} (GPIO {self.gpio_num})"
            elif clean_name.isdigit():
                self.gpio_num = int(clean_name)
                self.pin_label = f"GPIO {self.gpio_num}"
            else:
                self.gpio_num = 7
                self.pin_label = f"{clean_name} -> Fallback PA7 (GPIO 7)"

        self.gpio_path = f"/sys/class/gpio/gpio{self.gpio_num}"

        if self.enabled:
            self._init_gpio()

    def _init_gpio(self):
        if not self.is_linux:
            print(f"[*] [Buzzer] Mode Simulasi Desktop aktif pada pin {self.pin_label}.")
            return

        try:
            if not os.path.exists(self.gpio_path):
                with open("/sys/class/gpio/export", "w") as f:
                    f.write(str(self.gpio_num))
                time.sleep(0.1)

            dir_file = f"{self.gpio_path}/direction"
            with open(dir_file, "w") as f:
                f.write("out")

            self._write_raw(0)
            print(f"[+] [Buzzer] Berhasil inisialisasi pin {self.pin_label} via sysfs.")
        except PermissionError:
            print(f"[!] [Buzzer] Permission denied saat mengakses {self.gpio_path}.")
            print("    Silakan jalankan script dengan: sudo python run_live_norm_buzzer.py ...")
        except Exception as e:
            print(f"[!] [Buzzer] Gagal inisialisasi {self.pin_label}: {e}")

    def _write_raw(self, val: int):
        logic_val = 1 if (val ^ (1 if self.active_low else 0)) else 0
        if not self.is_linux:
            return
        try:
            with open(f"{self.gpio_path}/value", "w") as f:
                f.write(str(logic_val))
        except Exception:
            pass

    def on(self):
        if not self.enabled:
            return
        if not self.is_linux:
            print(f"    🔊 [BUZZER ON] ({self.pin_label})")
        self._write_raw(1)

    def off(self):
        if not self.enabled:
            return
        if not self.is_linux:
            print(f"    🔇 [BUZZER OFF] ({self.pin_label})")
        self._write_raw(0)

    def trigger_alarm(self, duration=1.5, pattern="continuous"):
        """Bunyikan alarm di thread background (asinkron / non-blocking)."""
        if not self.enabled:
            return

        def _worker():
            with self._lock:
                if self._beeping:
                    return
                self._beeping = True

            try:
                if pattern == "pulsed":
                    cycles = max(1, int(duration / 0.3))
                    for _ in range(cycles):
                        self.on()
                        time.sleep(0.15)
                        self.off()
                        time.sleep(0.15)
                else:
                    self.on()
                    time.sleep(duration)
                    self.off()
            finally:
                self.off()
                with self._lock:
                    self._beeping = False

        t = threading.Thread(target=_worker, daemon=True, name="BuzzerAlarmThread")
        t.start()

    def cleanup(self):
        if not self.enabled:
            return
        self.off()
        if self.is_linux and os.path.exists("/sys/class/gpio/unexport"):
            try:
                with open("/sys/class/gpio/unexport", "w") as f:
                    f.write(str(self.gpio_num))
            except Exception:
                pass
        print(f"[*] [Buzzer] Pin {self.pin_label} dimatikan & dibersihkan.")


NORM_VARIANT_MAP = {
    "svm":    "svm",
    "rf":     "rf",
    "cnn":    "cnn_only",
    "cnngru": "cnn_gru",
    "bigru":  "bigru",
}


def resolve_norm_model_dir(norm_mode: str, variant: str) -> Path:
    sub = NORM_VARIANT_MAP[variant]
    script_dir = Path(__file__).resolve().parent
    if norm_mode == "startup_global":
        cand = script_dir / f"live_continuous/artifacts/norm_startup_global/{sub}"
        if cand.exists():
            return cand
    cand = script_dir / f"live_continuous/artifacts/norm_running_global/{sub}"
    if cand.exists():
        return cand
    return Path(f"live_continuous/artifacts/norm_running_global/{sub}")


def main():
    # Pastikan working directory selalu berada di direktori skrip ini
    os.chdir(Path(__file__).resolve().parent)

    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    default_port = auto_detect_serial_port()
    default_capture = Path(f"data_sessions/captures/csi_live_norm_{timestamp_str}.csv")
    default_output = Path(f"data_sessions/predictions/pred_live_norm_{timestamp_str}.csv")

    parser = argparse.ArgumentParser(description="Live Fall Detector DENGAN Normalisasi Amplitudo & Alarm Buzzer GPIO")
    parser.add_argument("--port", "-p", type=str, default=default_port, help=f"Port serial ESP32 (default: {default_port})")
    parser.add_argument("--baud", "-b", type=int, default=921600, help="Baud rate (default: 921600)")
    parser.add_argument("--norm-mode", "-n", choices=["running_global", "startup_global"], default="running_global",
                        help="Metode normalisasi amplitudo: running_global | startup_global (default: running_global)")
    parser.add_argument("--variant", "-v", choices=list(NORM_VARIANT_MAP.keys()), default="svm",
                        help="Varian model: svm | rf | cnn | cnngru | bigru (default: svm)")
    parser.add_argument("--model", "-m", type=Path, default=None, help="Override path folder artefak model secara manual")
    parser.add_argument("--a-ref", type=float, default=20.0, help="Target skala amplitudo referensi A_ref (default: 20.0)")
    parser.add_argument("--threshold", "-t", type=float, default=0.70, help="Ambang dasar probabilitas alarm (default: 0.70)")
    parser.add_argument("--cooldown", type=float, default=7.0, help="Jeda waktu antar alarm dalam detik (default: 7.0)")
    parser.add_argument("--pca-gate", type=float, default=0.88, help="Maksimal rasio variansi PC1 derau global router (default: 0.88)")
    parser.add_argument("--cfar-alpha", type=float, default=0.80, help="Bobot adaptif radar CFAR background thresholding (default: 0.80)")
    parser.add_argument("--cfar-win-sec", type=float, default=6.0, help="Jendela waktu background noise CFAR (default: 6.0s)")
    parser.add_argument("--min-p2p", type=float, default=10.5, help="Ambang bawah benturan fisik P2P (default: 10.5)")
    parser.add_argument("--stillness", action="store_true", default=True,
                        help="Aktifkan verifikasi fase diam pasca-jatuh (Post-Impact Stillness) untuk mencegah false alarm gerakan biasa (default: True)")
    parser.add_argument("--no-stillness", dest="stillness", action="store_false",
                        help="Nonaktifkan verifikasi fase diam (alarm instan single-window)")
    parser.add_argument("--stillness-std", type=float, default=1.40,
                        help="Ambang batas variansi energi pasca-jatuh (std <= still_std menandakan diam/terkapur, default: 1.40)")
    parser.add_argument("--stillness-delay", type=float, default=1.2,
                        help="Durasi observasi pasca-benturan dalam detik (default: 1.2s)")
    parser.add_argument("--capture", "-c", type=Path, default=default_capture, help="Path file capture CSV")
    parser.add_argument("--no-capture", action="store_true", help="Jangan simpan data mentah CSV")
    parser.add_argument("--output", "-o", type=Path, default=default_output, help="Path file output prediksi CSV")

    # Parameter Buzzer
    parser.add_argument("--buzzer-pin", type=str, default="PA7",
                        help="Pin GPIO buzzer Orange Pi Zero LTS: PA7 / GPIO 7 (Pin Fisik 12) | PA6 / GPIO 6 (Pin Fisik 7) | PA10 (Pin 26) (default: PA7)")
    parser.add_argument("--buzzer-duration", type=float, default=1.5,
                        help="Durasi buzzer berbunyi saat jatuh terdeteksi (detik, default: 1.5)")
    parser.add_argument("--buzzer-pattern", choices=["continuous", "pulsed"], default="pulsed",
                        help="Pola bunyi buzzer: continuous (nada panjang) | pulsed (bip-bip-bip cepat) (default: pulsed)")
    parser.add_argument("--buzzer-active-low", action="store_true",
                        help="Aktifkan flag ini jika modul buzzer aktif LOW (0=bunyi, 1=diam)")
    parser.add_argument("--no-buzzer", action="store_true", help="Nonaktifkan fungsi buzzer")
    parser.add_argument("--test-buzzer", action="store_true", help="Mode uji mandiri: Tes bunyi buzzer 3x lalu keluar")

    # Streaming JSON via SSH / stdout
    parser.add_argument("--stream-json", action="store_true",
                        help="Keluarkan stream telemetri JSON per paket/window ke stdout (untuk streaming UI via SSH)")
    parser.add_argument("--subcarriers", type=str, default="51,52,53,49,48",
                        help="Daftar 5 subcarrier untuk live visualisasi (default: 51,52,53,49,48)")

    args = parser.parse_args()

    # Inisialisasi Buzzer
    buzzer = BuzzerController(
        pin_name_or_num=args.buzzer_pin,
        active_low=args.buzzer_active_low,
        enabled=(not args.no_buzzer)
    )

    # Jika user hanya ingin mengetes buzzer
    if args.test_buzzer:
        print("\n" + "=" * 60)
        print(f"[*] MODE UJI MANDIRI BUZZER ({buzzer.pin_label})")
        print("=" * 60)
        print("[*] Membunyikan buzzer tes (pola bip 3x)...")
        for i in range(3):
            print(f"    -> Bip #{i+1}...")
            buzzer.on()
            time.sleep(0.3)
            buzzer.off()
            time.sleep(0.3)
        buzzer.cleanup()
        print("[+] Tes buzzer selesai!")
        return

    model_dir = args.model if args.model is not None else resolve_norm_model_dir(args.norm_mode, args.variant)
    if not model_dir.exists():
        print(f"[ERROR] Folder model tidak ditemukan: {model_dir}")
        sys.exit(1)

    print("=" * 78)
    print(">>> LIVE FALL DETECTOR DENGAN NORMALISASI AMPLITUDO & ALARM BUZZER")
    print("=" * 78)
    print(f"[*] Port Serial    : {args.port} (Baud: {args.baud})")
    print(f"[*] Norm Amplitudo : {args.norm_mode.upper()} (A_ref = {args.a_ref:.1f})")
    print(f"[*] Varian Model   : {args.variant.upper()} ({model_dir.as_posix()})")
    print(f"[*] Threshold      : {args.threshold:.2f} | Cooldown: {args.cooldown:.1f}s")
    print(f"[*] Pin Buzzer     : {'DINONAKTIFKAN' if args.no_buzzer else buzzer.pin_label} (Durasi: {args.buzzer_duration}s, Pola: {args.buzzer_pattern})")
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

    verifier = None
    if args.stillness:
        verifier = PostImpactVerifier(
            threshold=args.threshold,
            still_std=args.stillness_std,
            post_end_sec=args.stillness_delay,
            cooldown_sec=args.cooldown
        )
        print(f"[*] Post-Impact Gate: AKTIF (Stillness std<={args.stillness_std:.2f}, Observasi: {args.stillness_delay:.1f}s)")
    else:
        print("[*] Post-Impact Gate: NONAKTIF (Alarm instan single-window)")

    capture_writer = None
    capture_f = None
    if not args.no_capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        capture_f = args.capture.open("w", newline="", encoding="utf-8", buffering=65536)
        capture_writer = csv.DictWriter(capture_f, fieldnames=CAPTURE_FIELDS)
        capture_writer.writeheader()

    total_packets = total_windows = scored_windows = invalid_windows = alarm_count = suppressed_count = 0
    origin_us = last_alarm_us = None
    subcarrier_indices = [int(x.strip()) for x in args.subcarriers.split(",") if x.strip().isdigit()]
    last_stream_emit_t = 0.0
    latest_prob = 0.0
    latest_rate = 0.0
    latest_rssi = 0.0
    latest_dyn_thr = args.threshold
    latest_pc1_ratio = 0.0
    latest_p2p = 0.0
    p2p_history = collections.deque()

    try:
        with args.output.open("w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=PREDICTION_FIELDS)
            writer.writeheader()
            for packet in unwrap_timestamps(packet_generator()):
                total_packets += 1
                if origin_us is None:
                    origin_us = packet.timestamp_us
                    msg_ready = "[+] Paket pertama diterima! Mengunci baseline & kalibrasi amplitudo (2 detik)..."
                    if args.stream_json:
                        print(msg_ready, file=sys.stderr, flush=True)
                    else:
                        print(msg_ready, flush=True)

                windows = stream.push(packet)
                for w in windows:
                    total_windows += 1
                    prob = model.probability(w.values) if w.valid else None
                    scored_windows += w.valid
                    invalid_windows += not w.valid
                    if prob is not None:
                        latest_prob = prob
                    if w.real_rate_hz:
                        latest_rate = w.real_rate_hz
                    if w.mean_rssi is not None:
                        latest_rssi = w.mean_rssi

                    t_sec = (w.end_us - origin_us) / 1e6
                    start_w_sec = (w.start_us - origin_us) / 1e6
                    tot_std = float(np.std(w.values)) if w.valid else 0.0

                    fire = False
                    alarm_prob = prob
                    alarm_t = t_sec

                    # Cascaded DSP Gates:
                    p2p_val = float(np.ptp(w.values)) if w.valid else 0.0
                    latest_p2p = p2p_val
                    pc1_ratio = 0.0
                    dyn_thr = args.threshold
                    suppressed_by = ""

                    if w.valid:
                        mu = np.mean(w.values, axis=0)
                        _, s, _ = np.linalg.svd(w.values - mu, full_matrices=False)
                        pc1_ratio = float((s[0]**2) / max(np.sum(s**2), 1e-6))
                        latest_pc1_ratio = pc1_ratio

                        p2p_history.append((t_sec, p2p_val))
                        while p2p_history and (t_sec - p2p_history[0][0]) > (args.cfar_win_sec + 2.0):
                            p2p_history.popleft()

                        if args.cfar_alpha > 0.0:
                            bg_p2ps = [p for (t, p) in p2p_history if (t_sec - args.cfar_win_sec) <= t <= (t_sec - 1.0)]
                            if bg_p2ps:
                                bg_mean = np.mean(bg_p2ps)
                                dyn_thr = args.threshold + args.cfar_alpha * min(max((bg_mean - 8.0) / 10.0, 0.0), 0.25)
                        latest_dyn_thr = dyn_thr

                        if prob is not None and prob >= args.threshold:
                            if prob < dyn_thr:
                                suppressed_by = "cfar_shield"
                            elif pc1_ratio > args.pca_gate:
                                suppressed_by = "pca_gate"
                            elif p2p_val < args.min_p2p:
                                suppressed_by = "p2p_floor"
                            elif last_alarm_us is not None and (w.end_us - last_alarm_us) < (args.cooldown * 1e6):
                                suppressed_by = "cooldown"

                    if suppressed_by:
                        suppressed_count += 1
                        if args.stream_json:
                            sys.stdout.write(json.dumps({
                                "type": "filter_blocked",
                                "t": round(t_sec, 2),
                                "prob": round(float(prob), 4),
                                "reason": suppressed_by,
                                "dyn_thr": round(dyn_thr, 3),
                                "pc1": round(pc1_ratio, 2),
                                "p2p": round(p2p_val, 1),
                                "message": f"🛡️ False Alarm Ditangkis: [{suppressed_by.upper()}] (P={prob:.2f}, TH_dyn={dyn_thr:.2f})"
                            }) + "\n")
                            sys.stdout.flush()

                    if verifier is not None and suppressed_by == "":
                        step = verifier.push(start_w_sec, t_sec, prob if prob is not None else 0.0, tot_std)
                        if step.status == "CANDIDATE":
                            if args.stream_json:
                                sys.stdout.write(json.dumps({
                                    "type": "verif_status",
                                    "status": "CANDIDATE",
                                    "t": round(t_sec, 2),
                                    "prob": round(float(prob), 4),
                                    "message": f"⏳ BENTURAN (Prob: {prob:.2f}). Mengamati fase diam ({args.stillness_delay:.1f}s)..."
                                }) + "\n")
                                sys.stdout.flush()
                        elif step.status == "REJECTED":
                            if args.stream_json:
                                sys.stdout.write(json.dumps({
                                    "type": "verif_status",
                                    "status": "REJECTED",
                                    "t": round(t_sec, 2),
                                    "prob": round(float(step.prob), 4),
                                    "message": "🛡️ False alarm digugurkan: Gerakan berlanjut (Aktivitas Jalan/ADL)."
                                }) + "\n")
                                sys.stdout.flush()
                        elif step.status == "CONFIRMED":
                            fire = True
                            alarm_prob = step.prob
                            alarm_t = step.t_sec
                    else:
                        above = bool(w.valid and prob is not None and prob >= dyn_thr and suppressed_by == "")
                        fire = bool(above)

                    if fire:
                        alarm_count += 1
                        last_alarm_us = w.end_us
                        if args.stream_json:
                            alarm_obj = {
                                "type": "alarm",
                                "t": round(alarm_t, 2),
                                "fall_no": alarm_count,
                                "prob": round(float(alarm_prob), 4),
                                "threshold": args.threshold,
                                "message": f"🚨 JATUH TERKONFIRMASI! (#{alarm_count})"
                            }
                            sys.stdout.write(json.dumps(alarm_obj) + "\n")
                            sys.stdout.flush()
                        else:
                            print(
                                f"\n🚨 [ALARM #{alarm_count}] Terdeteksi Jatuh Terkonfirmasi! | Waktu: {alarm_t:6.1f}s | "
                                f"Model: {args.variant.upper()} ({args.norm_mode.upper()}) | Prob: {alarm_prob:.4f} (Threshold: {args.threshold:.2f})"
                            )
                        # >>> BUNYIKAN BUZZER SECARA ASINKRON (NON-BLOCKING) <<<
                        buzzer.trigger_alarm(duration=args.buzzer_duration, pattern=args.buzzer_pattern)

                    above = bool(w.valid and prob is not None and prob >= args.threshold)
                    base_mean = float(np.mean(stream.baseline)) if stream.baseline is not None else 0.0
                    rssi_s = f"{w.mean_rssi:.0f}dBm" if w.mean_rssi is not None else "--"
                    prob_s = f"{prob:.2f}" if prob is not None else " -- "
                    if not args.stream_json:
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

                # Stream telemetry JSON ke stdout pada frekuensi ~30Hz
                if args.stream_json and origin_us is not None:
                    now_wall = time.time()
                    if now_wall - last_stream_emit_t >= 0.033:
                        last_stream_emit_t = now_wall
                        t_sec_cur = (packet.timestamp_us - origin_us) / 1e6
                        sc_vals = [round(float(packet.amp[idx]), 2) for idx in subcarrier_indices if idx < len(packet.amp)]
                        is_active_alarm = bool(last_alarm_us is not None and (packet.timestamp_us - last_alarm_us) < 3.0 * 1e6)
                        telemetry_obj = {
                            "type": "csi",
                            "t": round(t_sec_cur, 2),
                            "rate": round(latest_rate, 1),
                            "rssi": round(packet.rssi or latest_rssi, 1),
                            "prob": round(float(latest_prob), 3),
                            "alarm": is_active_alarm,
                            "count": alarm_count,
                            "sc": sc_vals,
                            "dyn_thr": round(latest_dyn_thr, 3),
                            "pc1": round(latest_pc1_ratio, 2),
                            "p2p": round(latest_p2p, 1),
                            "suppressed_count": suppressed_count
                        }
                        sys.stdout.write(json.dumps(telemetry_obj) + "\n")
                        sys.stdout.flush()

                if capture_writer:
                    capture_writer.writerow(capture_row(packet))
                    if total_packets % 100 == 0:
                        capture_f.flush()
    except KeyboardInterrupt:
        print("\n[!] Dihentikan oleh operator (Ctrl+C).")
    finally:
        stop_event.set()
        buzzer.cleanup()
        if capture_f:
            capture_f.close()
        ingest_proc.terminate()
        ingest_proc.join(timeout=2.0)

    print(f"\n[SELESAI] Total Paket: {total_packets} | Window: {scored_windows} | Total Alarm ({args.variant.upper()} - {args.norm_mode}): {alarm_count}")
    print(f"Prediksi tersimpan di: {args.output}")


if __name__ == "__main__":
    main()
