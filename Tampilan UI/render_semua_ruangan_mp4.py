import os
import json
import glob
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
FONT_PATH = BASE_DIR / "assets" / "fonts" / "Monocraft.ttc"

def load_retro_font(size):
    if FONT_PATH.exists():
        try:
            return ImageFont.truetype(str(FONT_PATH), size)
        except Exception:
            pass
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\CascadiaCode.ttf", size)
    except Exception:
        return ImageFont.load_default()

def draw_boxed_box(draw, xy, fill, outline=(17, 17, 17), width=3, shadow_offset=4, radius=10):
    x1, y1, x2, y2 = xy
    if shadow_offset > 0:
        draw.rounded_rectangle(
            [x1 + shadow_offset, y1 + shadow_offset, x2 + shadow_offset, y2 + shadow_offset],
            radius=radius, fill=outline
        )
    draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=fill, outline=outline, width=width)

def load_waves_from_real_csv(room_dir: Path):
    """Baca langsung file CSV continuous di dalam folder ruangan (prioritas csi_live / csi_log / realtime_record)."""
    continuous_files = sorted(
        [
            p for p in room_dir.glob("*.csv")
            if p.name.startswith(("csi_live_", "csi_log_", "realtime_record_"))
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    candidates = continuous_files + [room_dir / "csi_sample_utama.csv"]
    for csv_path in candidates:
        if not csv_path.exists():
            continue
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if len(lines) < 10:
                continue
            headers = [h.strip() for h in lines[0].split(",")]
            sc_idx = [i for i, h in enumerate(headers) if h.lower().startswith("sc_")]
            ts_idx = headers.index("timestamp_us") if "timestamp_us" in headers else -1
            if len(sc_idx) < 3:
                continue
            picks = [sc_idx[len(sc_idx) // 5], sc_idx[len(sc_idx) // 2], sc_idx[(len(sc_idx) * 4) // 5]]
            raw = [[], [], []]
            first_ts, last_ts = None, None
            # Stride agar file puluhan ribu baris tetap ringan tapi mencakup 100% durasi awal-akhir
            data_lines = lines[1:]
            stride = max(1, len(data_lines) // 6000)
            for ln in data_lines[::stride]:
                parts = ln.split(",")
                if len(parts) <= picks[2]:
                    continue
                if ts_idx >= 0 and len(parts) > ts_idx:
                    try:
                        t_val = float(parts[ts_idx])
                        if first_ts is None:
                            first_ts = t_val
                        last_ts = t_val
                    except Exception:
                        pass
                for s in range(3):
                    raw[s].append(float(parts[picks[s]]))
            if len(raw[0]) < 10:
                continue
            dur_sec = (last_ts - first_ts) / 1e6 if (first_ts is not None and last_ts is not None and last_ts > first_ts) else (len(data_lines) / 90.0)
            arr = np.array(raw, dtype=np.float64)
            arr = arr - np.mean(arr, axis=1, keepdims=True)
            max_abs = max(np.max(np.abs(arr)), 1e-6)
            arr = (arr / max_abs) * 65.0
            return arr.tolist(), csv_path.name, dur_sec, len(data_lines)
        except Exception:
            continue
    return None, None, None, 0

def render_room_video(room_dir: Path):
    sample_json = room_dir / "csi_room_sample.json"
    room_info = {}
    if sample_json.exists():
        with open(sample_json, "r", encoding="utf-8") as f:
            room_info = json.load(f)

    csv_waves, csv_name, csv_dur, csv_rows = load_waves_from_real_csv(room_dir)
    if csv_waves is not None:
        room_info["waves"] = csv_waves
        room_info["active_csv"] = f"{csv_name} ({csv_rows} baris, {csv_dur:.1f}s)"

    # Check if user placed a raw video file in this folder (excluding already generated *_OBS_Loop.mp4)
    video_files = [
        p for p in room_dir.iterdir()
        if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv") and not p.name.endswith("_OBS_Loop.mp4")
    ]
    src_video_path = video_files[0] if video_files else None

    width, height = 1280, 720
    cap = None
    if src_video_path:
        cap = cv2.VideoCapture(str(src_video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(fps * 8.0)
        duration_sec = total_frames / fps
        print(f"[{room_dir.name}] Menggabungkan video asli '{src_video_path.name}' ({duration_sec:.1f}s @ {fps:.0f}fps)...")
    else:
        fps = 30.0
        duration_sec = 8.0
        total_frames = int(fps * duration_sec)
        print(f"[{room_dir.name}] Belum ada video asli, merender simulasi lab ({duration_sec:.1f}s)...")

    out_path = room_dir / f"{room_dir.name}_OBS_Loop.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    font_title = load_retro_font(20)
    font_sub   = load_retro_font(14)
    font_mono  = load_retro_font(13)
    font_alert = load_retro_font(22)

    RGB_YELLOW = (255, 196, 0)
    RGB_BLUE   = (0, 71, 171)
    RGB_DARK   = (0, 38, 91)
    RGB_WHITE  = (255, 255, 255)
    RGB_BLACK  = (17, 17, 17)
    RGB_RED    = (217, 4, 41)

    room_waves = room_info.get("waves", [])
    total_pts = len(room_waves[0]) if room_waves and len(room_waves) > 0 else 0

    history_len = 130
    wave_history = [np.zeros(history_len) for _ in range(3)]

    for f in range(total_frames):
        t = f / fps
        norm_t = (t / max(duration_sec, 0.1)) * 8.0

        if norm_t < 4.0:
            phase = 'normal'
            status_text = "AMAN // AKTIVITAS NORMAL"
            status_bg, status_fg = RGB_WHITE, RGB_BLUE
        elif 4.0 <= norm_t < 5.2:
            phase = 'fall'
            status_text = "JATUH TERDETEKSI! (FALL)"
            blink = (f // 4) % 2 == 0
            status_bg = RGB_RED if blink else RGB_YELLOW
            status_fg = RGB_WHITE if blink else RGB_BLACK
        else:
            phase = 'stillness'
            status_text = "CEK DIAM // STILLNESS GATE"
            status_bg, status_fg = RGB_YELLOW, RGB_BLACK

        img = Image.new("RGB", (width, height), RGB_YELLOW)
        draw = ImageDraw.Draw(img)

        # Header
        draw_boxed_box(draw, (20, 14, width - 24, 80), fill=RGB_BLUE, width=4, shadow_offset=5, radius=14)
        draw.text((38, 22), f"UGM CAPSTONE B-02 // {room_dir.name.upper()}", font=font_title, fill=RGB_YELLOW, stroke_width=2, stroke_fill=RGB_BLACK)
        draw.text((38, 52), f"SIKLUS: {t:.1f}s / {duration_sec:.1f}s  |  {room_info.get('desc', '')}", font=font_mono, fill=RGB_WHITE)

        pill_x1, pill_y1, pill_x2, pill_y2 = width - 390, 24, width - 38, 70
        draw_boxed_box(draw, (pill_x1, pill_y1, pill_x2, pill_y2), fill=status_bg, width=3, shadow_offset=3, radius=12)
        sb_bbox = draw.textbbox((0, 0), status_text, font=font_sub)
        sb_w, sb_h = sb_bbox[2] - sb_bbox[0], sb_bbox[3] - sb_bbox[1]
        draw.text((pill_x1 + (pill_x2 - pill_x1 - sb_w) // 2, pill_y1 + (pill_y2 - pill_y1 - sb_h) // 2 - 2), status_text, font=font_sub, fill=status_fg)

        # Top Pane (Video)
        top_x1, top_y1, top_x2, top_y2 = 20, 94, width - 24, 386
        draw_boxed_box(draw, (top_x1, top_y1, top_x2, top_y2), fill=RGB_BLUE, width=4, shadow_offset=5, radius=16)
        draw.rounded_rectangle([top_x1 + 14, top_y1 + 10, top_x1 + 88, top_y1 + 34], radius=6, fill=RGB_YELLOW, outline=RGB_BLACK, width=2)
        draw.text((top_x1 + 23, top_y1 + 15), "ATAS", font=font_mono, fill=RGB_BLACK)
        draw.text((top_x1 + 100, top_y1 + 14), f"REKAMAN KAMERA ORANG NYATA — {room_dir.name.upper()}", font=font_sub, fill=RGB_WHITE)

        scr_x1, scr_y1, scr_x2, scr_y2 = top_x1 + 14, top_y1 + 42, top_x2 - 14, top_y2 - 14
        draw.rounded_rectangle([scr_x1, scr_y1, scr_x2, scr_y2], radius=10, fill=RGB_DARK, outline=RGB_BLACK, width=3)

        # Bottom Pane (CSI Waveform)
        bot_x1, bot_y1, bot_x2, bot_y2 = 20, 402, width - 24, 696
        draw_boxed_box(draw, (bot_x1, bot_y1, bot_x2, bot_y2), fill=RGB_BLUE, width=4, shadow_offset=5, radius=16)
        draw.rounded_rectangle([bot_x1 + 14, bot_y1 + 10, bot_x1 + 102, bot_y1 + 34], radius=6, fill=RGB_YELLOW, outline=RGB_BLACK, width=2)
        draw.text((bot_x1 + 22, bot_y1 + 15), "BAWAH", font=font_mono, fill=RGB_BLACK)
        draw.text((bot_x1 + 114, bot_y1 + 14), f"GRAFIK GELOMBANG WI-FI CSI — {room_dir.name.upper()}", font=font_sub, fill=RGB_WHITE)

        csi_x1, csi_y1, csi_x2, csi_y2 = bot_x1 + 14, bot_y1 + 42, bot_x2 - 14, bot_y2 - 36
        draw.rounded_rectangle([csi_x1, csi_y1, csi_x2, csi_y2], radius=10, fill=RGB_DARK, outline=RGB_BLACK, width=3)

        draw.text((bot_x1 + 20, bot_y2 - 28), "● CH_0 (Direct LOS - Kuning Asturo)", font=font_mono, fill=RGB_YELLOW)
        draw.text((bot_x1 + 420, bot_y2 - 28), "● CH_1 (Multipath Reflection - Putih)", font=font_mono, fill=RGB_WHITE)
        draw.text((bot_x2 - 360, bot_y2 - 28), "FONT: MONOCRAFT RETRO PIXEL", font=font_mono, fill=RGB_YELLOW)

        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        BGR_YELLOW = (0, 196, 255)
        BGR_WHITE  = (255, 255, 255)
        BGR_GRID   = (140, 70, 0)

        # Draw Top Video Frame (Real camera video if available, otherwise simulated)
        vid_drawn = False
        if cap is not None:
            ret, vframe = cap.read()
            if ret:
                target_w = scr_x2 - scr_x1 - 8
                target_h = scr_y2 - scr_y1 - 8
                v_resized = cv2.resize(vframe, (target_w, target_h))
                frame[scr_y1 + 4 : scr_y1 + 4 + target_h, scr_x1 + 4 : scr_x1 + 4 + target_w] = v_resized
                vid_drawn = True

        if not vid_drawn:
            floor_y = scr_y2 - 48
            cv2.line(frame, (scr_x1 + 4, floor_y), (scr_x2 - 4, floor_y), BGR_GRID, 2)
            cv2.rectangle(frame, (scr_x1 + 55, floor_y - 80), (scr_x1 + 63, floor_y), BGR_YELLOW, -1)
            cv2.rectangle(frame, (scr_x2 - 65, floor_y - 80), (scr_x2 - 57, floor_y), BGR_YELLOW, -1)
            if phase == 'normal':
                prog = norm_t / 4.0
                px = int(scr_x1 + 180 + prog * 360)
                py = int(floor_y - 10 + np.sin(t * 8) * 4)
                cv2.circle(frame, (px, py - 56), 11, BGR_YELLOW, -1)
                cv2.line(frame, (px, py - 44), (px, py - 15), BGR_YELLOW, 6, cv2.LINE_AA)
            elif phase == 'fall':
                prog = (norm_t - 4.0) / 1.2
                px = int(scr_x1 + 540 + prog * 60)
                py = int(floor_y - 10 + prog * 14)
                cv2.circle(frame, (px - 20, py - 35), 11, BGR_YELLOW, -1)
                cv2.line(frame, (px - 15, py - 28), (px + 15, py - 8), BGR_YELLOW, 6, cv2.LINE_AA)
            else:
                px, py = int(scr_x1 + 600), int(floor_y + 2)
                cv2.circle(frame, (px - 36, py - 5), 10, BGR_YELLOW, -1)
                cv2.line(frame, (px - 26, py - 4), (px + 38, py - 2), BGR_YELLOW, 6, cv2.LINE_AA)

        # CSI Waveform Update & Plot using real room waveform sample
        idx = int((f / max(total_frames, 1)) * total_pts) % max(total_pts, 1)
        for s in range(3):
            if phase == 'fall' and total_pts > 0:
                val = room_waves[s][idx] * 1.15
            elif phase == 'normal':
                base = room_waves[s][idx] * 0.25 if total_pts > 0 else 0
                val = base + np.sin(t * 9 + s * 0.7) * 14
            else:
                val = (np.random.rand() - 0.5) * 2.0
            wave_history[s] = np.roll(wave_history[s], -1)
            wave_history[s][-1] = val

        for g_y in range(csi_y1 + 24, csi_y2 - 10, 32):
            cv2.line(frame, (csi_x1 + 4, g_y), (csi_x2 - 4, g_y), BGR_GRID, 1)

        mid_y = (csi_y1 + csi_y2) // 2
        step_x = (csi_x2 - csi_x1 - 16) / (history_len - 1)
        pal = [BGR_YELLOW, BGR_WHITE, (255, 180, 107)]
        thick = [4, 2, 1]

        for s in reversed(range(3)):
            pts = []
            for i in range(history_len):
                x = int(csi_x1 + 8 + i * step_x)
                y = int(mid_y - wave_history[s][i])
                y = max(csi_y1 + 6, min(csi_y2 - 6, y))
                pts.append((x, y))
            cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, pal[s], thick[s], cv2.LINE_AA)

        out.write(frame)

    if cap is not None:
        cap.release()
    out.release()
    print(f" -> Selesai: {out_path}")

if __name__ == "__main__":
    for sub in sorted(BASE_DIR.iterdir()):
        if sub.is_dir() and sub.name != "assets":
            render_room_video(sub)
