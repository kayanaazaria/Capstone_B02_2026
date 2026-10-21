"""
TAHAP 2 -- Gabungkan .npz berlabel dari beberapa ruangan menjadi satu dataset.

Menggabungkan manual_labels/filtered_windows.npz dari tiap ruangan menjadi:
    preprocessing/processed/all_rooms_15win_cutoff10/manual_labels/filtered_windows.npz
    preprocessing/processed/all_rooms_15win_cutoff10/manifest.json

Kenapa butuh script khusus (bukan asal concat):
  1. trial_id tiap ruangan mulai dari 0, jadi harus di-OFFSET agar unik lintas
     ruangan. Tanpa ini, split_v1.py (yang menjaga satu trial utuh dalam satu
     partisi train/val/test berdasarkan trial_id) akan membocorkan window dari
     ruangan berbeda ke dalam "trial" yang sama.
  2. manifest.json gabungan harus tetap lolos validasi split_v1.py
     (cutoff 10 Hz, order 4, EMA 3.0, window 1.5s, stride 0.25s, shape 150x56).
  3. Semua invarian (shape, aturan label 0.5s) dicek sebelum digabung.

Jalankan dari ROOT repo:
    python preprocessing/merge_rooms.py
"""

from pathlib import Path
import json
import numpy as np

# Ruangan yang digabung, sesuai urutan. Offset trial_id diberi jarak 1000 per
# ruangan supaya selalu unik tanpa bergantung pada jumlah trial masing-masing.
ROOMS = ["lab_n207", "corridor_m", "office_f", "office_m"]
TRIAL_ID_STRIDE = 1000

PROCESSED = Path("preprocessing/processed")
OUT_DIR = PROCESSED / "all_rooms_15win_cutoff10"
OUT_NPZ = OUT_DIR / "manual_labels" / "filtered_windows.npz"
OUT_MANIFEST = OUT_DIR / "manifest.json"

# Field yang digabung per-window (sejajar dengan sumbu 0 / jumlah window).
PER_WINDOW_FIELDS = [
    "X", "y", "y_binary", "trial_id", "source_csv",
    "window_start_sec", "window_end_sec", "event_overlap_sec",
]

# Field skalar/konstan yang harus identik di semua ruangan.
SCALAR_FIELDS = ["label_rule", "min_fall_overlap_sec"]

# Invarian manifest yang wajib sama di semua ruangan dan diwariskan ke gabungan.
MANIFEST_INVARIANTS = {
    "butter_cutoff_hz": 10.0,
    "butter_order": 4,
    "dc_ema_tau_sec": 3.0,
    "window_sec": 1.5,
    "stride_sec": 0.25,
}


def load_room(room: str) -> tuple[dict, dict]:
    base = PROCESSED / f"{room}_15win_cutoff10"
    npz_path = base / "manual_labels" / "filtered_windows.npz"
    man_path = base / "manifest.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"{room}: {npz_path} tidak ada. Jalankan Tahap 1 dulu.")
    if not man_path.exists():
        raise FileNotFoundError(f"{room}: {man_path} tidak ada.")

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    for key, expected in MANIFEST_INVARIANTS.items():
        actual = manifest.get(key)
        if actual is None or not np.isclose(float(actual), float(expected)):
            raise ValueError(f"{room}: manifest {key}={actual}, harus {expected}")
    if manifest.get("filtered_window_shape") != [150, 56]:
        raise ValueError(f"{room}: filtered_window_shape={manifest.get('filtered_window_shape')}, harus [150, 56]")

    with np.load(npz_path, allow_pickle=True) as d:
        missing = set(PER_WINDOW_FIELDS + SCALAR_FIELDS) - set(d.files)
        if missing:
            raise ValueError(f"{room}: field hilang {sorted(missing)}")
        data = {k: d[k] for k in PER_WINDOW_FIELDS}
        data["label_rule"] = d["label_rule"]
        data["min_fall_overlap_sec"] = float(d["min_fall_overlap_sec"])

    x = data["X"]
    if x.ndim != 3 or list(x.shape[1:]) != [150, 56] or not np.isfinite(x).all():
        raise ValueError(f"{room}: X harus (N,150,56) finite, dapat {x.shape}")
    n = len(x)
    for f in PER_WINDOW_FIELDS:
        if len(data[f]) != n:
            raise ValueError(f"{room}: panjang field {f} tidak cocok dengan X")
    if not np.isin(data["y_binary"], [-1, 0, 1]).all():
        raise ValueError(f"{room}: y_binary di luar {{-1,0,1}}")
    if not np.isclose(data["min_fall_overlap_sec"], 0.5):
        raise ValueError(f"{room}: min_fall_overlap_sec={data['min_fall_overlap_sec']}, harus 0.5")

    return data, manifest


def main() -> None:
    merged = {f: [] for f in PER_WINDOW_FIELDS}
    merged["room"] = []          # kolom tambahan: asal ruangan tiap window
    class_counts: dict[str, int] = {}
    label_rule_ref = None
    per_room_report = []
    offset_base = 0

    for i, room in enumerate(ROOMS):
        data, manifest = load_room(room)
        n = len(data["X"])

        # Offset trial_id agar unik lintas ruangan.
        offset = i * TRIAL_ID_STRIDE
        original_ids = data["trial_id"].astype(np.int64)
        if original_ids.max() >= TRIAL_ID_STRIDE:
            raise ValueError(f"{room}: trial_id melebihi stride {TRIAL_ID_STRIDE}; naikkan TRIAL_ID_STRIDE")
        new_ids = original_ids + offset

        merged["X"].append(data["X"].astype(np.float32))
        merged["y"].append(data["y"].astype(str))
        merged["y_binary"].append(data["y_binary"].astype(np.int64))
        merged["trial_id"].append(new_ids)
        # source_csv diberi prefiks ruangan agar tetap unik & tertelusur.
        merged["source_csv"].append(np.array([f"{room}/{s}" for s in data["source_csv"].astype(str)], dtype=object))
        merged["window_start_sec"].append(data["window_start_sec"].astype(np.float64))
        merged["window_end_sec"].append(data["window_end_sec"].astype(np.float64))
        merged["event_overlap_sec"].append(data["event_overlap_sec"].astype(np.float64))
        merged["room"].append(np.array([room] * n, dtype=object))

        # Konsistensi label_rule antar ruangan.
        rule = str(np.asarray(data["label_rule"]).item() if np.ndim(data["label_rule"]) else data["label_rule"])
        if label_rule_ref is None:
            label_rule_ref = rule
        elif rule != label_rule_ref:
            raise ValueError(f"{room}: label_rule berbeda dari ruangan lain")

        for cls, c in manifest.get("class_counts", {}).items():
            class_counts[cls] = class_counts.get(cls, 0) + int(c)

        vals, cnts = np.unique(data["y_binary"], return_counts=True)
        per_room_report.append({
            "room": room, "windows": n, "trials": int(len(np.unique(original_ids))),
            "trial_id_offset": offset, "y_binary": dict(zip(vals.tolist(), cnts.tolist())),
        })

    out = {f: np.concatenate(merged[f]) for f in PER_WINDOW_FIELDS}
    out["room"] = np.concatenate(merged["room"])
    out["label_rule"] = np.array(label_rule_ref)
    out["min_fall_overlap_sec"] = np.array(0.5)

    # trial_id harus unik secara global (satu trial -> satu (room, source)).
    tid = out["trial_id"]
    for t in np.unique(tid):
        idx = np.flatnonzero(tid == t)
        if len(np.unique(out["source_csv"][idx])) != 1:
            raise AssertionError(f"trial_id {t} memetakan ke >1 source_csv")

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **out)

    manifest_out = {
        "pipeline_version": "v1",
        "merged_from": ROOMS,
        "merge_trial_id_stride": TRIAL_ID_STRIDE,
        "active_phase_selection": False,
        "window_selection": "all_sliding_windows",
        "n_windows": int(len(out["X"])),
        "window_shape": [150, 12],
        "filtered_window_shape": [150, 56],
        "class_counts": class_counts,
        "butter_cutoff_hz": 10.0,
        "butter_order": 4,
        "dc_ema_tau_sec": 3.0,
        "expected_trial_sec": 4.0,
        "window_sec": 1.5,
        "stride_sec": 0.25,
        "note": "Gabungan manual_labels dari beberapa ruangan. trial_id sudah "
                "di-offset per ruangan agar unik; source_csv diberi prefiks ruangan. "
                "Dibuat oleh preprocessing/merge_rooms_stage2.py.",
    }
    OUT_MANIFEST.write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    # ---- Ringkasan ----
    print("=== TAHAP 2: penggabungan selesai ===")
    for r in per_room_report:
        print(f"  {r['room']:12s} windows={r['windows']:4d} trials={r['trials']:3d} "
              f"offset={r['trial_id_offset']:5d} y_binary={r['y_binary']}")
    vals, cnts = np.unique(out["y_binary"], return_counts=True)
    print(f"  TOTAL windows={len(out['X'])} trials={len(np.unique(out['trial_id']))} "
          f"y_binary={dict(zip(vals.tolist(), cnts.tolist()))}")
    print(f"  X dtype={out['X'].dtype} shape={out['X'].shape}")
    print(f"  Output npz    : {OUT_NPZ}")
    print(f"  Output manifest: {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
