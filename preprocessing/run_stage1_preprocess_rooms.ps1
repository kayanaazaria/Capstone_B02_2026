# ============================================================
# TAHAP 1 — Preprocess ulang semua ruangan (raw -> filtered -> manual labels)
# ============================================================
# Jalankan dari ROOT repo:
#   powershell -ExecutionPolicy Bypass -File preprocessing\run_stage1_preprocess_rooms.ps1
#
# Sumber CSV: SEMUA dari data_sessions/<room>/.../trials (termasuk lab_n207).
# fall_intervals.csv diambil per-ruangan dari data_sessions (sudah lengkap).
# Sebagai arsip, keempat fall_intervals digabung menjadi satu file:
#   preprocessing/annotations/fall_intervals_all_rooms.csv
# (file gabungan ini untuk dokumentasi; pelabelan tetap per-ruangan agar benar.)
#
# Menghasilkan untuk tiap ruangan:
#   preprocessing/processed/<room>_15win_cutoff10/shared_filtered/filtered_windows.npz
#   preprocessing/processed/<room>_15win_cutoff10/manual_labels/filtered_windows.npz
#
# Baseline terkunci: Butterworth 10 Hz, window 1.5s, stride 0.25s, 150x56.

$ErrorActionPreference = "Stop"

# room_key | data_root (folder trials) | annotations csv (per-ruangan) | output dir
$rooms = @(
    @{
        key  = "lab_n207"
        data = "data_sessions/lab_n207/2026-9-20_person_m_trials/trials"
        ann  = "data_sessions/lab_n207/2026-9-20_person_m_trials/annotations/fall_intervals.csv"
        out  = "preprocessing/processed/lab_n207_15win_cutoff10"
    },
    @{
        key  = "corridor_m"
        data = "data_sessions/corridor/2026-10-9_person_m_trials/trials"
        ann  = "data_sessions/corridor/2026-10-9_person_m_trials/annotations/fall_intervals.csv"
        out  = "preprocessing/processed/corridor_m_15win_cutoff10"
    },
    @{
        key  = "office_f"
        data = "data_sessions/office_room/2026-10-9_person_f_trials/trials"
        ann  = "data_sessions/office_room/2026-10-9_person_f_trials/annotations/fall_intervals.csv"
        out  = "preprocessing/processed/office_f_15win_cutoff10"
    },
    @{
        key  = "office_m"
        data = "data_sessions/office_room/2026-10-9_person_m_trials/trials"
        ann  = "data_sessions/office_room/2026-10-9_person_m_trials/annotations/fall_intervals.csv"
        out  = "preprocessing/processed/office_m_15win_cutoff10"
    }
)

# ------------------------------------------------------------
# Langkah 0: gabungkan semua fall_intervals.csv jadi satu arsip
#            (kolom 'room' ditambahkan agar asal tiap entri jelas)
# ------------------------------------------------------------
$allAnn = "preprocessing/annotations/fall_intervals_all_rooms.csv"
Write-Output ">>> Membuat arsip gabungan: $allAnn"
$combined = foreach ($r in $rooms) {
    Import-Csv $r.ann | ForEach-Object {
        [pscustomobject]@{
            room           = $r.key
            source_csv     = $_.source_csv
            fall_start_sec = $_.fall_start_sec
            fall_end_sec   = $_.fall_end_sec
            confidence     = $_.confidence
            notes          = $_.notes
        }
    }
}
$combined | Export-Csv -Path $allAnn -NoTypeInformation -Encoding UTF8
Write-Output "    $($combined.Count) entri fall dari 4 ruangan tergabung."

# ------------------------------------------------------------
# Langkah 1-2: preprocess + label, PER RUANGAN
# ------------------------------------------------------------
foreach ($r in $rooms) {
    Write-Output ""
    Write-Output "============================================================"
    Write-Output ">>> PREPROCESS: $($r.key)   (sumber: $($r.data))"
    Write-Output "============================================================"

    # --- Langkah A: raw trials -> filtered windows (shared_filtered) ---
    python preprocessing/pipeline/preprocess_pipeline_v1.py `
        --data $r.data `
        --out  $r.out `
        --k 12 `
        --butter-cutoff-hz 10
    if ($LASTEXITCODE -ne 0) { throw "preprocess_pipeline_v1 gagal untuk $($r.key)" }

    # --- Langkah B: tambah label fall per-window (manual_labels) ---
    python preprocessing/pipeline/apply_fall_annotations.py `
        --input  "$($r.out)/shared_filtered/filtered_windows.npz" `
        --annotations $r.ann `
        --data-root $r.data `
        --output "$($r.out)/manual_labels/filtered_windows.npz" `
        --window-sec 1.5 `
        --stride-sec 0.25 `
        --min-fall-overlap-sec 0.5
    if ($LASTEXITCODE -ne 0) { throw "apply_fall_annotations gagal untuk $($r.key)" }
}

# ------------------------------------------------------------
# Verifikasi
# ------------------------------------------------------------
Write-Output ""
Write-Output "============================================================"
Write-Output ">>> VERIFIKASI: ringkasan tiap .npz berlabel"
Write-Output "============================================================"
python -c @"
import numpy as np, json
from pathlib import Path
rooms = ['lab_n207','corridor_m','office_f','office_m']
total = 0
for r in rooms:
    base = Path(f'preprocessing/processed/{r}_15win_cutoff10')
    npz = base / 'manual_labels' / 'filtered_windows.npz'
    man = json.loads((base / 'manifest.json').read_text())
    d = np.load(npz, allow_pickle=True)
    vals, cnts = np.unique(d['y_binary'], return_counts=True)
    ybin = dict(zip(vals.tolist(), cnts.tolist()))
    assert list(d['X'].shape[1:]) == [150, 56], f'{r}: shape salah {d[\"X\"].shape}'
    assert man['butter_cutoff_hz'] == 10.0 and man['butter_order'] == 4
    assert man['window_sec'] == 1.5 and man['stride_sec'] == 0.25
    total += len(d['X'])
    print(f'{r:12s} X={d[\"X\"].shape} trials={len(np.unique(d[\"trial_id\"]))} y_binary={ybin}')
print(f'TOTAL window semua ruangan: {total}')
print('Semua manifest cocok dengan baseline 10 Hz / 1.5s / 0.25s / 150x56.')
"@
if ($LASTEXITCODE -ne 0) { throw "Verifikasi gagal" }

Write-Output ""
Write-Output "TAHAP 1 SELESAI."
Write-Output "  - 4 ruangan punya manual_labels/filtered_windows.npz (sumber: data_sessions)"
Write-Output "  - arsip gabungan: $allAnn"
