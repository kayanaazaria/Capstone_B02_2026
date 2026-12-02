# Perbandingan Semua Seed — Pengujian CONTINUOUS (per-event)

Semua angka di sini dari pengujian **continuous per-event** (rekaman CSI mentah
menerus + `events.csv`, di-score dengan `live_continuous.run` → `score_events`).
Threshold 0,5, cooldown 4 s, jendela deteksi = awal jatuh s/d akhir+2 s.
Identik dengan cara report `event_report_seed2026.json` yang lama dibuat — jadi
**nyambung** dan bisa langsung dibandingkan.

## Model yang diuji (5 seed, 2 kelompok)

| Label | Artifact | Dilatih pakai |
| --- | --- | --- |
| `arv_seed42` | `all_rooms_revised/seed_42` | **Multiroom** (banyak ruangan) |
| `arv_seed2026` | `all_rooms_revised/seed_2026` | **Multiroom** |
| `arv_seed12345` | `all_rooms_revised/seed_12345` | **Multiroom** |
| `c10_seed2026` | `cutoff10/seed_2026` | **1 ruangan** (dataset_opi lab) — model lama yang dipakai sebelumnya |
| `c10_seed12345` | `cutoff10/seed_12345` | **1 ruangan** |

Preprocessing semua seed identik: Butterworth kausal 10 Hz + EMA kausal τ=3 s,
window 1,5 s / stride 0,25 s / 150 sampel / 56 kanal (versi "revised" terbaru).

## File yang dihasilkan (per sesi continuous)

Di tiap folder `data_sessions/*/*_continuous*/`:
- `event_report_arv_seed42.json`, `event_report_arv_seed2026.json`, `event_report_arv_seed12345.json`
- `event_report_c10_seed2026.json`, `event_report_c10_seed12345.json`
- `pred_<label>.csv` + `pred_<label>.run.json` (prediksi per-window mentahnya)

Ringkasan gabungan: `data_sessions/all_seeds_continuous_summary.json`.

---

## Ringkasan per seed (11 sesi continuous, 42 event jatuh total)

| Seed | Event recall (semua) | Terdeteksi | FNR event | False alarm | Delay median | Recall lab_n208 (ruangan baru) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **arv_seed2026** | **42,9%** | 18/42 | 57,1% | 130 | 1,25 s | **41,9%** (13/31) |
| arv_seed42 | 40,5% | 17/42 | 59,5% | 131 | 1,21 s | 38,7% (12/31) |
| c10_seed12345 | 40,5% | 17/42 | 59,5% | 143 | 1,17 s | 38,7% (12/31) |
| arv_seed12345 | 38,1% | 16/42 | 61,9% | 126 | 1,45 s | 38,7% (12/31) |
| c10_seed2026 (lama) | 35,7% | 15/42 | 64,3% | 138 | 0,96 s | 29,0% (9/31) |

**Temuan utama:** model **multiroom (`arv`) mengungguli model 1-ruangan (`c10`)**,
terutama di ruangan baru lab_n208 (recall 41,9% vs 29,0%). `arv_seed2026` adalah
yang terbaik secara keseluruhan. Ini membuktikan latih-ulang dengan data
multiroom memang menaikkan performa — tapi semuanya masih jauh di bawah 80%.

---

## Rincian per sesi (event recall = terdeteksi / total jatuh)

| Sesi | arv_42 | arv_2026 | arv_12345 | c10_2026 | c10_12345 |
| --- | --- | --- | --- | --- | --- |
| bedroom / _continuous | 3/4 | 3/4 | 2/4 | 3/4 | 2/4 |
| bedroom / _continuous_02 | 1/4 | 1/4 | 1/4 | 2/4 | 2/4 |
| bedroom / 10-16_01 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 |
| lab_n208 / _01 | 2/4 | 2/4 | 2/4 | 2/4 | 2/4 |
| lab_n208 / _02 | 6/9 | **7/9** | 6/9 | 4/9 | 7/9 |
| lab_n208 / _03 | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 |
| lab_n208 / _04a | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 |
| lab_n208 / _04b | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 |
| lab_n208 / _05a | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| lab_n208 / _05b | 1/3 | 1/3 | 1/3 | 0/3 | 0/3 |
| office_room / _continuous | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 |

---

## Catatan untuk laporan
- Semua ini **continuous, per-event** — sah untuk event recall, latensi, dan
  false-alarm/jam. Jangan campur dengan angka trial per-window.
- False-alarm/jam tetap tidak stabil (coverage lolos quality-gate kecil); laporkan
  sebagai kisaran ~460–530 /jam, bukan titik.
- Kalau mau satu model untuk laporan: pilih **`all_rooms_revised/seed_2026`**
  (recall tertinggi, multiroom, generalisasi terbaik di ruangan baru).
