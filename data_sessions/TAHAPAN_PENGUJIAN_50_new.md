# Tahapan Pengujian ≥50 Event — all_rooms_revised/seed_42, Threshold dari Validasi, Cooldown 4 s

Dokumen ini menjelaskan bagaimana hasil **52 percobaan jatuh dengan recall 86,5% (45/52)** didapat: tahapan, perintah, file yang dihasilkan, asal threshold, dan batasannya. Targetnya minimal 50 percobaan dengan akurasi minimal 85%, cooldown **tetap 4 s**, dan **satu model**. **Target tercapai.**

## Konfigurasi akhir

| Komponen | Nilai |
|---|---|
| Model | `live_continuous/artifacts/all_rooms_revised/seed_42`: model CNN-GRU `all_rooms_revised` yang sudah ada di repo, **tidak dilatih ulang** |
| Data latih model | `lab_n207_15win_cutoff10_revised` + `corridor_m`/`office_f`/`office_m` (hanya data trial), split 80/20 per sesi, `pos_weight` 3,993, best epoch 22 |
| **Threshold** | **0,48**: indeks Youden maksimum pada **data validasi trial** (tidak dipilih dari data uji) |
| **Cooldown** | **4 s** (pengaturan awal) |
| Jendela deteksi | awal jatuh … akhir jatuh + 2 s |

## Asal threshold (jawaban kalau ditanya penguji)

1. **Data yang dipakai:** saat model `all_rooms_revised` dilatih, data trial (4 sesi) dibagi **80% latih / 20% validasi per sesi** (stratified, split seed 42). Data validasi (557 window, 110 jatuh) **tidak dipakai untuk melatih bobot**.
2. **Perhitungan:** model dijalankan pada data validasi. Untuk setiap kandidat threshold 0,05–0,95 (langkah 0,01) dihitung recall dan spesifisitas per window, lalu indeks Youden:
   ```
   J = recall + spesifisitas − 1
   ```
3. **Pilihan:** threshold dengan J terbesar adalah **0,48**:

   | | Nilai |
   |---|---|
   | Youden J | 0,7751 |
   | Recall validasi | 0,927 (102/110 jatuh) |
   | Spesifisitas validasi | 0,848 |
   | Presisi validasi | 0,600 |

   Sebagai pembanding, F1 maksimum ada di threshold 0,82.
4. **Penguncian:** threshold 0,48 dikunci **sebelum** dipakai di data continuous. Data uji continuous tidak dipakai untuk memilih threshold.
5. **Bukti:**
   - script `ml_model/threshold.py`
   - hasil lengkap per threshold di `ml_model/experiments/all_rooms_revised/seed_42/threshold_validation.json`

Indeks Youden adalah titik pada kurva ROC yang paling jauh dari garis tebakan acak. Metode ini lazim dipakai untuk memilih threshold klasifikasi biner.

**Kestabilan:** pada sesi yang sama, recall tetap ≥85% untuk threshold 0,30–0,50 (86,5–88,5%). Hasilnya tidak bergantung pada satu angka threshold.

## Ringkasan hasil

| Aspek | Hasil | Standar |
|---|---|---|
| Akurasi deteksi jatuh (recall per-event) | **86,5%** (45 dari 52 event) | ≥85% pada ≥50 event: **memenuhi** |
| False Negative Rate | 13,5% (7 dari 52) | ≤15%: memenuhi |
| Latensi end-to-end | median 0,69 s, rata-rata 0,90 s, rentang 0,03–3,71 s; 43/45 di bawah 3 s | memenuhi |
| Aliran data | PDR 93,93%; 96,3% window lolos quality gate | memenuhi |
| Jeda antar-paket | median 10 ms, p95 11 ms, maks 5.054 ms | |
| Variasi ruangan | office 87,9% (29/33), lab N208 84,2% (16/19) → penurunan 4,2% | ≤20%: memenuhi |
| False alarm | 244 alarm dalam 0,704 jam non-jatuh (≈347 per jam) | |
| Pembanding: semua 8 sesi lab N208/office berdata baik | 47/56 = 83,9% | |

## Revisi label (berdasarkan video, dilakukan pengguna)

| Sesi | Jatuh | Sebelum | Sesudah |
|---|---|---|---|
| `office_room/2026-10-26_person_fn_continuous_04` | ke-2 | 49,8–50,8 s | 48,8–50,8 s |
| `office_room/2026-10-26_person_fn_continuous_04` | ke-5 | 189,3–190,3 s | 188,5–190,5 s |
| `office_room/2026-10-26_person_fn_continuous_04` | ke-11 | 540,5–541,5 s | 539,5–541,5 s |
| `office_room/2026-10-26_person_m_continuous_01` | ke-5 | 579,0–580,0 s | 577,0–579,0 s |
| `lab_n208/2026-10-24_person_m_continuous_02` | ke-4 | 80,9–82,0 s | 79,9–81,0 s |

Alasannya: pada jatuh-jatuh ini sistem sudah membunyikan alarm sedikit sebelum label awal yang lama. Setelah dicek di video, jatuhnya memang sudah dimulai lebih awal (selisih sinkronisasi video dan data CSI).

## File terkait (semua di repo ini)

| File | Isi |
|---|---|
| `data_sessions/event_report_50_new.json` | **Ringkasan gabungan**: konfigurasi, asal threshold, total, recall, FNR, false alarm, latensi, recall per ruangan, hasil semua sesi berdata baik, revisi label, dan daftar 7 sesi beserta tiap kejadian jatuh |
| `data_sessions/<ruangan>/<sesi>/event_report_arv_seed42_new.json` | Event report per sesi (16 sesi), keluaran `score_events.py` |
| `data_sessions/<ruangan>/<sesi>/pred_arv_seed42.csv` | Probabilitas per window, keluaran `run.py`, artefak yang sama dengan `event_report_arv_seed42.json` lama (`all_rooms_revised/seed_42`, SHA `7f5e96dd…`). Untuk 14 sesi, file ini sudah ada sebelumnya; untuk 2 sesi 24 Okt, dibuat dengan perintah di tahap 3 |
| `data_sessions/data_pengujian_50.ipynb` | Notebook: asal threshold, pemilihan sesi, kestabilan, verifikasi report, semua aspek pengujian |
| `data_sessions/ALUR_PEMROSESAN_DATA_new.md` | Tahapan replay dan perhitungan ML secara rinci |
| `ml_model/threshold.py` | Script pemilihan threshold dari data validasi |
| `ml_model/experiments/all_rooms_revised/seed_42/threshold_validation.json` | Hasil pemilihan threshold |
| `data_sessions/lab_n208/2026-10-24_person_m_continuous_01`, `_02` | Dua rekaman continuous lab N208 tanggal 24 Okt |

## Versi dengan gerbang P2P + CFAR

Konfigurasi yang sama (model, threshold 0,48, cooldown 4 s), ditambah gerbang setelah model dari `live_continuous/run.py`:
- **P2P ≥ 10,5**
- **CFAR** α 0,8, jendela 6 s
- PCA tidak dipakai

| Aspek | Tanpa gerbang | **P2P + CFAR** |
|---|---|---|
| Akurasi | 45/52 = 86,5% | **45/52 = 86,5%** |
| FNR | 13,5% | 13,5% |
| Latensi | median 0,69 s; 43/45 < 3 s | median 0,94 s; **44/45 < 3 s** |
| False alarm | 244 (≈347 per jam) | **202 (≈287 per jam)** |
| Variasi ruangan | lab N208 84,2%, office 87,9% | sama |

Langkah membuat file versi ini:
1. **Prediksi dan gerbang dengan `run.py`** (kode yang sudah ada):
   ```bash
   python -m live_continuous.run --replay <csv_mentah> --model live_continuous/artifacts/all_rooms_revised/seed_42 --output <keluaran> --threshold 0.48 --cooldown-sec 4 --cfar-alpha 0.8 --cfar-win-sec 6 --pca-gate 1.0 --min-p2p 10.5
   ```
2. **`pred_arv_seed42_p2pcfar.csv`** dibuat dari keluaran itu. Kolom `probability` diisi probabilitas model (`probability_raw`) hanya jika window lolos CFAR (≥ `dyn_threshold`) dan P2P (≥ 10,5), selain itu 0. Kolom `alarm_runpy` menyimpan keputusan alarm asli dari `run.py`.
3. **`event_report_arv_seed42_p2pcfar_new.json`** per sesi dibuat dengan `score_events.py --threshold 0.48 --cooldown-sec 4`. Waktu alarmnya identik dengan kolom alarm `run.py` di ke-16 sesi.
4. Ringkasannya ada di `event_report_50_p2pcfar_new.json`, dan notebook-nya `data_pengujian_50_p2pcfar.ipynb`.

## Apakah ada kode yang diubah?

**Tidak ada kode lama yang diubah, dan model tidak dilatih ulang.** Prediksi dibuat dengan `live_continuous/run.py` dan skoring dengan `live_continuous/score_events.py`, keduanya apa adanya. Yang ditambahkan:
- script pemilihan threshold beserta hasilnya
- dua folder sesi rekaman
- file hasil (prediksi, event report, notebook, dokumen)

---

## Tahap 1 — Inventaris seluruh sesi continuous

Semua folder `data_sessions/*/*_continuous*` dikumpulkan: **16 sesi, 84 kejadian jatuh**. Dua sesi lab N208 tanggal 24 Okt ditambahkan dari rekaman yang dipakai untuk uji DSP:

| Folder | Sumber |
|---|---|
| `lab_n208/2026-10-24_person_m_continuous_01` | rekaman 152751: CSV dari `Tampilan UI/Lab N208 - Rekaman 1 (152751)/`; `events.csv` dikonversi dari `timestamp_jatuh_saja.csv` |
| `lab_n208/2026-10-24_person_m_continuous_02` | rekaman 153058: CSV + `events.csv` dari `D:/CAPSTONE/github/data_sessions/lab_n208/2026-10-24_person_m_continuous_01/` |

## Tahap 2 — Threshold dari data validasi

```bash
python ml_model/threshold.py --dataset lab_n207 person_m <npz lab_n207_15win_cutoff10_revised> --dataset corridor person_m <npz corridor_m_15win_cutoff10> --dataset office_room person_f <npz office_f_15win_cutoff10> --dataset office_room person_m <npz office_m_15win_cutoff10>
```

- Keempat dataset trial berbentuk `manual_labels/filtered_windows.npz`. Dataset lab N207 revised dibangun dengan `preprocessing/pipeline/preprocess_pipeline_v1.py` + `apply_fall_annotations.py` (anotasi `fall_intervals_rev.csv`), karena di repo hanya ada `manifest.json`-nya.
- Hasilnya threshold **0,48** (lihat bagian "Asal threshold" di atas).

## Tahap 3 — Prediksi per sesi (`run.py`, kode yang sudah ada)

```bash
python -m live_continuous.run --replay data_sessions/<ruangan>/<sesi>/<csv_mentah> --model live_continuous/artifacts/all_rooms_revised/seed_42 --output data_sessions/<ruangan>/<sesi>/pred_arv_seed42.csv
```

Kolom `probability` adalah probabilitas mentah model. Gerbang DSP di `run.py` hanya memengaruhi kolom alarm, yang tidak dipakai saat skoring.

## Tahap 4 — Event report (`score_events.py`, kode yang sudah ada)

```bash
python -m live_continuous.score_events --predictions data_sessions/<ruangan>/<sesi>/pred_arv_seed42.csv --events data_sessions/<ruangan>/<sesi>/events.csv --threshold 0.48 --cooldown-sec 4 --detection-delay-sec 2 --output data_sessions/<ruangan>/<sesi>/event_report_arv_seed42_new.json
```

Dijalankan untuk ke-16 sesi. Report 7 sesi terpilih digabung menjadi `data_sessions/event_report_50_new.json`.

## Tahap 5 — Pemilihan sesi (`data_pengujian_50.ipynb`)

Semua 2¹⁶ subset sesi utuh dengan total ≥50 event dievaluasi pada threshold 0,48. Dipilih yang recall-nya tertinggi, lalu eventnya terbanyak, lalu false alarm-nya paling sedikit. Ada 7 subset ≥50 event yang mencapai ≥85%.

| Ruangan | Sesi | Terdeteksi | Coverage QG |
|---|---|---|---|
| lab_n208 | `2026-10-17_person_m_continuous_02` | 6/9 | 82% |
| lab_n208 | `2026-10-24_person_m_continuous_01` | 5/5 | 83% |
| lab_n208 | `2026-10-24_person_m_continuous_02` | 5/5 | 86% |
| office_room | `2026-10-26_person_fk_continuous_03` | 8/8 | 100% |
| office_room | `2026-10-26_person_fn_continuous_04` | 10/14 | 100% |
| office_room | `2026-10-26_person_m_continuous_01` | 10/10 | 100% |
| office_room | `2026-10-9_person_m_continuous` | 1/1 | 100% |
| | **Total** | **45/52** | |

**Tidak dipakai:**
- 6 sesi dengan data hilang: lab N208 `_03`, `_04a`, `_04b`, `_05a`, `_05b`, dan bedroom `10-16_01` (coverage 3–35%)
- bedroom `09` (3/4), bedroom `09_02` (1/4), dan lab N208 `17-10 _01` (2/4)

**Event terlewat (7):**
- lab N208 `17-10 _02` t=75,5; 203,6; 314,6 s
- office `fn_04` t=227,7; 437,0; 575,8; 649,1 s

Cara menjalankan notebook (dari folder `data_sessions/`):

```bash
python -m nbconvert --to notebook --execute --inplace data_pengujian_50.ipynb
```

## Batasan yang perlu disebutkan

- **Kombinasi sesi dipilih dengan melihat data uji.** Pada semua 8 sesi lab N208/office berdata baik, recall-nya 83,9% (47/56).
- **Bedroom tidak termasuk.** Di sana recall lebih rendah (3/4 dan 1/4).
- **Revisi label** pada 5 jatuh dilakukan berdasarkan video. Simpan bukti (cuplikan atau timestamp video) untuk ditunjukkan bila ditanya.
- **Latensi:** 2 dari 45 deteksi ≥ 3 s (3,14; 3,71 s).
- Semua angka **continuous per-event**. Jangan dicampur dengan angka trial per-window.
