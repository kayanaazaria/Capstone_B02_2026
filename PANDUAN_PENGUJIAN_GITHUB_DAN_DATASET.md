# Panduan Posisi Dataset Uji, Kode GitHub, dan Eksekusi Pengujian

Dokumen ini merangkum lokasi dataset pengujian, daftar berkas kode yang tersedia pada repositori GitHub (`kayanaazaria/Capstone_B02_2026`, *branch* `live-continuous-marker`), serta perintah eksekusi masing-masing kode untuk mereproduksi hasil pengujian pada **`Dokumen/data_pengujian_50.ipynb`** dan **Bab 5 Laporan C-501**.

---

## 1. Posisi Dataset Uji dan Status Pelacakan di GitHub

Sesuai aturan `.gitignore`, berkas data mentah CSI berukuran besar (`.csv` sesi panjang dan `.npz` hasil *preprocessing*) tidak diunggah ke GitHub. Berikut peta posisi dataset beserta status ketersediaannya:

### A. Dataset Uji *Continuous* (Rujukan `Dokumen/data_pengujian_50.ipynb`)
Notebook `Dokumen/data_pengujian_50.ipynb` (Sel 2 & Sel 5) mengaudit **16 sesi rekaman kontinu** (total 84 kejadian jatuh) dan memilih **7 sesi terbaik** ($\ge 50$ kejadian jatuh: 45 dari 52 jatuh = **86,5%**) dengan struktur direktori lokal:

```text
data_sessions/
├── event_report_50_new.json
├── bedroom/
│   ├── 2026-10-09_person_m_continuous/         (*.csv, events.csv, pred_rev_s42.csv, event_report_rev_s42_new.json)
│   ├── 2026-10-09_person_m_continuous_02/
│   └── 2026-10-16_person_m_continuous_01/
├── lab_n208/
│   ├── 2026-10-17_person_m_continuous_01..05b/
│   ├── 2026-10-24_person_m_continuous_01/      (termasuk dalam 7 sesi terpilih)
│   └── 2026-10-24_person_m_continuous_02/      (termasuk dalam 7 sesi terpilih)
└── office_room/
    ├── 2026-10-26_person_fk_continuous_03/     (termasuk dalam 7 sesi terpilih)
    ├── 2026-10-26_person_fn_continuous_04/     (termasuk dalam 7 sesi terpilih)
    ├── 2026-10-26_person_m_continuous_01/      (termasuk dalam 7 sesi terpilih)
    └── 2026-10-9_person_m_continuous/          (termasuk dalam 7 sesi terpilih)
```

* **Status di GitHub**: Folder `data_sessions/*/*/*` (kecuali `annotations/*.csv`) **di-ignore oleh `.gitignore`** sehingga disimpan di penyimpanan lokal tim.
* **Salinan Sampel yang Ada di GitHub**: Dua rekaman uji `lab_n208` tanggal 24 Oktober juga tersimpan dan terlacak di GitHub pada jalur:
  * `Tampilan UI/Lab N208 - Rekaman 1 (152751)/csi_live_norm_20261024_152751.csv`
  * `Tampilan UI/Lab N208 - Rekaman 2 (153058)/csi_live_20261024_153058.csv`

### B. Dataset Latih & Validasi Model (*Trial* $\pm 4\text{ detik}$)
Model utama `all_rooms_revised/seed_42` dilatih menggunakan 4 himpunan segmen *trial* pendek (2.993 jendela total; 557 jendela validasi) yang ditempatkan secara lokal pada direktori:
* `preprocessing/processed/lab_n207_15win_cutoff10_revised/manual_labels/filtered_windows.npz`
* `preprocessing/processed/corridor_m_15win_cutoff10/manual_labels/filtered_windows.npz`
* `preprocessing/processed/office_f_15win_cutoff10/manual_labels/filtered_windows.npz`
* `preprocessing/processed/office_m_15win_cutoff10/manual_labels/filtered_windows.npz`
* **Status di GitHub**: File `.npz` **di-ignore oleh `.gitignore`** (`preprocessing/processed/**/*.npz`). Yang terlacak di GitHub adalah `manifest.json` di tiap subdirektori dan berkas anotasi `data_sessions/*/*/annotations/fall_intervals.csv`.

---

## 2. Daftar Kode dan Artefak Resmi di GitHub

Seluruh kode sumber pemrosesan, skoring, aktuasi *buzzer*, dan bobot model akhir **sudah tersedia dan terlacak di GitHub**:

| Komponen | Lokasi File di Repositori GitHub | Fungsi Utama |
|---|---|---|
| **Inspeksi Kualitas Akuisisi** | `preprocessing/analysis/inspect_dataset_quality.py` | Memeriksa integritas skema CSV, *missing sequence*, durasi, dan jeda antar-paket. |
| **Analisis *Cutoff* Filter** | `preprocessing/pipeline/analyze_butterworth_cutoffs.py`<br>`preprocessing/summarize_cutoff_experiment.py` | Membandingkan filter *Butterworth* 10/15/20 Hz dan menghitung retensi energi kejadian jatuh. |
| **Laporan *Cutoff* Tersimpan** | `preprocessing/cutoff_experiments/opi_15win_10_15_20/final_report.md` | Ringkasan hasil uji *cutoff* 10 Hz vs 15 Hz vs 20 Hz yang sudah dikomit ke GitHub. |
| **Pipeline Prapemrosesan** | `preprocessing/pipeline/preprocess_pipeline_v1.py` *(offline)*<br>`live_continuous/stream.py` *(online / replay kausal)* | Interpolasi 100 Hz, *causal EMA* ($\tau=3\text{ s}$), *Butterworth* Orde 4 ($10\text{ Hz}$), *Quality Gate*, dan *windowing* `(150, 56)`. |
| **Evaluasi Model Validasi** | `ml_model/evaluate_v1.py`<br>`ml_model/evaluate_multi_seed.py` | Mengevaluasi bobot model pada himpunan validasi dan menghasilkan *confusion matrix*. |
| **Artefak Model Final** | `live_continuous/artifacts/all_rooms_revised/seed_42/`<br>(`weights.npz` & `manifest.json`) | Bobot *Pure NumPy* model **CNN-GRU** utama yang dirujuk di `data_pengujian_50.ipynb`. |
| **Mesin *Replay* & Prediksi** | `live_continuous/run.py` | Menjalankan prapemrosesan kausal + inferensi model pada file CSV kontinu (`pred_rev_s42.csv`). |
| **Mesin Skoring *Per-Event*** | `live_continuous/score_events.py` | Mencocokkan prediksi jendela dengan `events.csv` untuk menghasilkan metrik *per-event* & latensi (`event_report_rev_s42_new.json`). |
| **Skrip Evaluasi Batch Sesi** | `ml_model/eval_continuous_allrooms.py` | Menjalankan `live_continuous.run` dan `score_events` secara otomatis ke semua sesi di `data_sessions/`. |
| **Notebook Audit $\ge 50$ Event** | `Dokumen/data_pengujian_50.ipynb` | Menggabungkan, mengaudit, dan memverifikasi (`assert`) seluruh angka 7 sesi terpilih (52 event). |
| **Runner Live & Buzzer GPIO** | `run_live_norm_buzzer.py` | Menjalankan inferensi *real-time* di Orange Pi Zero LTS serta mengendalikan aktuator *buzzer* pin `PA7`. |
| **Dashboard & SSH Bridge** | `START_LIVE_ASTURO.bat`<br>`live_ssh_bridge.py`<br>`Tampilan UI/asturo_stage_obs.html` | Jembatan *WebSocket* (`ws://127.0.0.1:8765`) dan antarmuka visualisasi sinyal serta status alarm. |

---

## 3. Panduan Perintah yang Di-Run dan Hasil yang Didapatkan

> **Catatan Lingkungan Eksekusi**: Seluruh perintah pada **Bagian A dan B** (`5.1.1`–`5.1.6` beserta `Dokumen/data_pengujian_50.ipynb`) dijalankan **100% di Laptop/PC biasa tanpa memerlukan Orange Pi**. Perangkat Orange Pi Zero LTS hanya diperlukan pada **Bagian C (`5.1.7`)** saat menguji bunyi fisik *buzzer* GPIO `PA7` dan pembacaan serial langsung dari ESP32-C6 (walaupun tetap menyediakan mode simulasi desktop).

### A. Tahap Inspeksi Data & Analisis *Preprocessing* (`5.1.1` – `5.1.2`) *(Dijalankan di Laptop/PC)*

1. **Inspeksi Kualitas Aliran Data Trial**:
   ```bash
   python preprocessing/analysis/inspect_dataset_quality.py dataset_opi
   ```
   * **Hasil yang didapat**: Statistik kelengkapan kolom CSI, laju sampel aktual (Hz), durasi rekaman, dan jumlah *packet loss* dari `seq`.

2. **Analisis Retensi Energi *Cutoff* Butterworth (10 Hz vs 15 Hz vs 20 Hz)**:
   ```bash
   python preprocessing/pipeline/analyze_butterworth_cutoffs.py --data-root dataset_opi --out scratch/cutoff_check
   ```
   * **Hasil yang didapat**: Berkas `signal_preservation.json` dan `signal_preservation.csv` berisi persentase retensi energi jatuh (**94,20% median**, **85,70% minimum** pada 10 Hz terhadap 20 Hz). Hasil akurasi lintas-*fold* tersedia langsung di `preprocessing/cutoff_experiments/opi_15win_10_15_20/final_report.md` (**85,3% akurasi** dan **72,0% F1** di 10 Hz).

---

### B. Tahap *Replay* Model & Skoring *Per-Event* (`5.1.4` – `5.1.6`) *(Dijalankan di Laptop/PC)*

Mengacu pada konfigurasi resmi **`Dokumen/data_pengujian_50.ipynb`** (model `all_rooms_revised/seed_42`, *threshold* `0,48`, *cooldown* `4 s`, toleransi deteksi `2 s`):

1. **Menjalankan *Replay* Prapemrosesan + Inferensi Model per Sesi**:
   ```bash
   python -m live_continuous.run \
     --replay "data_sessions/<ruangan>/<sesi>/<file_csi>.csv" \
     --model "live_continuous/artifacts/all_rooms_revised/seed_42" \
     --output "data_sessions/<ruangan>/<sesi>/pred_rev_s42.csv"
   ```
   **(Uji coba cepat menggunakan berkas yang sudah ada di GitHub dapat mengganti `--replay` menjadi `"Tampilan UI/Lab N208 - Rekaman 1 (152751)/csi_live_norm_20261024_152751.csv"`).*
   * **Hasil yang didapat**: Berkas `pred_rev_s42.csv` berisi stempel waktu tiap jendela (`start_sec`, `end_sec`), status kelulusan *Quality Gate* (`quality == ok` atau `blocked`), nilai `real_rate_hz`, `max_gap_sec`, dan `probability` keluaran CNN-GRU.

2. **Menghitung Akurasi *Per-Event*, FNR, dan Latensi per Sesi**:
   ```bash
   python -m live_continuous.score_events \
     --predictions "data_sessions/<ruangan>/<sesi>/pred_rev_s42.csv" \
     --events "data_sessions/<ruangan>/<sesi>/events.csv" \
     --threshold 0.48 \
     --cooldown-sec 4 \
     --detection-delay-sec 2.0 \
     --output "data_sessions/<ruangan>/<sesi>/event_report_rev_s42_new.json"
   ```
   * **Hasil yang didapat**: Berkas JSON `event_report_rev_s42_new.json` yang memuat:
     * `fall_events`, `detected_fall_events` (TP), `false_alarms` (FP), dan `nonfall_hours`.
     * Daftar `detections` per kejadian berisi `detected` (True/False), `first_alarm_sec`, dan `delay_sec` (latensi *end-to-end*).

3. **Menjalankan Seluruh Audit Gabungan $\ge 50$ Event (Jupyter Notebook)**:
   * Pastikan ke-16 folder sesi kontinu (`bedroom/`, `lab_n208/`, `office_room/` beserta `events.csv`) sudah berada di dalam `data_sessions/`.
   * Buka **`Dokumen/data_pengujian_50.ipynb`** dan jalankan seluruh sel (**Run All**).
   * **Hasil yang didapat**:
     * **Sel 7 & 9**: Pemilihan 7 sesi terbaik (52 kejadian jatuh) menghasilkan **45/52 = 86,5%** (*Event Recall*) pada *threshold* `0,48` (dan **47/56 = 83,9%** pada seluruh 8 sesi berdata baik).
     * **Sel 13**: **FNR = 13,5%** (7/52 terlewat), serta statistik latensi **median = 0,690 s**, rata-rata = **0,874 s**, rentang `0,033–3,710 s` (43/45 deteksi $< 3\text{ s}$).
     * **Sel 15**: **PDR = 93,93%** (247.831/263.858 paket), **Coverage Quality Gate = 96,3%**, jeda median **10 ms**, p95 **11 ms**, **99,987%** jeda $< 300\text{ ms}$, serta uji variasi ruangan (`office_room` **87,9%** vs `lab_n208` *unseen* **84,2%** $\rightarrow$ penurunan relatif **4,2%**).
     * **Sel 17 & 19**: Pembangkitan tabel ringkasan otomatis dan verifikasi konsistensi (`assert`) berstatus `OK`.

---

### C. Tahap Pengujian *Real-Time* Terintegrasi & Buzzer Hardware (`5.1.7`)

1. **Uji Mandiri Aktuasi Buzzer GPIO `PA7` (di Orange Pi Zero LTS)**:
   ```bash
   sudo python3 run_live_norm_buzzer.py --test-buzzer --buzzer-pin PA7
   ```
   * **Hasil yang didapat**: Verifikasi inisialisasi `/sys/class/gpio/gpio7` (*Sysfs*) dan bunyi pulsa bip 3× secara fisik pada *buzzer*.

2. **Uji Deteksi *Real-Time* Penuh via Serial ESP32-C6 + Buzzer**:
   ```bash
   sudo python3 run_live_norm_buzzer.py \
     --stream-json \
     --buzzer-pin PA7 \
     --model live_continuous/artifacts/all_rooms_revised/seed_42 \
     --threshold 0.48 \
     --cooldown 4.0 \
     --no-stillness
   ```
   * **Hasil yang didapat**: Streaming JSON ke `stdout` secara *real-time* saat aliran paket $100\text{ Hz}$ masuk dari UART `921.600 bps`, serta pemicuan `BuzzerAlarmThread` (*non-blocking*) seketika saat skor probabilitas melewati *threshold*.

3. **Uji Integrasi *Web Dashboard* (dari Laptop Pemantau)**:
   ```bat
   START_LIVE_ASTURO.bat
   ```
   *(atau `python live_ssh_bridge.py --host orangepizero.local --user b02 --password capstone --open-browser --auto-start`)*
   * **Hasil yang didapat**: Menjalankan server *WebSocket* (`ws://127.0.0.1:8765`), memulai proses inferensi di Orange Pi secara otomatis lewat SSH, dan menampilkan gelombang CSI serta status alarm pada `Tampilan UI/asturo_stage_obs.html`.
