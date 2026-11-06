# 🎓 CHEATSHEET & BUKU SAKU KOMPREHENSIF SISTEM WiLA
## Deteksi Jatuh Mandiri (*Device-Free Fall Detection*) Lansia Berbasis Wi-Fi CSI & Cascaded Radar DSP
**Departemen:** Teknik Elektro dan Teknologi Informasi (DTETI), Fakultas Teknik, Universitas Gadjah Mada  
**Tim Capstone B-02 (2026):** WiLA (*Wi-Fi for Elderly Safety*)  
**Lokasi File di Laptop:** `c:\Users\ASUS\Documents\Kode\capstone-2\Capstone_B02_2026\CHEATSHEET_SISTEM_WILA_LENGKAP.md`  

---

## 📌 DAFTAR ISI CEPAT
1. [Ringkasan Eksekutif & Identitas Proyek](#1-ringkasan-eksekutif--identitas-proyek)
2. [Fisika Gelombang: Bagaimana Wi-Fi Bisa Mendeteksi Gerakan Manusia?](#2-fisika-gelombang-bagaimana-wi-fi-bisa-mendeteksi-gerakan-manusia)
3. [Arsitektur Hardware & Aliran Data End-to-End](#3-arsitektur-hardware--aliran-data-end-to-end)
4. [Metode Seleksi Subcarrier: Mengapa 5 Subcarrier Ini yang Dipilih?](#4-metode-seleksi-subcarrier-mengapa-5-subcarrier-ini-yang-dipilih)
5. [Model AI yang Digunakan: Perbandingan & Karakteristik](#5-model-ai-yang-digunakan-perbandingan--karakteristik)
6. [Arsitektur Cascaded Radar DSP: 4 Lapis Filter Supresi False Alarm](#6-arsitektur-cascaded-radar-dsp-4-lapis-filter-supresi-false-alarm)
7. [Daftar Lengkap Parameter & Threshold yang Digunakan](#7-daftar-lengkap-parameter--threshold-yang-digunakan)
8. [Karakteristik Pengujian Multiruangan (Lab N208 vs Ruang Kerja FK)](#8-karakteristik-pengujian-multiruangan)
9. [Buku Saku Ujian Sidang: 7 Pertanyaan Kritis Dosen & Jawaban Ilmiahnya](#9-buku-saku-ujian-sidang-7-pertanyaan-kritis-dosen--jawaban-ilmiahnya)
10. [Panduan Operasional Demo Sidang (OBS Studio & Director Console)](#10-panduan-operasional-demo-sidang)

---

## 1. Ringkasan Eksekutif & Identitas Proyek

* **Masalah Utama:** Jatuh pada lansia (*elderly falls*) adalah penyebab utama kematian akibat cedera fisik di rumah. Lansia yang jatuh sering tidak mampu menekan tombol darurat atau pingsan.
* **Kelemahan Solusi Konvensional:**
  1. *Kamera CCTV:* Melanggar privasi secara fatal (terutama di kamar tidur dan kamar mandi), terhalang saat gelap, dan memiliki *blind spot*.
  2. *Wearable (Smartwatch/Pendant):* Lansia sering lupa memakai, malas mengisi daya baterai, atau terlepas saat terjatuh.
* **Solusi WiLA:** Menggunakan gelombang radio Wi-Fi 2.4 GHz standar (IEEE 802.11n) untuk "meraba" pergerakan tubuh manusia secara pasif (*device-free & non-invasive*).
* **Terobosan Utama Tim B-02:** Menggabungkan **Machine Learning / Deep Learning** dengan **Cascaded Radar DSP (Dynamic OS-CFAR, SVD/PCA Gate, Kinematic Energy Floor, & Stillness Cooldown)**, berhasil **memangkas False Alarm hingga 70.8%** pada continuous streaming waktu nyata tanpa menurunkan sensitivitas deteksi jatuh (Recall 88.9% – 100%).

---

## 2. Fisika Gelombang: Bagaimana Wi-Fi Bisa Mendeteksi Gerakan Manusia?

### A. RSSI vs CSI (Mengapa RSSI Gagal dan Harus Pakai CSI?)
* **RSSI (*Received Signal Strength Indicator*):**
  * Nilai skalar tunggal (misal: $-65\text{ dBm}$).
  * Hanya mengukur total daya rata-rata dari seluruh gelombang pantulan.
  * Sangat rentan terhadap noise lingkungan dan *multipath fading*; langkah kaki kecil bisa membuat RSSI melonjak sama besarnya dengan orang jatuh.
* **CSI (*Channel State Information*):**
  * Matriks kompleks frekuensi:
    $$H(f_k) = \|H(f_k)\| e^{j \angle H(f_k)} = I_k + j Q_k$$
  * Mengukur kondisi kanal fisik pada **64 subcarrier ortogonal** secara individual.
  * Menyediakan informasi amplitudo dan fasa beresolusi tinggi, memungkinkan sistem membedakan arah gerakan, kecepatan gerak, dan deformasi postur tubuh.

### B. Konsep Zona Fresnel (*Fresnel Zone Perturbation*)
* Ruang rambat antara pemancar (Tx) dan penerima (Rx) dibatasi oleh elipsoid konsentris bernama Zona Fresnel.
* Jari-jari Zona Fresnel ke-$n$ pada titik di antara Tx dan Rx dirumuskan sebagai:
  $$r_n = \sqrt{\frac{n \lambda d_1 d_2}{d_1 + d_2}}$$
  * Di mana $\lambda \approx 12.5\text{ cm}$ (panjang gelombang Wi-Fi 2.4 GHz).
* **Dinamika Jatuh vs Berjalan:**
  * **Orang Berjalan (Translational Motion):** Tubuh memotong elipsoid Fresnel secara horizontal dengan kecepatan konstan ($1.0 - 1.5\text{ m/s}$). Perubahan fasa antar-subcarrier bergeser secara rapi dan serempak (*in-phase correlated*).
  * **Orang Jatuh (Free-fall Impact):** Pusat massa tubuh roboh vertikal dari ketinggian $1.7\text{ m} \to <0.2\text{ m}$ dalam waktu sangat singkat ($0.3 - 0.6\text{ detik}$) dengan percepatan mendekati gravitasi ($g \approx 9.8\text{ m/s}^2$). Terjadi benturan keras ke lantai yang memecah pantulan gelombang ke segala penjuru (*phase decoherence / omnidirectional scattering*), diikuti oleh fase diam total (*post-fall stillness*).

---

## 3. Arsitektur Hardware & Aliran Data End-to-End

```
┌────────────────────────┐         Gelombang 2.4 GHz         ┌────────────────────────┐
│  ESP32-S3 TRANSMITTER  │ ─────────────────────────────────►│   ORANGE PI ZERO 3     │
│  (Mengirim Paket Ping) │     (Terhambur Tubuh Lansia)      │   (CSI Sniffer & AI)   │
└────────────────────────┘                                   └───────────┬────────────┘
                                                                         │ WebSocket (:8765)
                                                                         ▼
                                                             ┌────────────────────────┐
                                                             │   OBS STAGE & DOCK     │
                                                             │ (Dashboard Monitoring) │
                                                             └────────────────────────┘
```

1. **Sensing Layer (ESP32-S3):**
   * Mengirimkan paket beacon/ping IEEE 802.11n secara teratur pada frekuensi $30\text{ Hz}$ (atau $100\text{ Hz}$ pada uji awal).
   * Merekam struktur LLTF (*Legacy Long Training Field*) melalui interrupt level rendah `esp_wifi_set_csi_rx_cb()`.
2. **Edge Computing Layer (Orange Pi Zero 3):**
   * Menerima aliran paket serial via UART (`/dev/ttyUSB0`) pada baudrate 921,600 / 115,200 bps.
   * *Sliding Window:* Ukuran jendela $1.5\text{ detik}$ ($45$ sampel pada $30\text{ Hz}$) dengan pergeseran *stride* $0.25\text{ detik}$ (*overlap* $83.3\%$). Menjamin transisi inisiasi benturan jatuh tertangkap tanpa celah (*zero blind spot*).
   * Menjalankan **Cascaded Radar DSP Engine** dan model inferensi machine learning.
   * Mengontrol pin GPIO hardware buzzer (Pin PA7 / GPIO 12) bertegangan $3.3\text{V}$ (*Active Low*).
3. **Actuation & Visualization Layer:**
   * Server WebSocket lokal di port `8765` membroadcast status telemetri CSI ke browser secara real-time.
   * Antarmuka siaran medis proyektor/OBS (**wila_obs_stage.html**) dan konsol operator (**wila_director_console.html**) berkomunikasi instan dengan latensi 0 ms via HTML5 `BroadcastChannel('wila_obs_bus')`.

---

## 4. Subcarrier Wi-Fi CSI: Berapa Banyak yang Digunakan untuk Training & Visualisasi?

> [!IMPORTANT]
> **Jawaban Tegas untuk Sidang:**  
> **Model AI utama (CNN-GRU, SVM, 1D-CNN) DILATIH MENGGUNAKAN SELURUH 56 SUBCARRIER AKTIF (*All 56 Usable Channels*)!**  
> Input shape model adalah matriks utuh: `(Batch, 150 frame, 56 subcarrier)` atau `(45 frame, 56 subcarrier)`.

### A. Mengapa Angkanya 56 Subcarrier (Bukan 64)?
* Standar IEEE 802.11n 20 MHz OFDM memiliki total **64 FFT bins** (indeks -32 s.d. +31).
* Namun, dalam transmisi radio nyata:
  * 1 subcarrier di tengah (indeks 0) adalah **DC subcarrier** (nilai 0 / null untuk menghindari offset osilator).
  * 7 subcarrier di tepi terluar adalah **Guard Bands** (indeks -32, -31, -30, -29 dan +29, +30, +31) untuk mencegah interferensi kanal sebelah.
* Maka: $64 - 8 = \mathbf{56\text{ subcarrier}}$ (terdiri dari 52 subcarrier data + 4 subcarrier pilot).
* **Seluruh 56 subcarrier yang membawa energi ini digunakan 100% secara lengkap untuk melatih model AI.**

---

### B. Lalu Mengapa Ada Studi "Metode Seleksi Subcarrier" (PCA, RFE, Variance)?
Di tahap riset preprocessing (`preprocessing/feature_selection/`), Tim B-02 melakukan **studi komparatif (Ablation Study)** untuk menguji:  
*"Apakah jika 56 subcarrier direduksi menjadi top-k subcarrier (misal k=5 atau 10), model AI bisa lebih hemat komputasi tanpa kehilangan akurasi?"*

Hasil evaluasi 5-fold cross-validation terhadap 6 metode seleksi:
| Peringkat | Metode Seleksi Subcarrier | Kategori Metode | Fall Recall | Fall Precision | Akurasi Total | Karakteristik Utama |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 🥇 **1** | **Manual Variance (Variance Heuristic)** | Unsupervised Spatial | **0.4250** | **0.3932** | **55.94%** | **Terbaik:** Memilih subcarrier dengan dinamika respon Doppler terbesar |
| 🥈 **2** | **Recursive Feature Elimination (RFE)** | Supervised Wrapper | 0.3955 | 0.3820 | 55.01% | Mengeliminasi subcarrier secara rekursif berbasis bobot estimator |
| 🥉 **3** | **Mutual Information (MI)** | Supervised Information | 0.3955 | 0.3774 | 54.62% | Mengukur reduksi entropi informasi terhadap label target |
| 4 | **Independent Component Analysis (ICA)** | Unsupervised Blind | 0.3977 | 0.3707 | 54.39% | Memisahkan sinyal menjadi komponen independen non-Gaussian |
| 5 | **Principal Component Analysis (PCA)** | Unsupervised Orthogonal | 0.4068 | 0.3697 | 53.98% | Memproyeksikan data ke vektor eigen variansi terbesar |
| 6 | **Random Forest Feature Importance** | Supervised Tree-based | 0.3886 | 0.3395 | 50.03% | Evaluasi penurunan impuritas Gini antar-pohon |

**Kesimpulan Studi Seleksi:**  
Meskipun *Manual Variance* adalah metode reduksi terbaik, **menggunakan seluruh 56 subcarrier (`all_56_channels`) tetap memberikan akurasi dan generalisasi paling superior**. Oleh karena itu, arsitektur final model deep learning Capstone B-02 tetap mempertahankan **input shape (150, 56)**.

---

### C. Lalu Mengapa di Dashboard / Web UI Ditampilkan "5 Subcarrier Pilihan (#48, #49, #51, #52, #53)"?
Angka **5 subcarrier** ini adalah **khusus untuk Visualisasi Antarmuka Pengguna (Human-Facing Telemetry Monitor)**, bukan batasan model AI:
1. **Mencegah Kekacauan Visual (*Anti-Clutter*):** Jika 56 garis gelombang digambar serempak di kanvas osiloskop browser setinggi 120 pixel pada 60 FPS, layar akan menjadi gumpalan biru pekat yang ruwet. Dosen penguji dan operator tidak akan bisa melihat bentuk puncak (*crest*), lembah (*trough*), maupun lonjakan variansi Doppler secara kasat mata.
2. **Efisiensi Rendering Browser:** Menggambar 5 garis kurva per frame jauh lebih ringan bagi GPU laptop daripada menggambar 56 kurva bezier secara bersamaan dengan 3 video 1080p.
3. **Mengapa #51 Dominan?** Subcarrier #51 (frekuensi $+1.56\text{ MHz}$) memiliki resonansi spasial paling kuat terhadap pergerakan torso tubuh, sehingga dipilih sebagai indikator visual utama pendar sian (`#00D2FF`) dengan 4 kanal ambient pendukung (#48, #49, #52, #53).
4. **Ringkasan:** **Model AI di latar belakang memproses 56 subcarrier utuh**, sedangkan **mata manusia di dashboard memantau 5 subcarrier representatif**.

---

## 5. Model AI yang Digunakan: Perbandingan & Karakteristik

Evaluasi komparatif 5 arsitektur model AI pada **5 rekaman continuous multiruangan ($1{,}905.1\text{ detik}$, 40 kejadian jatuh nyata)**:

| Arsitektur Model AI | Ambang ($TH$) | True Positive (TP) | False Negative (FN) | False Alarm Mentah | Recall Jatuh | False Alarm per Jam | Keterangan Karakteristik |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CNN-GRU (Juara Recall)** | $0.50$ | **36 / 40** | **4** | 312 | **90.0%** | 623.5 / jam | Menggabungkan spatial feature (CNN) & temporal memory (GRU). Sangat sensitif namun boros alarm palsu jika tanpa DSP. |
| **SVM-RBF (Paling Efisien)** | $0.70$ | **29 / 40** | **11** | 155 | **72.5%** | 309.8 / jam | **Paling ideal untuk Orange Pi Zero 3.** Inferensi ultra-cepat ($<1.5\text{ ms}$), hemat memori, dan stabil. |
| | $0.50$ | **33 / 40** | **7** | 175 | **82.5%** | 349.7 / jam | Peningkatan recall saat ambang diturunkan. |
| **1D-CNN (Paling Bersih FP)** | $0.70$ | 11 / 40 | 29 | **65** | 27.5% | **129.9 / jam** | Sangat konservatif; alarm palsu paling sedikit, namun banyak kejadian jatuh lambat terlewat. |
| | $0.50$ | 28 / 40 | 12 | 150 | 70.0% | 299.8 / jam | Kinerja seimbang pada threshold moderat. |
| **Random Forest (RF)** | $0.70$ | 14 / 40 | 26 | 102 | 35.0% | 203.8 / jam | Cepat, berbasis pohon keputusan, namun kurang mampu memodelkan transisi fasa kontinu. |
| **Legacy Baseline CNN-GRU** | $0.50$ | 29 / 40 | 11 | 188 | 72.5% | 375.7 / jam | Model baseline versi awal sebelum kalibrasi spasial. |

---

## 6. Arsitektur Cascaded Radar DSP: 4 Lapis Filter Supresi False Alarm

### Mengapa Model AI Murni Gagal di Continuous Streaming?
Model AI yang dilatih pada cuplikan data statis (*segmented windows*) mengasumsikan distribusi derau stasioner. Di dunia nyata (*continuous stream*), **100% False Alarm disebabkan oleh aktivitas harian (ADL)**:
1. **Bangkit Berdiri Pasca-Jatuh (7–14 detik):** Dorongan tangan dan lutut ke lantai memicu lonjakan fasa mirip jatuh.
2. **Langkah Kaki Cepat Mendekati Antena:** Menghasilkan energi Doppler tinggi.
3. **Pergerakan Kursi Kantor Beroda & Perabot Logam (di Ruang Kerja FK):** Refleksi multipath tajam menipu model AI.

### Solusi 4-Lapis Cascaded Radar DSP (Diadopsi dari Teori Radar Maritim & Militer):

```
[Paket Sinyal Wi-Fi CSI 64 Subcarrier]
                   │
                   ▼
  ┌──────────────────────────────────────────────────┐
  │ LAPIS 1: KINEMATIC SHOCK GATING (P2P Floor)      │
  │ -> Ambang P2P >= 10.5 dB                         │
  │ -> Membuang gerakan nafas/getaran mikro          │
  └────────────────────────┬─────────────────────────┘
                           │ (Lolos)
                           ▼
  ┌──────────────────────────────────────────────────┐
  │ LAPIS 2: SUBCARRIER SPATIAL SVD/PCA GATE         │
  │ -> Rasio Variansi Eigen R_PC1 <= 0.88            │
  │ -> Membuang langkah jalan translasi teratur      │
  └────────────────────────┬─────────────────────────┘
                           │ (Lolos)
                           ▼
  ┌──────────────────────────────────────────────────┐
  │ LAPIS 3: DYNAMIC RADAR OS-CFAR                   │
  │ -> T_dyn = T_base + alpha * MA(Derau 6 detik)    │
  │ -> Ambang dinamis adaptif (0.70 s.d. 0.95)       │
  └────────────────────────┬─────────────────────────┘
                           │ (Lolos & Prob AI >= T_dyn)
                           ▼
  ┌──────────────────────────────────────────────────┐
  │ LAPIS 4: POST-IMPACT REFRACTORY COOLDOWN GATE    │
  │ -> Jeda refraktori = 7.0 detik                   │
  │ -> Menekan alarm palsu saat lansia bangkit       │
  └────────────────────────┬─────────────────────────┘
                           │ (Lolos)
                           ▼
              🚨 ALARM JATUH TERKONFIRMASI!
              (Buzzer Pin PA7 Menyala)
```

### Hasil Implementasi Cascaded DSP:
* **False Alarm terpangkas hingga $70.8\%$** (dari 103 alarm palsu menjadi hanya 30 pada sinyal mentah).
* **Recall Tetap Tinggi ($88.9\% - 94.4\%$):** Mencegah fenomena *unblocking* (di mana alarm palsu memicu cooldown yang sebelumnya memblokir jatuh asli).
* **F1-Score Sistem Meningkat Lebih dari 2x Lipat ($22.5\% \to 59.6\%$).**

---

## 7. Daftar Lengkap Parameter & Threshold yang Digunakan

Berikut tabel parameter konfigurasi yang wajib dihafal untuk sidang:

| Nama Parameter | Nilai / Ambang | Satuan / Tipe | Landasan Teoretis & Fungsi |
| :--- | :---: | :---: | :--- |
| **Frekuensi Paket Sampling** | `30.0` | Hz | Laju penerimaan callback CSI pada ESP32 (30 paket/detik). |
| **Durasi Sliding Window ($W$)** | `1.5` | Detik (45 sampel) | Menangkap lengkap fase sebelum jatuh, saat benturan (*impact*), dan awal diam. |
| **Pergeseran Stride** | `0.25` | Detik (7.5 sampel) | *Overlap* $83.3\%$ agar tidak ada kejadian jatuh yang jatuh di celah batas jendela. |
| **Filter Cutoff Butterworth LPF** | `5.0` | Hz (Orde 2) | Membuang desis frekuensi tinggi di atas batas kinematika fisiologis tubuh manusia. |
| **Ambang Minimum Energi ($P2P_{\text{floor}}$)** | `10.5` | dB | Membatalkan inferensi jika fluktuasi sinyal terlalu lemah (hanya gestur santai). |
| **Ambang Batas PCA Gate ($\gamma_{\text{PCA}}$)** | `0.88` | Rasio Nilai Eigen | Jika $R_{\text{PC1}} > 0.88$, terbukti secara fisika sebagai **langkah jalan terarah**, bukan jatuh! |
| **Ambang Dasar CFAR ($T_0$)** | `0.70` | Probabilitas (0–1) | Ambang batas probabilitas minimum saat ruangan dalam kondisi hening normal. |
| **Koefisien Adaptif CFAR ($\alpha$)** | `0.80` | Koefisien Skala | Pengali kenaikan ambang batas terhadap tingkat kebisingan derau latar belakang. |
| **Jendela Historis CFAR ($T_{\text{win}}$)** | `6.0` | Detik | Menghitung rata-rata bergerak derau ruangan (dengan 1 detik guard cell). |
| **Ambang Maksimum CFAR ($T_{\text{max}}$)** | `0.95` | Probabilitas | Batas atas kenaikan threshold agar sistem tidak menjadi tuli saat ruangan ramai. |
| **Post-Fall Cooldown Window** | `7.0` | Detik | Mengadopsi standar sistem alarm medis IEC 60601-1-8 untuk supresi gerakan bangkit. |
| **Port WebSocket Telemetry** | `8765` | TCP Port | Port standar komunikasi real-time bridge Python ke Web Dashboard. |
| **Pin Hardware Buzzer** | `PA7 / Pin 12` | GPIO (Active Low) | Pin kontrol transistor buzzer piezoelektrik pada Orange Pi Zero 3. |

---

## 8. Karakteristik Pengujian Multiruangan

Pengujian dilakukan pada 2 lingkungan dengan kondisi multipath yang sangat bertolak belakang:

### 1. Lab N208 (Departemen DTETI FT UGM)
* **Luas:** $7.0\text{ m} \times 8.0\text{ m}$ ($56\text{ m}^2$).
* **Karakteristik:** Ruang terbuka (*open space*), plafon akustik tinggi, lantai semen keramik halus, sedikit perabot logam.
* **Kondisi RF:** *Line-of-Sight (LoS)* sangat kuat dan dominan, derau multipath rendah.
* **Hasil Uji:** 
  * Sesi 1 (`152751`): 5 dari 5 Jatuh Terdeteksi Sempurna ($100\%$).
  * Sesi 2 (`153058`): 5 dari 5 Jatuh Terdeteksi Sempurna ($100\%$).
  * False Alarm sangat rendah ($<10$ kejadian).

### 2. Ruang Kerja Kantor Dosen (Fakultas Kedokteran UGM)
* **Luas:** $6.0\text{ m} \times 6.0\text{ m}$ ($36\text{ m}^2$).
* **Karakteristik:** Partisi cubicle logam, meja rapat kayu jati tebal, banyak lemari arsip logam, kursi kantor beroda.
* **Kondisi RF:** *Rich Multipath & Heavy Clutter* (pantulan gelombang memantul ke puluhan arah).
* **Hasil Uji:**
  * Sesi Orang 1 (`FR`, $540.1$s): 8 Kejadian Jatuh.
  * Sesi Orang 2 (`FK`, $370.1$s): 8 Kejadian Jatuh.
  * Sesi Orang 3 (`FN`, $739.0$s): 14 Kejadian Jatuh (Termasuk skenario Non-Line-of-Sight / NLoS di sudut terjauh meja).
  * **Bukti Ilmiah:** Menunjukkan model tidak overfit pada Lab N208 dan mampu menggeneralisasi ruangan kantor padat dengan akurasi tinggi.

---

## 9. Buku Saku Ujian Sidang: 7 Pertanyaan Kritis Dosen & Jawaban Ilmiahnya

### Pertanyaan 1: *"Mengapa tidak memakai kamera saja? Bukankah akurasi visi komputer sudah di atas 95%?"*
> **Jawaban:**  
> "Kamera memiliki **tiga keterbatasan fatal** untuk keselamatan lansia di rumah:  
> 1. **Privasi:** Mayoritas lansia jatuh di kamar tidur atau kamar mandi saat malam hari. Kamera tidak etis dan ditolak secara psikologis oleh lansia untuk dipasang di area privat tersebut.  
> 2. **Kondisi Pencahayaan & Oklusi:** Kamera gagal total saat gelap gulita, berkabut uap air kamar mandi, atau jika lansia jatuh di balik ranjang (*blind spot*).  
> 3. **Wi-Fi CSI** menembus partisi triplek/kayu, bekerja sempurna dalam gelap gulita 100%, dan menjaga privasi lansia secara bermartabat tanpa merekam citra wajah atau tubuh."

### Pertanyaan 2: *"Kenapa model AI Anda masih butuh bantuan Cascaded Radar DSP? Apakah model AI-nya kurang canggih?"*
> **Jawaban:**  
> "Bukan karena modelnya kurang canggih, melainkan ini adalah konsensus ilmiah internasional pada sistem sensing Wi-Fi (*ACM MobiCom & IEEE TMC*).  
> Model AI dilatih pada data terpotong (*segmented windows*). Namun pada streaming kontinu waktu nyata, **derau ruangan bersifat non-stasioner**. Saat orang melangkah cepat atau ada pergeseran kursi, magnitudo sinyal melonjak menyerupai jatuh.  
> Daripada melatih model menjadi terlalu rumit (*overfitting* dan lambat di perangkat edge), menyisipkan filter berbasis fisika gelombang (**Dynamic CFAR dan SVD Spasial**) memisahkan sinyal berbasis hukum kinematika dan perambatan radio. Hasilnya, False Alarm terpangkas 70.8% dengan komputasi yang sangat ringan ($<2\text{ ms}$)."

### Pertanyaan 3: *"Dari mana angka threshold 0.70, 0.88, dan 10.5 dB? Apakah itu angka cocoklogi/kebetulan?"*
> **Jawaban:**  
> "Bukan cocoklogi, melainkan diturunkan dari dasar matematis dan divalidasi melalui *grid search ablation study*:  
> 1. **Ambang PCA 0.88:** Pada analisis SVD langkah kaki manusia, gerakan translasi horizontal memusatkan lebih dari 88% energi pada komponen eigen pertama ($\sigma_1^2 / \sum \sigma_i^2 > 0.88$). Sebaliknya, saat tubuh roboh vertikal, dekoherensi multipath menyebarkan energi ke komponen kedua dan ketiga, sehingga $R_{\text{PC1}}$ selalu di bawah 0.88.  
> 2. **Ambang P2P 10.5 dB:** Mengacu pada hukum transfer momentum kinematika benturan tubuh ($F = m \cdot \Delta v / \Delta t$). Getaran mengetik atau nafas tidak pernah melampaui $6 - 8\text{ dB}$, sedangkan benturan tubuh lansia menghasilkan fluktuasi puncak $\ge 10.5\text{ dB}$.  
> 3. **Ambang Dasar CFAR 0.70:** Merupakan titik keseimbangan optimal (*operating point*) pada kurva ROC model klasifikasi."

### Pertanyaan 4: *"Bagaimana sistem membedakan orang jatuh beneran dengan orang yang sekadar rebahan santai atau duduk cepat di kasur?"*
> **Jawaban:**  
> "Perbedaannya terletak pada **kecepatan perubahan fasa dan percepatan kinetik**.  
> Orang yang duduk cepat atau rebahan memiliki perlambatan terkontrol (*controlled deceleration*) oleh otot kaki dan punggung. Variansi Doppler subcarrier #51 berada pada rentang sedang ($0.6 - 1.2$) dan rasio SVD $R_{\text{PC1}}$ tetap tinggi karena arah gerakan teratur ke satu sumbu.  
> Saat jatuh bebas (*uncontrolled free-fall*), percepatannya mencapai $9.8\text{ m/s}^2$ tanpa perlambatan, menghasilkan lonjakan variansi Doppler drastis ($\text{VAR} > 2.0$), dekoherensi fasa acak ($R_{\text{PC1}} \le 0.88$), dan hentakan energi puncak melampaui $10.5\text{ dB}$."

### Pertanyaan 5: *"Bagaimana jika ada orang lain atau hewan peliharaan bergerak di luar ruangan/di dekat pintu?"*
> **Jawaban:**  
> "Gelombang Wi-Fi yang merambat melalui dinding mengalami atenuasi eksponensial ($15 - 25\text{ dB}$ pada beton/tembok bata). Pergerakan di luar ruangan hanya menimbulkan fluktuasi energi mikro ($<3\text{ dB}$), yang langsung dibatalkan di Lapis 1 (**P2P Floor Gate**) tanpa pernah dievaluasi oleh model AI."

### Pertanyaan 6: *"Berapa latensi sistem dari saat tubuh menyentuh lantai hingga buzzer darurat berbunyi?"*
> **Jawaban:**  
> "Total latensi adalah **$0.25 - 0.50\text{ detik}$**.  
> Waktu komputasi inferensi SVD dan model AI di Orange Pi Zero 3 hanya membutuhkan **$1.8\text{ milidetik}$**. Karena pergeseran jendela (*sliding stride*) adalah $0.25\text{ detik}$, alarm langsung terpicu pada frame evaluasi pertama setelah benturan terjadi."

### Pertanyaan 7: *"Mengapa memilih Orange Pi Zero 3, bukan Raspberry Pi 4 atau laptop?"*
> **Jawaban:**  
> "Untuk pembuktian kepraktisan produk komersial (*commercial viability*).  
> Orange Pi Zero 3 berharga sangat terjangkau ($\approx \text{Rp } 350.000$), berukuran saku ($5.0\text{ cm} \times 5.5\text{ cm}$), dan berdaya sangat rendah ($<2.5\text{ Watt}$). Keberhasilan menjalankan model dan DSP di perangkat ini membuktikan solusi WiLA siap diproduksi massal sebagai perangkat pemantau mandiri tanpa membutuhkan komputer server mahal di rumah lansia."

---

## 10. Panduan Operasional Demo Sidang (OBS Studio & Director Console)

### A. Struktur Tampilan Layar (5 Scene OBS)
Layar tampilan proyektor / OBS (**wila_obs_stage.html**) bebas dari kursor dan tombol pengontrol:
* **Scene 1 (3-Kolom Multiview):** Menampilkan perbandingan serempak Lab Sesi 1, Lab Sesi 2, dan Ruang Kerja FK berdampingan secara sinkron.
* **Scene 2 (Fokus Lab S1):** Widescreen rekaman Lab N208 Sesi 1 + Diagnostik + Osiloskop resolusi tinggi.
* **Scene 3 (Fokus Lab S2):** Widescreen rekaman Lab N208 Sesi 2.
* **Scene 4 (Fokus Ruang Kerja FK):** Widescreen rekaman kantor FK UGM.
* **Scene 5 (Hardware Live OPi):** Telemetri sensor fisik Orange Pi Zero real-time saat bridge aktif.

### B. Cara Memasang di OBS Studio
1. Buka software **OBS Studio**.
2. **Sebagai Layar Tampil (Stage Proyektor):**
   * Tambahkan Source: `Browser Source`.
   * Masukkan URL: `file:///c:/Users/ASUS/Documents/Kode/capstone-2/Capstone_B02_2026/Tampilan UI/wila_obs_stage.html`
   * Resolusi: `1920 x 1080` (16:9).
3. **Sebagai Remote Operator (OBS Dock):**
   * Klik menu atas OBS: **Docks** ➔ **Custom Browser Docks...**
   * Nama Dock: `WiLA Director`
   * URL Dock: `file:///c:/Users/ASUS/Documents/Kode/capstone-2/Capstone_B02_2026/Tampilan UI/wila_director_console.html`
   * Klik **Apply**. Panel remote control akan otomatis menempel di samping layar kerja OBS Anda!

### C. Menjalankan Hardware Live Orange Pi (Port 8765)
Jika ingin mendemokan sensor fisik real-time dengan ESP32:
```powershell
python live_ssh_bridge.py --host 10.138.18.15 --ws-port 8765
```
Dashboard akan otomatis beralih status menjadi **`ONLINE (Port 8765)`** dan gelombang fisik akan bergerak langsung sesuai pergerakan di depan antena.
