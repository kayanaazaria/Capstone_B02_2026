# Panduan Penyiapan Aset Video & Operasional Dashboard ASTURO
**Proyek:** Capstone Fall Detection DTETI FT UGM 2026 — Tim B-02  
**Dashboard:** `Tampilan UI/asturo_stage_obs.html`

Dokumen ini menjelaskan struktur penempatan file video kamera nyata, metode pemotongan (*trimming*) per detik agar sinkron dengan sinyal Wi-Fi CSI, serta opsi pengoperasian Live Stream secara offline (tanpa board Orange Pi).

---

## 1. Mengapa File Video Tidak Di-commit ke GitHub?
1. **Batasan Ukuran File GitHub:** File rekaman kamera nyata dan rekaman layar memiliki ukuran gabungan lebih dari 3 GB, melebihi batas maksimal 100 MB per file di GitHub.
2. **Dashboard Tetap Berfungsi Tanpa Video:** Dashboard `asturo_stage_obs.html` telah dirancang secara *fault-tolerant*. Seluruh visualisasi sinyal Wi-Fi CSI (5 channel dominan), kurva probabilitas ML, penghitung variansi, dan deteksi alarm jatuh tetap berjalan 100% normal meskipun video kamera tidak ada.
3. Jika video ditempatkan sesuai panduan di bawah ini, video kamera orang nyata akan otomatis muncul dan sinkron detik-per-detik dengan lonjakan gelombang CSI.

---

## 2. Struktur Folder & Penempatan File Video

Setiap ruangan memiliki foldernya masing-masing di dalam direktori `Tampilan UI/`. Letakkan file video hasil pemotongan dengan nama persis **`video_kamera_nyata.mp4`** pada folder terkait:

```text
Capstone_B02_2026/
└── Tampilan UI/
    ├── asturo_stage_obs.html          <- Dashboard Web Utama
    ├── START_LIVE_ASTURO.bat          <- Launcher One-Click (Hardware OPi)
    ├── START_SIMULASI_OFFLINE.bat     <- Launcher One-Click (Simulasi Tanpa OPi)
    │
    ├── Lab N208 - Rekaman 1 (152751)/
    │   ├── csi_live_norm_20261024_152751.csv
    │   ├── csi_room_sample.json
    │   ├── timestamp_jatuh_saja.csv
    │   └── video_kamera_nyata.mp4     <- [TARUH DI SINI]
    │
    ├── Lab N208 - Rekaman 2 (153058)/
    │   ├── csi_live_20261024_153058.csv
    │   ├── csi_room_sample.json
    │   ├── timestamp_jatuh_saja.csv
    │   └── video_kamera_nyata.mp4     <- [TARUH DI SINI]
    │
    ├── Ruang Kerja - Orang 1/
    │   ├── csi_room_sample.json
    │   ├── timestamp_jatuh_saja.csv
    │   └── video_kamera_nyata.mp4     <- [TARUH DI SINI]
    │
    ├── Ruang Kerja - Orang 2/
    │   ├── csi_room_sample.json
    │   ├── timestamp_jatuh_saja.csv
    │   └── video_kamera_nyata.mp4     <- [TARUH DI SINI]
    │
    └── Ruang Kerja - Orang 3/
        ├── csi_room_sample.json
        ├── timestamp_jatuh_saja.csv
        └── video_kamera_nyata.mp4     <- [TARUH DI SINI]
```

---

## 3. Spesifikasi Trimming & Timestamp Sinkronisasi Detik-per-Detik

Untuk menghasilkan video yang pas dan sinkron dengan permulaan data CSI (detik `00:00`), video sumber mentah (*raw screen/camera recording*) dipotong menggunakan rentang waktu berikut:

| # | Nama Ruangan / Folder | File Sumber Asli | Waktu Mulai (`t_start`) | Waktu Selesai (`t_end`) | Durasi Akhir | Kejadian Jatuh |
|---|---|---|:---:|:---:|:---:|---|
| **1** | `Lab N208 - Rekaman 1 (152751)` | `Screen Recording 2026-10-24 153006.mp4` | **10.80 detik** | **141.10 detik** | 02:10 (130.3s) | 5 kali jatuh (#1 00:16, #2 00:40, #3 01:07, #4 01:28, #5 01:59) |
| **2** | `Lab N208 - Rekaman 2 (153058)` | `Screen Recording 2026-10-24 153307.mp4` | **5.95 detik** | **131.50 detik** | 02:05 (125.5s) | 5 kali jatuh (#1 00:13, #2 00:40, #3 01:08, #4 01:21, #5 01:54) |
| **3** | `Ruang Kerja - Orang 1` | `Screen Recording 2026-10-26 173311.mp4` | **2.95 detik** | **543.10 detik** | 09:00 (540.1s) | 6 kali jatuh |
| **4** | `Ruang Kerja - Orang 2` | `Screen Recording 2026-10-26 174056.mp4` | **5.95 detik** | **376.00 detik** | 06:10 (370.0s) | 5 kali jatuh |
| **5** | `Ruang Kerja - Orang 3` | `Screen Recording 2026-10-26 175727.mp4` | **2.55 detik** | **741.50 detik** | 12:18 (738.9s) | 5 kali jatuh |

---

## 4. Cara Melakukan Trimming Video

### Metode A: Menggunakan FFmpeg (Direkomendasikan & Otomatis)
Buka terminal PowerShell di folder root project dan jalankan perintah `ffmpeg` berikut:

```bash
# 1. Lab N208 - Rekaman 1
ffmpeg -ss 10.80 -to 141.10 -i "Tampilan UI/Lab N208 - Rekaman 1 (152751)/Screen Recording 2026-10-24 153006.mp4" -c:v libx264 -crf 22 -preset fast -c:a aac "Tampilan UI/Lab N208 - Rekaman 1 (152751)/video_kamera_nyata.mp4"

# 2. Lab N208 - Rekaman 2
ffmpeg -ss 5.95 -to 131.50 -i "Tampilan UI/Lab N208 - Rekaman 2 (153058)/Screen Recording 2026-10-24 153307.mp4" -c:v libx264 -crf 22 -preset fast -c:a aac "Tampilan UI/Lab N208 - Rekaman 2 (153058)/video_kamera_nyata.mp4"

# 3. Ruang Kerja - Orang 1
ffmpeg -ss 2.95 -to 543.10 -i "Tampilan UI/Ruang Kerja - Orang 1/Screen Recording 2026-10-26 173311.mp4" -c:v libx264 -crf 22 -preset fast -c:a aac "Tampilan UI/Ruang Kerja - Orang 1/video_kamera_nyata.mp4"

# 4. Ruang Kerja - Orang 2
ffmpeg -ss 5.95 -to 376.00 -i "Tampilan UI/Ruang Kerja - Orang 2/Screen Recording 2026-10-26 174056.mp4" -c:v libx264 -crf 22 -preset fast -c:a aac "Tampilan UI/Ruang Kerja - Orang 2/video_kamera_nyata.mp4"

# 5. Ruang Kerja - Orang 3
ffmpeg -ss 2.55 -to 741.50 -i "Tampilan UI/Ruang Kerja - Orang 3/Screen Recording 2026-10-26 175727.mp4" -c:v libx264 -crf 22 -preset fast -c:a aac "Tampilan UI/Ruang Kerja - Orang 3/video_kamera_nyata.mp4"
```

### Metode B: Menggunakan Aplikasi Editor Video (CapCut / Premiere / Clipchamp Windows)
Jika menggunakan aplikasi editor video GUI:
1. Impor video rekaman asli.
2. Geser playhead ke **Waktu Mulai (`t_start`)** dari tabel di atas dan potong bagian awal (hapus bagian sebelum `t_start`).
3. Geser ke **Waktu Selesai (`t_end`)** dan potong bagian akhir.
4. Ekspor video dengan format **MP4 (H.264), 30 FPS, resolusi 720p atau 1080p**.
5. Beri nama file **`video_kamera_nyata.mp4`** dan letakkan di folder ruangan yang bersangkutan.

---

## 5. Menjalankan Dashboard Live Tanpa Orange Pi (Simulasi Offline)

Jika Anda ingin mendemonstrasikan atau menguji sistem live tanpa menghubungkan board Orange Pi fisik:

### Cara 1: Menggunakan Launcher Satu-Klik (Windows)
Cukup klik dua kali file:
```cmd
START_SIMULASI_OFFLINE.bat
```
File ini akan:
1. Menjalankan server bridge lokal dalam mode simulasi streaming paket CSI real-time (30 Hz).
2. Membuka dashboard `asturo_stage_obs.html` secara otomatis di browser default Anda.
3. Menyiarkan sinyal CSI yang berosilasi dinamis dan memicu simulasi alarm jatuh saat gelombang melonjak.

### Cara 2: Tombol Cepat di Browser
1. Buka `Tampilan UI/asturo_stage_obs.html` di browser.
2. Klik tombol **🔴 LIVE STREAM OPi (REAL-TIME)** di panel kiri.
3. Klik tombol kuning **💻 SIMULASI (BEBAS OPi)** di panel atas.
4. Sistem akan langsung memutar streaming simulasi secara mandiri.
