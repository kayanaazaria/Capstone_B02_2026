# ESP CSI RX

Modul ini merupakan bentuk perombakan arsitektur besar-besaran dari contoh bawaan `csi_recv` ESP-IDF. Kode telah dioptimalkan dengan multithreading FreeRTOS untuk menangani throughput data berkecepatan tinggi melalui antarmuka Native USB-CDC mikrokontroler menuju Orange Pi (Edge Device).

## Daftar Modifikasi Utama dan Dampaknya:

- Decoupling Callback Wi-Fi Menggunakan FreeRTOS Queue
    - Modifikasi: Menghapus fungsi cetak langsung (`ets_printf`) dari dalam rutin interupsi `wifi_csi_rx_cb`. Menambahkan antrean memori (`s_csi_queue`) berkapasitas 512 struktur `csi_packet_t`.
    - Dampak: Membebaskan thread utama Wi-Fi dari operasi I/O serial yang lambat. Mampu menyerap burst data dari pemancar pada frekuensi 100Hz tanpa memblokir sistem (zero blocking), yang pada akhirnya mengeleminasi insiden packet drop (sequence gaps mendekati 0%).
- Optimalisasi Output Native USB-CDC
    - Modifikasi: Membangun `uart_logger_task` terpisah yang merangkai string menggunakan `snprintf` ke dalam buffer RAM 4KB, mencetaknya sekaligus via `printf`, dan memaksanya keluar ke port USB dengan `fflush(stdout)`.
    - Dampak: Menggantikan transmisi serial karakter-demi-karakter bawaan ROM yang lambat dengan transmisi chunking Virtual File System (VFS). Ini membuka potensi penuh throughput Native USB-CDC sehingga mampu mengimbangi kecepatan skrip multi-utas `csi_logger_headless.py`.
- Sinkronisasi Parameter Radio & Filter MAC
    - Modifikasi: Menyamakan nilai Channel (13), PHY Mode (HT20), serta menambahkan filter ketat alamat MAC pemancar (`1a:00:00:00:00:03`). Menambahkan aturan eksplisit `.acquire_csi_ht40 = false` pada konfigurasi khusus C6.
    - Dampak: Memastikan penerima beroperasi pada pita yang sama secara presisi, memaksa konversi matriks CSI ke resolusi 64-subcarrier murni, dan langsung membuang paket asing di level perangkat keras.
- Implementasi Keamanan Memori (Buffer Clamping)
    - Modifikasi: Menerapkan konstanta `CSI_BUF_MAX_LEN` 256 untuk membatasi proses `memcpy` muatan data array ke dalam struct.
    - Dampak: Mengamankan tumpukan memori (stack) dari korupsi data atau insiden kernel panic apabila terjadi lonjakan anomali ukuran muatan frame nirkabel.