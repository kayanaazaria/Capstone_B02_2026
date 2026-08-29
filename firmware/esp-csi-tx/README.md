# ESP CSI TX

Modul ini merupakan hasil modifikasi dari contoh bawaan `csi_send` ESP-IDF. Kode telah disesuaikan secara khusus untuk proyek Capstone B-02 guna mengirimkan paket ESP-NOW bervolume tinggi (100Hz) dengan parameter radio yang selaras dengan arsitektur ekstraksi matriks 64-subcarrier.

## Daftar Modifikasi Utama dan Dampaknya:

- **Penyesuaian Lebar Bandwidth ke 20 MHz (WIFI_BW20 / HT20)**
    - Modifikasi: Mengubah makro konfigurasi `CONFIG_WIFI_2G_BANDWIDTHS` dan `CONFIG_ESP_NOW_PHYMODE` dari standar HT40 menjadi bandwidth 20 MHz.
    - Dampak: Menyusutkan jumlah subcarrier aktif dari 128 menjadi 64. Hal ini sangat krusial agar keluaran matriks `CSI_DATA` berjumlah tepat 128 elemen integer (64 pasang I/Q), sehingga selaras dengan parameter `N_SC` = 64 pada skrip logger Python dan menghindari shape mismatch pada arsitektur model 1D-CNN.
- Pemindahan Frekuensi ke Channel 13
    - Modifikasi: Mengubah `CONFIG_LESS_INTERFERENCE_CHANNEL` dari 11 menjadi 13.
    - Dampak: Memindahkan pita transmisi (2472 MHz) untuk menjauhi kepadatan lalu lintas Wi-Fi konvensional. Hal ini menghasilkan nilai RSSI yang lebih stabil, meminimalkan fluktuasi noise_floor, dan secara signifikan menurunkan tingkat kehilangan paket (sequence gaps).
- Spesifikasi Alamat MAC Tujuan
    - Modifikasi: Mengubah oktet terakhir `CONFIG_CSI_SEND_MAC` menjadi `1a:00:00:00:00:03`.
    - Dampak: Menciptakan identitas paket yang spesifik sehingga perangkat receiver dapat melakukan whitelisting paket secara efisien dan membuang paket ESP-NOW acak dari perangkat lain di sekitarnya.
- Pembaruan Makro ESP-IDF v5.x+
    - Modifikasi: Memperbarui makro `WIFI_BW_HT20` menjadi `WIFI_BW20` pada blok inisialisasi Wi-Fi.
    - Dampak: Memastikan kompatibilitas kompilasi (menghindari build fail atau deprecation warning) untuk mikrokontroler generasi terbaru seperti seri ESP32-C6.