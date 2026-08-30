# Firmware

Folder ini berisi firmware untuk sistem pengambilan data CSI pada proyek Capstone B-02.

## Struktur

- `esp-csi-tx/` : firmware pengirim yang mengirimkan paket ESP-NOW dengan parameter radio yang disesuaikan agar cocok dengan konfigurasi penerima.
- `esp-csi-rx/` : firmware penerima yang menangkap CSI, memproses data, dan mengirimkan output ke host melalui USB-CDC.

## Tujuan umum

Firmware ini dipakai untuk menghasilkan data CSI yang konsisten dan siap diproses oleh pipeline Python di bagian preprocessing dan modeling.

Detail implementasi, perubahan arsitektur, dan penjelasan teknis masing-masing modul sudah dijelaskan di README masing-masing folder.
