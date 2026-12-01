# Dataset Tugas Akhir (Image Segmentation)

Direktori ini digunakan untuk menyimpan seluruh dataset yang digunakan dalam implementasi dan eksperimen Tugas Akhir.

---

## 📁 Struktur Folder

```
03_proyek_ta/data/
├── raw/                               # Data mentah asli (tidak diubah-ubah)
│   └── sessile-main-Kvasir-SEG/       # Dataset Kvasir-SEG (Sessile Polyps)
│       ├── images/                    # 196 citra polip (.jpg)
│       └── masks/                     # 196 ground truth mask (.jpg)
├── processed/                         # Data hasil prapemrosesan / siap latih
│   ├── train/                         # (Opsional) Data split pelatihan
│   ├── val/                           # (Opsional) Data split validasi
│   └── test/                          # (Opsional) Data split pengujian
└── README.md
```

---

## 📌 Deskripsi Dataset

### 1. Kvasir-SEG (Sessile Main)
* **Kategori**: Polip kolorektal jenis sessile (datar/menempel di dinding usus, lebih menantang untuk dideteksi).
* **Jumlah Sampel**: 196 pasang citra dan ground truth mask.
* **Format**: `.jpg` (RGB image dan binary mask).
* **Penggunaan**: Dataset evaluasi/benchmark segmentasi semantik polip menggunakan Deep Gaussian Process.

---

## 💡 Konvensi Pengerjaan
1. **Jangan mengubah data di `raw/` secara manual**: Biarkan data mentah tetap orisinal.
2. **Preprocessing**: Jika melakukan augmentasi, resizing (misal $256 \times 256$ atau $512 \times 512$), atau normalisasi, simpan hasilnya ke dalam folder `processed/`.
3. **Git Status**: Folder `raw/` dan `processed/` sudah otomatis diabaikan oleh `.gitignore` agar repositori tidak membengkak karena file gambar berukuran besar.
