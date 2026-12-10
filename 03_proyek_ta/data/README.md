# Dataset Tugas Akhir (Image Segmentation)

Direktori ini digunakan untuk menyimpan seluruh dataset yang digunakan dalam implementasi dan eksperimen Tugas Akhir.

---

## 📁 Struktur Folder

```
03_proyek_ta/data/
├── raw/                               # Data mentah asli (tidak diubah-ubah)
│   ├── sessile-main-Kvasir-SEG/       # [Dataset Lama] Subset polip sessile (196 citra + mask)
│   │   ├── images/                    # 196 citra polip (.jpg)
│   │   └── masks/                     # 196 ground truth mask (.jpg)
│   └── Kvasir-SEG-full-1000/          # [Dataset Baru] Kvasir-SEG lengkap (1000 citra + mask)
│       ├── images/                    # 1000 citra polip (.jpg)
│       ├── masks/                     # 1000 ground truth mask (.jpg)
│       └── kavsir_bboxes.json         # Anotasi bounding box bawaan Kvasir-SEG
├── processed/                         # Data hasil prapemrosesan / siap latih
│   ├── train/                         # (Opsional) Data split pelatihan
│   ├── val/                           # (Opsional) Data split validasi
│   └── test/                          # (Opsional) Data split pengujian
└── README.md
```

---

## 📌 Deskripsi Dataset

### 1. `sessile-main-Kvasir-SEG/` *(Dataset Lama — 196 Citra)*
* **Kategori**: Subset polip kolorektal jenis *sessile* (datar/menempel di dinding usus).
* **Jumlah Sampel**: **196** pasang citra dan *ground truth mask*.
* **Format**: `.jpg` (citra RGB dan *binary mask*).
* **Penggunaan**: Dataset awal yang dipakai pada Eksperimen 02 (`02_eksperimen/02_dnn_distribusi_pixel_rgb/`).

### 2. `Kvasir-SEG-full-1000/` *(Dataset Baru — 1000 Citra)*
* **Kategori**: Dataset lengkap *Kvasir-SEG* untuk segmentasi polip gastrointestinal.
* **Jumlah Sampel**: **1000** pasang citra dan *ground truth mask* (dilengkapi `kavsir_bboxes.json`).
* **Format**: `.jpg` (citra RGB dan *binary mask*).
* **Penggunaan**: Dataset utama yang dipakai pada Eksperimen 03 (`02_eksperimen/03_dnn_distribusi_sigmoid_loss_variasi/`).

---

## 💡 Konvensi Pengerjaan
1. **Jangan mengubah data di `raw/` secara manual**: Biarkan data mentah tetap orisinal.
2. **Pemisahan Dataset Lama vs Baru**: Eksperimen yang memakai data baru wajib merujuk ke `data/raw/Kvasir-SEG-full-1000/`, sedangkan `data/raw/sessile-main-Kvasir-SEG/` tetap dipertahankan terpisah agar eksperimen sebelumnya tetap *reproducible*.
3. **Git Status**: Folder `raw/` dan `processed/` sudah otomatis diabaikan oleh `.gitignore` agar repositori tidak membengkak karena file gambar berukuran besar.
