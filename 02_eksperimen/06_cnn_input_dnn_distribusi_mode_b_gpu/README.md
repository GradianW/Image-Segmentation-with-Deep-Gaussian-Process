# Eksperimen 06: Hybrid CNN Input Representation + Gaussian-Weight DNN (Mode B: End-to-End, GPU)

Direktori ini berisi **2 notebook GPU (PyTorch CUDA)** yang mengimplementasikan pendekatan **Dokumen 03 (Mode B: *End-to-End Training*)**: **CNN 3 lapis ($3\times 3$)** mengekstrak `C_FEAT = 16` fitur spasial per piksel untuk diumpankan ke **DNN Bobot Berdistribusi Gaussian** ($16 \to 16 \to 8 \to 1$) menggunakan *loss* **Weighted MSE** dan **Full-Batch Gradient Descent murni** pada 2 dataset.

---

## 📁 Daftar Notebook GPU

| No | Notebook | Dataset | Split |
|:---|:---|:---|:---|
| **01** | [`01_oxford_pet_cnn_dnn_mode_b_wmse_gpu.ipynb`](01_oxford_pet_cnn_dnn_mode_b_wmse_gpu.ipynb) | **Oxford-IIIT Pet** ([`../../03_proyek_ta/Oxford-IIIT Pet`](../../03_proyek_ta/Oxford-IIIT%20Pet)) | `Train` (`1.024` citra `512×512`) / `Test` (`256` citra `512×512`) |
| **02** | [`02_kvasir_cnn_dnn_mode_b_wmse_gpu.ipynb`](02_kvasir_cnn_dnn_mode_b_wmse_gpu.ipynb) | **Kvasir-SEG-full-1000** ([`../../03_proyek_ta/data/raw/Kvasir-SEG-full-1000`](../../03_proyek_ta/data/raw/Kvasir-SEG-full-1000)) | `Train` (`800` citra) / `Test` (`200` citra), `seed = 67`, resolusi asli tanpa *resize* |

---

## ⚙️ Spesifikasi Terkontrol & Diagnostik
- **Arsitektur Mode B**:
  - **CNN Front-End (`from scratch`)**: 3 lapis `Conv2D 3×3` (`padding=1`, `stride=1`, `ReLU`) menghasilkan **`C = 16`** kanal fitur per piksel ($F^{(1..3)}, b_c^{(1..3)}$ deterministik).
  - **Gaussian-Weight DNN Head**: `16 -> 16 -> 8 -> 1` (`ReLU–ReLU–ReLU` + `Sigmoid`), dengan $W^{(\ell)} = M^{(\ell)} + \Sigma^{(\ell)} \odot Z^{(\ell)}$ disampel 1 kali per epoch.
- **Inisialisasi (`seed = 67`)**: He Initialization untuk `F1..F3` & `M1..M3`, Xavier Initialization untuk `M4`, serta $\Sigma^{(1..4)} = 0{,}05$.
- **Pelatihan & Backprop**: **Full-Batch Gradient Descent eksak** (`lr = 0.05`, `num_epochs = 1000`, tanpa *clipping*, tanpa Adam), menggunakan ***backpropagation* analitik manual** di dalam `torch.no_grad()`.
- **Integrasi Google Drive & *Auto-Resume* Colab**: Di Google Colab, notebook otomatis *mount* Google Drive ke `/content/drive/MyDrive/TA_Exp06_CNN_DNN_ModeB/<EXP_KEY>`, menyimpan *checkpoint* atomik setiap `10` epoch atau `5` menit (lengkap dengan cadangan `.pt`, log `.csv`, grafik `.png`, dan parameter final `.npz`). Jika *runtime* Colab terputus, cukup *reconnect* dan jalankan ulang (**Run All**) — training otomatis dilanjutkan dari epoch terakhir yang tersimpan.
- **Diagnostik Per Iterasi (Bagian 2)**:
  - **Gambar 2A**: Kurva *Weighted MSE*, Akurasi, dan `F1-FG` training.
  - **Gambar 2B**: Perkembangan norma parameter CNN & DNN, besar langkah update ($\|\Delta F\|_F, \|\Delta b_c\|_F, \|\Delta M\|_F, \|\Delta\Sigma\|_F, \|\Delta\mathbf{b}\|_F$, rasio relatif $\|\Delta\theta\|/\|\theta\|$), serta rata-rata lebar Gaussian $\text{Mean}(|\Sigma^{(\ell)}|)$.
  - **Gambar 2C**: Evolusi rata-rata persentil ($P_{2.5}, P_{12.5}, P_{50}, P_{87.5}, P_{97.5}$), batas atas/bawah, lebar pita 95%, dan **perubahan batas atas & bawah persentil per iterasi** ($P^{(t)} - P^{(t-1)}$).
- **Evaluasi & Visualisasi (Bagian 3–4)**: Evaluasi *batched* GPU Monte Carlo ($S = 1000$, $\hat{p} = 0{,}5$) pada seluruh citra uji, **5 Terbaik / 5 Median / 5 Terburuk** (4 kolom), **16 Feature Map CNN (`Gambar 4B`)** pada citra uji median, serta analisis persentil *from scratch* pada 10 piksel sampel (`Gambar 5`).
