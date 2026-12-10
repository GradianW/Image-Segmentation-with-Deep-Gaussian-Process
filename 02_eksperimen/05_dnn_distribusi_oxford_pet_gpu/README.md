# Eksperimen 05: Uji Dataset Oxford-IIIT Pet (RGB Pixel-Wise + Sigmoid + MSE & Weighted MSE GPU)

Direktori ini berisi **2 notebook GPU (PyTorch CUDA)** untuk menguji apakah performa *pixel-wise RGB* pada model **DNN Bobot Berdistribusi Gaussian** dipengaruhi oleh tingkat kesulitan dataset medis (Kvasir-SEG) atau keterbatasan representasi fitur itu sendiri, menggunakan dataset **Oxford-IIIT Pet** ([`../../03_proyek_ta/Oxford-IIIT Pet`](../../03_proyek_ta/Oxford-IIIT%20Pet)).

---

## 📁 Daftar Notebook GPU

| No | Notebook | Fungsi Loss | Dataset Split |
|:---|:---|:---|:---|
| **01** | [`01_oxford_pet_rgb_sigmoid_mse_gpu.ipynb`](01_oxford_pet_rgb_sigmoid_mse_gpu.ipynb) | **MSE** | `Train` (`1.024` citra `512×512`) / `Test` (`256` citra `512×512`) |
| **02** | [`02_oxford_pet_rgb_sigmoid_wmse_gpu.ipynb`](02_oxford_pet_rgb_sigmoid_wmse_gpu.ipynb) | **Weighted MSE** | `Train` (`1.024` citra `512×512`) / `Test` (`256` citra `512×512`) |

---

## ⚙️ Spesifikasi Terkontrol & Diagnostik Tambahan
- **Input**: **RGB murni per piksel** ternormalisasi `[0, 1]` (**tanpa *preprocessing*** dan tanpa *subsampling*, total `268.435.456` piksel latih).
- **Arsitektur**: $3 \to 5 \to 7 \to 5 \to 1$ (`ReLU–ReLU–ReLU` + `Sigmoid`), `lr = 0.01`, `num_epochs = 2000`, *threshold* $\hat{p} = 0{,}5$, *auto-adjust* `CHUNK_SIZE` sesuai VRAM GPU.
- **Diagnostik Konvergensi Per Iterasi (Bagian 2)**:
  - **Gambar 2A**: Kurva *Loss*, Akurasi, dan `F1-FG` training.
  - **Gambar 2B**: Perubahan parameter/hyperparameter distribusi ($\|M^{(\ell)}\|_F, \|\Sigma^{(\ell)}\|_F, \|\mathbf{b}^{(\ell)}\|_F$, serta besar langkah $\|\Delta M\|_F, \|\Delta\Sigma\|_F, \|\Delta\mathbf{b}\|_F$, dan rasio relatif $\|\Delta\theta\|/\|\theta\|$) per iterasi.
  - **Gambar 2C**: Evolusi rata-rata persentil output ($\bar{P}_{2.5}, \bar{P}_{12.5}, \bar{P}_{50}, \bar{P}_{87.5}, \bar{P}_{97.5}$) keseluruhan serta per kelas (Background vs Object/Pet) pada setiap iterasi.
- **Evaluasi & Visualisasi (Bagian 3–4)**: Evaluasi *batched* GPU Monte Carlo ($S = 1000$) pada seluruh `256` citra uji `Test`, diikuti visualisasi **5 Terbaik**, **5 Median**, dan **5 Terburuk** dalam 4 kolom (*Citra Asli*, *Ground Truth Mask*, *Heatmap Sebelum Threshold*, dan *Hasil Prediksi* $\hat{p} \ge 0{,}5$).
