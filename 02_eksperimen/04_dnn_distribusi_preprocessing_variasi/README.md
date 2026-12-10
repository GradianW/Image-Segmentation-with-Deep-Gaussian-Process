# Eksperimen 04: Variasi Preprocessing Input (CIE Lab, CLAHE, Per-Image Z-Score) pada GPU

Direktori ini berisi **6 notebook eksperimen GPU (PyTorch CUDA)** hasil persilangan **2 Loss Function** (**Weighted MSE** dan **Weighted BCE**) $\times$ **3 Preprocessing** (**CIE Lab**, **CLAHE**, dan **Per-Image Z-Score**) pada dataset lengkap **Kvasir-SEG (`Kvasir-SEG-full-1000`, 1000 citra)** dengan **Full-Batch Gradient Descent eksak pada 100% seluruh piksel latih** (*tanpa subsampling*, *tanpa resize*, dan *tanpa unique-RGB lookup*).

---

## 📁 Daftar 6 Notebook GPU

| No | Notebook | Loss Function | Preprocessing | Default `CHUNK_SIZE` | Penyimpanan |
|:---|:---|:---|:---|:---:|:---|
| **01** | [`01_wmse_cielab_gpu.ipynb`](01_wmse_cielab_gpu.ipynb) | **Weighted MSE** | **CIE Lab** (`RGB -> Lab / 255.0`) | `20_000_000` | `uint8` (~1,08 GiB) |
| **02** | [`02_wmse_clahe_gpu.ipynb`](02_wmse_clahe_gpu.ipynb) | **Weighted MSE** | **CLAHE** (`clipLimit=2.0, grid=8x8` pada kanal $L^*$) | `20_000_000` | `uint8` (~1,08 GiB) |
| **03** | [`03_wmse_zscore_gpu.ipynb`](03_wmse_zscore_gpu.ipynb) | **Weighted MSE** | **Per-Image Z-Score** (`(rgb - mean)/(std + 1e-6)`) | `15_000_000` | `float32` (~3,43 GiB) |
| **04** | [`04_wbce_cielab_gpu.ipynb`](04_wbce_cielab_gpu.ipynb) | **Weighted BCE** | **CIE Lab** (`RGB -> Lab / 255.0`) | `20_000_000` | `uint8` (~1,08 GiB) |
| **05** | [`05_wbce_clahe_gpu.ipynb`](05_wbce_clahe_gpu.ipynb) | **Weighted BCE** | **CLAHE** (`clipLimit=2.0, grid=8x8` pada kanal $L^*$) | `20_000_000` | `uint8` (~1,08 GiB) |
| **06** | [`06_wbce_zscore_gpu.ipynb`](06_wbce_zscore_gpu.ipynb) | **Weighted BCE** | **Per-Image Z-Score** (`(rgb - mean)/(std + 1e-6)`) | `15_000_000` | `float32` (~3,43 GiB) |

---

## ⚙️ Kondisi Terkontrol & Optimasi GPU
- **Dataset & Split**: 1000 citra [`../../03_proyek_ta/data/raw/Kvasir-SEG-full-1000`](../../03_proyek_ta/data/raw/Kvasir-SEG-full-1000), dibagi `seed = 67` menjadi **800 Train** ($pprox 283{,}1$ juta piksel) dan **200 Test** pada resolusi asli.
- **Arsitektur & Hyperparameter**: $3 \to 5 \to 7 \to 5 \to 1$ (`ReLU–ReLU–ReLU` + `Sigmoid`), Normal Baku (`sigma_ratio = 0.1`, `seed = 67`), `lr = 0.01`, `num_epochs = 2000`, `THRESHOLD = 0.5`.
- **Manual Analytical Backprop di GPU (`torch.no_grad`)**:
  - Bobot & akumulator gradien dijaga presisi `float64`; operasi *chunk* GPU berjalan pada `float32` (default cepat untuk T4/L4/RTX, atau `float64` penuh via `USE_FLOAT64_GPU = True`).
  - Untuk **Weighted BCE**, *loss* dihitung secara stabil langsung dari logit $H_i^{(4)}$ melalui `softplus(H4_c) - Y_c * H4_c` untuk mencegah overflow/NaN pada `float32`.
- **Inferensi *Batched* GPU ($S = 1000$ untuk 200 Citra Uji)**: Evaluasi *direct pixel-by-pixel* (tanpa *resize* & tanpa *lookup*) dengan *batch* sampel $Z$ adaptif agar cepat di GPU T4 sambil tetap membatasi pemakaian VRAM `< 0,7 GB`.
- **Output Artefak Terpisah**: Setiap notebook menyimpan `trained_params_kvasir1000_allpx_sigmoid_{EXP_KEY}.npz` dan `figures/{EXP_KEY}_fig*.png`.
