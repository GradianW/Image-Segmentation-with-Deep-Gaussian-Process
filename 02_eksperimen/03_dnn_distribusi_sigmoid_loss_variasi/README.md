# Eksperimen 03: Variasi *Loss Function* pada DNN Bobot Berdistribusi (1 Output + Sigmoid + Threshold)

Direktori ini berisi **4 notebook eksperimen terkontrol** untuk membandingkan fungsi kerugian (**MSE**, **Weighted MSE**, **BCE**, dan **Weighted BCE**) menggunakan arsitektur baru: **1 neuron output + aktivasi Sigmoid + *threshold***, pada dataset lengkap **Kvasir-SEG (`Kvasir-SEG-full-1000`, 1000 citra)** dengan **Full-Batch Gradient Descent eksak pada 100% seluruh piksel latih** (*tanpa subsampling*, *tanpa resize*, dan *tanpa unique-RGB lookup*).

---

## 📁 Daftar Notebook Variasi

| No | Notebook | Fungsi Loss | Gradien Output Layer $\frac{\partial \mathcal{L}}{\partial H_i^{(4)}}$ |
|:---|:---|:---|:---|
| **01** | [`01_pixel_rgb_sigmoid_mse.ipynb`](01_pixel_rgb_sigmoid_mse.ipynb) | **MSE** | $\frac{1}{N}(\hat{p}_i - y_i)\,\hat{p}_i(1 - \hat{p}_i)$ |
| **02** | [`02_pixel_rgb_sigmoid_weighted_mse.ipynb`](02_pixel_rgb_sigmoid_weighted_mse.ipynb) | **Weighted MSE** (CPU NumPy) | $\frac{1}{N}\, w_i (\hat{p}_i - y_i)\,\hat{p}_i(1 - \hat{p}_i)$ |
| **02-GPU** | [`02_pixel_rgb_sigmoid_weighted_mse_gpu.ipynb`](02_pixel_rgb_sigmoid_weighted_mse_gpu.ipynb) | **Weighted MSE** (GPU PyTorch CUDA) | $\frac{1}{N}\, w_i (\hat{p}_i - y_i)\,\hat{p}_i(1 - \hat{p}_i)$ |
| **03** | [`03_pixel_rgb_sigmoid_bce.ipynb`](03_pixel_rgb_sigmoid_bce.ipynb) | **Binary Cross-Entropy (BCE)** | $\frac{1}{N}(\hat{p}_i - y_i)$ |
| **04** | [`04_pixel_rgb_sigmoid_weighted_bce.ipynb`](04_pixel_rgb_sigmoid_weighted_bce.ipynb) | **Weighted BCE** | $\frac{1}{N}\, w_i (\hat{p}_i - y_i)$ |

---

## ⚙️ Kondisi Terkontrol yang Identik di Keempat Notebook
- **Dataset & Split**: 1000 citra **Kvasir-SEG Lengkap** ([`../../03_proyek_ta/data/raw/Kvasir-SEG-full-1000`](../../03_proyek_ta/data/raw/Kvasir-SEG-full-1000)), terpisah dari dataset lama `sessile-main-Kvasir-SEG` (196 citra). Dibagi dengan `seed = 67` menjadi **800 Train** dan **200 Test** pada resolusi asli.
- **Pelatihan (*Full-Batch* 100% Seluruh Piksel Latih)**:
  - Memuat seluruh **$283{.}147{.}901$ piksel** dari 800 citra latih ke array `uint8` (`~1.08 GB` RAM) tanpa *subsampling*.
  - Menggunakan **akumulasi gradien *full-batch* eksak** per *chunk* `2.000.000` piksel: $Z^{(\ell)}$ disampel **1 kali per epoch**, gradien dijumlahkan di seluruh $283{,}1$ juta piksel, dan parameter diperbarui **1 kali per epoch** (ekuivalen secara matematis dengan *full-batch* monolitik, namun puncak RAM hanya $\sim 1{,}8\text{ GB}$ alih-alih $\sim 156\text{ GiB}$).
- **Bobot Kelas (*Inverse-Frequency Normalized*)**: $w_{\text{neg}} = \frac{N}{2 n_{\text{neg}}}$ dan $w_{\text{pos}} = \frac{N}{2 n_{\text{pos}}}$ dihitung eksak dari seluruh $283{.}147{.}901$ piksel latih (aktif pada `Weighted MSE` dan `Weighted BCE`).
- **Arsitektur & Hyperparameter**: $3 \to 5 \to 7 \to 5 \to 1$ (`ReLU–ReLU–ReLU` + `Sigmoid`), inisialisasi Normal Baku (`sigma_ratio = 0.1`, `seed = 67`), `lr = 0.01`, `num_epochs = 2000`, `THRESHOLD = 0.5`.
- **File Parameter Tersimpan**: `trained_params_kvasir1000_allpx_sigmoid_{mse,wmse,bce,wbce}.npz`.
- **Inferensi Monte Carlo (*Direct Pixel-by-Pixel*, $S = 1000$ untuk Seluruh 200 Citra Uji)**:
  - Evaluasi langsung seluruh **200 citra uji** resolusi penuh dengan **$S = 1000$ sampel** $Z^{(\ell)} \sim \mathcal{N}(0, 1)$, dilengkapi **Tabel Sensitivitas Threshold** ($\tau \in \{0{,}05, \dots, 0{,}70\}$).
  - Visualisasi **15 citra uji representatif** (5 terbaik, 5 menengah/median, 5 terburuk) dalam **3 figur perbandingan @ 5 citra** + **1 galeri khusus *Heatmap* Nilai Output Sebelum Threshold ($3 \times 5$)** (`{key}_fig4b_heatmap_15_output_pre_threshold.png`), ditambah analisis persentil *from scratch* pada 10 piksel sampel ($S = 1000$).
