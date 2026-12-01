# Eksperimen 02: Representasi Input *Pixel-Wise* RGB (*Copula Paper Approach*) pada DNN Bobot Berdistribusi

Eksperimen ini menguji penerapan pendekatan *input representation* dari paper [`copula_classification.pdf`](../../04_dokumen_ta/referensi_paper/copula_classification.pdf) (*Salinas-Gutiérrez dkk.*) ke model **DNN dengan Bobot Berdistribusi Gaussian** dari Bimbingan #10–#12 pada dataset **Kvasir-SEG** ([`sessile-main-Kvasir-SEG`](../../03_proyek_ta/data/raw/sessile-main-Kvasir-SEG)) dengan skenario **lintas-gambar (*cross-image split*)**.

---

## 📁 Isi Direktori
- [`02_dnn_distribusi_pixel_rgb.ipynb`](02_dnn_distribusi_pixel_rgb.ipynb) — Notebook utama (terlaksana lengkap dengan seluruh keluaran, tabel, dan grafik tertanam).
- [`trained_params_pixel_rgb.npz`](trained_params_pixel_rgb.npz) — Parameter terlatih ($M^{(\\ell)*}, \\Sigma^{(\\ell)*}, \\mathbf{b}^{(\\ell)*}$ untuk $\\ell=1..4$), daftar *split* citra, dan riwayat *loss*/akurasi.
- [`figures/`](figures/) — 5 grafik hasil eksperimen:
  - [`fig1_eda_kvasir_rgb.png`](figures/fig1_eda_kvasir_rgb.png)
  - [`fig2_training_mse_curve.png`](figures/fig2_training_mse_curve.png)
  - [`fig3_test_metrics_per_image.png`](figures/fig3_test_metrics_per_image.png)
  - [`fig4_segmentation_and_uncertainty.png`](figures/fig4_segmentation_and_uncertainty.png)
  - [`fig5_pixel_mc1000_percentiles.png`](figures/fig5_pixel_mc1000_percentiles.png)

---

## ⚙️ Ringkasan Desain Eksperimen
| Komponen | Spesifikasi |
|---|---|
| **Representasi Input** | *Pixel-wise* RGB ternormalisasi $(r, g, b) \\in [0, 1]^3$ (tanpa koordinat spasial dan tanpa fitur tekstur) |
| **Dataset & Split** | Kvasir-SEG ($196$ citra): **156 Train** ($80\\%$) vs **40 Test** ($20\\%$), `seed = 67` |
| **Sampling Training** | *Balanced pixel sampling*: $N_{\\text{train}} = 20{.}000$ piksel ($10{.}000$ Background + $10{.}000$ Object) |
| **Arsitektur DNN** | $3 \\to 5 \\to 7 \\to 5 \\to 2$ (`ReLU–ReLU–ReLU` + `Linear`) dengan *reparameterization trick* $W^{(\\ell)} = M^{(\\ell)} + \\Sigma^{(\\ell)} \\odot Z^{(\\ell)}$ |
| **Target & Loss** | 2 Output *One-Hot* (Background $[1, 0]$, Object $[0, 1]$), **MSE Loss**, $\\eta = 0{,}01$, $2000$ iterasi |
| **Inferensi MC** | *Streaming Monte Carlo* ($S = 100$ pada 40 citra uji; $S = 1000$ pada 5 citra representatif & 10 piksel sampel) via *exact unique-RGB lookup* |

---

## 📊 Hasil Utama Terverifikasi

### 1. Pelatihan ($N = 20{.}000$ piksel, 2000 iterasi)
- **MSE Loss**: turun dari **$5{,}385806$** menjadi **$0{,}192504$** (di bawah *baseline* trivial $[0{,}5, 0{,}5]$ sebesar $0{,}250000$).
- **Akurasi Training**: naik dari **$50{,}00\\%$** menjadi **$71{,}19\\%$** (waktu latih: **$48{,}98\\text{ s}$**).

### 2. Evaluasi Lintas-Gambar pada 40 Citra Uji ($S = 100$)
| Metrik | Minimum | Median | Mean | Maximum | Std. deviation |
|---|---:|---:|---:|---:|---:|
| **TC-BG (IoU BG)** | 0.2468 | 0.5696 | **0.5802** | 0.9564 | 0.1661 |
| **TC-FG (IoU Object)** | 0.0000 | 0.0925 | **0.1631** | 0.7883 | 0.1877 |
| **Dice-FG** | 0.0000 | 0.1693 | **0.2459** | 0.8816 | 0.2232 |
| **Accuracy** | 0.2877 | 0.5831 | **0.6079** | 0.9566 | 0.1606 |
| **Precision-FG** | 0.0000 | 0.0933 | **0.1715** | 0.8839 | 0.2028 |
| **Recall-FG** | 0.0000 | 0.9711 | **0.8509** | 0.9999 | 0.2641 |

### 3. Deep-Dive $S = 1000$ Sampel $Z$ (5 Citra Representatif)
- **Terbaik #1** (`cju7db7lp2f400755tntd1ohf`): `TC-FG = 0.7842`, `Dice-FG = 0.8791`, `Accuracy = 0.9286`
- **Terbaik #2** (`cju1c0qb4tzi308355wtsnp0y`): `TC-FG = 0.7533`, `Dice-FG = 0.8593`, `Accuracy = 0.9038`
- **Median** (`cju2urqpwvxw70835rvndvtsi`): `TC-FG = 0.0877`, `Dice-FG = 0.1612`, `Accuracy = 0.7265`
- **Terburuk #2** (`cju2rmd2rsw9g09888hh1efu0`): `TC-FG = 0.0090`, `Dice-FG = 0.0178`, `Accuracy = 0.4556`
- **Terburuk #1** (`cju1egh885m1l0855ci1lt37c`): `TC-FG = 0.0000`, `Dice-FG = 0.0000`, `Accuracy = 0.7275`

---

## 💡 Kesimpulan Singkat
Pendekatan *pixel-wise* RGB murni mampu menangkap separasi warna pada citra dengan kontras polip-mukosa yang jelas (hingga `TC-FG = 0.7883` / `Dice-FG = 0.8816`), namun pada skenario **lintas-gambar** Kvasir-SEG rata-rata `TC-FG` masih rendah (**$0{,}1631$**) dengan *Recall* tinggi ($0{,}8509$) dan *Precision* rendah ($0{,}1715$). Penyebab utamanya adalah tumpang tindih distribusi warna kemerahan antara polip dan mukosa sehat, variasi pencahayaan antar gambar endoskopi, serta absennya informasi konteks spasial/tekstur.
