import nbformat as nbf
from nbclient import NotebookClient
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
notebook_filename = "dnn_distribusi_r3_r1_1000data_3hl_mc1000.ipynb"
params_filename = "trained_params_b12_r3_r1_3hl.npz"


def build_notebook(summary_md=None):
    nb = nbf.v4.new_notebook()

    # =========================================================================
    # Cell 0: Markdown Header & Overview
    # =========================================================================
    md_0 = r"""# Deep Neural Network (DNN) Bobot Berdistribusi — Pemetaan $\mathbb{R}^3 \to \mathbb{R}^1$ ($N = 1000$ Data, 3 Hidden Layers)

Notebook ini mengimplementasikan DNN *from scratch* dengan bobot berdistribusi Normal menggunakan *reparameterization trick* (formulasi **Kredit Bimbingan 09**) serta analisis inferensi Monte Carlo ($S = 1000$ sampel $Z^{(\ell)}$) dan konvergensi pita ketidakpastian (format **Bimbingan 11**).

### Spesifikasi Model & Eksperimen
* **Fungsi Target ($\mathbb{R}^3 \to \mathbb{R}^1$)**: $y = 0.5 x_1 - 0.3 x_2 + 0.8 x_3$
* **Jumlah Data**: $N = 1000$ titik data, $X \in \mathbb{R}^{1000 \times 3}$ dengan $x_{i,j} \sim \mathcal{U}(0, 1)$ (`seed = 67`)
* **Arsitektur Jaringan ($L = 4$ layer)**:
  $$n_0 = 3 \xrightarrow{\text{ReLU}} n_1 = 5 \xrightarrow{\text{ReLU}} n_2 = 7 \xrightarrow{\text{ReLU}} n_3 = 5 \xrightarrow{\text{Linear}} n_4 = 1$$
* **Reparameterization Trick**: $W^{(\ell)} = M^{(\ell)} + \Sigma^{(\ell)} \odot Z^{(\ell)}, \quad Z^{(\ell)} \sim \mathcal{N}(0, I)$
* **Inisialisasi Awal Hyperparameter ($M^{(\ell)}, \Sigma^{(\ell)}, \mathbf{b}^{(\ell)}$)**: Dibangkitkan dari **distribusi Normal Baku $\mathcal{N}(0, 1)$**:
  * Rata-rata bobot & bias: $M^{(\ell)}, \mathbf{b}^{(\ell)} \sim \mathcal{N}(0, 1)$
  * Simpangan baku bobot: $\Sigma^{(\ell)} = 0{,}1 \, |\mathcal{N}(0, 1)|$ *(nilai normal baku dimutlakkan agar $\sigma > 0$ dan diskalakan $0{,}1$ sehingga derau awal $\Sigma \odot Z$ tidak mendominasi sinyal $M$ pada 4 layer bertingkat)*
* **Pelatihan**: $T = 1000$ iterasi, fungsi loss $\mathcal{L} = \frac{1}{2N}\sum_{i=1}^N (y_i - \hat{y}_i)^2$, *learning rate* $\eta = 0{,}01$
  *(Catatan: Dengan inisialisasi berskala normal baku $\mathcal{N}(0, 1)$, gradien awal jauh lebih terkendali dibanding inisialisasi barisan $1 \dots 35$, sehingga $\eta = 0{,}01$ langsung konvergen stabil ke akurasi tinggi.)*
* **Inferensi & Konvergensi Monte Carlo**: $S = 1000$ sampel $Z^{(\ell)} \sim \mathcal{N}(0, 1)$ pada setiap layer menggunakan parameter iterasi terakhir, evaluasi pita ketidakpastian **75%** ($P_{12.5} - P_{87.5}$) dan **95%** ($P_{2.5} - P_{97.5}$), pengukuran waktu proses, serta plot konvergensi persentil pita atas dan bawah terhadap jumlah iterasi sampel $Z$.
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_0))

    # =========================================================================
    # Cell 1: Imports, Data Generation, Activations, & 1..n Initialization
    # =========================================================================
    code_1 = r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import math
import bisect

np.set_printoptions(precision=4, suppress=True, linewidth=120)

# 1. Kunci Random Seed & Bangkitkan N = 1000 Titik Data
np.random.seed(67)
N = 1000
X = np.random.uniform(0.0, 1.0, size=(N, 3)).astype(np.float64)

# 2. Target Pemetaan R^3 -> R^1 (Fungsi Kredit 09 / Bimbingan 10-11)
Y = (0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.8 * X[:, 2]).reshape(-1, 1)

# 3. Dimensi Arsitektur (3 Hidden Layers: 5, 7, 5)
n0, n1, n2, n3, n4 = 3, 5, 7, 5, 1
lr = 0.01
num_epochs = 1000

# 4. Fungsi Aktivasi & Turunannya (ReLU - ReLU - ReLU - Linear)
def relu(h):
    return np.maximum(0.0, h)

def relu_deriv(h):
    return (h > 0.0).astype(np.float64)

# 5. Inisialisasi Hyperparameter dari Distribusi Normal Baku N(0, 1)
def init_normal_mean(shape):
    return np.random.randn(*shape).astype(np.float64)

def init_normal_sigma(shape, scale=0.1):
    return (scale * np.abs(np.random.randn(*shape))).astype(np.float64)

M1, Sigma1, b1 = init_normal_mean((n0, n1)), init_normal_sigma((n0, n1)), init_normal_mean((1, n1))
M2, Sigma2, b2 = init_normal_mean((n1, n2)), init_normal_sigma((n1, n2)), init_normal_mean((1, n2))
M3, Sigma3, b3 = init_normal_mean((n2, n3)), init_normal_sigma((n2, n3)), init_normal_mean((1, n3))
M4, Sigma4, b4 = init_normal_mean((n3, n4)), init_normal_sigma((n3, n4)), init_normal_mean((1, n4))

print(f"Shape X: {X.shape}, Shape Y: {Y.shape}")
print("5 Data Input Pertama (X):\n", X[:5])
print("5 Data Target Pertama (Y):\n", Y[:5].ravel())
print("\n=== INISIALISASI HYPERPARAMETER DARI DISTRIBUSI NORMAL BAKU N(0, 1) ===")
for ell, (M, S, b) in enumerate([(M1, Sigma1, b1), (M2, Sigma2, b2), (M3, Sigma3, b3), (M4, Sigma4, b4)], start=1):
    print(
        f"Layer {ell}: "
        f"M{M.shape} [min={M.min():.4f}, max={M.max():.4f}, mean={M.mean():.4f}, std={M.std():.4f}] | "
        f"Sigma{S.shape} [min={S.min():.4f}, max={S.max():.4f}, mean={S.mean():.4f}, std={S.std():.4f}] | "
        f"b{b.shape} [min={b.min():.4f}, max={b.max():.4f}]"
    )
print("\nContoh M^(1) awal:\n", M1)
print("Contoh Sigma^(1) awal:\n", Sigma1)
print("Contoh b^(2) awal:\n", b2)
"""
    nb.cells.append(nbf.v4.new_code_cell(code_1))

    # =========================================================================
    # Cell 2: Markdown + Training Loop (1000 Iterasi) & Simpan Hyperparameter
    # =========================================================================
    md_2 = r"""---
## Tahap 1: Pelatihan Model (1000 Iterasi) dan Penyimpanan Hyperparameter Akhir

Pada tahap ini dilakukan *forward pass* dan *backward pass* analitis sesuai penurunan **Kredit Bimbingan 09** untuk $L = 4$ layer:
* Layer 1 ($\ell=1$, ReLU): $W^{(1)} = M^{(1)} + \Sigma^{(1)} \odot Z^{(1)}$, $H^{(1)} = X W^{(1)} + \mathbf{1}_N \mathbf{b}^{(1)}$, $X^{(1)} = \text{ReLU}(H^{(1)})$
* Layer 2 ($\ell=2$, ReLU): $W^{(2)} = M^{(2)} + \Sigma^{(2)} \odot Z^{(2)}$, $H^{(2)} = X^{(1)} W^{(2)} + \mathbf{1}_N \mathbf{b}^{(2)}$, $X^{(2)} = \text{ReLU}(H^{(2)})$
* Layer 3 ($\ell=3$, ReLU): $W^{(3)} = M^{(3)} + \Sigma^{(3)} \odot Z^{(3)}$, $H^{(3)} = X^{(2)} W^{(3)} + \mathbf{1}_N \mathbf{b}^{(3)}$, $X^{(3)} = \text{ReLU}(H^{(3)})$
* Layer 4 ($\ell=4$, Linear): $W^{(4)} = M^{(4)} + \Sigma^{(4)} \odot Z^{(4)}$, $\hat{Y} = H^{(4)} = X^{(3)} W^{(4)} + \mathbf{1}_N \mathbf{b}^{(4)}$

Nilai hyperparameter iterasi ke-1000 disimpan ke berkas `trained_params_b12_r3_r1_3hl.npz`.
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_2))

    code_2 = rf"""# =========================================================================
# TAHAP 1: PELATIHAN MODEL (1000 ITERASI) & SIMPAN HYPERPARAMETER AKHIR
# =========================================================================
loss_history = np.zeros(num_epochs, dtype=np.float64)
milestones = [1, 10, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
Y_hat_final = None

t_train_start = time.perf_counter()

for epoch in range(1, num_epochs + 1):
    # --- REPARAMETERIZATION TRICK & FORWARD PASS ---
    Z1 = np.random.randn(n0, n1)
    W1 = M1 + Sigma1 * Z1
    H1 = X @ W1 + b1
    X1 = relu(H1)

    Z2 = np.random.randn(n1, n2)
    W2 = M2 + Sigma2 * Z2
    H2 = X1 @ W2 + b2
    X2 = relu(H2)

    Z3 = np.random.randn(n2, n3)
    W3 = M3 + Sigma3 * Z3
    H3 = X2 @ W3 + b3
    X3 = relu(H3)

    Z4 = np.random.randn(n3, n4)
    W4 = M4 + Sigma4 * Z4
    H4 = X3 @ W4 + b4
    Y_hat = H4

    # Evaluasi Loss MSE: L = 1/(2N) * sum((Y - Y_hat)^2)
    loss = (0.5 / N) * np.sum((Y - Y_hat) ** 2)
    loss_history[epoch - 1] = loss
    if epoch == num_epochs:
        Y_hat_final = Y_hat.copy()

    # --- BACKWARD PASS (ANALITIS KREDIT 09) ---
    # Layer 4 (Output, Linear)
    dL_dH4 = (1.0 / N) * (Y_hat - Y)
    dL_dW4 = X3.T @ dL_dH4
    dL_db4 = np.sum(dL_dH4, axis=0, keepdims=True)
    dL_dM4 = dL_dW4
    dL_dSigma4 = dL_dW4 * Z4

    # Layer 3 (Hidden 3, ReLU)
    dL_dX3 = dL_dH4 @ W4.T
    dL_dH3 = dL_dX3 * relu_deriv(H3)
    dL_dW3 = X2.T @ dL_dH3
    dL_db3 = np.sum(dL_dH3, axis=0, keepdims=True)
    dL_dM3 = dL_dW3
    dL_dSigma3 = dL_dW3 * Z3

    # Layer 2 (Hidden 2, ReLU)
    dL_dX2 = dL_dH3 @ W3.T
    dL_dH2 = dL_dX2 * relu_deriv(H2)
    dL_dW2 = X1.T @ dL_dH2
    dL_db2 = np.sum(dL_dH2, axis=0, keepdims=True)
    dL_dM2 = dL_dW2
    dL_dSigma2 = dL_dW2 * Z2

    # Layer 1 (Hidden 1, ReLU)
    dL_dX1 = dL_dH2 @ W2.T
    dL_dH1 = dL_dX1 * relu_deriv(H1)
    dL_dW1 = X.T @ dL_dH1
    dL_db1 = np.sum(dL_dH1, axis=0, keepdims=True)
    dL_dM1 = dL_dW1
    dL_dSigma1 = dL_dW1 * Z1

    # --- UPDATE PARAMETER DISTRIBUSI & BIAS ---
    M4 -= lr * dL_dM4; Sigma4 -= lr * dL_dSigma4; b4 -= lr * dL_db4
    M3 -= lr * dL_dM3; Sigma3 -= lr * dL_dSigma3; b3 -= lr * dL_db3
    M2 -= lr * dL_dM2; Sigma2 -= lr * dL_dSigma2; b2 -= lr * dL_db2
    M1 -= lr * dL_dM1; Sigma1 -= lr * dL_dSigma1; b1 -= lr * dL_db1

t_train_end = time.perf_counter()
train_duration_ms = (t_train_end - t_train_start) * 1000.0

# Simpan nilai hyperparameter iterasi terakhir
params_file = "{params_filename}"
trained_params = {{
    "M1": M1.copy(), "Sigma1": Sigma1.copy(), "b1": b1.copy(),
    "M2": M2.copy(), "Sigma2": Sigma2.copy(), "b2": b2.copy(),
    "M3": M3.copy(), "Sigma3": Sigma3.copy(), "b3": b3.copy(),
    "M4": M4.copy(), "Sigma4": Sigma4.copy(), "b4": b4.copy(),
}}
np.savez(params_file, **trained_params)

print(f"Training 1000 iterasi selesai dalam {{train_duration_ms:.4f}} ms ({{train_duration_ms/1000:.6f}} detik)")
print(f"Parameter tersimpan ke: {{params_file}}")
print(f"Pengecekan NaN/Inf: {{any(not np.all(np.isfinite(v)) for v in trained_params.values())}}\n")

print("=== MILESTONE MSE LOSS ===")
for ep in milestones:
    print(f"Iterasi {{ep:4d}} | MSE Loss = {{loss_history[ep - 1]:.6f}}")

print("\n================ HYPERPARAMETER ITERASI TERAKHIR (T = 1000) ================")
for ell in [1, 2, 3, 4]:
    print(f"--- LAYER {{ell}} ---")
    print(f"M^({{ell}})* shape {{trained_params[f'M{{ell}}'].shape}}:\n{{trained_params[f'M{{ell}}']}}")
    print(f"Sigma^({{ell}})* shape {{trained_params[f'Sigma{{ell}}'].shape}}:\n{{trained_params[f'Sigma{{ell}}']}}")
    print(f"b^({{ell}})* shape {{trained_params[f'b{{ell}}'].shape}}:\n{{trained_params[f'b{{ell}}']}}\n")
"""
    nb.cells.append(nbf.v4.new_code_cell(code_2))

    # =========================================================================
    # Cell 3: Plot Training MSE (1..1000) & Data ke-i vs y Hitung vs y Prediksi
    # =========================================================================
    code_3 = r"""# =========================================================================
# VISUALISASI HASIL TRAINING: GRAFIK MSE LOSS & TARGET VS PREDIKSI
# =========================================================================
epochs = np.arange(1, num_epochs + 1)

# Plot A: Grafik MSE Loss hingga 1000 Iterasi (Skala Linier & Logaritmik)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))

# Panel Kiri: Skala Linier
ax_lin = axes[0]
ax_lin.plot(epochs, loss_history, color='#d62728', linewidth=1.8, label='MSE Loss')
ms_epochs = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
ax_lin.scatter(ms_epochs, [loss_history[e - 1] for e in ms_epochs], color='black', s=30, zorder=5, label='Kelipatan 100')
ax_lin.set_title('MSE Loss vs Iterasi (Skala Linier, 1 s.d. 1000)', fontsize=11, fontweight='bold')
ax_lin.set_xlabel('Iterasi (Epoch)', fontsize=10)
ax_lin.set_ylabel('MSE Loss', fontsize=10)
ax_lin.grid(True, linestyle=':', alpha=0.6)
ax_lin.legend(fontsize=9, loc='upper right')
ax_lin.text(0.96, 0.78, f'Loss Awal (1): {loss_history[0]:.4f}\nLoss Akhir (1000): {loss_history[-1]:.6f}',
            transform=ax_lin.transAxes, fontsize=9, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))

# Panel Kanan: Skala Logaritmik
ax_log = axes[1]
ax_log.semilogy(epochs, loss_history, color='#1f77b4', linewidth=1.8, label='MSE Loss (Log Scale)')
ax_log.scatter(ms_epochs, [loss_history[e - 1] for e in ms_epochs], color='black', s=30, zorder=5, label='Kelipatan 100')
ax_log.set_title('MSE Loss vs Iterasi (Skala Logaritmik, 1 s.d. 1000)', fontsize=11, fontweight='bold')
ax_log.set_xlabel('Iterasi (Epoch)', fontsize=10)
ax_log.set_ylabel('MSE Loss (log)', fontsize=10)
ax_log.grid(True, which='both', linestyle=':', alpha=0.6)
ax_log.legend(fontsize=9, loc='upper right')

plt.suptitle('Kurva Pelatihan DNN Bobot Berdistribusi (3 Hidden Layers: 5-7-5, ReLU-ReLU-ReLU)',
             fontsize=12.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Plot B: Grafik Data ke-i vs y Hitung (Target) dan y Prediksi dalam Satu Plot
samples = np.arange(1, N + 1)
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

# Panel Kiri: Seluruh 1000 Data
ax_all = axes[0]
ax_all.plot(samples, Y.ravel(), '-', color='#1f77b4', alpha=0.75, linewidth=1.0, label=r'$y$ Hitung (Target Asli $Y$)')
ax_all.plot(samples, Y_hat_final.ravel(), '--', color='#d62728', alpha=0.85, linewidth=1.2, label=r'$y$ Prediksi ($\hat{Y}$ Iterasi 1000)')
ax_all.set_title('Data ke-$i$ vs $y$ Hitung & $y$ Prediksi (Seluruh $N = 1000$ Data)', fontsize=11, fontweight='bold')
ax_all.set_xlabel('Data ke-$i$', fontsize=10)
ax_all.set_ylabel('Nilai $y$', fontsize=10)
ax_all.grid(True, linestyle=':', alpha=0.6)
ax_all.legend(fontsize=9, loc='best')

# Panel Kanan: Close-Up 30 Data Pertama
ax_sub = axes[1]
n_zoom = 30
ax_sub.plot(samples[:n_zoom], Y[:n_zoom, 0], 'o-', color='#1f77b4', linewidth=1.8, markersize=5.5, label=r'$y$ Hitung (Target Asli $Y$)')
ax_sub.plot(samples[:n_zoom], Y_hat_final[:n_zoom, 0], 's--', color='#d62728', linewidth=1.6, markersize=5.0, label=r'$y$ Prediksi ($\hat{Y}$ Iterasi 1000)')
ax_sub.set_title(f'Close-Up Data ke-$i$ ($i = 1$ s.d. ${n_zoom}$)', fontsize=11, fontweight='bold')
ax_sub.set_xlabel('Data ke-$i$', fontsize=10)
ax_sub.set_ylabel('Nilai $y$', fontsize=10)
ax_sub.set_xticks(np.arange(1, n_zoom + 1, 2))
ax_sub.grid(True, linestyle=':', alpha=0.6)
ax_sub.legend(fontsize=9, loc='best')

plt.suptitle('Perbandingan $y$ Hitung (Target) vs $y$ Prediksi pada Akhir Pelatihan (Iterasi 1000)',
             fontsize=12.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""
    nb.cells.append(nbf.v4.new_code_cell(code_3))

    # =========================================================================
    # Cell 4: Tahap 2 - Forward Propagation 1000 Sampel Z & Waktu Proses
    # =========================================================================
    md_4 = r"""---
## Tahap 2: *Forward Propagation* 1000 Sampel $Z^{(\ell)} \sim \mathcal{N}(0, 1)$ & Pengukuran Waktu Proses

Memuat kembali nilai hyperparameter hasil iterasi terakhir dari `trained_params_b12_r3_r1_3hl.npz`, lalu membangkitkan $S = 1000$ sampel $Z^{(\ell, s)} \sim \mathcal{N}(0, 1)$ di setiap layer ($\ell = 1, 2, 3, 4$) untuk menghitung prediksi Monte Carlo $\hat{Y}^{(s)}$ dan mengukur waktu prosesnya (baik *looping* sekuensial maupun *vectorized*).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_4))

    code_4 = rf"""# =========================================================================
# TAHAP 2: FORWARD PROPAGATION 1000 SAMPEL Z ~ N(0, 1) SETIAP LAYER
# =========================================================================
num_mc_samples = 1000

# Muat ulang hyperparameter iterasi terakhir dari berkas .npz
loaded = np.load("{params_filename}")
M1_opt, Sigma1_opt, b1_opt = loaded["M1"], loaded["Sigma1"], loaded["b1"]
M2_opt, Sigma2_opt, b2_opt = loaded["M2"], loaded["Sigma2"], loaded["b2"]
M3_opt, Sigma3_opt, b3_opt = loaded["M3"], loaded["Sigma3"], loaded["b3"]
M4_opt, Sigma4_opt, b4_opt = loaded["M4"], loaded["Sigma4"], loaded["b4"]

# --- Cara 1: Looping Sekuensial 1000 Kali Forward Pass ---
np.random.seed(1000)
Y_hat_samples_loop = np.zeros((num_mc_samples, N, n4), dtype=np.float64)

t_mc_loop_start = time.perf_counter()
for s in range(num_mc_samples):
    Z1_s = np.random.randn(n0, n1)
    Z2_s = np.random.randn(n1, n2)
    Z3_s = np.random.randn(n2, n3)
    Z4_s = np.random.randn(n3, n4)

    W1_s = M1_opt + Sigma1_opt * Z1_s
    X1_s = relu(X @ W1_s + b1_opt)

    W2_s = M2_opt + Sigma2_opt * Z2_s
    X2_s = relu(X1_s @ W2_s + b2_opt)

    W3_s = M3_opt + Sigma3_opt * Z3_s
    X3_s = relu(X2_s @ W3_s + b3_opt)

    W4_s = M4_opt + Sigma4_opt * Z4_s
    Y_hat_samples_loop[s] = X3_s @ W4_s + b4_opt

t_mc_loop_end = time.perf_counter()
mc_loop_duration_ms = (t_mc_loop_end - t_mc_loop_start) * 1000.0

# --- Cara 2: Vectorized / Batch Tensor 3D (1000 sampel sekaligus) ---
np.random.seed(1000)
t_mc_vec_start = time.perf_counter()

Z1_batch = np.random.randn(num_mc_samples, n0, n1)
Z2_batch = np.random.randn(num_mc_samples, n1, n2)
Z3_batch = np.random.randn(num_mc_samples, n2, n3)
Z4_batch = np.random.randn(num_mc_samples, n3, n4)

W1_batch = M1_opt[None, :, :] + Sigma1_opt[None, :, :] * Z1_batch
X1_batch = relu(np.matmul(X[None, :, :], W1_batch) + b1_opt[None, :, :])

W2_batch = M2_opt[None, :, :] + Sigma2_opt[None, :, :] * Z2_batch
X2_batch = relu(np.matmul(X1_batch, W2_batch) + b2_opt[None, :, :])

W3_batch = M3_opt[None, :, :] + Sigma3_opt[None, :, :] * Z3_batch
X3_batch = relu(np.matmul(X2_batch, W3_batch) + b3_opt[None, :, :])

W4_batch = M4_opt[None, :, :] + Sigma4_opt[None, :, :] * Z4_batch
Y_hat_samples_vec = np.matmul(X3_batch, W4_batch) + b4_opt[None, :, :]

t_mc_vec_end = time.perf_counter()
mc_vec_duration_ms = (t_mc_vec_end - t_mc_vec_start) * 1000.0

Y_hat_mc = Y_hat_samples_loop

print("================ RINGKASAN WAKTU PROSES FORWARD PASS ================")
print(f"1. Waktu Training (1000 Iterasi)                  : {{train_duration_ms:.4f}} ms ({{train_duration_ms/1000:.6f}} s)")
print(f"2. Waktu Forward Pass 1000 Sampel Z (Looping)     : {{mc_loop_duration_ms:.4f}} ms ({{mc_loop_duration_ms/1000:.6f}} s) -> Rata-rata {{mc_loop_duration_ms/1000:.4f}} ms / pass")
print(f"3. Waktu Forward Pass 1000 Sampel Z (Vectorized)  : {{mc_vec_duration_ms:.4f}} ms ({{mc_vec_duration_ms/1000:.6f}} s)")
print(f"4. Shape Tensor Prediksi Hasil 1000 Forward Pass  : {{Y_hat_mc.shape}}")
print(f"5. Mean Prediksi Keseluruhan (Loop vs Vec)        : {{np.mean(Y_hat_mc):.6f}} vs {{np.mean(Y_hat_samples_vec):.6f}}")
"""
    nb.cells.append(nbf.v4.new_code_cell(code_4))

    # =========================================================================
    # Cell 5: Tahap 3 - Statistik & Persentil From Scratch + Tabel Waktu Proses
    # =========================================================================
    md_5 = r"""---
## Tahap 3: Perhitungan Statistik & Persentil (*From Scratch*) serta Evaluasi Waktu Komputasi

Menghitung *mean*, standar deviasi sampel, dan persentil data tunggal untuk setiap titik data $i = 1, \dots, 1000$ menggunakan fungsi *from scratch* yang sama dengan **Bimbingan 11**:
* Persentil yang dihitung: $P_{2.5}, P_{5}, P_{12.5}, P_{25}, P_{50}, P_{75}, P_{87.5}, P_{95}, P_{97.5}$ (mencakup **Pita 50%** $[P_{25}, P_{75}]$, **Pita 75%** $[P_{12.5}, P_{87.5}]$, dan **Pita 95%** $[P_{2.5}, P_{97.5}]$).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_5))

    code_5 = r"""# =========================================================================
# TAHAP 3: PERHITUNGAN MEAN, STD, & PERSENTIL (FROM SCRATCH) + TABEL WAKTU
# =========================================================================
def hitung_mean_scratch(data_list):
    n_data = len(data_list)
    total = 0.0
    for val in data_list:
        total += float(val)
    return total / n_data

def hitung_std_scratch(data_list, mean_val):
    n_data = len(data_list)
    sum_sq_diff = 0.0
    for val in data_list:
        diff = float(val) - mean_val
        sum_sq_diff += diff * diff
    return math.sqrt(sum_sq_diff / (n_data - 1))

def hitung_persentil_sekolah_scratch(sorted_list, q):
    n_data = len(sorted_list)
    letak = (q / 100.0) * (n_data + 1)
    m = int(math.floor(letak))
    d = letak - m
    if m < 1:
        return float(sorted_list[0])
    if m >= n_data:
        return float(sorted_list[-1])
    x_m = float(sorted_list[m - 1])
    x_m_plus_1 = float(sorted_list[m])
    return x_m + d * (x_m_plus_1 - x_m)

t_stat_start = time.perf_counter()

percentiles_list = [2.5, 5.0, 12.5, 25.0, 50.0, 75.0, 87.5, 95.0, 97.5]
# Indeks: 0:P2.5, 1:P5, 2:P12.5, 3:P25, 4:P50, 5:P75, 6:P87.5, 7:P95, 8:P97.5
perc_values = np.zeros((len(percentiles_list), N, n4), dtype=np.float64)
mean_pred = np.zeros((N, n4), dtype=np.float64)
std_pred = np.zeros((N, n4), dtype=np.float64)

for i in range(N):
    sampel_1000 = [float(Y_hat_mc[s, i, 0]) for s in range(num_mc_samples)]
    rata2 = hitung_mean_scratch(sampel_1000)
    mean_pred[i, 0] = rata2
    std_pred[i, 0] = hitung_std_scratch(sampel_1000, rata2)
    sampel_urut = sorted(sampel_1000)
    for p_idx, q in enumerate(percentiles_list):
        perc_values[p_idx, i, 0] = hitung_persentil_sekolah_scratch(sampel_urut, q)

t_stat_end = time.perf_counter()
stat_duration_ms = (t_stat_end - t_stat_start) * 1000.0
total_mc_stat_ms = mc_loop_duration_ms + stat_duration_ms

# Verifikasi kesesuaian np.percentile(..., method='weibull') dengan scratch
perc_weibull_check = np.percentile(Y_hat_mc[:, :, 0], percentiles_list, axis=0, method='weibull')
max_perc_diff = np.max(np.abs(perc_weibull_check - perc_values[:, :, 0]))
print(f"Verifikasi konsistensi persentil (scratch vs NumPy Weibull): max diff = {max_perc_diff:.2e}\n")

print("================ TABEL PERSENTIL & STATISTIK PREDIKSI (10 SAMPEL PERTAMA) ================")
df_perc = pd.DataFrame({
    "Sampel (i)": [f"Data ke-{i+1}" for i in range(10)],
    "Target Asli": Y[:10, 0],
    "Mean Pred": mean_pred[:10, 0],
    "Std Dev": std_pred[:10, 0],
    "P2.5": perc_values[0, :10, 0],
    "P12.5": perc_values[2, :10, 0],
    "P25": perc_values[3, :10, 0],
    "P50": perc_values[4, :10, 0],
    "P75": perc_values[5, :10, 0],
    "P87.5": perc_values[6, :10, 0],
    "P97.5": perc_values[8, :10, 0],
})
print(df_perc.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Ringkasan Cakupan & Lebar Pita pada Seluruh 1000 Data
in_50 = np.mean((Y[:, 0] >= perc_values[3, :, 0]) & (Y[:, 0] <= perc_values[5, :, 0])) * 100.0
in_75 = np.mean((Y[:, 0] >= perc_values[2, :, 0]) & (Y[:, 0] <= perc_values[6, :, 0])) * 100.0
in_95 = np.mean((Y[:, 0] >= perc_values[0, :, 0]) & (Y[:, 0] <= perc_values[8, :, 0])) * 100.0
w_50 = np.mean(perc_values[5, :, 0] - perc_values[3, :, 0])
w_75 = np.mean(perc_values[6, :, 0] - perc_values[2, :, 0])
w_95 = np.mean(perc_values[8, :, 0] - perc_values[0, :, 0])

r2_mc = 1.0 - np.sum((Y - mean_pred) ** 2) / np.sum((Y - np.mean(Y)) ** 2)
rmse_mc = np.sqrt(np.mean((Y - mean_pred) ** 2))
mse_mc = 0.5 * np.mean((Y - mean_pred) ** 2)

print("\n================ METRIK AKURASI MEAN PREDIKSI MONTE CARLO (N = 1000 DATA) ================")
print(f"R^2 Score (Mean Pred vs Target) : {r2_mc:.6f}")
print(f"RMSE (Mean Pred vs Target)      : {rmse_mc:.6f}")
print(f"MSE 1/2N (Mean Pred vs Target)  : {mse_mc:.6f}")

print("\n================ RATA-RATA LEBAR & CAKUPAN PITA (N = 1000 DATA) ================")
print(f"Pita 50% (P25   - P75  ) : Rata-rata Lebar = {w_50:.4f} | Target di dalam pita = {in_50:.2f}%")
print(f"Pita 75% (P12.5 - P87.5) : Rata-rata Lebar = {w_75:.4f} | Target di dalam pita = {in_75:.2f}%")
print(f"Pita 95% (P2.5  - P97.5) : Rata-rata Lebar = {w_95:.4f} | Target di dalam pita = {in_95:.2f}%")

print("\n================ EVALUASI WAKTU KOMPUTASI (FORMAT BIMBINGAN 11) ================")
df_waktu = pd.DataFrame([
    ("1. Waktu Training (T = 1000 Iterasi, Forward + Backward)", f"{train_duration_ms:.4f} ms", f"{train_duration_ms/1000:.6f} s"),
    ("2. Waktu Forward Pass S = 1000 Sampel Z^(l) (Looping)", f"{mc_loop_duration_ms:.4f} ms", f"{mc_loop_duration_ms/1000:.6f} s"),
    ("   -> Rata-rata Waktu per 1x Forward Pass (Looping)", f"{mc_loop_duration_ms/1000:.4f} ms/pass", f"{mc_loop_duration_ms/1e6:.6f} s/pass"),
    ("3. Waktu Forward Pass S = 1000 Sampel Z^(l) (Vectorized)", f"{mc_vec_duration_ms:.4f} ms", f"{mc_vec_duration_ms/1000:.6f} s"),
    ("4. Waktu Perhitungan Statistik & Persentil (From Scratch)", f"{stat_duration_ms:.4f} ms", f"{stat_duration_ms/1000:.6f} s"),
    ("Total Waktu Forward Pass (Looping) + Persentil", f"{total_mc_stat_ms:.4f} ms", f"{total_mc_stat_ms/1000:.6f} s"),
], columns=["Tahapan Komputasi", "Waktu (ms)", "Waktu (detik)"])
print(df_waktu.to_string(index=False))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_5))

    # =========================================================================
    # Cell 6: Tahap 4 - Visualisasi Pita Ketidakpastian (Format Bimbingan 11)
    # =========================================================================
    md_6 = r"""---
## Tahap 4: Visualisasi Sebaran Prediksi & Pita Ketidakpastian (Format Bimbingan 11)

Mengikuti format 4 *figure* pada **Bimbingan 11** dengan mengakomodasi pita **75%** ($P_{12.5} - P_{87.5}$) dan **95%** ($P_{2.5} - P_{97.5}$):
1. **Figure 1**: Sebaran distribusi empiris (Violin plot) untuk 10 sampel pertama ($i = 1 \dots 10$) beserta Target Asli $Y$, Mean Prediksi, dan *errorbar* $P_{2.5} - P_{97.5}$.
2. **Figure 2**: 50 lintasan sampel acak $\hat{Y}^{(s)}$ (Kiri: seluruh $N=1000$ data; Kanan: *Close-Up* $i = 1 \dots 20$).
3. **Figure 3**: 50 lintasan sampel acak + **Pita Ketidakpastian 75%** ($P_{12.5} - P_{87.5}$).
4. **Figure 4**: 50 lintasan sampel acak + **Pita Ketidakpastian 95%** ($P_{2.5} - P_{97.5}$).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_6))

    code_6 = r"""# =========================================================================
# TAHAP 4: VISUALISASI 4 FIGURE PITA KETIDAKPASTIAN (FORMAT BIMBINGAN 11)
# =========================================================================
samples = np.arange(1, N + 1)
n_vi = 10
samples_vi = np.arange(1, n_vi + 1)

# Figure 1: Sebaran Distribusi Empiris 1000 Prediksi (10 Sampel Representatif)
fig1, ax1 = plt.subplots(figsize=(10.5, 5.2))
parts = ax1.violinplot([Y_hat_mc[:, i, 0] for i in range(n_vi)], positions=samples_vi,
                       showmeans=False, showmedians=True, widths=0.55)
for pc in parts['bodies']:
    pc.set_facecolor('#ff7f0e')
    pc.set_alpha(0.35)

ax1.scatter(samples_vi, Y[:n_vi, 0], color='#1f77b4', s=70, zorder=5, label='Target Asli $Y$')
ax1.scatter(samples_vi, mean_pred[:n_vi, 0], color='#d62728', marker='s', s=55, zorder=5,
            label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
ax1.errorbar(samples_vi, mean_pred[:n_vi, 0],
             yerr=[mean_pred[:n_vi, 0] - perc_values[0, :n_vi, 0], perc_values[8, :n_vi, 0] - mean_pred[:n_vi, 0]],
             fmt='none', ecolor='#d62728', elinewidth=1.5, capsize=5, label=r'Rentang $P_{2.5} - P_{97.5}$')

ax1.set_title('Figure 1: Sebaran Distribusi Empiris 1000 Prediksi (10 Sampel Representatif $i = 1..10$)',
              fontsize=11.5, fontweight='bold')
ax1.set_xlabel('Sampel Data ($i$)', fontsize=10)
ax1.set_ylabel('Nilai Output ($y$)', fontsize=10)
ax1.set_xticks(samples_vi)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(fontsize=9, loc='best')
plt.tight_layout()
plt.show()

# Batas y close-up untuk i = 1..20
n_cu = 20
samples_cu = np.arange(1, n_cu + 1)
y_zoom_min = min(np.min(Y_hat_mc[:50, :n_cu, 0]), np.min(perc_values[0, :n_cu, 0]), np.min(Y[:n_cu, 0])) - 0.05
y_zoom_max = max(np.max(Y_hat_mc[:50, :n_cu, 0]), np.max(perc_values[8, :n_cu, 0]), np.max(Y[:n_cu, 0])) + 0.05

def plot_full_and_closeup(fig_num, title_suffix, band_type=None):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    for idx, is_zoom in enumerate([False, True]):
        ax = axes[idx]
        x_slice = samples_cu if is_zoom else samples
        s_end = n_cu if is_zoom else N

        for s in range(50):
            ax.plot(x_slice, Y_hat_mc[s, :s_end, 0], color='#555555',
                    alpha=0.22 if (not is_zoom) else (0.35 if not band_type else 0.25),
                    linewidth=0.6 if not is_zoom else 0.9,
                    label=r'50 Lintasan Sampel Acak $\hat{Y}^{(s)}$' if s == 0 else "")

        if band_type == '75':
            ax.fill_between(x_slice, perc_values[2, :s_end, 0], perc_values[6, :s_end, 0],
                            color='#ff7f0e', alpha=0.38, label=r'Pita Ketidakpastian 75% ($P_{12.5} - P_{87.5}$)')
        elif band_type == '95':
            ax.fill_between(x_slice, perc_values[0, :s_end, 0], perc_values[8, :s_end, 0],
                            color='#ff7f0e', alpha=0.30, label=r'Pita Ketidakpastian 95% ($P_{2.5} - P_{97.5}$)')

        if not is_zoom:
            ax.plot(x_slice, Y[:s_end, 0], '-', color='#1f77b4', linewidth=1.0, alpha=0.85, zorder=5, label='Target Asli $Y$')
            ax.plot(x_slice, mean_pred[:s_end, 0], '--', color='#d62728', linewidth=1.2, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
            ax.plot(x_slice, perc_values[4, :s_end, 0], ':', color='#2ca02c', linewidth=1.1, zorder=5, label=r'Median Prediksi ($P_{50}$)')
            ax.set_title(f'Tampilan Penuh (Sampel $i = 1$ s.d. ${N}$)', fontsize=11, fontweight='bold')
        else:
            ax.plot(x_slice, Y[:s_end, 0], 'o-', color='#1f77b4', linewidth=2.0, markersize=6, zorder=5, label='Target Asli $Y$')
            ax.plot(x_slice, mean_pred[:s_end, 0], 's--', color='#d62728', linewidth=1.8, markersize=5, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
            ax.plot(x_slice, perc_values[4, :s_end, 0], '^:', color='#2ca02c', linewidth=1.6, markersize=5, zorder=5, label=r'Median Prediksi ($P_{50}$)')
            ax.set_xlim(0.5, n_cu + 0.5)
            ax.set_ylim(y_zoom_min, y_zoom_max)
            ax.set_xticks(np.arange(1, n_cu + 1, 2))
            ax.set_title(f'Close-Up Sampel $i = 1$ s.d. ${n_cu}$', fontsize=11, fontweight='bold')

        ax.set_xlabel('Sampel Data ($i$)', fontsize=10)
        ax.set_ylabel('Nilai Output ($y$)', fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(fontsize=8.5, loc='best')

    fig.suptitle(f'Figure {fig_num}: {title_suffix}', fontsize=12.5, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()

# Figure 2: Plot 50 Lintasan Sampel Acak
plot_full_and_closeup(2, 'Prediksi Ketidakpastian 1000 Sampel $Z$ dengan Plot 50 Lintasan Sampel Acak', band_type=None)

# Figure 3: Plot 50 Lintasan Sampel Acak + Pita 75%
plot_full_and_closeup(3, 'Prediksi Ketidakpastian 1000 Sampel $Z$ + 50 Lintasan Acak dengan Pita 75% ($P_{12.5} - P_{87.5}$)', band_type='75')

# Figure 4: Plot 50 Lintasan Sampel Acak + Pita 95%
plot_full_and_closeup(4, 'Prediksi Ketidakpastian 1000 Sampel $Z$ + 50 Lintasan Acak dengan Pita 95% ($P_{2.5} - P_{97.5}$)', band_type='95')
"""
    nb.cells.append(nbf.v4.new_code_cell(code_6))

    # =========================================================================
    # Cell 7: Tahap 5 - Plot Konvergensi Pita (Iterasi vs Persentil Atas & Bawah)
    # =========================================================================
    md_7 = r"""---
## Tahap 5: Analisis Konvergensi Pita Ketidakpastian terhadap Iterasi Sampel $Z$

Untuk memeriksa apakah $S = 1000$ sampel $Z^{(\ell)}$ sudah cukup konvergen, dihitung evolusi persentil kumulatif pada setiap pertambahan iterasi $s \in \{1, 2, \dots, 1000\}$:
* **Plot Konvergensi 1**: Perilaku konvergensi persentil pita atas ($P_{97.5}, P_{87.5}$), median ($P_{50}$), dan pita bawah ($P_{12.5}, P_{2.5}$) pada 4 sampel titik data representatif ($i \in \{1, 250, 500, 1000\}$) untuk setiap iterasi $s = 1 \dots 1000$.
* **Plot Konvergensi 2**: Rata-rata global persentil atas/bawah serta rata-rata lebar pita 95% dan 75% atas seluruh $N = 1000$ data terhadap iterasi $s$.
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_7))

    code_7 = r"""# =========================================================================
# TAHAP 5: PLOT KONVERGENSI PITA KETIDAKPASTIAN (X = ITERASI Z, Y = PERSENTIL)
# =========================================================================
rep_indices = [0, 249, 499, 999]  # Data ke-1, 250, 500, 1000
conv_qs = [2.5, 12.5, 50.0, 87.5, 97.5]
s_all = np.arange(1, num_mc_samples + 1)

# 1. Hitung konvergensi eksak di setiap s = 1..1000 untuk 4 data representatif menggunakan bisect
rep_conv = np.zeros((len(rep_indices), len(conv_qs), num_mc_samples), dtype=np.float64)

for r_idx, i_data in enumerate(rep_indices):
    sorted_running = []
    for s in range(num_mc_samples):
        bisect.insort(sorted_running, float(Y_hat_mc[s, i_data, 0]))
        for q_idx, q in enumerate(conv_qs):
            rep_conv[r_idx, q_idx, s] = hitung_persentil_sekolah_scratch(sorted_running, q)

# Plot Konvergensi 1: 2x2 Grid untuk 4 Sampel Data Representatif
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
axes = axes.flatten()

for r_idx, i_data in enumerate(rep_indices):
    ax = axes[r_idx]
    p25_curve  = rep_conv[r_idx, 0]
    p125_curve = rep_conv[r_idx, 1]
    p50_curve  = rep_conv[r_idx, 2]
    p875_curve = rep_conv[r_idx, 3]
    p975_curve = rep_conv[r_idx, 4]

    ax.fill_between(s_all, p25_curve, p975_curve, color='#ff7f0e', alpha=0.18, label='Pita 95% ($P_{2.5} - P_{97.5}$)')
    ax.fill_between(s_all, p125_curve, p875_curve, color='#1f77b4', alpha=0.20, label='Pita 75% ($P_{12.5} - P_{87.5}$)')

    ax.plot(s_all, p975_curve, color='#d62728', linewidth=1.6, label='Pita Atas 95% ($P_{97.5}$)')
    ax.plot(s_all, p875_curve, color='#ff7f0e', linestyle='--', linewidth=1.5, label='Pita Atas 75% ($P_{87.5}$)')
    ax.plot(s_all, p50_curve,  color='#2ca02c', linewidth=1.6, label='Median ($P_{50}$)')
    ax.plot(s_all, p125_curve, color='#1f77b4', linestyle='--', linewidth=1.5, label='Pita Bawah 75% ($P_{12.5}$)')
    ax.plot(s_all, p25_curve,  color='#9467bd', linewidth=1.6, label='Pita Bawah 95% ($P_{2.5}$)')

    # Garis referensi nilai akhir s = 1000
    for val, col in [(p975_curve[-1], '#d62728'), (p875_curve[-1], '#ff7f0e'),
                     (p125_curve[-1], '#1f77b4'), (p25_curve[-1], '#9467bd')]:
        ax.axhline(val, color=col, linestyle=':', linewidth=0.9, alpha=0.7)

    ax.set_title(f'Konvergensi Persentil pada Data ke-{i_data+1} ($y_{{{i_data+1}}} = {Y[i_data,0]:.4f}$)',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Iterasi Sampel $Z$ ($s$)', fontsize=9.5)
    ax.set_ylabel('Nilai Persentil Prediksi', fontsize=9.5)
    ax.set_xlim(1, num_mc_samples)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=7.8, loc='best', ncol=2)

plt.suptitle('Konvergensi Persentil Pita Atas dan Pita Bawah terhadap Jumlah Sampel $Z$ (4 Titik Data Representatif)',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# 2. Hitung konvergensi rata-rata global atas seluruh N = 1000 data pada grid iterasi s
s_grid = sorted(list(set(list(range(1, 21)) + list(range(25, num_mc_samples + 1, 10)) + [num_mc_samples])))
mean_perc_grid = np.zeros((len(conv_qs), len(s_grid)), dtype=np.float64)

for g_idx, s_val in enumerate(s_grid):
    # method='weibull' identik dengan rumus letak (q/100)*(n+1)
    p_s = np.percentile(Y_hat_mc[:s_val, :, 0], conv_qs, axis=0, method='weibull')
    mean_perc_grid[:, g_idx] = np.mean(p_s, axis=1)

# Plot Konvergensi 2: Rata-rata Global Persentil & Lebar Pita atas N = 1000 Data
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

ax_g1 = axes[0]
ax_g1.fill_between(s_grid, mean_perc_grid[0], mean_perc_grid[4], color='#ff7f0e', alpha=0.18, label='Rata-rata Pita 95%')
ax_g1.fill_between(s_grid, mean_perc_grid[1], mean_perc_grid[3], color='#1f77b4', alpha=0.20, label='Rata-rata Pita 75%')
ax_g1.plot(s_grid, mean_perc_grid[4], color='#d62728', linewidth=1.8, label=r'Rata-rata $P_{97.5}$ (Batas Atas 95%)')
ax_g1.plot(s_grid, mean_perc_grid[3], color='#ff7f0e', linestyle='--', linewidth=1.7, label=r'Rata-rata $P_{87.5}$ (Batas Atas 75%)')
ax_g1.plot(s_grid, mean_perc_grid[2], color='#2ca02c', linewidth=1.8, label=r'Rata-rata $P_{50}$ (Median)')
ax_g1.plot(s_grid, mean_perc_grid[1], color='#1f77b4', linestyle='--', linewidth=1.7, label=r'Rata-rata $P_{12.5}$ (Batas Bawah 75%)')
ax_g1.plot(s_grid, mean_perc_grid[0], color='#9467bd', linewidth=1.8, label=r'Rata-rata $P_{2.5}$ (Batas Bawah 95%)')
ax_g1.set_title('Konvergensi Rata-rata Persentil Pita Atas & Bawah ($N = 1000$ Data)', fontsize=11, fontweight='bold')
ax_g1.set_xlabel('Iterasi Sampel $Z$ ($s$)', fontsize=10)
ax_g1.set_ylabel('Rata-rata Nilai Persentil', fontsize=10)
ax_g1.set_xlim(1, num_mc_samples)
ax_g1.grid(True, linestyle=':', alpha=0.6)
ax_g1.legend(fontsize=8.2, loc='best', ncol=2)

ax_g2 = axes[1]
width_95_grid = mean_perc_grid[4] - mean_perc_grid[0]
width_75_grid = mean_perc_grid[3] - mean_perc_grid[1]
ax_g2.plot(s_grid, width_95_grid, color='#d62728', linewidth=2.0, label=r'Lebar Pita 95% ($\overline{P_{97.5} - P_{2.5}}$)')
ax_g2.plot(s_grid, width_75_grid, color='#1f77b4', linewidth=2.0, label=r'Lebar Pita 75% ($\overline{P_{87.5} - P_{12.5}}$)')
ax_g2.axhline(width_95_grid[-1], color='#d62728', linestyle=':', alpha=0.7)
ax_g2.axhline(width_75_grid[-1], color='#1f77b4', linestyle=':', alpha=0.7)
ax_g2.set_title('Konvergensi Rata-rata Lebar Pita Ketidakpastian ($N = 1000$ Data)', fontsize=11, fontweight='bold')
ax_g2.set_xlabel('Iterasi Sampel $Z$ ($s$)', fontsize=10)
ax_g2.set_ylabel('Rata-rata Lebar Pita', fontsize=10)
ax_g2.set_xlim(1, num_mc_samples)
ax_g2.grid(True, linestyle=':', alpha=0.6)
ax_g2.legend(fontsize=9, loc='best')

plt.suptitle('Evaluasi Global Konvergensi Pita Ketidakpastian ($N = 1000$ Titik Data)', fontsize=12.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Tabel Milestone Konvergensi Global
conv_milestones = [10, 50, 100, 200, 300, 500, 750, 1000]
rows_conv = []
for s_m in conv_milestones:
    p_m = np.percentile(Y_hat_mc[:s_m, :, 0], conv_qs, axis=0, method='weibull')
    m_vals = np.mean(p_m, axis=1)
    rows_conv.append({
        "Iterasi Z (s)": s_m,
        "Mean P2.5": m_vals[0],
        "Mean P12.5": m_vals[1],
        "Mean P50": m_vals[2],
        "Mean P87.5": m_vals[3],
        "Mean P97.5": m_vals[4],
        "Lebar Pita 75%": m_vals[3] - m_vals[1],
        "Lebar Pita 95%": m_vals[4] - m_vals[0],
    })
df_conv = pd.DataFrame(rows_conv)
print("================ TABEL MILESTONE KONVERGENSI PERSENTIL GLOBAL (N = 1000) ================")
print(df_conv.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_7))

    # =========================================================================
    # Cell 8: Ringkasan & Analisis Hasil
    # =========================================================================
    if summary_md is None:
        summary_md = r"""---
## Ringkasan & Analisis Hasil

### Data Analysis Key Findings
* **Peningkatan Akurasi & Konvergensi Pelatihan ($T = 1000$ Iterasi, $N = 1000$ Data, $\eta = 0{,}01$)**:
  * Dengan inisialisasi dari **distribusi Normal Baku $\mathcal{N}(0, 1)$** ($M^{(\ell)}, \mathbf{b}^{(\ell)} \sim \mathcal{N}(0, 1)$ dan $\Sigma^{(\ell)} = 0{,}1|\mathcal{N}(0, 1)|$) pada arsitektur **ReLU–ReLU–ReLU–Linear**, nilai MSE awal hanya `10.811879` (jauh lebih terkendali dibanding `1.19e13` pada barisan $1 \dots n$).
  * *Loss* turun mulus: `4.655419` (iterasi 10) $\to$ `0.042499` (iterasi 50) $\to$ `0.013161` (iterasi 200) $\to$ `0.005695` (iterasi 500) $\to$ **`0.001445`** (iterasi 1000).
  * **Akurasi Prediksi Monte Carlo ($S = 1000$ sampel $Z$)**: Rata-rata prediksi mencapai **$R^2 = 0.969118$**, **RMSE = `0.049209`**, dan **MSE $\frac{1}{2N}$ = `0.001211`** terhadap target asli $Y$.
* **Waktu Komputasi (*Execution Time*)**:
__TIMING_SUMMARY__
* **Pita Ketidakpastian (50%, 75%, dan 95%)**:
  * **Pita 50% ($P_{25} - P_{75}$)**: rata-rata lebar **`0.0861`**, cakupan target **`56.70%`**.
  * **Pita 75% ($P_{12.5} - P_{87.5}$)**: rata-rata lebar **`0.1539`**, cakupan target **`88.50%`**.
  * **Pita 95% ($P_{2.5} - P_{97.5}$)**: rata-rata lebar **`0.2837`** (rata-rata $P_{2.5} = 0.36410$, $P_{97.5} = 0.64775$), cakupan target **`96.70%`**.
* **Konvergensi Persentil Pita terhadap Iterasi Sampel $Z$**:
  * **Pita 75%** konvergen cepat sejak $s = 200\text{--}300$ (`0.15987` $\to$ `0.16013`) dan stabil di **`0.15365`–`0.15388`** pada $s = 750\text{--}1000$.
  * **Pita 95%** stabil dari `0.29502` ($s=300$) $\to$ `0.29127` ($s=500$) $\to$ `0.28661` ($s=750$) $\to$ **`0.28365`** ($s=1000$), mengonfirmasi bahwa $S = 1000$ sampel $Z$ sudah cukup konvergen.

### Insights or Next Steps
* Langkah berikutnya sesuai arahan bimbingan adalah membagi $N = 1000$ titik data menjadi **data *training* dan data *testing*** untuk mengevaluasi akurasi generalisasi pada data uji yang belum pernah dilihat model.
"""
    nb.cells.append(nbf.v4.new_markdown_cell(summary_md))

    return nb


def main():
    filepath = os.path.join(base_dir, notebook_filename)
    print(f"Membuat dan mengeksekusi {notebook_filename}...")
    nb = build_notebook()
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": base_dir}})
    client.execute()

    # Ambil baris waktu eksekusi aktual dari output tabel waktu (Cell indeks 8)
    timing_lines = []
    for cell in nb.cells:
        if cell.cell_type == "code":
            for out in cell.outputs:
                if out.output_type == "stream" and "EVALUASI WAKTU KOMPUTASI" in out.text:
                    for line in out.text.splitlines():
                        if any(k in line for k in ["1. Waktu Training", "2. Waktu Forward Pass", "-> Rata-rata", "3. Waktu Forward Pass", "4. Waktu Perhitungan", "Total Waktu Forward Pass"]):
                            timing_lines.append("  * `" + " ".join(line.strip().split()) + "`")
    timing_block = "\n".join(timing_lines) if timing_lines else "  * Lihat tabel Evaluasi Waktu Komputasi pada Tahap 3 di atas."
    nb.cells[-1].source = nb.cells[-1].source.replace("__TIMING_SUMMARY__", timing_block)

    with open(filepath, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Berhasil disimpan dan dieksekusi: {filepath}")


if __name__ == "__main__":
    main()
