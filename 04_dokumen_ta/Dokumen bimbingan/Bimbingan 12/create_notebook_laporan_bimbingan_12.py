import nbformat as nbf
from nbclient import NotebookClient
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
notebook_filename = "laporan_bimbingan_12_reproducible.ipynb"


def build_reproducible_notebook():
    nb = nbf.v4.new_notebook()

    # =========================================================================
    # Cell 0: Markdown Header & Daftar Isi
    # =========================================================================
    md_0 = r"""# Reproduksi Laporan Bimbingan Tugas Akhir #12

Notebook ini mereproduksi secara menyeluruh dan identik seluruh matriks, tabel, metrik, serta $9$ grafik pada dokumen laporan **`kredit_bimbingan_12.pdf`** (*Sections 1–5*):

1. **Bagian 1 (`Subbab 1.1–1.3`)**: Dataset $N = 1000$ ($x_{i,j} \sim \mathcal{U}(0, 1)$, `seed = 67`), matriks inisialisasi **Barisan Aritmetika** ($\Delta = 0{,}05$) & **Normal Baku** ($\mathcal{N}(0, 1)$), eksperimen terkontrol $8$ variasi ($\eta = 0{,}01$, $1000$ iterasi) (**Tabel 1**), serta **Gambar 1–2** (kurva MSE & perbandingan target vs prediksi beserta *close-up* $i = 101\text{--}110$).
2. **Bagian 2 & 3 (`Subbab 2.1–3.3`)**: Matriks parameter terlatih ($M^{(\ell)*}, \Sigma^{(\ell)*}, \mathbf{b}^{(\ell)*}$), *forward pass* $S = 1000$ sampel $Z^{(\ell)} \sim \mathcal{N}(0, 1)$ (`seed = 1000`), statistik & persentil *from scratch* (**Tabel 2**), serta **Gambar 3–7** (50 lintasan acak, Pita 75% & Pita 95% dengan *close-up* $i = 101\text{--}110$, serta konvergensi persentil atas/bawah tiap iterasi sampel $Z$).
3. **Bagian 4 (`Tabel 3`)**: Evaluasi waktu komputasi pelatihan, *forward pass* $1000$ sampel $Z$, dan perhitungan statistik/persentil.
4. **Bagian 5 (`Subbab 5.1–5.4`)**: Pengujian (*testing*) pada parameter terlatih yang dibekukan: **Interpolasi** ($5$ data di $[0, 1]^3$) dan **Ekstrapolasi** ($5$ data di $[-0{,}2, 0)^3 \cup (1, 1{,}2]^3 \cup \{(3, 3, 3)\}$) (**Tabel 4–6** & **Gambar 8–9**).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_0))

    # =========================================================================
    # Cell 1: Bagian 1.1 & 1.2 - Dataset, Inisialisasi, & Eksperimen 8 Variasi
    # =========================================================================
    md_1 = r"""---
## Bagian 1.1 & 1.2: Dataset, Matriks Inisialisasi, dan Eksperimen Terkontrol ($8$ Variasi)
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_1))

    code_1 = r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import math
import bisect
import os

np.set_printoptions(precision=4, suppress=True, linewidth=140)

# 1. Konfigurasi Umum Eksperimen
N = 1000
n0, n1, n2, n3, n4 = 3, 5, 7, 5, 1
lr = 0.01
num_epochs = 1000

def target_fn(X_in):
    return (0.5 * X_in[:, 0] - 0.3 * X_in[:, 1] + 0.8 * X_in[:, 2]).reshape(-1, 1)

def sigmoid(h):
    h_clip = np.clip(h, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-h_clip))

def sigmoid_deriv(h):
    s = sigmoid(h)
    return s * (1.0 - s)

def relu(h):
    return np.maximum(0.0, h)

def relu_deriv(h):
    return (h > 0.0).astype(np.float64)

ACTIVATIONS = [
    ("Sigmoid--Sigmoid--Sigmoid", [(sigmoid, sigmoid_deriv)] * 3),
    ("Sigmoid--ReLU--Sigmoid", [(sigmoid, sigmoid_deriv), (relu, relu_deriv), (sigmoid, sigmoid_deriv)]),
    ("Sigmoid--ReLU--ReLU", [(sigmoid, sigmoid_deriv), (relu, relu_deriv), (relu, relu_deriv)]),
    ("ReLU--ReLU--ReLU", [(relu, relu_deriv)] * 3),
]

# 2. Skema Inisialisasi
def init_barisan(step=0.05, sigma_ratio=0.1):
    def seq_mat(shape, scale=1.0):
        cnt = shape[0] * shape[1]
        return np.arange(1, cnt + 1, dtype=np.float64).reshape(shape) * step * scale
    dims = [(n0, n1), (n1, n2), (n2, n3), (n3, n4)]
    params = {}
    for ell, (r, c) in enumerate(dims, start=1):
        params[f"M{ell}"] = seq_mat((r, c), 1.0)
        params[f"Sigma{ell}"] = seq_mat((r, c), sigma_ratio)
        params[f"b{ell}"] = seq_mat((1, c), 1.0)
    return params

def init_normal_baku(sigma_ratio=0.1):
    dims = [(n0, n1), (n1, n2), (n2, n3), (n3, n4)]
    params = {}
    for ell, (r, c) in enumerate(dims, start=1):
        params[f"M{ell}"] = np.random.randn(r, c).astype(np.float64)
        params[f"Sigma{ell}"] = (sigma_ratio * np.abs(np.random.randn(r, c))).astype(np.float64)
        params[f"b{ell}"] = np.random.randn(1, c).astype(np.float64)
    return params

# Bangkitkan dataset pelatihan N = 1000 (seed = 67)
np.random.seed(67)
X = np.random.uniform(0.0, 1.0, size=(N, 3)).astype(np.float64)
Y = target_fn(X)

init_seq_sample = init_barisan()
init_norm_sample = init_normal_baku()

print("=== MATRIKS INISIALISASI: BARISAN ARITMETIKA (Delta = 0.05) ===")
for ell in [1, 2, 3, 4]:
    print(f"--- Layer {ell} ---")
    print(f"M^({ell}):\n{init_seq_sample[f'M{ell}']}")
    print(f"Sigma^({ell}):\n{init_seq_sample[f'Sigma{ell}']}")
    print(f"b^({ell}):\n{init_seq_sample[f'b{ell}']}")

print("\n=== MATRIKS INISIALISASI: NORMAL BAKU N(0, 1) (seed = 67) ===")
for ell in [1, 2, 3, 4]:
    print(f"--- Layer {ell} ---")
    print(f"M^({ell}):\n{init_norm_sample[f'M{ell}']}")
    print(f"Sigma^({ell}):\n{init_norm_sample[f'Sigma{ell}']}")
    print(f"b^({ell}):\n{init_norm_sample[f'b{ell}']}")

# 3. Fungsi Pelatihan 1000 Iterasi (Tanpa Early Stopping)
def train_variation(init_mode, act_list, n_iters=num_epochs):
    np.random.seed(67)
    X_cur = np.random.uniform(0.0, 1.0, size=(N, 3)).astype(np.float64)
    Y_cur = target_fn(X_cur)
    p = init_barisan() if init_mode == "Barisan Aritmetika" else init_normal_baku()

    M1, S1, b1 = p["M1"].copy(), p["Sigma1"].copy(), p["b1"].copy()
    M2, S2, b2 = p["M2"].copy(), p["Sigma2"].copy(), p["b2"].copy()
    M3, S3, b3 = p["M3"].copy(), p["Sigma3"].copy(), p["b3"].copy()
    M4, S4, b4 = p["M4"].copy(), p["Sigma4"].copy(), p["b4"].copy()
    (f1, df1), (f2, df2), (f3, df3) = act_list

    loss_hist = np.zeros(n_iters, dtype=np.float64)
    Y_hat_last = None

    t0 = time.perf_counter()
    for ep in range(1, n_iters + 1):
        Z1 = np.random.randn(n0, n1); W1 = M1 + S1 * Z1; H1 = X_cur @ W1 + b1; X1 = f1(H1)
        Z2 = np.random.randn(n1, n2); W2 = M2 + S2 * Z2; H2 = X1 @ W2 + b2; X2 = f2(H2)
        Z3 = np.random.randn(n2, n3); W3 = M3 + S3 * Z3; H3 = X2 @ W3 + b3; X3 = f3(H3)
        Z4 = np.random.randn(n3, n4); W4 = M4 + S4 * Z4; H4 = X3 @ W4 + b4; Y_hat = H4

        loss = (0.5 / N) * np.sum((Y_cur - Y_hat) ** 2)
        loss_hist[ep - 1] = loss
        if ep == n_iters:
            Y_hat_last = Y_hat.copy()

        dH4 = (1.0 / N) * (Y_hat - Y_cur); dW4 = X3.T @ dH4; db4 = np.sum(dH4, axis=0, keepdims=True)
        dH3 = (dH4 @ W4.T) * df3(H3);      dW3 = X2.T @ dH3; db3 = np.sum(dH3, axis=0, keepdims=True)
        dH2 = (dH3 @ W3.T) * df2(H2);      dW2 = X1.T @ dH2; db2 = np.sum(dH2, axis=0, keepdims=True)
        dH1 = (dH2 @ W2.T) * df1(H1);      dW1 = X_cur.T @ dH1; db1 = np.sum(dH1, axis=0, keepdims=True)

        M4 -= lr * dW4; S4 -= lr * (dW4 * Z4); b4 -= lr * db4
        M3 -= lr * dW3; S3 -= lr * (dW3 * Z3); b3 -= lr * db3
        M2 -= lr * dW2; S2 -= lr * (dW2 * Z2); b2 -= lr * db2
        M1 -= lr * dW1; S1 -= lr * (dW1 * Z1); b1 -= lr * db1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    trained = {
        "M1": M1, "Sigma1": S1, "b1": b1,
        "M2": M2, "Sigma2": S2, "b2": b2,
        "M3": M3, "Sigma3": S3, "b3": b3,
        "M4": M4, "Sigma4": S4, "b4": b4,
    }
    return loss_hist, elapsed_ms, trained, Y_hat_last

# Warm-up singkat agar pengukuran waktu stabil
_ = train_variation("Normal Baku", ACTIVATIONS[3][1], n_iters=50)

# Jalankan seluruh 8 kombinasi terkontrol
expected_mses = {
    ("Barisan Aritmetika", "Sigmoid--Sigmoid--Sigmoid"): 0.039201,
    ("Barisan Aritmetika", "Sigmoid--ReLU--Sigmoid"):    0.039206,
    ("Barisan Aritmetika", "Sigmoid--ReLU--ReLU"):       0.039206,
    ("Barisan Aritmetika", "ReLU--ReLU--ReLU"):          0.039206,
    ("Normal Baku",        "Sigmoid--Sigmoid--Sigmoid"): 0.039000,
    ("Normal Baku",        "Sigmoid--ReLU--Sigmoid"):    0.034868,
    ("Normal Baku",        "Sigmoid--ReLU--ReLU"):       0.029522,
    ("Normal Baku",        "ReLU--ReLU--ReLU"):          0.001445,
}

rows_tab1 = []
best_res = None
for init_label in ["Barisan Aritmetika", "Normal Baku"]:
    for act_label, act_fn in ACTIVATIONS:
        l_hist, dt_ms, tr_p, y_last = train_variation(init_label, act_fn)
        mse_end = float(l_hist[-1])
        assert round(mse_end, 6) == expected_mses[(init_label, act_label)], (
            f"MSE tidak cocok pada ({init_label}, {act_label}): {mse_end:.6f}"
        )
        rows_tab1.append({
            "Inisialisasi": init_label,
            "Fungsi Aktivasi": act_label,
            "MSE Akhir": f"{mse_end:.6f}",
            "Waktu Latih (ms)": f"{dt_ms:.2f} ms",
        })
        if init_label == "Normal Baku" and act_label == "ReLU--ReLU--ReLU":
            best_res = (l_hist, dt_ms, tr_p, y_last)

loss_history, train_duration_ms, trained_params, Y_hat_final = best_res

# Verifikasi kesesuaian eksak dengan file .npz tersimpan (jika ada)
npz_path = "trained_params_b12_r3_r1_3hl.npz"
if os.path.exists(npz_path):
    saved_npz = np.load(npz_path)
    for k, v in trained_params.items():
        assert np.allclose(v, saved_npz[k], atol=1e-12), f"Parameter {k} berbeda dengan {npz_path}!"
    print(f"\n[Verifikasi OK] Seluruh 12 array parameter cocok persis dengan '{npz_path}'.")

df_tab1 = pd.DataFrame(rows_tab1)
print("\n=== TABEL 1: PERBANDINGAN NILAI MSE LOSS (L) ===")
print(df_tab1.to_string(index=False))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_1))

    # =========================================================================
    # Cell 2: Bagian 1.3 - Gambar 1 & Gambar 2 (Model Terpilih)
    # =========================================================================
    md_2 = r"""---
## Bagian 1.3: Kurva Pelatihan dan Perbandingan Target vs Prediksi (Gambar 1 & Gambar 2)
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_2))

    code_2 = r"""# Gambar 1: Kurva MSE Loss model terpilih (1000 iterasi)
epochs = np.arange(1, num_epochs + 1)
ms_epochs = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))

ax_lin = axes[0]
ax_lin.plot(epochs, loss_history, color='#d62728', linewidth=1.8, label='MSE Loss')
ax_lin.scatter(ms_epochs, [loss_history[e - 1] for e in ms_epochs], color='black', s=28, zorder=5, label='Kelipatan 100')
ax_lin.set_title('MSE Loss vs Iterasi (Skala Linier, 1 s.d. 1000)', fontsize=11, fontweight='bold')
ax_lin.set_xlabel('Iterasi (Epoch)', fontsize=10)
ax_lin.set_ylabel('MSE Loss', fontsize=10)
ax_lin.grid(True, linestyle=':', alpha=0.6)
ax_lin.legend(fontsize=9, loc='upper right')
ax_lin.text(0.96, 0.76, f'Loss Awal (1): {loss_history[0]:.4f}\nLoss Akhir (1000): {loss_history[-1]:.6f}',
            transform=ax_lin.transAxes, fontsize=9, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.88))

ax_log = axes[1]
ax_log.semilogy(epochs, loss_history, color='#1f77b4', linewidth=1.8, label='MSE Loss (Log Scale)')
ax_log.scatter(ms_epochs, [loss_history[e - 1] for e in ms_epochs], color='black', s=28, zorder=5, label='Kelipatan 100')
ax_log.set_title('MSE Loss vs Iterasi (Skala Logaritmik, 1 s.d. 1000)', fontsize=11, fontweight='bold')
ax_log.set_xlabel('Iterasi (Epoch)', fontsize=10)
ax_log.set_ylabel('MSE Loss (log)', fontsize=10)
ax_log.grid(True, which='both', linestyle=':', alpha=0.6)
ax_log.legend(fontsize=9, loc='upper right')

plt.suptitle('Gambar 1: Kurva MSE Loss model terpilih (1000 iterasi)', fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Gambar 2: Target asli Y vs prediksi Y_hat iterasi ke-1000 (Full & Close-Up 101..110)
samples = np.arange(1, N + 1)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))

ax_all = axes[0]
ax_all.plot(samples, Y.ravel(), '-', color='#1f77b4', alpha=0.75, linewidth=1.0, label=r'$y$ Hitung (Target Asli $Y$)')
ax_all.plot(samples, Y_hat_final.ravel(), '--', color='#d62728', alpha=0.85, linewidth=1.1, label=r'$y$ Prediksi ($\hat{Y}$ Iterasi 1000)')
ax_all.set_title('Seluruh Data ($i = 1$ s.d. $1000$)', fontsize=11, fontweight='bold')
ax_all.set_xlabel('Data ke-$i$', fontsize=10)
ax_all.set_ylabel('Nilai $y$', fontsize=10)
ax_all.grid(True, linestyle=':', alpha=0.6)
ax_all.legend(fontsize=9, loc='best')

ax_sub = axes[1]
cu_start, cu_end = 100, 110
samples_cu1 = samples[cu_start:cu_end]
ax_sub.plot(samples_cu1, Y[cu_start:cu_end, 0], 'o-', color='#1f77b4', linewidth=1.8, markersize=5.2, label=r'$y$ Hitung (Target Asli $Y$)')
ax_sub.plot(samples_cu1, Y_hat_final[cu_start:cu_end, 0], 's--', color='#d62728', linewidth=1.6, markersize=4.8, label=r'$y$ Prediksi ($\hat{Y}$ Iterasi 1000)')
ax_sub.set_title('Close-Up Data ke-101 s.d. 110 ($i = 101$ s.d. $110$)', fontsize=11, fontweight='bold')
ax_sub.set_xlabel('Data ke-$i$', fontsize=10)
ax_sub.set_ylabel('Nilai $y$', fontsize=10)
ax_sub.set_xticks(np.arange(101, 111, 1))
ax_sub.grid(True, linestyle=':', alpha=0.6)
ax_sub.legend(fontsize=9, loc='best')

plt.suptitle('Gambar 2: Target asli Y vs prediksi Y_hat iterasi ke-1000', fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""
    nb.cells.append(nbf.v4.new_code_cell(code_2))

    # =========================================================================
    # Cell 3: Bagian 2, 3.1, & 3.2 - Parameter Terlatih, Forward Pass S=1000 Z, & Tabel 2
    # =========================================================================
    md_3 = r"""---
## Bagian 2 & 3.1–3.2: Parameter Terlatih, Forward Pass 1000 Sampel $Z^{(\ell)}$, dan Tabel Persentil (**Tabel 2**)
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_3))

    code_3 = r"""M1_opt, Sigma1_opt, b1_opt = trained_params["M1"], trained_params["Sigma1"], trained_params["b1"]
M2_opt, Sigma2_opt, b2_opt = trained_params["M2"], trained_params["Sigma2"], trained_params["b2"]
M3_opt, Sigma3_opt, b3_opt = trained_params["M3"], trained_params["Sigma3"], trained_params["b3"]
M4_opt, Sigma4_opt, b4_opt = trained_params["M4"], trained_params["Sigma4"], trained_params["b4"]

print("=== MATRIKS PARAMETER HASIL TRAINING (1000 ITERASI) ===")
for ell in [1, 2, 3, 4]:
    print(f"--- Layer {ell} ---")
    print(f"M^({ell})*:\n{trained_params[f'M{ell}']}")
    print(f"Sigma^({ell})*:\n{trained_params[f'Sigma{ell}']}")
    print(f"b^({ell})*:\n{trained_params[f'b{ell}']}")

# Forward pass S = 1000 sampel Z^(l) ~ N(0, 1) (seed = 1000)
num_mc_samples = 1000
np.random.seed(1000)
Y_hat_mc = np.zeros((num_mc_samples, N, n4), dtype=np.float64)

t_mc_fwd_start = time.perf_counter()
for s in range(num_mc_samples):
    Z1_s = np.random.randn(n0, n1)
    Z2_s = np.random.randn(n1, n2)
    Z3_s = np.random.randn(n2, n3)
    Z4_s = np.random.randn(n3, n4)

    X1_s = relu(X @ (M1_opt + Sigma1_opt * Z1_s) + b1_opt)
    X2_s = relu(X1_s @ (M2_opt + Sigma2_opt * Z2_s) + b2_opt)
    X3_s = relu(X2_s @ (M3_opt + Sigma3_opt * Z3_s) + b3_opt)
    Y_hat_mc[s] = X3_s @ (M4_opt + Sigma4_opt * Z4_s) + b4_opt
mc_fwd_duration_ms = (time.perf_counter() - t_mc_fwd_start) * 1000.0

# Fungsi statistik & persentil from scratch (sesuai Bagian 2.2 laporan)
def hitung_mean_scratch(data_list):
    total = 0.0
    for val in data_list:
        total += float(val)
    return total / len(data_list)

def hitung_std_scratch(data_list, mean_val):
    sum_sq_diff = 0.0
    for val in data_list:
        diff = float(val) - mean_val
        sum_sq_diff += diff * diff
    return math.sqrt(sum_sq_diff / (len(data_list) - 1))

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
perc_values = np.zeros((len(percentiles_list), N), dtype=np.float64)
mean_pred = np.zeros(N, dtype=np.float64)
std_pred = np.zeros(N, dtype=np.float64)

for i in range(N):
    samp = [float(Y_hat_mc[s, i, 0]) for s in range(num_mc_samples)]
    rata2 = hitung_mean_scratch(samp)
    mean_pred[i] = rata2
    std_pred[i] = hitung_std_scratch(samp, rata2)
    samp_urut = sorted(samp)
    for p_idx, q in enumerate(percentiles_list):
        perc_values[p_idx, i] = hitung_persentil_sekolah_scratch(samp_urut, q)
mc_stat_duration_ms = (time.perf_counter() - t_stat_start) * 1000.0

perc_weibull_check = np.percentile(Y_hat_mc[:, :, 0], percentiles_list, axis=0, method='weibull')
max_diff = float(np.max(np.abs(perc_weibull_check - perc_values)))
assert max_diff < 1e-13, f"Selisih persentil scratch vs Weibull terlalu besar: {max_diff}"
print(f"\n[Verifikasi Persentil OK] max |scratch - NumPy Weibull| = {max_diff:.2e}")

df_tab2 = pd.DataFrame({
    "Data": [f"i = {i + 1}" for i in range(10)],
    "y_i": Y[:10, 0],
    "y_bar_hat": mean_pred[:10],
    "s_y_hat": std_pred[:10],
    "P2.5": perc_values[0, :10],
    "P12.5": perc_values[2, :10],
    "P50": perc_values[4, :10],
    "P87.5": perc_values[6, :10],
    "P97.5": perc_values[8, :10],
})
print("\n=== TABEL 2: STATISTIK & PERSENTIL PREDIKSI (10 DATA PERTAMA) ===")
print(df_tab2.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_3))

    # =========================================================================
    # Cell 4: Bagian 3.3 - Visualisasi Pita & Konvergensi Persentil (Gambar 3-7)
    # =========================================================================
    md_4 = r"""---
## Bagian 3.3: Visualisasi Pita Ketidakpastian dan Konvergensi Persentil (**Gambar 3–7**)
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_4))

    code_4 = r"""cu_idx0, cu_idx1 = 100, 110
samples_cu = np.arange(cu_idx0 + 1, cu_idx1 + 1)
y_zoom_min = min(np.min(Y_hat_mc[:50, cu_idx0:cu_idx1, 0]), np.min(perc_values[0, cu_idx0:cu_idx1]), np.min(Y[cu_idx0:cu_idx1, 0])) - 0.05
y_zoom_max = max(np.max(Y_hat_mc[:50, cu_idx0:cu_idx1, 0]), np.max(perc_values[8, cu_idx0:cu_idx1]), np.max(Y[cu_idx0:cu_idx1, 0])) + 0.05

def plot_full_and_closeup(fig_title, band_type=None):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.8))
    for idx, is_zoom in enumerate([False, True]):
        ax = axes[idx]
        x_slice = samples_cu if is_zoom else samples
        sl = slice(cu_idx0, cu_idx1) if is_zoom else slice(0, N)

        for s in range(50):
            ax.plot(x_slice, Y_hat_mc[s, sl, 0], color='#555555',
                    alpha=0.22 if (not is_zoom) else (0.35 if not band_type else 0.25),
                    linewidth=0.6 if not is_zoom else 0.9,
                    label=r'50 Lintasan Sampel Acak $\hat{Y}^{(s)}$' if s == 0 else "")

        if band_type == '75':
            ax.fill_between(x_slice, perc_values[2, sl], perc_values[6, sl],
                            color='#ff7f0e', alpha=0.38, label=r'Pita Ketidakpastian 75% ($P_{12.5} - P_{87.5}$)')
        elif band_type == '95':
            ax.fill_between(x_slice, perc_values[0, sl], perc_values[8, sl],
                            color='#ff7f0e', alpha=0.30, label=r'Pita Ketidakpastian 95% ($P_{2.5} - P_{97.5}$)')

        if not is_zoom:
            ax.plot(x_slice, Y[sl, 0], '-', color='#1f77b4', linewidth=1.0, alpha=0.85, zorder=5, label='Target Asli $Y$')
            ax.plot(x_slice, mean_pred[sl], '--', color='#d62728', linewidth=1.2, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
            ax.plot(x_slice, perc_values[4, sl], ':', color='#2ca02c', linewidth=1.1, zorder=5, label=r'Median Prediksi ($P_{50}$)')
            ax.set_title(f'Tampilan Penuh (Sampel $i = 1$ s.d. ${N}$)', fontsize=11, fontweight='bold')
        else:
            ax.plot(x_slice, Y[sl, 0], 'o-', color='#1f77b4', linewidth=2.0, markersize=5.8, zorder=5, label='Target Asli $Y$')
            ax.plot(x_slice, mean_pred[sl], 's--', color='#d62728', linewidth=1.7, markersize=4.8, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
            ax.plot(x_slice, perc_values[4, sl], '^:', color='#2ca02c', linewidth=1.5, markersize=4.8, zorder=5, label=r'Median Prediksi ($P_{50}$)')
            ax.set_xlim(100.5, 110.5)
            ax.set_ylim(y_zoom_min, y_zoom_max)
            ax.set_xticks(np.arange(101, 111, 1))
            ax.set_title('Close-Up Sampel $i = 101$ s.d. $110$', fontsize=11, fontweight='bold')

        ax.set_xlabel('Sampel Data ($i$)', fontsize=10)
        ax.set_ylabel('Nilai Output ($y$)', fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(fontsize=8.3, loc='best')

    plt.suptitle(fig_title, fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()

# Gambar 3, 4, 5
plot_full_and_closeup('Gambar 3: Prediksi 1000 Sampel Z dengan Plot 50 Lintasan Sampel Acak (Close-Up i = 101..110)', band_type=None)
plot_full_and_closeup('Gambar 4: Pita Ketidakpastian 75% (P12.5 - P87.5)', band_type='75')
plot_full_and_closeup('Gambar 5: Pita Ketidakpastian 95% (P2.5 - P97.5)', band_type='95')

# Gambar 6: Perubahan Persentil Atas & Bawah Tiap Iterasi Z (4 Titik Representatif)
rep_indices = [0, 249, 499, 999]
conv_qs = [2.5, 12.5, 50.0, 87.5, 97.5]
s_all = np.arange(1, num_mc_samples + 1)
rep_conv = np.zeros((len(rep_indices), len(conv_qs), num_mc_samples), dtype=np.float64)

for r_idx, i_data in enumerate(rep_indices):
    sorted_running = []
    for s in range(num_mc_samples):
        bisect.insort(sorted_running, float(Y_hat_mc[s, i_data, 0]))
        for q_idx, q in enumerate(conv_qs):
            rep_conv[r_idx, q_idx, s] = hitung_persentil_sekolah_scratch(sorted_running, q)

fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
axes = axes.flatten()
for r_idx, i_data in enumerate(rep_indices):
    ax = axes[r_idx]
    p25_c, p125_c, p50_c, p875_c, p975_c = rep_conv[r_idx]
    ax.fill_between(s_all, p25_c, p975_c, color='#ff7f0e', alpha=0.18, label=r'Pita 95% ($P_{2.5} - P_{97.5}$)')
    ax.fill_between(s_all, p125_c, p875_c, color='#1f77b4', alpha=0.20, label=r'Pita 75% ($P_{12.5} - P_{87.5}$)')
    ax.plot(s_all, p975_c, color='#d62728', linewidth=1.6, label=r'Pita Atas 95% ($P_{97.5}$)')
    ax.plot(s_all, p875_c, color='#ff7f0e', linestyle='--', linewidth=1.5, label=r'Pita Atas 75% ($P_{87.5}$)')
    ax.plot(s_all, p50_c, color='#2ca02c', linewidth=1.6, label=r'Median ($P_{50}$)')
    ax.plot(s_all, p125_c, color='#1f77b4', linestyle='--', linewidth=1.5, label=r'Pita Bawah 75% ($P_{12.5}$)')
    ax.plot(s_all, p25_c, color='#9467bd', linewidth=1.6, label=r'Pita Bawah 95% ($P_{2.5}$)')
    for val, col in [(p975_c[-1], '#d62728'), (p875_c[-1], '#ff7f0e'),
                     (p125_c[-1], '#1f77b4'), (p25_c[-1], '#9467bd')]:
        ax.axhline(val, color=col, linestyle=':', linewidth=0.9, alpha=0.7)
    ax.set_title(f'Data ke-{i_data + 1} ($y_{{{i_data + 1}}} = {Y[i_data, 0]:.4f}$)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Iterasi Sampel $Z$ ($s$)', fontsize=9.5)
    ax.set_ylabel('Nilai Persentil Prediksi', fontsize=9.5)
    ax.set_xlim(1, num_mc_samples)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=7.8, loc='best', ncol=2)

plt.suptitle('Gambar 6: Perubahan Persentil Atas & Bawah Tiap Iterasi Z (i = 1, 250, 500, 1000)', fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# Gambar 7: Rata-rata Global Persentil Atas/Bawah & Rata-rata Lebar Pita
s_grid = sorted(list(set(list(range(1, 21)) + list(range(25, num_mc_samples + 1, 10)) + [num_mc_samples])))
mean_perc_grid = np.zeros((len(conv_qs), len(s_grid)), dtype=np.float64)
for g_idx, s_val in enumerate(s_grid):
    p_s = np.percentile(Y_hat_mc[:s_val, :, 0], conv_qs, axis=0, method='weibull')
    mean_perc_grid[:, g_idx] = np.mean(p_s, axis=1)

fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.8))
ax_g1 = axes[0]
ax_g1.fill_between(s_grid, mean_perc_grid[0], mean_perc_grid[4], color='#ff7f0e', alpha=0.18, label='Rata-rata Pita 95%')
ax_g1.fill_between(s_grid, mean_perc_grid[1], mean_perc_grid[3], color='#1f77b4', alpha=0.20, label='Rata-rata Pita 75%')
ax_g1.plot(s_grid, mean_perc_grid[4], color='#d62728', linewidth=1.8, label=r'Rata-rata $P_{97.5}$ (Atas 95%)')
ax_g1.plot(s_grid, mean_perc_grid[3], color='#ff7f0e', linestyle='--', linewidth=1.7, label=r'Rata-rata $P_{87.5}$ (Atas 75%)')
ax_g1.plot(s_grid, mean_perc_grid[2], color='#2ca02c', linewidth=1.8, label=r'Rata-rata $P_{50}$ (Median)')
ax_g1.plot(s_grid, mean_perc_grid[1], color='#1f77b4', linestyle='--', linewidth=1.7, label=r'Rata-rata $P_{12.5}$ (Bawah 75%)')
ax_g1.plot(s_grid, mean_perc_grid[0], color='#9467bd', linewidth=1.8, label=r'Rata-rata $P_{2.5}$ (Bawah 95%)')
ax_g1.set_title('Konvergensi Rata-rata Persentil Atas & Bawah ($N = 1000$)', fontsize=11, fontweight='bold')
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
ax_g2.set_title('Konvergensi Rata-rata Lebar Pita ($N = 1000$)', fontsize=11, fontweight='bold')
ax_g2.set_xlabel('Iterasi Sampel $Z$ ($s$)', fontsize=10)
ax_g2.set_ylabel('Rata-rata Lebar Pita', fontsize=10)
ax_g2.set_xlim(1, num_mc_samples)
ax_g2.grid(True, linestyle=':', alpha=0.6)
ax_g2.legend(fontsize=9, loc='best')

plt.suptitle('Gambar 7: Perubahan Rata-rata Persentil Atas/Bawah & Lebar Pita (N = 1000)', fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""
    nb.cells.append(nbf.v4.new_code_cell(code_4))

    # =========================================================================
    # Cell 5: Bagian 4 - Evaluasi Waktu Komputasi (Tabel 3)
    # =========================================================================
    md_5 = r"""---
## Bagian 4: Evaluasi Waktu Komputasi (**Tabel 3**)
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_5))

    code_5 = r"""total_mc_stat_ms = mc_fwd_duration_ms + mc_stat_duration_ms
df_tab3 = pd.DataFrame([
    ("1. Waktu Training (1000 Iterasi, Forward + Backward)", f"{train_duration_ms:.2f} ms ({train_duration_ms/1000:.4f} s)"),
    ("2. Waktu Forward Pass S = 1000 Sampel Z^(l)", f"{mc_fwd_duration_ms:.2f} ms ({mc_fwd_duration_ms/1000:.4f} s)"),
    ("   -> Rata-rata per 1x Forward Pass", f"{mc_fwd_duration_ms/1000:.4f} ms / pass"),
    ("3. Waktu Perhitungan Statistik & Persentil", f"{mc_stat_duration_ms:.2f} ms ({mc_stat_duration_ms/1000:.4f} s)"),
    ("Total Waktu Forward Pass 1000 Sampel + Persentil", f"{total_mc_stat_ms:.2f} ms ({total_mc_stat_ms/1000:.4f} s)"),
], columns=["Tahapan Komputasi", "Waktu Proses"])

print("=== TABEL 3: EVALUASI WAKTU KOMPUTASI ===")
print(df_tab3.to_string(index=False))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_5))

    # =========================================================================
    # Cell 6: Bagian 5 - Testing Interpolasi & Ekstrapolasi (Tabel 4-6, Gambar 8-9)
    # =========================================================================
    md_6 = r"""---
## Bagian 5: Pengujian (*Testing*): Interpolasi ($5$ Data) dan Ekstrapolasi ($5$ Data) (**Tabel 4–6 & Gambar 8–9**)
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_6))

    code_6 = r"""# 1. Data Uji (seed = 2026)
np.random.seed(2026)
X_interp = np.random.uniform(0.0, 1.0, size=(10, 3)).astype(np.float64)[:5]
X_extrap_low = np.random.uniform(-0.2, 0.0, size=(5, 3)).astype(np.float64)[:2]
X_extrap_high = np.random.uniform(1.0, 1.2, size=(5, 3)).astype(np.float64)[:2]
X_extrap_far = np.array([[3.0, 3.0, 3.0]], dtype=np.float64)
X_extrap = np.vstack([X_extrap_low, X_extrap_high, X_extrap_far])

Y_interp = target_fn(X_interp)
Y_extrap = target_fn(X_extrap)

print("X_interp [0, 1]^3:\n", X_interp)
print("\nX_ekstrap [-0.2, 0)^3 U (1, 1.2]^3 U {(3,3,3)}:\n", X_extrap)

def eval_test_mc(X_in, Y_in, S_mc=1000, seed_mc=1000):
    N_t = X_in.shape[0]
    np.random.seed(seed_mc)
    Y_mc_t = np.zeros((S_mc, N_t, 1), dtype=np.float64)

    t0 = time.perf_counter()
    for s in range(S_mc):
        Z1 = np.random.randn(n0, n1)
        Z2 = np.random.randn(n1, n2)
        Z3 = np.random.randn(n2, n3)
        Z4 = np.random.randn(n3, n4)
        X1 = relu(X_in @ (M1_opt + Sigma1_opt * Z1) + b1_opt)
        X2 = relu(X1 @ (M2_opt + Sigma2_opt * Z2) + b2_opt)
        X3 = relu(X2 @ (M3_opt + Sigma3_opt * Z3) + b3_opt)
        Y_mc_t[s] = X3 @ (M4_opt + Sigma4_opt * Z4) + b4_opt
    t_fwd_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    qs_t = [2.5, 12.5, 50.0, 87.5, 97.5]
    P_t = np.zeros((len(qs_t), N_t), dtype=np.float64)
    mean_t = np.zeros(N_t, dtype=np.float64)
    std_t = np.zeros(N_t, dtype=np.float64)
    for i in range(N_t):
        samp = [float(Y_mc_t[s, i, 0]) for s in range(S_mc)]
        m_i = hitung_mean_scratch(samp)
        mean_t[i] = m_i
        std_t[i] = hitung_std_scratch(samp, m_i)
        samp_urut = sorted(samp)
        for q_i, q in enumerate(qs_t):
            P_t[q_i, i] = hitung_persentil_sekolah_scratch(samp_urut, q)
    t_stat_ms = (time.perf_counter() - t1) * 1000.0

    y_vec = Y_in[:, 0]
    mse_t = 0.5 * np.mean((y_vec - mean_t) ** 2)
    w75_t = np.mean(P_t[3] - P_t[1])
    w95_t = np.mean(P_t[4] - P_t[0])
    cov75_t = np.mean((y_vec >= P_t[1]) & (y_vec <= P_t[3])) * 100.0
    cov95_t = np.mean((y_vec >= P_t[0]) & (y_vec <= P_t[4])) * 100.0
    return {
        "Y_mc": Y_mc_t[:, :, 0],
        "y": y_vec, "mean": mean_t, "std": std_t, "P": P_t,
        "mse": mse_t, "w75": w75_t, "w95": w95_t,
        "cov75": cov75_t, "cov95": cov95_t,
        "t_tot_ms": t_fwd_ms + t_stat_ms,
    }

res_interp = eval_test_mc(X_interp, Y_interp)
res_extrap = eval_test_mc(X_extrap, Y_extrap)

# Verifikasi kesesuaian eksak dengan angka pada laporan
assert round(res_interp["mse"], 6) == 0.001666
assert round(res_interp["w75"], 4) == 0.1341
assert round(res_interp["w95"], 4) == 0.2657
assert round(res_extrap["mse"], 6) == 0.047212
assert round(res_extrap["w75"], 4) == 0.5547
assert round(res_extrap["w95"], 4) == 0.9572
assert round(res_extrap["mean"][4], 4) == 2.3452
assert round(res_extrap["std"][4], 4) == 0.6282

def make_test_df(res):
    return pd.DataFrame({
        "Data": [f"i = {i + 1}" for i in range(5)],
        "y_i": res["y"], "y_bar_hat": res["mean"], "s_y_hat": res["std"],
        "P2.5": res["P"][0], "P12.5": res["P"][1], "P50": res["P"][2],
        "P87.5": res["P"][3], "P97.5": res["P"][4],
    })

print("\n=== TABEL 4: HASIL UJI INTERPOLASI (5 DATA) ===")
print(make_test_df(res_interp).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

def plot_test_pita(res, title_fig, prefix_lbl, is_extrap=False):
    x_pts = np.arange(1, 6)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    band_configs = [
        (0, "Pita Ketidakpastian 75% ($P_{12.5} - P_{87.5}$)", res["P"][1], res["P"][3], 0.38),
        (1, "Pita Ketidakpastian 95% ($P_{2.5} - P_{97.5}$)", res["P"][0], res["P"][4], 0.30),
    ]
    for ax_idx, band_label, p_lo, p_hi, alpha_val in band_configs:
        ax = axes[ax_idx]
        for s in range(50):
            ax.plot(x_pts, res["Y_mc"][s], color='#555555', alpha=0.25, linewidth=0.9,
                    label=r'50 Lintasan Sampel Acak $\hat{Y}^{(s)}$' if s == 0 else "")
        ax.fill_between(x_pts, p_lo, p_hi, color='#ff7f0e', alpha=alpha_val, label=band_label)
        ax.plot(x_pts, res["y"], 'o-', color='#1f77b4', linewidth=2.0, markersize=6.2, zorder=5, label='Target Asli $Y$')
        ax.plot(x_pts, res["mean"], 's--', color='#d62728', linewidth=1.7, markersize=5.2, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
        ax.plot(x_pts, res["P"][2], '^:', color='#2ca02c', linewidth=1.5, markersize=5.2, zorder=5, label=r'Median Prediksi ($P_{50}$)')
        if is_extrap:
            ax.axvline(2.5, color='black', linestyle='-.', linewidth=1.0, alpha=0.65, label='Batas Zona Bawah / Atas')
            ax.axvline(4.5, color='#9467bd', linestyle=':', linewidth=1.2, alpha=0.8, label='Batas Titik Jauh $(3,3,3)$')
        ax.set_title(band_label, fontsize=11, fontweight='bold')
        ax.set_xlabel(f'Data Uji {prefix_lbl} ke-$i$', fontsize=10)
        ax.set_ylabel('Nilai Output ($y$)', fontsize=10)
        ax.set_xticks(x_pts)
        ax.set_xlim(0.7, 5.3)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(fontsize=8.0, loc='best')

    plt.suptitle(title_fig, fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()

plot_test_pita(res_interp, "Gambar 8: Pengujian Interpolasi (5 Data, S = 1000 Sampel Z)", "Interpolasi", is_extrap=False)

print("\n=== TABEL 5: HASIL UJI EKSTRAPOLASI (5 DATA) ===")
print(make_test_df(res_extrap).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

plot_test_pita(res_extrap, "Gambar 9: Pengujian Ekstrapolasi (5 Data, S = 1000 Sampel Z)", "Ekstrapolasi", is_extrap=True)

df_tab6 = pd.DataFrame([
    {
        "Skenario": "Interpolasi",
        "Himpunan x": "[0, 1]^3",
        "MSE": f"{res_interp['mse']:.6f}",
        "Lebar 75%": f"{res_interp['w75']:.4f}",
        "Lebar 95%": f"{res_interp['w95']:.4f}",
        "Cakupan 75%": f"{res_interp['cov75']:.0f}%",
        "Cakupan 95%": f"{res_interp['cov95']:.0f}%",
        "Waktu Proses": f"{res_interp['t_tot_ms']:.2f} ms",
    },
    {
        "Skenario": "Ekstrapolasi",
        "Himpunan x": "[-0.2, 0)^3 U (1, 1.2]^3 U {(3,3,3)}",
        "MSE": f"{res_extrap['mse']:.6f}",
        "Lebar 75%": f"{res_extrap['w75']:.4f}",
        "Lebar 95%": f"{res_extrap['w95']:.4f}",
        "Cakupan 75%": f"{res_extrap['cov75']:.0f}%",
        "Cakupan 95%": f"{res_extrap['cov95']:.0f}%",
        "Waktu Proses": f"{res_extrap['t_tot_ms']:.2f} ms",
    },
])
print("\n=== TABEL 6: RINGKASAN PERBANDINGAN INTERPOLASI & EKSTRAPOLASI ===")
print(df_tab6.to_string(index=False))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_6))

    return nb


def main():
    filepath = os.path.join(base_dir, notebook_filename)
    print(f"Membuat dan mengeksekusi {notebook_filename}...")
    nb = build_reproducible_notebook()
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": base_dir}})
    client.execute()
    with open(filepath, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Berhasil disimpan dan dieksekusi: {filepath}")


if __name__ == "__main__":
    main()
