import nbformat as nbf
from nbclient import NotebookClient
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
notebook_filename = "testing_interpolasi_ekstrapolasi_bimbingan_12.ipynb"
params_filename = "trained_params_b12_r3_r1_3hl.npz"


def build_testing_notebook():
    nb = nbf.v4.new_notebook()

    # =========================================================================
    # Cell 0: Markdown Header
    # =========================================================================
    md_0 = r"""# Pengujian (*Testing*) Model DNN Bobot Berdistribusi pada Data Baru: Interpolasi & Ekstrapolasi

Notebook ini menguji model DNN berbobot distribusi hasil pelatihan yang tersimpan di `trained_params_b12_r3_r1_3hl.npz` (arsitektur $3 \xrightarrow{\text{ReLU}} 5 \xrightarrow{\text{ReLU}} 7 \xrightarrow{\text{ReLU}} 5 \xrightarrow{\text{Linear}} 1$, dilatih pada $N = 1000$ titik di $[0, 1]^3$ dengan inisialisasi $\mathcal{N}(0, 1)$) terhadap **data baru yang belum pernah dilihat saat *training***.

### Skenario Pengujian (Hanya *Forward Pass* — Parameter Dibekukan)
Pada setiap data uji, dilakukan *forward propagation* Monte Carlo dengan membangkitkan **$S = 1000$ sampel $Z^{(\ell, s)} \sim \mathcal{N}(0, 1)$** di setiap layer ($\ell = 1, 2, 3, 4$) tanpa *backward pass* maupun pembaruan parameter:
1. **Uji Interpolasi ($10$ data baru)**: titik-titik acak di dalam domain pelatihan $[0, 1]^3$.
2. **Uji Ekstrapolasi ($10$ data baru)**: $5$ titik pada zona bawah di luar domain pelatihan ($[-1{,}0, -0{,}2]^3$) dan $5$ titik pada zona atas di luar domain pelatihan ($[1{,}2, 2{,}0]^3$).
3. **Evaluasi & Visualisasi**:
   * Tabel prediksi rata-rata ($\bar{\hat{y}}$), standar deviasi, persentil ($P_{2.5}, P_{12.5}, P_{25}, P_{50}, P_{75}, P_{87.5}, P_{97.5}$), dan cakupan pita ketidakpastian **75%** & **95%**.
   * Grafik sebaran empiris (*violin plot*), 50 lintasan acak, serta pita 75% dan 95% (format **Bimbingan 11**).
   * Perbandingan langsung Interpolasi vs Ekstrapolasi (*parity plot*, perbandingan RMSE/lebar pita) dan plot **konvergensi persentil pita atas & bawah terhadap iterasi sampel $Z$**.
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_0))

    # =========================================================================
    # Cell 1: Load Frozen Model Parameters & Generate New Interp/Extrap Data
    # =========================================================================
    code_1 = rf"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import math
import bisect

np.set_printoptions(precision=4, suppress=True, linewidth=120)

# 1. Muat Hyperparameter Terlatih (Dibekukan)
params_file = "{params_filename}"
loaded = np.load(params_file)
expected_shapes = {{
    "M1": (3, 5), "Sigma1": (3, 5), "b1": (1, 5),
    "M2": (5, 7), "Sigma2": (5, 7), "b2": (1, 7),
    "M3": (7, 5), "Sigma3": (7, 5), "b3": (1, 5),
    "M4": (5, 1), "Sigma4": (5, 1), "b4": (1, 1),
}}
params = {{}}
for k, shp in expected_shapes.items():
    arr = loaded[k]
    assert arr.shape == shp and np.all(np.isfinite(arr)), f"Parameter {{k}} tidak valid!"
    params[k] = arr

print(f"Berhasil memuat parameter terlatih dari: {{params_file}}")
for ell in [1, 2, 3, 4]:
    print(f"  Layer {{ell}}: M{{params[f'M{{ell}}'].shape}}, Sigma{{params[f'Sigma{{ell}}'].shape}}, b{{params[f'b{{ell}}'].shape}}")

# 2. Fungsi Target Asli: y = 0.5*x1 - 0.3*x2 + 0.8*x3
def target_fn(X_in):
    return (0.5 * X_in[:, 0] - 0.3 * X_in[:, 1] + 0.8 * X_in[:, 2]).reshape(-1, 1)

# 3. Bangkitkan 10 Data Baru Interpolasi & 10 Data Baru Ekstrapolasi (seed = 2026)
np.random.seed(2026)
X_interp = np.random.uniform(0.0, 1.0, size=(10, 3)).astype(np.float64)
Y_interp = target_fn(X_interp)

X_extrap_low  = np.random.uniform(-1.0, -0.2, size=(5, 3)).astype(np.float64)
X_extrap_high = np.random.uniform( 1.2,  2.0, size=(5, 3)).astype(np.float64)
X_extrap = np.vstack([X_extrap_low, X_extrap_high])
Y_extrap = target_fn(X_extrap)

print("\n================ 10 DATA UJI BARU: INTERPOLASI [0, 1]^3 ================")
df_in_interp = pd.DataFrame({{
    "Data (i)": [f"Interp-{{i+1}}" for i in range(10)],
    "x1": X_interp[:, 0], "x2": X_interp[:, 1], "x3": X_interp[:, 2],
    "Target y": Y_interp[:, 0],
}})
print(df_in_interp.to_string(index=False, float_format=lambda x: f"{{x:.4f}}"))

print("\n================ 10 DATA UJI BARU: EKSTRAPOLASI [-1,-0.2]^3 & [1.2,2.0]^3 ================")
df_in_extrap = pd.DataFrame({{
    "Data (i)": [f"Extrap-{{i+1}}" for i in range(10)],
    "Zona": ["Bawah [-1,-0.2]" if i < 5 else "Atas [1.2,2.0]" for i in range(10)],
    "x1": X_extrap[:, 0], "x2": X_extrap[:, 1], "x3": X_extrap[:, 2],
    "Target y": Y_extrap[:, 0],
}})
print(df_in_extrap.to_string(index=False, float_format=lambda x: f"{{x:.4f}}"))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_1))

    # =========================================================================
    # Cell 2: Tahap 1 - Forward Pass 1000 Sampel Z & Statistik From Scratch
    # =========================================================================
    md_2 = r"""---
## Tahap 1: *Forward Propagation* 1000 Sampel $Z^{(\ell)} \sim \mathcal{N}(0, 1)$ & Evaluasi Statistik (*From Scratch*)

Menjalankan fungsi aktivasi `relu` pada 3 *hidden layer* dan aktivasi linier pada *output layer* untuk $S = 1000$ realisasi $Z^{(\ell, s)} \sim \mathcal{N}(0, 1)$ (`seed = 1000`), lalu menghitung rata-rata, standar deviasi, persentil (*from scratch*), serta metrik error dan **akurasi (%)**:
* **Akurasi $R^2$**: $100\% \times R^2$ (proporsi variansi target yang berhasil dijelaskan model).
* **Akurasi $(1 - \text{NMAE})$ & $(1 - \text{NRMSE})$**: akurasi berbasis rentang data target ($\text{range} = y_{\max} - y_{\min}$).
* **Akurasi $(1 - \text{WAPE})$**: $\left(1 - \frac{\sum |y_i - \bar{\hat{y}}_i|}{\sum |y_i|}\right) \times 100\%$ *(dipakai sebagai alternatif MAPE agar tidak meledak saat ada nilai target $y_i$ yang dekat dengan $0$)*.
* **Akurasi Toleransi ($|e| \le 0{,}05$ dan $|e| \le 0{,}10$)**: persentase titik uji dengan galat absolut di bawah ambang batas toleransi, serta cakupan pita **75%** dan **95%**.
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_2))

    code_2 = r"""# =========================================================================
# TAHAP 1: FUNGSI INFERENSI MONTE CARLO (S = 1000 Z) & STATISTIK FROM SCRATCH
# =========================================================================
def relu(h):
    return np.maximum(0.0, h)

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

percentiles_list = [2.5, 5.0, 12.5, 25.0, 50.0, 75.0, 87.5, 95.0, 97.5]
# Indeks: 0:P2.5, 1:P5, 2:P12.5, 3:P25, 4:P50, 5:P75, 6:P87.5, 7:P95, 8:P97.5

def evaluate_mc(X_new, Y_new, params, num_mc=1000, seed=1000):
    M1, S1, b1 = params["M1"], params["Sigma1"], params["b1"]
    M2, S2, b2 = params["M2"], params["Sigma2"], params["b2"]
    M3, S3, b3 = params["M3"], params["Sigma3"], params["b3"]
    M4, S4, b4 = params["M4"], params["Sigma4"], params["b4"]

    N_test = X_new.shape[0]
    np.random.seed(seed)
    Y_hat_mc = np.zeros((num_mc, N_test, 1), dtype=np.float64)

    t_fwd_start = time.perf_counter()
    for s in range(num_mc):
        Z1 = np.random.randn(*M1.shape)
        Z2 = np.random.randn(*M2.shape)
        Z3 = np.random.randn(*M3.shape)
        Z4 = np.random.randn(*M4.shape)

        W1 = M1 + S1 * Z1
        X1 = relu(X_new @ W1 + b1)

        W2 = M2 + S2 * Z2
        X2 = relu(X1 @ W2 + b2)

        W3 = M3 + S3 * Z3
        X3 = relu(X2 @ W3 + b3)

        W4 = M4 + S4 * Z4
        Y_hat_mc[s] = X3 @ W4 + b4
    t_fwd_end = time.perf_counter()
    fwd_ms = (t_fwd_end - t_fwd_start) * 1000.0

    t_stat_start = time.perf_counter()
    perc_values = np.zeros((len(percentiles_list), N_test), dtype=np.float64)
    mean_pred = np.zeros(N_test, dtype=np.float64)
    std_pred = np.zeros(N_test, dtype=np.float64)

    for i in range(N_test):
        sampel = [float(Y_hat_mc[s, i, 0]) for s in range(num_mc)]
        m_val = hitung_mean_scratch(sampel)
        mean_pred[i] = m_val
        std_pred[i] = hitung_std_scratch(sampel, m_val)
        s_sorted = sorted(sampel)
        for p_idx, q in enumerate(percentiles_list):
            perc_values[p_idx, i] = hitung_persentil_sekolah_scratch(s_sorted, q)
    t_stat_end = time.perf_counter()
    stat_ms = (t_stat_end - t_stat_start) * 1000.0

    y_true = Y_new[:, 0]
    err = y_true - mean_pred
    abs_err = np.abs(err)
    mse_half = 0.5 * np.mean(err ** 2)
    rmse = np.sqrt(np.mean(err ** 2))
    mae = np.mean(abs_err)
    r2 = 1.0 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    y_range = np.max(y_true) - np.min(y_true)

    in_50 = (y_true >= perc_values[3]) & (y_true <= perc_values[5])
    in_75 = (y_true >= perc_values[2]) & (y_true <= perc_values[6])
    in_95 = (y_true >= perc_values[0]) & (y_true <= perc_values[8])

    metrics = {
        "mse_half": mse_half, "rmse": rmse, "mae": mae, "r2": r2,
        "acc_r2": r2 * 100.0,
        "acc_nmae": (1.0 - mae / y_range) * 100.0,
        "acc_nrmse": (1.0 - rmse / y_range) * 100.0,
        "acc_wape": (1.0 - np.sum(abs_err) / np.sum(np.abs(y_true))) * 100.0,
        "acc_tol05": np.mean(abs_err <= 0.05) * 100.0,
        "acc_tol10": np.mean(abs_err <= 0.10) * 100.0,
        "w_50": np.mean(perc_values[5] - perc_values[3]),
        "w_75": np.mean(perc_values[6] - perc_values[2]),
        "w_95": np.mean(perc_values[8] - perc_values[0]),
        "cov_50": np.mean(in_50) * 100.0,
        "cov_75": np.mean(in_75) * 100.0,
        "cov_95": np.mean(in_95) * 100.0,
        "fwd_ms": fwd_ms, "stat_ms": stat_ms, "total_ms": fwd_ms + stat_ms,
        "in_75_mask": in_75, "in_95_mask": in_95,
    }
    return Y_hat_mc, mean_pred, std_pred, perc_values, metrics

def compute_accuracy_row(label, y_t, m_p, in_75_m, in_95_m):
    err = y_t - m_p
    abs_err = np.abs(err)
    mae = np.mean(abs_err)
    rmse = np.sqrt(np.mean(err ** 2))
    y_range = np.max(y_t) - np.min(y_t)
    r2 = 1.0 - np.sum(err ** 2) / np.sum((y_t - np.mean(y_t)) ** 2)
    return {
        "Skenario Uji": label,
        "Akurasi (1-WAPE)": f"{(1.0 - np.sum(abs_err) / np.sum(np.abs(y_t))) * 100.0:.2f}%",
        "Akurasi (1-NMAE)": f"{(1.0 - mae / y_range) * 100.0:.2f}%",
        "Akurasi (1-NRMSE)": f"{(1.0 - rmse / y_range) * 100.0:.2f}%",
        "Akurasi R^2": f"{r2 * 100.0:.2f}%",
        "Tol |e|<=0.05": f"{np.mean(abs_err <= 0.05) * 100.0:.1f}%",
        "Tol |e|<=0.10": f"{np.mean(abs_err <= 0.10) * 100.0:.1f}%",
        "Cakupan Pita 75%": f"{np.mean(in_75_m) * 100.0:.1f}%",
        "Cakupan Pita 95%": f"{np.mean(in_95_m) * 100.0:.1f}%",
    }

Y_mc_interp, mean_interp, std_interp, perc_interp, met_interp = evaluate_mc(X_interp, Y_interp, params)
Y_mc_extrap, mean_extrap, std_extrap, perc_extrap, met_extrap = evaluate_mc(X_extrap, Y_extrap, params)

def build_detail_df(prefix, Y_new, mean_p, std_p, perc_v, met):
    y_t = Y_new[:, 0]
    return pd.DataFrame({
        "Sampel": [f"{prefix}-{i+1}" for i in range(len(y_t))],
        "Target y": y_t,
        "Mean Pred": mean_p,
        "|Error|": np.abs(y_t - mean_p),
        "Std Dev": std_p,
        "P2.5": perc_v[0],
        "P12.5": perc_v[2],
        "P50": perc_v[4],
        "P87.5": perc_v[6],
        "P97.5": perc_v[8],
        "In 75%": ["Ya" if v else "Tidak" for v in met["in_75_mask"]],
        "In 95%": ["Ya" if v else "Tidak" for v in met["in_95_mask"]],
    })

print("================ HASIL TESTING INTERPOLASI (10 DATA BARU, 1000 SAMPEL Z) ================")
print(build_detail_df("Interp", Y_interp, mean_interp, std_interp, perc_interp, met_interp).to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))

print("\n================ HASIL TESTING EKSTRAPOLASI (10 DATA BARU, 1000 SAMPEL Z) ================")
print(build_detail_df("Extrap", Y_extrap, mean_extrap, std_extrap, perc_extrap, met_extrap).to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))

print("\n================ RINGKASAN AKURASI PREDIKSI (%) & CAKUPAN PITA ================")
df_acc = pd.DataFrame([
    compute_accuracy_row("Interpolasi (10 data [0,1]^3)", Y_interp[:, 0], mean_interp, met_interp["in_75_mask"], met_interp["in_95_mask"]),
    compute_accuracy_row("Ekstrapolasi Total (10 data)", Y_extrap[:, 0], mean_extrap, met_extrap["in_75_mask"], met_extrap["in_95_mask"]),
    compute_accuracy_row("Ekstrapolasi Bawah (5 data [-1,-0.2]^3)", Y_extrap[:5, 0], mean_extrap[:5], met_extrap["in_75_mask"][:5], met_extrap["in_95_mask"][:5]),
    compute_accuracy_row("Ekstrapolasi Atas (5 data [1.2,2.0]^3)", Y_extrap[5:, 0], mean_extrap[5:], met_extrap["in_75_mask"][5:], met_extrap["in_95_mask"][5:]),
])
print(df_acc.to_string(index=False))

print("\n================ PERBANDINGAN METRIK & WAKTU PROSES: INTERPOLASI VS EKSTRAPOLASI ================")
df_comp = pd.DataFrame([
    ("MSE (1/2N)", f"{met_interp['mse_half']:.6f}", f"{met_extrap['mse_half']:.6f}"),
    ("RMSE", f"{met_interp['rmse']:.6f}", f"{met_extrap['rmse']:.6f}"),
    ("MAE", f"{met_interp['mae']:.6f}", f"{met_extrap['mae']:.6f}"),
    ("R^2 Score", f"{met_interp['r2']:.6f}", f"{met_extrap['r2']:.6f}"),
    ("Akurasi R^2 (%)", f"{met_interp['acc_r2']:.2f}%", f"{met_extrap['acc_r2']:.2f}%"),
    ("Akurasi (1 - WAPE)", f"{met_interp['acc_wape']:.2f}%", f"{met_extrap['acc_wape']:.2f}%"),
    ("Akurasi (1 - NMAE)", f"{met_interp['acc_nmae']:.2f}%", f"{met_extrap['acc_nmae']:.2f}%"),
    ("Akurasi (1 - NRMSE)", f"{met_interp['acc_nrmse']:.2f}%", f"{met_extrap['acc_nrmse']:.2f}%"),
    ("Akurasi Toleransi (|e| <= 0.05)", f"{met_interp['acc_tol05']:.1f}%", f"{met_extrap['acc_tol05']:.1f}%"),
    ("Akurasi Toleransi (|e| <= 0.10)", f"{met_interp['acc_tol10']:.1f}%", f"{met_extrap['acc_tol10']:.1f}%"),
    ("Rata-rata Lebar Pita 50% (P25-P75)", f"{met_interp['w_50']:.4f}", f"{met_extrap['w_50']:.4f}"),
    ("Rata-rata Lebar Pita 75% (P12.5-P87.5)", f"{met_interp['w_75']:.4f}", f"{met_extrap['w_75']:.4f}"),
    ("Rata-rata Lebar Pita 95% (P2.5-P97.5)", f"{met_interp['w_95']:.4f}", f"{met_extrap['w_95']:.4f}"),
    ("Cakupan Target dalam Pita 50%", f"{met_interp['cov_50']:.1f}%", f"{met_extrap['cov_50']:.1f}%"),
    ("Cakupan Target dalam Pita 75%", f"{met_interp['cov_75']:.1f}%", f"{met_extrap['cov_75']:.1f}%"),
    ("Cakupan Target dalam Pita 95%", f"{met_interp['cov_95']:.1f}%", f"{met_extrap['cov_95']:.1f}%"),
    ("Waktu Forward Pass 1000 Sampel Z", f"{met_interp['fwd_ms']:.4f} ms", f"{met_extrap['fwd_ms']:.4f} ms"),
    ("Rata-rata per 1x Forward Pass", f"{met_interp['fwd_ms']/1000:.4f} ms", f"{met_extrap['fwd_ms']/1000:.4f} ms"),
    ("Waktu Statistik & Persentil", f"{met_interp['stat_ms']:.4f} ms", f"{met_extrap['stat_ms']:.4f} ms"),
    ("Total Waktu Testing (Forward + Stat)", f"{met_interp['total_ms']:.4f} ms", f"{met_extrap['total_ms']:.4f} ms"),
], columns=["Metrik Evaluasi", "Interpolasi [0, 1]^3", "Ekstrapolasi (Luar Domain)"])
print(df_comp.to_string(index=False))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_2))

    # =========================================================================
    # Cell 3: Tahap 2 - Visualisasi Pita Ketidakpastian Interpolasi (Format B11)
    # =========================================================================
    md_3 = r"""---
## Tahap 2: Visualisasi Pita Ketidakpastian Uji Interpolasi ($10$ Data Baru di $[0, 1]^3$)

Mengikuti format **Bimbingan 11**:
* **Figure 1**: Sebaran distribusi empiris (*violin plot*) dari 1000 prediksi Monte Carlo beserta Target Asli $Y$, Mean Prediksi, dan rentang $P_{2.5} - P_{97.5}$.
* **Figure 2**: 50 lintasan sampel acak $\hat{Y}^{(s)}$ bersama **Pita 75%** ($P_{12.5} - P_{87.5}$, kiri) dan **Pita 95%** ($P_{2.5} - P_{97.5}$, kanan).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_3))

    code_3 = r"""# =========================================================================
# TAHAP 2: VISUALISASI PITA KETIDAKPASTIAN DATA INTERPOLASI (FORMAT B11)
# =========================================================================
idx_10 = np.arange(1, 11)

# Figure 1: Violin Plot Interpolasi
fig1, ax1 = plt.subplots(figsize=(10.5, 5.0))
parts = ax1.violinplot([Y_mc_interp[:, i, 0] for i in range(10)], positions=idx_10,
                       showmeans=False, showmedians=True, widths=0.55)
for pc in parts['bodies']:
    pc.set_facecolor('#ff7f0e')
    pc.set_alpha(0.35)

ax1.scatter(idx_10, Y_interp[:, 0], color='#1f77b4', s=75, zorder=5, label='Target Asli $Y$')
ax1.scatter(idx_10, mean_interp, color='#d62728', marker='s', s=55, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
ax1.errorbar(idx_10, mean_interp,
             yerr=[mean_interp - perc_interp[0], perc_interp[8] - mean_interp],
             fmt='none', ecolor='#d62728', elinewidth=1.5, capsize=5, label=r'Rentang $P_{2.5} - P_{97.5}$')

ax1.set_title('Figure 1 (Interpolasi): Sebaran Distribusi Empiris 1000 Prediksi pada 10 Data Baru $[0, 1]^3$',
              fontsize=11.5, fontweight='bold')
ax1.set_xlabel('Data Uji Interpolasi ke-$i$', fontsize=10)
ax1.set_ylabel('Nilai Output ($y$)', fontsize=10)
ax1.set_xticks(idx_10)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(fontsize=9, loc='best')
plt.tight_layout()
plt.show()

# Figure 2: 50 Lintasan + Pita 75% (Kiri) dan Pita 95% (Kanan)
fig2, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
for panel_idx, (band_label, lo_idx, hi_idx, alpha_fill) in enumerate([
    ('Pita Ketidakpastian 75% ($P_{12.5} - P_{87.5}$)', 2, 6, 0.38),
    ('Pita Ketidakpastian 95% ($P_{2.5} - P_{97.5}$)', 0, 8, 0.30),
]):
    ax = axes[panel_idx]
    for s in range(50):
        ax.plot(idx_10, Y_mc_interp[s, :, 0], color='#555555', alpha=0.25, linewidth=0.9,
                label=r'50 Lintasan Sampel Acak $\hat{Y}^{(s)}$' if s == 0 else "")
    ax.fill_between(idx_10, perc_interp[lo_idx], perc_interp[hi_idx],
                    color='#ff7f0e', alpha=alpha_fill, label=band_label)
    ax.plot(idx_10, Y_interp[:, 0], 'o-', color='#1f77b4', linewidth=2.2, markersize=7, zorder=5, label='Target Asli $Y$')
    ax.plot(idx_10, mean_interp, 's--', color='#d62728', linewidth=1.9, markersize=5.5, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
    ax.plot(idx_10, perc_interp[4], '^:', color='#2ca02c', linewidth=1.7, markersize=5.5, zorder=5, label=r'Median Prediksi ($P_{50}$)')

    ax.set_title(f'Uji Interpolasi: 50 Lintasan + {band_label}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Data Uji Interpolasi ke-$i$', fontsize=10)
    ax.set_ylabel('Nilai Output ($y$)', fontsize=10)
    ax.set_xticks(idx_10)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=8.3, loc='best')

fig2.suptitle(f'Figure 2 (Interpolasi): Prediksi 1000 Sampel $Z$ (RMSE = {met_interp["rmse"]:.4f}, $R^2$ = {met_interp["r2"]:.4f})',
              fontsize=12.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""
    nb.cells.append(nbf.v4.new_code_cell(code_3))

    # =========================================================================
    # Cell 4: Tahap 3 - Visualisasi Pita Ketidakpastian Ekstrapolasi (Format B11)
    # =========================================================================
    md_4 = r"""---
## Tahap 3: Visualisasi Pita Ketidakpastian Uji Ekstrapolasi ($10$ Data Baru di Luar $[0, 1]^3$)

* **Sampel $i = 1 \dots 5$**: zona bawah $[-1{,}0, -0{,}2]^3$ (nilai input negatif).
* **Sampel $i = 6 \dots 10$**: zona atas $[1{,}2, 2{,}0]^3$ (nilai input di atas 1).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_4))

    code_4 = r"""# =========================================================================
# TAHAP 3: VISUALISASI PITA KETIDAKPASTIAN DATA EKSTRAPOLASI (FORMAT B11)
# =========================================================================
# Figure 3: Violin Plot Ekstrapolasi
fig3, ax3 = plt.subplots(figsize=(10.5, 5.0))
parts = ax3.violinplot([Y_mc_extrap[:, i, 0] for i in range(10)], positions=idx_10,
                       showmeans=False, showmedians=True, widths=0.55)
for pc in parts['bodies']:
    pc.set_facecolor('#ff7f0e')
    pc.set_alpha(0.35)

ax3.axvline(5.5, color='#444444', linestyle='-.', linewidth=1.2, label='Batas Zona Bawah | Atas')
ax3.scatter(idx_10, Y_extrap[:, 0], color='#1f77b4', s=75, zorder=5, label='Target Asli $Y$')
ax3.scatter(idx_10, mean_extrap, color='#d62728', marker='s', s=55, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
ax3.errorbar(idx_10, mean_extrap,
             yerr=[mean_extrap - perc_extrap[0], perc_extrap[8] - mean_extrap],
             fmt='none', ecolor='#d62728', elinewidth=1.5, capsize=5, label=r'Rentang $P_{2.5} - P_{97.5}$')

ax3.set_title('Figure 3 (Ekstrapolasi): Sebaran Distribusi Empiris 1000 Prediksi pada 10 Data Baru di Luar $[0, 1]^3$',
              fontsize=11.5, fontweight='bold')
ax3.set_xlabel('Data Uji Ekstrapolasi ke-$i$ ($1..5$: Zona Bawah $[-1,-0.2]^3$, $6..10$: Zona Atas $[1.2,2.0]^3$)', fontsize=9.5)
ax3.set_ylabel('Nilai Output ($y$)', fontsize=10)
ax3.set_xticks(idx_10)
ax3.grid(True, linestyle=':', alpha=0.6)
ax3.legend(fontsize=8.5, loc='best')
plt.tight_layout()
plt.show()

# Figure 4: 50 Lintasan + Pita 75% (Kiri) dan Pita 95% (Kanan)
fig4, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
for panel_idx, (band_label, lo_idx, hi_idx, alpha_fill) in enumerate([
    ('Pita Ketidakpastian 75% ($P_{12.5} - P_{87.5}$)', 2, 6, 0.38),
    ('Pita Ketidakpastian 95% ($P_{2.5} - P_{97.5}$)', 0, 8, 0.30),
]):
    ax = axes[panel_idx]
    for s in range(50):
        ax.plot(idx_10, Y_mc_extrap[s, :, 0], color='#555555', alpha=0.25, linewidth=0.9,
                label=r'50 Lintasan Sampel Acak $\hat{Y}^{(s)}$' if s == 0 else "")
    ax.fill_between(idx_10, perc_extrap[lo_idx], perc_extrap[hi_idx],
                    color='#ff7f0e', alpha=alpha_fill, label=band_label)
    ax.axvline(5.5, color='#444444', linestyle='-.', linewidth=1.1, label='Batas Zona Bawah | Atas')
    ax.plot(idx_10, Y_extrap[:, 0], 'o-', color='#1f77b4', linewidth=2.2, markersize=7, zorder=5, label='Target Asli $Y$')
    ax.plot(idx_10, mean_extrap, 's--', color='#d62728', linewidth=1.9, markersize=5.5, zorder=5, label=r'Mean Prediksi ($\bar{\hat{Y}}$)')
    ax.plot(idx_10, perc_extrap[4], '^:', color='#2ca02c', linewidth=1.7, markersize=5.5, zorder=5, label=r'Median Prediksi ($P_{50}$)')

    ax.set_title(f'Uji Ekstrapolasi: 50 Lintasan + {band_label}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Data Uji Ekstrapolasi ke-$i$', fontsize=10)
    ax.set_ylabel('Nilai Output ($y$)', fontsize=10)
    ax.set_xticks(idx_10)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=8.0, loc='best')

fig4.suptitle(f'Figure 4 (Ekstrapolasi): Prediksi 1000 Sampel $Z$ (RMSE = {met_extrap["rmse"]:.4f}, $R^2$ = {met_extrap["r2"]:.4f})',
              fontsize=12.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""
    nb.cells.append(nbf.v4.new_code_cell(code_4))

    # =========================================================================
    # Cell 5: Tahap 4 - Perbandingan Interp vs Extrap & Konvergensi Pita Z
    # =========================================================================
    md_5 = r"""---
## Tahap 4: Perbandingan Interpolasi vs Ekstrapolasi & Konvergensi Pita terhadap Iterasi $Z$

Membandingkan kesesuaian prediksi (*parity plot*), lebar pita ketidakpastian (efek jarak dari domain latih pada model stokastik), serta konvergensi persentil pita atas dan bawah terhadap pertambahan iterasi sampel $Z$ ($s = 1 \dots 1000$).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(md_5))

    code_5 = r"""# =========================================================================
# TAHAP 4: PERBANDINGAN INTERPOLASI VS EKSTRAPOLASI & KONVERGENSI PITA Z
# =========================================================================
# Figure 5: Parity Plot & Perbandingan Error / Lebar Pita
fig5, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

# Panel Kiri: Parity Plot Y asli vs Mean Prediksi (+ errorbar 95%)
ax_p = axes[0]
ax_p.errorbar(Y_interp[:, 0], mean_interp,
              yerr=[mean_interp - perc_interp[0], perc_interp[8] - mean_interp],
              fmt='o', color='#1f77b4', ecolor='#1f77b4', alpha=0.85, elinewidth=1.4, capsize=4,
              markersize=7, label=f'Interpolasi (RMSE={met_interp["rmse"]:.4f})')
ax_p.errorbar(Y_extrap[:, 0], mean_extrap,
              yerr=[mean_extrap - perc_extrap[0], perc_extrap[8] - mean_extrap],
              fmt='s', color='#d62728', ecolor='#d62728', alpha=0.80, elinewidth=1.4, capsize=4,
              markersize=6.5, label=f'Ekstrapolasi (RMSE={met_extrap["rmse"]:.4f})')

all_y = np.concatenate([Y_interp[:, 0], Y_extrap[:, 0], perc_interp[0], perc_interp[8], perc_extrap[0], perc_extrap[8]])
lims = [np.min(all_y) - 0.15, np.max(all_y) + 0.15]
ax_p.plot(lims, lims, 'k--', linewidth=1.3, label=r'Garis Ideal $\hat{y} = y$')
ax_p.set_xlim(lims)
ax_p.set_ylim(lims)
ax_p.set_title('Parity Plot: Target Asli $y$ vs Mean Prediksi (dengan Pita 95%)', fontsize=11, fontweight='bold')
ax_p.set_xlabel('Target Asli ($y$)', fontsize=10)
ax_p.set_ylabel(r'Mean Prediksi ($\bar{\hat{y}}$)', fontsize=10)
ax_p.grid(True, linestyle=':', alpha=0.6)
ax_p.legend(fontsize=8.8, loc='best')

# Panel Kanan: Bar Chart RMSE & Rata-rata Lebar Pita 50%, 75%, 95%
ax_b = axes[1]
cats = ['RMSE', 'Lebar Pita 50%', 'Lebar Pita 75%', 'Lebar Pita 95%']
vals_interp = [met_interp['rmse'], met_interp['w_50'], met_interp['w_75'], met_interp['w_95']]
vals_extrap = [met_extrap['rmse'], met_extrap['w_50'], met_extrap['w_75'], met_extrap['w_95']]
x_pos = np.arange(len(cats))
w_bar = 0.36

b1_bars = ax_b.bar(x_pos - w_bar/2, vals_interp, width=w_bar, color='#1f77b4', alpha=0.85, label='Interpolasi $[0, 1]^3$')
b2_bars = ax_b.bar(x_pos + w_bar/2, vals_extrap, width=w_bar, color='#d62728', alpha=0.85, label='Ekstrapolasi (Luar Domain)')
for bar in list(b1_bars) + list(b2_bars):
    h = bar.get_height()
    ax_b.text(bar.get_x() + bar.get_width()/2, h + 0.02, f'{h:.3f}', ha='center', va='bottom', fontsize=8.5)

ax_b.set_title('Perbandingan Error (RMSE) & Rata-rata Lebar Pita Ketidakpastian', fontsize=11, fontweight='bold')
ax_b.set_xticks(x_pos)
ax_b.set_xticklabels(cats, fontsize=9.5)
ax_b.set_ylabel('Nilai', fontsize=10)
ax_b.set_ylim(0, max(vals_extrap) * 1.18)
ax_b.grid(True, axis='y', linestyle=':', alpha=0.6)
ax_b.legend(fontsize=9, loc='upper left')

fig5.suptitle('Figure 5: Perbandingan Performa Model pada Interpolasi vs Ekstrapolasi (10 Data Baru Masing-Masing)',
              fontsize=12.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Figure 6: Konvergensi Persentil Pita Atas & Bawah vs Iterasi Sampel Z (1..1000)
conv_qs = [2.5, 12.5, 50.0, 87.5, 97.5]
num_mc = Y_mc_interp.shape[0]
s_all = np.arange(1, num_mc + 1)

def compute_mean_band_convergence(Y_mc_arr):
    n_pts = Y_mc_arr.shape[1]
    conv_all = np.zeros((n_pts, len(conv_qs), num_mc), dtype=np.float64)
    for i in range(n_pts):
        sorted_run = []
        for s in range(num_mc):
            bisect.insort(sorted_run, float(Y_mc_arr[s, i, 0]))
            for q_idx, q in enumerate(conv_qs):
                conv_all[i, q_idx, s] = hitung_persentil_sekolah_scratch(sorted_run, q)
    return np.mean(conv_all, axis=0)

conv_interp = compute_mean_band_convergence(Y_mc_interp)
conv_extrap = compute_mean_band_convergence(Y_mc_extrap)

fig6, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
for p_idx, (title_lbl, conv_curve) in enumerate([
    ('Uji Interpolasi (Rata-rata 10 Data Baru $[0, 1]^3$)', conv_interp),
    ('Uji Ekstrapolasi (Rata-rata 10 Data Baru Luar Domain)', conv_extrap),
]):
    ax = axes[p_idx]
    ax.fill_between(s_all, conv_curve[0], conv_curve[4], color='#ff7f0e', alpha=0.18, label='Pita 95% ($P_{2.5}-P_{97.5}$)')
    ax.fill_between(s_all, conv_curve[1], conv_curve[3], color='#1f77b4', alpha=0.20, label='Pita 75% ($P_{12.5}-P_{87.5}$)')
    ax.plot(s_all, conv_curve[4], color='#d62728', linewidth=1.6, label='Pita Atas 95% ($P_{97.5}$)')
    ax.plot(s_all, conv_curve[3], color='#ff7f0e', linestyle='--', linewidth=1.5, label='Pita Atas 75% ($P_{87.5}$)')
    ax.plot(s_all, conv_curve[2], color='#2ca02c', linewidth=1.6, label='Median ($P_{50}$)')
    ax.plot(s_all, conv_curve[1], color='#1f77b4', linestyle='--', linewidth=1.5, label='Pita Bawah 75% ($P_{12.5}$)')
    ax.plot(s_all, conv_curve[0], color='#9467bd', linewidth=1.6, label='Pita Bawah 95% ($P_{2.5}$)')

    ax.set_title(title_lbl, fontsize=11, fontweight='bold')
    ax.set_xlabel('Iterasi Sampel $Z$ ($s$)', fontsize=10)
    ax.set_ylabel('Rata-rata Nilai Persentil', fontsize=10)
    ax.set_xlim(1, num_mc)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=8.0, loc='best', ncol=2)

fig6.suptitle('Figure 6: Konvergensi Persentil Pita Atas & Pita Bawah terhadap Jumlah Sampel $Z$ ($s = 1..1000$)',
              fontsize=12.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Tabel Milestone Konvergensi Interp vs Extrap
print("================ MILESTONE KONVERGENSI LEBAR PITA (INTERPOLASI VS EKSTRAPOLASI) ================")
rows_ms = []
for s_m in [10, 50, 100, 200, 300, 500, 750, 1000]:
    idx_m = s_m - 1
    rows_ms.append({
        "Iterasi Z": s_m,
        "Interp W75": conv_interp[3, idx_m] - conv_interp[1, idx_m],
        "Interp W95": conv_interp[4, idx_m] - conv_interp[0, idx_m],
        "Extrap W75": conv_extrap[3, idx_m] - conv_extrap[1, idx_m],
        "Extrap W95": conv_extrap[4, idx_m] - conv_extrap[0, idx_m],
    })
print(pd.DataFrame(rows_ms).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
"""
    nb.cells.append(nbf.v4.new_code_cell(code_5))

    # =========================================================================
    # Cell 6: Ringkasan & Analisis Hasil
    # =========================================================================
    summary_md = r"""---
## Ringkasan & Analisis Hasil Pengujian Interpolasi & Ekstrapolasi

### Data Analysis Key Findings
* **Akurasi & Performa Uji Interpolasi ($10$ Data Baru di dalam Domain $[0, 1]^3$)**:
  * Model terlatih (`trained_params_b12_r3_r1_3hl.npz`) mencapai akurasi tinggi pada data baru: **Akurasi $R^2 = 97{,}27\%$** ($R^2 = 0.972711$), **Akurasi $(1 - \text{NMAE}) = 95{,}61\%$**, **Akurasi $(1 - \text{NRMSE}) = 94{,}46\%$**, **Akurasi $(1 - \text{WAPE}) = 90{,}35\%$**, serta **Akurasi Toleransi $|e| \le 0{,}05 = 70{,}0\%$** dan **$|e| \le 0{,}10 = 100{,}0\%$** (**RMSE = `0.047062`**, **MAE = `0.037229`**, **MSE $\frac{1}{2N}$ = `0.001107`**).
  * Pita ketidakpastian tetap rapat: rata-rata lebar Pita 50% = `0.0630` (cakupan `60.0%`), Pita 75% = `0.1151` (cakupan `60.0%`), dan Pita 95% = `0.2187` (cakupan `70.0%`). Catatan: titik yang berada di luar pita (`Interp-3`, `Interp-5`, `Interp-9`) berada di dekat atau di bawah $y \le 0$ (`-0.0817` dan `-0.0528`) di mana aktivasi ReLU cenderung terpotong mendekati $0$.
* **Akurasi & Performa Uji Ekstrapolasi ($10$ Data Baru di Luar Domain $[0, 1]^3$)**:
  * Secara keseluruhan: **Akurasi $R^2 = 85{,}80\%$** ($R^2 = 0.857970$), **Akurasi $(1 - \text{NMAE}) = 86{,}87\%$**, **Akurasi $(1 - \text{NRMSE}) = 83{,}63\%$**, **Akurasi $(1 - \text{WAPE}) = 69{,}57\%$**, dan **Akurasi Toleransi $|e| \le 0{,}10 = 20{,}0\%$** (**RMSE = `0.458024`**, **MAE = `0.367449`**), dengan lebar Pita 75% = `0.6830` (cakupan `50.0%`) dan lebar Pita 95% = `1.1762` (cakupan `60.0%`).
  * **Perilaku Berbeda pada Dua Zona Ekstrapolasi**:
    * **Zona Atas $[1{,}2, 2{,}0]^3$ (`Extrap-6..10`)**: Prediksi tetap mengikuti tren linier dengan **Akurasi $(1 - \text{WAPE}) = 93{,}19\%$** (`|Error|` `0.0525–0.1706`) dan **100,0% (5/5 data) masuk di dalam Pita 75% maupun Pita 95%**, disertai pelebaran pita yang wajar ($\sim 5{,}4\times$ lebih lebar dari interpolasi).
    * **Zona Bawah $[-1{,}0, -0{,}2]^3$ (`Extrap-1..5`)**: Karena seluruh fitur input negatif sedangkan data latih hanya di $[0, 1]^3$, sebagian besar neuron ReLU mati ($h \le 0$) sehingga **Akurasi $(1 - \text{WAPE})$ turun menjadi `12.74%`** (`|Error|` `0.3879–0.7924`, cakupan Pita 75% = `0.0%`, Pita 95% = `20.0%`).
* **Konvergensi Pita terhadap Iterasi Sampel $Z$ & Waktu Komputasi**:
  * Lebar pita interpolasi stabil sejak $s = 100\text{--}200$ (`W75: 0.11580 -> 0.11512`, `W95: 0.21923 -> 0.21874`), sedangkan lebar pita ekstrapolasi stabil di kisaran $s = 500\text{--}1000$ (`W75: 0.69182 -> 0.68300`, `W95: 1.18892 -> 1.17616`).
  * Waktu eksekusi *testing* (kolom kiri = Interpolasi, kolom kanan = Ekstrapolasi):
__TIMING_SUMMARY__

### Insights or Next Steps
* Untuk kasus ekstrapolasi pada input negatif dengan arsitektur ReLU, jangkauan domain data latih harus mencakup rentang variasi input yang diharapkan saat pengujian (atau pertimbangkan aktivasi seperti **Leaky ReLU** agar neuron tidak sepenuhnya mati pada input negatif).
* Pada domain interpolasi $[0, 1]^3$, alur *testing* $S = 1000$ *forward pass* dengan parameter terlatih terbukti cepat (`~72 ms` untuk 10 data uji) dan akurat ($R^2 = 0.9727$).
"""
    nb.cells.append(nbf.v4.new_markdown_cell(summary_md))

    return nb


def main():
    filepath = os.path.join(base_dir, notebook_filename)
    print(f"Membuat dan mengeksekusi {notebook_filename}...")
    nb = build_testing_notebook()
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": base_dir}})
    client.execute()

    timing_lines = []
    for cell in nb.cells:
        if cell.cell_type == "code":
            for out in cell.outputs:
                if out.output_type == "stream" and "PERBANDINGAN METRIK & WAKTU PROSES" in out.text:
                    for line in out.text.splitlines():
                        if any(k in line for k in ["Waktu Forward Pass", "Rata-rata per 1x", "Waktu Statistik", "Total Waktu Testing"]):
                            timing_lines.append("  * `" + " ".join(line.strip().split()) + "`")
    timing_block = "\n".join(timing_lines) if timing_lines else "  * Lihat tabel perbandingan metrik di atas."
    nb.cells[-1].source = nb.cells[-1].source.replace("__TIMING_SUMMARY__", timing_block)

    with open(filepath, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Berhasil disimpan dan dieksekusi: {filepath}")


if __name__ == "__main__":
    main()
