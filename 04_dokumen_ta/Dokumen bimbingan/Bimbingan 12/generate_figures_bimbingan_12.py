import numpy as np
import matplotlib.pyplot as plt
import os
import math
import bisect
import time

base_dir = os.path.dirname(os.path.abspath(__file__))
fig_dir = os.path.join(base_dir, "figures")
os.makedirs(fig_dir, exist_ok=True)

# 1. Reproduksi Eksak Pelatihan Model Terbaik (N = 1000, 3 Hidden Layers: 5-7-5, All-ReLU, Init N(0,1))
np.random.seed(67)
N = 1000
X = np.random.uniform(0.0, 1.0, size=(N, 3)).astype(np.float64)
Y = (0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.8 * X[:, 2]).reshape(-1, 1)

n0, n1, n2, n3, n4 = 3, 5, 7, 5, 1
lr = 0.01
num_epochs = 1000

def relu(h):
    return np.maximum(0.0, h)

def relu_deriv(h):
    return (h > 0.0).astype(np.float64)

def init_normal_mean(shape):
    return np.random.randn(*shape).astype(np.float64)

def init_normal_sigma(shape, scale=0.1):
    return (scale * np.abs(np.random.randn(*shape))).astype(np.float64)

M1, Sigma1, b1 = init_normal_mean((n0, n1)), init_normal_sigma((n0, n1)), init_normal_mean((1, n1))
M2, Sigma2, b2 = init_normal_mean((n1, n2)), init_normal_sigma((n1, n2)), init_normal_mean((1, n2))
M3, Sigma3, b3 = init_normal_mean((n2, n3)), init_normal_sigma((n2, n3)), init_normal_mean((1, n3))
M4, Sigma4, b4 = init_normal_mean((n3, n4)), init_normal_sigma((n3, n4)), init_normal_mean((1, n4))

loss_history = np.zeros(num_epochs, dtype=np.float64)
Y_hat_final = None

for epoch in range(1, num_epochs + 1):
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

    loss = (0.5 / N) * np.sum((Y - Y_hat) ** 2)
    loss_history[epoch - 1] = loss
    if epoch == num_epochs:
        Y_hat_final = Y_hat.copy()

    dL_dH4 = (1.0 / N) * (Y_hat - Y)
    dL_dW4 = X3.T @ dL_dH4
    dL_db4 = np.sum(dL_dH4, axis=0, keepdims=True)
    dL_dM4 = dL_dW4
    dL_dSigma4 = dL_dW4 * Z4

    dL_dX3 = dL_dH4 @ W4.T
    dL_dH3 = dL_dX3 * relu_deriv(H3)
    dL_dW3 = X2.T @ dL_dH3
    dL_db3 = np.sum(dL_dH3, axis=0, keepdims=True)
    dL_dM3 = dL_dW3
    dL_dSigma3 = dL_dW3 * Z3

    dL_dX2 = dL_dH3 @ W3.T
    dL_dH2 = dL_dX2 * relu_deriv(H2)
    dL_dW2 = X1.T @ dL_dH2
    dL_db2 = np.sum(dL_dH2, axis=0, keepdims=True)
    dL_dM2 = dL_dW2
    dL_dSigma2 = dL_dW2 * Z2

    dL_dX1 = dL_dH2 @ W2.T
    dL_dH1 = dL_dX1 * relu_deriv(H1)
    dL_dW1 = X.T @ dL_dH1
    dL_db1 = np.sum(dL_dH1, axis=0, keepdims=True)
    dL_dM1 = dL_dW1
    dL_dSigma1 = dL_dW1 * Z1

    M4 -= lr * dL_dM4; Sigma4 -= lr * dL_dSigma4; b4 -= lr * dL_db4
    M3 -= lr * dL_dM3; Sigma3 -= lr * dL_dSigma3; b3 -= lr * dL_db3
    M2 -= lr * dL_dM2; Sigma2 -= lr * dL_dSigma2; b2 -= lr * dL_db2
    M1 -= lr * dL_dM1; Sigma1 -= lr * dL_dSigma1; b1 -= lr * dL_db1

# Verifikasi kesesuaian dengan berkas .npz tersimpan
saved = np.load(os.path.join(base_dir, "trained_params_b12_r3_r1_3hl.npz"))
assert np.allclose(M1, saved["M1"]) and np.allclose(M4, saved["M4"]), "Parameter tidak sinkron dengan .npz!"
print(f"Loss[0] = {loss_history[0]:.6f}, Loss[999] = {loss_history[-1]:.6f} (Sinkron dengan .npz)")

# -------------------------------------------------------------------------
# Gambar 1.1: Kurva MSE Loss vs Iterasi (1 s.d. 1000)
# -------------------------------------------------------------------------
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

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "b12_sec1_mse_loss.png"), dpi=220, bbox_inches='tight')
plt.close()

# -------------------------------------------------------------------------
# Gambar 1.2: Data ke-i vs y Hitung (Target) dan y Prediksi (Iterasi 1000)
# -------------------------------------------------------------------------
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

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "b12_sec1_target_vs_pred.png"), dpi=220, bbox_inches='tight')
plt.close()

print("Gambar Section 1 berhasil disimpan ke figures/!")

# =========================================================================
# Section 2: Forward Pass 1000 Sampel Z & Konvergensi Pita Ketidakpastian
# =========================================================================
num_mc_samples = 1000
M1_opt, Sigma1_opt, b1_opt = saved["M1"], saved["Sigma1"], saved["b1"]
M2_opt, Sigma2_opt, b2_opt = saved["M2"], saved["Sigma2"], saved["b2"]
M3_opt, Sigma3_opt, b3_opt = saved["M3"], saved["Sigma3"], saved["b3"]
M4_opt, Sigma4_opt, b4_opt = saved["M4"], saved["Sigma4"], saved["b4"]

np.random.seed(1000)
Y_hat_mc = np.zeros((num_mc_samples, N, n4), dtype=np.float64)
for s in range(num_mc_samples):
    Z1_s = np.random.randn(n0, n1)
    Z2_s = np.random.randn(n1, n2)
    Z3_s = np.random.randn(n2, n3)
    Z4_s = np.random.randn(n3, n4)

    X1_s = relu(X @ (M1_opt + Sigma1_opt * Z1_s) + b1_opt)
    X2_s = relu(X1_s @ (M2_opt + Sigma2_opt * Z2_s) + b2_opt)
    X3_s = relu(X2_s @ (M3_opt + Sigma3_opt * Z3_s) + b3_opt)
    Y_hat_mc[s] = X3_s @ (M4_opt + Sigma4_opt * Z4_s) + b4_opt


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
perc_values = np.percentile(Y_hat_mc[:, :, 0], percentiles_list, axis=0, method='weibull')
mean_pred = np.mean(Y_hat_mc[:, :, 0], axis=0)
std_pred = np.std(Y_hat_mc[:, :, 0], axis=0, ddof=1)

# Helper plot 50 lintasan + pita (Full & Close-up i = 101..110)
cu_idx0, cu_idx1 = 100, 110
samples_cu = np.arange(cu_idx0 + 1, cu_idx1 + 1)
y_zoom_min = min(np.min(Y_hat_mc[:50, cu_idx0:cu_idx1, 0]), np.min(perc_values[0, cu_idx0:cu_idx1]), np.min(Y[cu_idx0:cu_idx1, 0])) - 0.05
y_zoom_max = max(np.max(Y_hat_mc[:50, cu_idx0:cu_idx1, 0]), np.max(perc_values[8, cu_idx0:cu_idx1]), np.max(Y[cu_idx0:cu_idx1, 0])) + 0.05


def export_full_and_closeup(out_name, band_type=None):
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

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, out_name), dpi=220, bbox_inches='tight')
    plt.close()


export_full_and_closeup("b12_sec2_lintasan.png", band_type=None)
export_full_and_closeup("b12_sec2_pita75.png", band_type='75')
export_full_and_closeup("b12_sec2_pita95.png", band_type='95')

# Figure Conv 1: 2x2 Grid 4 Titik Data Representatif (Iterasi s vs Persentil Atas & Bawah)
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
    p25_curve = rep_conv[r_idx, 0]
    p125_curve = rep_conv[r_idx, 1]
    p50_curve = rep_conv[r_idx, 2]
    p875_curve = rep_conv[r_idx, 3]
    p975_curve = rep_conv[r_idx, 4]

    ax.fill_between(s_all, p25_curve, p975_curve, color='#ff7f0e', alpha=0.18, label=r'Pita 95% ($P_{2.5} - P_{97.5}$)')
    ax.fill_between(s_all, p125_curve, p875_curve, color='#1f77b4', alpha=0.20, label=r'Pita 75% ($P_{12.5} - P_{87.5}$)')

    ax.plot(s_all, p975_curve, color='#d62728', linewidth=1.6, label=r'Pita Atas 95% ($P_{97.5}$)')
    ax.plot(s_all, p875_curve, color='#ff7f0e', linestyle='--', linewidth=1.5, label=r'Pita Atas 75% ($P_{87.5}$)')
    ax.plot(s_all, p50_curve, color='#2ca02c', linewidth=1.6, label=r'Median ($P_{50}$)')
    ax.plot(s_all, p125_curve, color='#1f77b4', linestyle='--', linewidth=1.5, label=r'Pita Bawah 75% ($P_{12.5}$)')
    ax.plot(s_all, p25_curve, color='#9467bd', linewidth=1.6, label=r'Pita Bawah 95% ($P_{2.5}$)')

    for val, col in [(p975_curve[-1], '#d62728'), (p875_curve[-1], '#ff7f0e'),
                     (p125_curve[-1], '#1f77b4'), (p25_curve[-1], '#9467bd')]:
        ax.axhline(val, color=col, linestyle=':', linewidth=0.9, alpha=0.7)

    ax.set_title(f'Data ke-{i_data + 1} ($y_{{{i_data + 1}}} = {Y[i_data, 0]:.4f}$)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Iterasi Sampel $Z$ ($s$)', fontsize=9.5)
    ax.set_ylabel('Nilai Persentil Prediksi', fontsize=9.5)
    ax.set_xlim(1, num_mc_samples)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=7.8, loc='best', ncol=2)

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "b12_sec2_conv_rep.png"), dpi=220, bbox_inches='tight')
plt.close()

# Figure Conv 2: Rata-rata Global Persentil Atas/Bawah & Lebar Pita (N = 1000)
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

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "b12_sec2_conv_global.png"), dpi=220, bbox_inches='tight')
plt.close()

print("5 Gambar Section 2 berhasil disimpan ke figures/!")


def fmt_num(val, dec=4):
    return f"{val:.{dec}f}".replace(".", "{,}")


def to_bmatrix(arr, dec=4, indent="        "):
    rows = [indent + "    " + " & ".join(fmt_num(x, dec) for x in r) for r in arr]
    return "\\begin{bmatrix}\n" + " \\\\\n".join(rows) + "\n" + indent + "\\end{bmatrix}"


def to_row_vec(arr, dec=4):
    return "\\begin{bmatrix} " + " & ".join(fmt_num(x, dec) for x in arr.ravel()) + " \\end{bmatrix}"


print("\n=== TRAINED MATRICES LATEX ===")
for ell in [1, 2, 3, 4]:
    M, S, b = saved[f"M{ell}"], saved[f"Sigma{ell}"], saved[f"b{ell}"]
    if ell == 4:
        print(f"M^{{({ell})*}} &= {to_row_vec(M)}^T \\\\[0.3em]")
        print(f"\\Sigma^{{({ell})*}} &= {to_row_vec(S)}^T, \\qquad \\mathbf{{b}}^{{({ell})*}} = {to_row_vec(b)}")
    elif ell == 2:
        print(f"M^{{({ell})*}} &= {to_bmatrix(M)} \\\\[0.3em]")
        print(f"\\Sigma^{{({ell})*}} &= {to_bmatrix(S)} \\\\[0.3em]")
        print(f"\\mathbf{{b}}^{{({ell})*}} &= {to_row_vec(b)} \\\\[0.4em]")
    else:
        print(f"M^{{({ell})*}} &= {to_bmatrix(M)}, \\quad \\Sigma^{{({ell})*}} = {to_bmatrix(S)} \\\\[0.3em]")
        print(f"\\mathbf{{b}}^{{({ell})*}} &= {to_row_vec(b)} \\\\[0.4em]")

print("\n=== TABLE 10 PERTAMA LATEX ===")
for i in range(10):
    vals = [
        f"$i = {i + 1}$",
        fmt_num(Y[i, 0]),
        fmt_num(mean_pred[i]),
        fmt_num(std_pred[i]),
        fmt_num(perc_values[0, i]),
        fmt_num(perc_values[2, i]),
        fmt_num(perc_values[4, i]),
        fmt_num(perc_values[6, i]),
        fmt_num(perc_values[8, i]),
    ]
    print("        " + " & ".join(vals) + " \\\\")

# =========================================================================
# Section 5: Pengujian (Testing) Interpolasi (5 Data) & Ekstrapolasi (5 Data)
# =========================================================================
np.random.seed(2026)
X_interp = np.random.uniform(0.0, 1.0, size=(10, 3)).astype(np.float64)[:5]
X_extrap_low = np.random.uniform(-0.2, 0.0, size=(5, 3)).astype(np.float64)[:2]
X_extrap_high = np.random.uniform(1.0, 1.2, size=(5, 3)).astype(np.float64)[:2]
X_extrap_far = np.array([[3.0, 3.0, 3.0]], dtype=np.float64)
X_extrap = np.vstack([X_extrap_low, X_extrap_high, X_extrap_far])


def target_fn(X_in):
    return (0.5 * X_in[:, 0] - 0.3 * X_in[:, 1] + 0.8 * X_in[:, 2]).reshape(-1, 1)


Y_interp = target_fn(X_interp)
Y_extrap = target_fn(X_extrap)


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
        samp_sorted = sorted(samp)
        for q_i, q in enumerate(qs_t):
            P_t[q_i, i] = hitung_persentil_sekolah_scratch(samp_sorted, q)
    t_stat_ms = (time.perf_counter() - t1) * 1000.0

    y_vec = Y_in[:, 0]
    mse_t = 0.5 * np.mean((y_vec - mean_t) ** 2)
    w75_t = np.mean(P_t[3] - P_t[1])
    w95_t = np.mean(P_t[4] - P_t[0])
    cov75_t = np.mean((y_vec >= P_t[1]) & (y_vec <= P_t[3])) * 100.0
    cov95_t = np.mean((y_vec >= P_t[0]) & (y_vec <= P_t[4])) * 100.0
    return {
        "Y_mc": Y_mc_t[:, :, 0],
        "y": y_vec,
        "mean": mean_t,
        "std": std_t,
        "P": P_t,
        "mse": mse_t,
        "w75": w75_t,
        "w95": w95_t,
        "cov75": cov75_t,
        "cov95": cov95_t,
        "t_fwd_ms": t_fwd_ms,
        "t_stat_ms": t_stat_ms,
        "t_tot_ms": t_fwd_ms + t_stat_ms,
    }


res_interp = eval_test_mc(X_interp, Y_interp)
res_extrap = eval_test_mc(X_extrap, Y_extrap)


def export_test_pita(res, out_name, prefix_label, is_extrap=False):
    x_pts = np.arange(1, len(res["y"]) + 1)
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
        ax.set_xlabel(f'Data Testing {prefix_label} ke-$i$', fontsize=10)
        ax.set_ylabel('Nilai Output ($y$)', fontsize=10)
        ax.set_xticks(x_pts)
        ax.set_xlim(0.7, 5.3)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(fontsize=8.0, loc='best')

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, out_name), dpi=220, bbox_inches='tight')
    plt.close()


export_test_pita(res_interp, "b12_sec5_interp_pita.png", "Interpolasi", is_extrap=False)
export_test_pita(res_extrap, "b12_sec5_extrap_pita.png", "Ekstrapolasi", is_extrap=True)
print("2 Gambar Section 5 berhasil disimpan ke figures/!")

print("\n=== X_INTERP & X_EXTRAP LATEX ===")
print("X_{\\text{interp}} &= " + to_bmatrix(X_interp, 4, "    "))
print("X_{\\text{ekstrap}} &= " + to_bmatrix(X_extrap, 4, "    "))

for name, res in [("INTERPOLASI", res_interp), ("EKSTRAPOLASI", res_extrap)]:
    print(f"\n=== TABEL {name} LATEX ===")
    for i in range(5):
        vals = [
            f"$i = {i + 1}$",
            fmt_num(res["y"][i]),
            fmt_num(res["mean"][i]),
            fmt_num(res["std"][i]),
            fmt_num(res["P"][0, i]),
            fmt_num(res["P"][1, i]),
            fmt_num(res["P"][2, i]),
            fmt_num(res["P"][3, i]),
            fmt_num(res["P"][4, i]),
        ]
        print("        " + " & ".join(vals) + " \\\\")
    print(
        f"SUMMARY {name}: MSE={res['mse']:.6f}, W75={res['w75']:.4f}, W95={res['w95']:.4f}, "
        f"Cov75={res['cov75']:.0f}%, Cov95={res['cov95']:.0f}%, "
        f"fwd={res['t_fwd_ms']:.2f} ms, stat={res['t_stat_ms']:.2f} ms, tot={res['t_tot_ms']:.2f} ms"
    )
