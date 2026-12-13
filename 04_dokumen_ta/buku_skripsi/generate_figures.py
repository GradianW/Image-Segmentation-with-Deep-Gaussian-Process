"""
Generate print-friendly (grayscale-safe) vector PDF figures and PNG previews
for Bab II and Bab III of the thesis, sized for crisp readability on A4 print.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
PREVIEW_DIR = os.path.join(os.path.dirname(__file__), "_fig_previews")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10.5,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
})


def save_fig(fig, name):
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    png_path = os.path.join(PREVIEW_DIR, f"{name}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {pdf_path}")


def draw_box(ax, x, y, w, h, text, fc="#F4F4F4", ec="#222222", lw=1.1,
             fontsize=9.5, ls="-", bold=False, text_color="#111111"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, color=text_color,
            linespacing=1.25)


def draw_diamond(ax, cx, cy, w, h, text, fc="#EFEFEF", ec="#222222",
                 lw=1.1, fontsize=10):
    pts = np.array([
        [cx, cy + h / 2],
        [cx + w / 2, cy],
        [cx, cy - h / 2],
        [cx - w / 2, cy],
    ])
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
            color="#111111", linespacing=1.2)


def draw_oval(ax, x, y, w, h, text, fc="#E2E2E2", ec="#222222", lw=1.2,
              fontsize=10.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.3",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="#111111")


def draw_arrow(ax, x1, y1, x2, y2, label="", label_pos=(0, 0),
               ls="-", lw=1.15, color="#222222", fontsize=9.2, rad=0.0):
    style = f"arc3,rad={rad}" if rad != 0 else "arc3,rad=0"
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.36",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=style, shrinkA=0, shrinkB=0
        )
    )
    if label:
        lx, ly = label_pos
        ax.text(lx, ly, label, ha="center", va="center", fontsize=fontsize,
                color="#111111")


def draw_elbow_arrow(ax, pts, lw=1.15, color="#222222"):
    """Draw a multi-segment polyline ending with an arrowhead at the last segment."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    ax.plot(xs, ys, color=color, lw=lw)
    draw_arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], lw=lw, color=color)


# =========================================================================
# 1. fig_conv2d_padding (Serpentine / berbelok ke bawah)
# =========================================================================
def make_conv2d_padding():
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 9.6)
    ax.axis("off")

    # --- ROW 1 (Top): Input A^(0) -> Lapis 1 -> ... -> turn down ---
    for dx, dy, fc in [(0.26, 0.26, "#FAFAFA"), (0.13, 0.13, "#EFEFEF"), (0.0, 0.0, "#E4E4E4")]:
        rect = patches.Rectangle((0.45 + dx, 7.25 + dy), 1.65, 1.55,
                                 facecolor=fc, edgecolor="#222222", linewidth=1.0)
        ax.add_patch(rect)
    ax.text(1.28, 8.02, "Tensor\nMasukan\n" + r"$A^{(0)}$",
            ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(1.38, 6.82, r"$A^{(0)} \in \mathbb{R}^{H \times W \times C_0}$",
            ha="center", va="center", fontsize=9.2)

    draw_arrow(ax, 2.42, 8.02, 3.15, 8.02)

    draw_box(ax, 3.22, 7.20, 2.75, 1.65,
             "Lapisan 1\n"
             + r"Kernel $k_1 \times k_1$, $C_1$ filter" + "\n"
             + r"$A^{(1)} \in \mathbb{R}^{H \times W \times C_1}$",
             fc="#F2F2F2", fontsize=9.3)

    draw_arrow(ax, 6.04, 8.02, 6.72, 8.02)
    ax.text(7.10, 8.02, r"$\cdots$", ha="center", va="center",
            fontsize=18, fontweight="bold", color="#333333")

    # Elbow arrow turning down into the dashed box
    draw_elbow_arrow(ax, [(7.48, 8.02), (8.75, 8.02), (8.75, 6.22)])

    # --- ROW 2 (Middle): Dashed box for general Layer r ---
    outer = FancyBboxPatch(
        (0.25, 2.85), 9.70, 3.25,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#FAFAFA", edgecolor="#444444", linewidth=1.2, linestyle="--"
    )
    ax.add_patch(outer)
    ax.text(5.10, 5.82,
            r"Operasi Umum Lapisan ke-$r$ ($r \in \{1, \dots, L_{\mathrm{conv}}\}$: Kernel $k_r \times k_r$, $C_r$ filter, $s = 1$)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#111111")

    # 3a. Zero-padding & Patch
    draw_box(ax, 0.48, 3.55, 2.72, 1.90,
             r"$\mathit{Zero\text{-}Padding}$" + "\n"
             + "& Matriks Potongan Lokal\n\n"
             + r"$\tilde{A}^{(r-1)} \rightarrow P^{(r)}$" + "\n"
             + r"$P^{(r)} \in \mathbb{R}^{N_{\mathrm{out}} \times (k_r^2 C_{r-1})}$",
             fc="#EFEFEF", fontsize=8.8)

    draw_arrow(ax, 3.26, 4.50, 3.65, 4.50)

    # 3b. Konvolusi & ReLU
    draw_box(ax, 3.72, 3.55, 3.15, 1.90,
             "Konvolusi & ReLU\n\n"
             + r"$U^{(r)} = P^{(r)} F^{(r)} + \mathbf{1}\mathbf{b}_c^{(r)}$" + "\n"
             + r"$V^{(r)} = f_{\mathrm{ReLU}}(U^{(r)})$" + "\n"
             + r"$F^{(r)} \in \mathbb{R}^{(k_r^2 C_{r-1}) \times C_r}$",
             fc="#E6E6E6", fontsize=8.8)

    draw_arrow(ax, 6.93, 4.50, 7.32, 4.50)

    # 3c. Reshape to 2D grid
    draw_box(ax, 7.39, 3.55, 2.34, 1.90,
             "Penataan Ulang\nke Kisi 2D\n\n"
             + r"$A^{(r)} \in \mathbb{R}_{\geq 0}^{H \times W \times C_r}$",
             fc="#EFEFEF", fontsize=8.8)

    ax.text(5.10, 3.12,
            r"$\mathit{Zero\text{-}padding}$ penjaga resolusi ($H_{\mathrm{out}} = H$, $W_{\mathrm{out}} = W$) — $\mathit{receptive\ field}$ meluas tiap lapis",
            ha="center", va="center", fontsize=8.5, color="#333333")

    # --- ROW 3 (Bottom): Turn down from dashed box -> ... -> Keluaran L_conv ---
    draw_elbow_arrow(ax, [(1.85, 2.77), (1.85, 1.45), (3.15, 1.45)])
    ax.text(3.52, 1.45, r"$\cdots$", ha="center", va="center",
            fontsize=18, fontweight="bold", color="#333333")
    draw_arrow(ax, 3.90, 1.45, 4.72, 1.45)

    for dx, dy, fc in [(0.26, 0.26, "#F5F5F5"), (0.13, 0.13, "#E8E8E8"), (0.0, 0.0, "#DCDCDC")]:
        rect = patches.Rectangle((4.82 + dx, 0.55 + dy), 1.85, 1.65,
                                 facecolor=fc, edgecolor="#222222", linewidth=1.0)
        ax.add_patch(rect)
    ax.text(5.74, 1.38, "Keluaran\nLapisan " + r"$L_{\mathrm{conv}}$" + "\n" + r"$V^{(L_{\mathrm{conv}})}$",
            ha="center", va="center", fontsize=9.4, fontweight="bold")
    ax.text(8.42, 1.38,
            r"$V^{(L_{\mathrm{conv}})} \in \mathbb{R}_{\geq 0}^{N_{\mathrm{out}} \times C_{L_{\mathrm{conv}}}}$" + "\n\n"
            + r"(atau $A^{(L_{\mathrm{conv}})} \in \mathbb{R}_{\geq 0}^{H \times W \times C_{L_{\mathrm{conv}}}}$)",
            ha="center", va="center", fontsize=9.1)

    save_fig(fig, "fig_conv2d_padding")


# =========================================================================
# 2. fig_aktivasi_relu_sigmoid (Vertikal 2x1, tulisan diperbesar)
# =========================================================================
def make_aktivasi_relu_sigmoid():
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 6.8))
    h = np.linspace(-6, 6, 400)

    # Panel 1: Sigmoid
    ax = axes[0]
    sig = 1.0 / (1.0 + np.exp(-h))
    dsig = sig * (1.0 - sig)
    ax.plot(h, sig, color="#111111", lw=2.2, label=r"$f_{\mathrm{sig}}(h)$")
    ax.plot(h, dsig, color="#555555", lw=1.8, ls="--", label=r"$f'_{\mathrm{sig}}(h)$")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axhline(1, color="#999999", lw=0.8, ls=":")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.scatter([0], [0.25], color="#333333", s=30, zorder=5)
    ax.annotate(r"maks $= 0{,}25$", xy=(0, 0.25), xytext=(1.2, 0.36),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
                fontsize=10)
    ax.set_title(r"(a) Fungsi Aktivasi $\mathit{Sigmoid}$ dan Turunannya", fontsize=11.5, pad=8)
    ax.set_xlabel(r"$h$", fontsize=10.5)
    ax.set_ylabel("Nilai fungsi", fontsize=10.5)
    ax.tick_params(labelsize=9.5)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.08, 1.12)
    ax.grid(True, linestyle=":", alpha=0.45, color="#AAAAAA")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=10)

    # Panel 2: ReLU
    ax = axes[1]
    relu = np.maximum(0.0, h)
    ax.plot(h, relu, color="#111111", lw=2.2, label=r"$f_{\mathrm{ReLU}}(h)$")
    h_neg = h[h <= 0]
    h_pos = h[h > 0]
    ax.plot(h_neg, np.zeros_like(h_neg), color="#555555", lw=1.8, ls="--",
            label=r"$f'_{\mathrm{ReLU}}(h)$")
    ax.plot(h_pos, np.ones_like(h_pos), color="#555555", lw=1.8, ls="--")
    ax.scatter([0], [0], color="#333333", s=30, zorder=5)
    ax.scatter([0], [1], facecolors="white", edgecolors="#333333", s=32, zorder=5, lw=1.3)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_title(r"(b) Fungsi Aktivasi $\mathit{ReLU}$ dan Turunannya", fontsize=11.5, pad=8)
    ax.set_xlabel(r"$h$", fontsize=10.5)
    ax.set_ylabel("Nilai fungsi", fontsize=10.5)
    ax.tick_params(labelsize=9.5)
    ax.set_xlim(-4, 4)
    ax.set_ylim(-0.25, 4.2)
    ax.grid(True, linestyle=":", alpha=0.45, color="#AAAAAA")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=10)

    fig.tight_layout(h_pad=2.2)
    save_fig(fig, "fig_aktivasi_relu_sigmoid")


# =========================================================================
# 3. fig_arsitektur_dnn (Vertikal: atas ke bawah)
# =========================================================================
def make_arsitektur_dnn():
    fig, ax = plt.subplots(figsize=(6.4, 7.0))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    layer_ys = [9.2, 7.1, 4.7, 2.6, 0.7]
    layer_counts = [4, 5, 5, 3, 1]
    layer_labels = [
        "Masukan\n" + r"$X^{(0)} \in \mathbb{R}^{N \times n_0}$",
        "Lapisan Tersembunyi 1\n" + r"$X^{(1)} = f_{\mathrm{ReLU}}(H^{(1)})$",
        r"Lapisan Tersembunyi $\ell$" + "\n" + r"$X^{(\ell)} = f_{\mathrm{ReLU}}(H^{(\ell)})$",
        r"Lapisan Tersembunyi $L_{\mathrm{DNN}}-1$" + "\n" + r"$X^{(L_{\mathrm{DNN}}-1)} = f_{\mathrm{ReLU}}(H^{(L_{\mathrm{DNN}}-1)})$",
        "Lapisan Keluaran\n" + r"$\hat{Y} = f_{\mathrm{sig}}(H^{(L_{\mathrm{DNN}})})$",
    ]

    node_positions = []
    cx_nodes = 6.15
    for li, (ly, count) in enumerate(zip(layer_ys, layer_counts)):
        xs = np.linspace(cx_nodes - 1.75, cx_nodes + 1.75, count) if count > 1 else [cx_nodes]
        pts = []
        for lx in xs:
            if li == 0:
                fc = "#F5F5F5"
            elif li == len(layer_ys) - 1:
                fc = "#D4D4D4"
            else:
                fc = "#E8E8E8"
            circ = patches.Circle((lx, ly), 0.27, facecolor=fc, edgecolor="#222222", lw=1.15, zorder=4)
            ax.add_patch(circ)
            pts.append((lx, ly))
        node_positions.append(pts)
        ax.text(1.90, ly, layer_labels[li], ha="center", va="center",
                fontsize=9.2, linespacing=1.28)

    # Connections between layers (skip dots between layer 1 and l)
    for li in range(len(layer_ys) - 1):
        if li == 1:
            ax.text(cx_nodes, (layer_ys[1] + layer_ys[2]) / 2, r"$\vdots$",
                    fontsize=20, ha="center", va="center")
            continue
        for (x1, y1) in node_positions[li]:
            for (x2, y2) in node_positions[li + 1]:
                ax.plot([x1, x2], [y1 - 0.27, y2 + 0.27], color="#777777", lw=0.75, zorder=2)

    # Weight and bias annotations on the right
    ax.text(9.20, (layer_ys[0] + layer_ys[1]) / 2,
            r"$W^{(1)} \in \mathbb{R}^{n_0 \times n_1}$" + "\n" + r"$\mathbf{b}^{(1)}$",
            ha="center", va="center", fontsize=9.4, linespacing=1.25)
    ax.text(9.20, (layer_ys[2] + layer_ys[3]) / 2,
            r"$W^{(L_{\mathrm{DNN}}-1)}$" + "\n" + r"$\mathbf{b}^{(L_{\mathrm{DNN}}-1)}$",
            ha="center", va="center", fontsize=9.4, linespacing=1.25)
    ax.text(9.20, (layer_ys[3] + layer_ys[4]) / 2,
            r"$W^{(L_{\mathrm{DNN}})} \in \mathbb{R}^{n_{L_{\mathrm{DNN}}-1} \times n_{L_{\mathrm{DNN}}}}$" + "\n" + r"$\mathbf{b}^{(L_{\mathrm{DNN}})}$",
            ha="center", va="center", fontsize=9.1, linespacing=1.25)

    save_fig(fig, "fig_arsitektur_dnn")


# =========================================================================
# 4. fig_reparam_trick (Bersandingan atas-bawah)
# =========================================================================
def make_reparam_trick():
    fig, ax = plt.subplots(figsize=(6.4, 6.8))
    ax.set_xlim(0, 9.2)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    # --- Top panel: Direct sampling (broken gradient) ---
    ax.text(4.6, 9.35, r"(a) Pengambilan Sampel Langsung",
            ha="center", va="center", fontsize=11, fontweight="bold")
    draw_box(ax, 0.55, 7.15, 2.35, 1.15,
             r"$M^{(\ell)},\ \Sigma^{(\ell)}$" + "\n(Parameter)", fc="#F2F2F2", fontsize=9.8)
    draw_box(ax, 3.75, 7.15, 2.65, 1.15,
             r"$W^{(\ell)} \sim \mathcal{N}(M^{(\ell)}, \dots)$" + "\n(Operasi Acak)",
             fc="#E0E0E0", ls="--", fontsize=9.5)
    draw_box(ax, 7.25, 7.15, 1.45, 1.15,
             r"$\mathcal{L}$", fc="#F2F2F2", fontsize=10.5)

    # Forward arrows (top)
    draw_arrow(ax, 2.96, 7.92, 3.69, 7.92)
    draw_arrow(ax, 6.46, 7.92, 7.19, 7.92)
    # Backward arrows (broken)
    draw_arrow(ax, 7.19, 7.45, 6.46, 7.45, ls="--", color="#444444")
    draw_arrow(ax, 3.69, 7.45, 2.96, 7.45, ls="--", color="#444444")
    ax.text(3.32, 7.45, r"$\times$", fontsize=17, fontweight="bold", color="#111111", ha="center", va="center")
    ax.text(4.6, 6.15,
            "Aliran gradien terputus (operasi pengambilan sampel acak tidak terdiferensialkan)",
            ha="center", va="center", fontsize=9.3, color="#333333")

    # Divider
    ax.plot([0.4, 8.8], [5.35, 5.35], color="#AAAAAA", lw=1.1, ls=":")

    # --- Bottom panel: Reparameterization trick ---
    ax.text(4.6, 4.85, "(b) Parameterisasi Ulang",
            ha="center", va="center", fontsize=11, fontweight="bold")
    draw_box(ax, 0.55, 2.85, 2.35, 1.15,
             r"$M^{(\ell)},\ \Sigma^{(\ell)}$" + "\n(Terlatih)", fc="#F2F2F2", fontsize=9.8)

    circ = patches.Circle((1.72, 1.25), 0.72, facecolor="#E6E6E6", edgecolor="#222222", lw=1.1, ls="--")
    ax.add_patch(circ)
    ax.text(1.72, 1.25, r"$Z^{(\ell)}$" + "\n" + r"$\mathcal{N}(\mathbf{0}, I)$",
            ha="center", va="center", fontsize=9.5)

    draw_box(ax, 3.70, 2.05, 3.05, 1.35,
             "Transformasi Deterministik\n" + r"$W^{(\ell)} = M^{(\ell)} + \Sigma^{(\ell)} \odot Z^{(\ell)}$",
             fc="#EBEBEB", fontsize=9.5)
    draw_box(ax, 7.45, 2.15, 1.30, 1.15,
             r"$\mathcal{L}$", fc="#F2F2F2", fontsize=10.5)

    # Forward arrows
    draw_arrow(ax, 2.96, 3.60, 3.64, 3.05)
    draw_arrow(ax, 2.46, 1.48, 3.64, 2.35)
    draw_arrow(ax, 6.81, 2.95, 7.39, 2.95)

    # Backward gradient arrows (continuous!)
    draw_arrow(ax, 7.39, 2.50, 6.81, 2.50, ls="--", color="#222222")
    draw_arrow(ax, 3.64, 2.75, 2.96, 3.22, ls="--", color="#222222")
    ax.text(7.10, 1.65, "Gradien\nmengalir", ha="center", va="center", fontsize=9.2)
    ax.text(4.75, 4.10,
            r"$\frac{\partial \mathcal{L}}{\partial M^{(\ell)}},\ \frac{\partial \mathcal{L}}{\partial \Sigma^{(\ell)}}$",
            ha="center", va="center", fontsize=10)

    save_fig(fig, "fig_reparam_trick")


# =========================================================================
# 5. fig_arsitektur_model (Bab III.2 — berbelok ke bawah)
# =========================================================================
def make_arsitektur_model():
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    # --- ROW 1 (Top): Gambar Masukan -> Tahap 1 ---
    draw_box(ax, 0.25, 6.05, 2.05, 1.55,
             "Gambar\nMasukan\n" + r"$I \in [0,1]^{H\times W\times 3}$",
             fc="#EFEFEF", fontsize=9.2)
    draw_arrow(ax, 2.36, 6.82, 2.86, 6.82)

    # Stage 1 dashed box
    stage1 = FancyBboxPatch(
        (2.94, 5.10), 6.95, 3.55,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#FAFAFA", edgecolor="#555555", linewidth=1.15, linestyle="--"
    )
    ax.add_patch(stage1)
    ax.text(6.41, 8.20,
            "Tahap 1: Ekstraksi Fitur Spasial\n"
            + r"(Konvolusi 2D Deterministik, tanpa $\mathit{pooling}$)",
            ha="center", va="center", fontsize=9.4, fontweight="bold")

    draw_box(ax, 3.18, 5.95, 3.45, 1.65,
             r"$L_{\mathrm{conv}}$ Lapisan Konvolusi 2D" + "\n"
             + r"$U^{(r)} = P^{(r)}F^{(r)} + \mathbf{1}\mathbf{b}_c^{(r)}$" + "\n"
             + r"$V^{(r)} = f_{\mathrm{ReLU}}(U^{(r)})$",
             fc="#EAEAEA", fontsize=9.0)
    draw_arrow(ax, 6.69, 6.78, 7.12, 6.78)

    draw_box(ax, 7.19, 6.00, 2.48, 1.55,
             "Fitur Spasial\n"
             + r"$X_{\mathrm{conv}} = V^{(L_{\mathrm{conv}})}$" + "\n"
             + r"$\to X^{(0)} \in \mathbb{R}_{\geq 0}^{N\times n_0}$",
             fc="#F2F2F2", fontsize=9.0)

    ax.text(6.41, 5.42,
            r"$s=1$, $\mathit{zero}$-$\mathit{padding}$ penjaga resolusi $H \times W$",
            ha="center", va="center", fontsize=8.8, color="#333333")

    # Elbow arrow turning down from Tahap 1 -> Tahap 2
    draw_elbow_arrow(ax, [(8.43, 5.02), (8.43, 4.42), (0.55, 4.42), (0.55, 2.30), (0.95, 2.30)])

    # --- ROW 2 (Bottom): Tahap 2 -> Prediksi Piksel ---
    stage2 = FancyBboxPatch(
        (1.02, 0.50), 6.50, 3.55,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#FAFAFA", edgecolor="#555555", linewidth=1.15, linestyle="--"
    )
    ax.add_patch(stage2)
    ax.text(4.27, 3.60,
            "Tahap 2: DNN Berbobot Normal\n"
            + r"($W^{(\ell)} = M^{(\ell)} + \Sigma^{(\ell)} \odot Z^{(\ell)}$)",
            ha="center", va="center", fontsize=9.4, fontweight="bold")

    draw_box(ax, 1.24, 1.38, 3.45, 1.65,
             r"$L_{\mathrm{DNN}}-1$ Lapisan Tersembunyi" + "\n"
             + r"$H^{(\ell)} = X^{(\ell-1)}W^{(\ell)} + \mathbf{1}\mathbf{b}^{(\ell)}$" + "\n"
             + r"$X^{(\ell)} = f_{\mathrm{ReLU}}(H^{(\ell)})$",
             fc="#EAEAEA", fontsize=8.9)
    draw_arrow(ax, 4.75, 2.20, 5.15, 2.20)

    draw_box(ax, 5.22, 1.43, 2.08, 1.55,
             "Lapisan Keluaran\n"
             + r"$n_{L_{\mathrm{DNN}}} = 1$" + "\n"
             + r"$\hat{Y} = f_{\mathrm{sig}}(H^{(L_{\mathrm{DNN}})})$",
             fc="#E2E2E2", fontsize=9.0)

    ax.text(4.27, 0.84,
            r"Parameter terlatih: $\Theta = \{F^{(r)}, \mathbf{b}_c^{(r)}\} \cup \{M^{(\ell)}, \Sigma^{(\ell)}, \mathbf{b}^{(\ell)}\}$",
            ha="center", va="center", fontsize=8.8, color="#333333")

    draw_arrow(ax, 7.60, 2.20, 8.05, 2.20)
    draw_box(ax, 8.12, 1.43, 1.85, 1.55,
             "Prediksi\nPiksel\n" + r"$\hat{Y} \in (0,1)^{N\times 1}$",
             fc="#D8D8D8", fontsize=9.2)

    save_fig(fig, "fig_arsitektur_model")


# =========================================================================
# 6. fig_flowchart_pelatihan (Bab III.3 — diperbesar untuk cetak)
# =========================================================================
def make_flowchart_pelatihan():
    fig, ax = plt.subplots(figsize=(6.8, 8.4))
    ax.set_xlim(0, 8.8)
    ax.set_ylim(-0.15, 11.1)
    ax.axis("off")

    cx = 4.15
    bw = 5.65

    # 1. Start
    draw_oval(ax, cx - 1.75, 10.35, 3.5, 0.56, "Mulai Pelatihan", fontsize=10.5)
    draw_arrow(ax, cx, 10.33, cx, 9.95)

    # 2. Init (outside loop: includes sampling Z once)
    draw_box(ax, cx - bw / 2, 8.95, bw, 0.96,
             r"Inisialisasi parameter awal $\Theta_0$, hitung bobot kelas $\mathbf{w}$," + "\n"
             + r"bangkitkan satu realisasi $Z^{(\ell)} \sim \mathcal{N}(\mathbf{0}, I)$," + "\n"
             + r"dan tetapkan $t = 0$",
             fc="#F4F4F4", fontsize=9.6)
    draw_arrow(ax, cx, 8.92, cx, 8.58)

    # 3. Conv2D forward
    draw_box(ax, cx - bw / 2, 7.70, bw, 0.85,
             r"Perambatan maju Konvolusi 2D ($r = 1,\dots,L_{\mathrm{conv}}$)" + "\n"
             + r"untuk $M$ gambar latih $\to$ matriks fitur $X_t^{(0)}$",
             fc="#EFEFEF", fontsize=9.8)
    draw_arrow(ax, cx, 7.67, cx, 7.28)

    # 4. Form W using fixed Z
    draw_box(ax, cx - bw / 2, 6.42, bw, 0.83,
             r"Bentuk bobot $W_t^{(\ell)} = M_t^{(\ell)} + \Sigma_t^{(\ell)} \odot Z^{(\ell)}$" + "\n"
             + r"memakai $Z^{(\ell)}$ yang sama untuk $\ell = 1,\dots,L_{\mathrm{DNN}}$",
             fc="#EAEAEA", fontsize=9.8)
    draw_arrow(ax, cx, 6.39, cx, 5.98)

    # 5. DNN forward & Loss
    draw_box(ax, cx - bw / 2, 5.12, bw, 0.83,
             r"Perambatan maju DNN ($\ell = 1,\dots,L_{\mathrm{DNN}}$) $\to \hat{Y}_t$" + "\n"
             + r"dan hitung fungsi objektif $\mathcal{L}$",
             fc="#EFEFEF", fontsize=9.8)
    draw_arrow(ax, cx, 5.09, cx, 4.68)

    # 6. Backprop
    draw_box(ax, cx - bw / 2, 3.68, bw, 0.97,
             r"Perambatan balik terpadu memakai $Z^{(\ell)}$" + "\n"
             + r"yang sama: hitung gradien pada DNN ($\partial/\partial M, \Sigma, \mathbf{b}$)" + "\n"
             + r"lalu pada Konvolusi 2D ($\partial/\partial F, \mathbf{b}_c$)",
             fc="#E6E6E6", fontsize=9.5)
    draw_arrow(ax, cx, 3.65, cx, 3.25)

    # 7. GD update
    draw_box(ax, cx - bw / 2, 2.42, bw, 0.80,
             r"Perbarui seluruh parameter $\Theta_{t+1} = \Theta_t - \eta\,\nabla_\Theta \mathcal{L}$" + "\n"
             + r"dan naikkan iterasi $t \leftarrow t + 1$",
             fc="#F4F4F4", fontsize=9.8)
    draw_arrow(ax, cx, 2.39, cx, 2.02)

    # 8. Decision t < T
    draw_diamond(ax, cx, 1.48, 2.7, 1.05, r"$t < T$?", fontsize=10.5)

    # Loop back "Ya"
    ax.plot([cx + 1.35, 8.10, 8.10], [1.48, 1.48, 8.15], color="#222222", lw=1.15)
    draw_arrow(ax, 8.10, 8.15, cx + bw / 2 + 0.04, 8.15)
    ax.text(7.72, 4.9, "Ya", fontsize=10.2, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))

    # "Tidak" -> Save Theta* -> End
    draw_arrow(ax, cx, 0.95, cx, 0.62, label="Tidak", label_pos=(cx - 0.55, 0.80), fontsize=10.0)
    draw_box(ax, cx - 2.05, 0.02, 4.10, 0.58,
             r"Simpan $\Theta^*$ dan Selesai", fc="#E2E2E2", fontsize=10.2, bold=True)

    save_fig(fig, "fig_flowchart_pelatihan")


# =========================================================================
# 7. fig_flowchart_prediksi (Bab III.4 — diperbesar untuk cetak)
# =========================================================================
def make_flowchart_prediksi():
    fig, ax = plt.subplots(figsize=(6.8, 8.4))
    ax.set_xlim(0, 8.8)
    ax.set_ylim(-0.15, 11.1)
    ax.axis("off")

    cx = 4.15
    bw = 5.65

    # 1. Start
    draw_oval(ax, cx - 1.95, 10.35, 3.9, 0.56, r"Mulai Prediksi Gambar Uji $I_*$", fontsize=10.3)
    draw_arrow(ax, cx, 10.33, cx, 9.90)

    # 2. Conv2D once
    draw_box(ax, cx - bw / 2, 9.02, bw, 0.85,
             r"Evaluasi Konvolusi 2D deterministik satu kali" + "\n"
             + r"memakai $F^{(r)*}, \mathbf{b}_c^{(r)*} \to X_{\mathrm{conv}, *}$",
             fc="#F4F4F4", fontsize=9.8)
    draw_arrow(ax, cx, 8.99, cx, 8.56)

    # 3. Init s = 1
    draw_box(ax, cx - 2.475, 7.90, 4.95, 0.63,
             r"Tetapkan banyaknya sampel $S$ dan indeks $s = 1$",
             fc="#EFEFEF", fontsize=10.0)
    draw_arrow(ax, cx, 7.87, cx, 7.45)

    # 4. Sample Z^(l, s)
    draw_box(ax, cx - bw / 2, 6.58, bw, 0.84,
             r"Bangkitkan $Z^{(\ell, s)} \sim \mathcal{N}(\mathbf{0}, I)$ untuk $\ell = 1,\dots,L_{\mathrm{DNN}}$" + "\n"
             + r"dan hitung $W^{(\ell, s)} = M^{(\ell)*} + \Sigma^{(\ell)*} \odot Z^{(\ell, s)}$",
             fc="#EAEAEA", fontsize=9.6)
    draw_arrow(ax, cx, 6.55, cx, 6.14)

    # 5. Forward pass DNN without backprop
    draw_box(ax, cx - bw / 2, 5.28, bw, 0.83,
             "Jalankan perambatan maju DNN (tanpa perambatan balik)\n"
             + r"untuk memperoleh realisasi prediksi $\hat{Y}_*^{(s)}$",
             fc="#EFEFEF", fontsize=9.6)
    draw_arrow(ax, cx, 5.25, cx, 4.82)

    # 6. Decision s < S
    draw_diamond(ax, cx, 4.26, 2.75, 1.05, r"$s < S$?", fontsize=10.5)

    # Loop back "Ya"
    ax.plot([cx + 1.38, 8.05, 8.05], [4.26, 4.26, 7.00], color="#222222", lw=1.15)
    draw_arrow(ax, 8.05, 7.00, cx + bw / 2 + 0.04, 7.00)
    ax.text(8.05, 5.65, "Ya\n" + r"($s \leftarrow s+1$)", fontsize=9.5, ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))

    # 7. Compute mean, std, percentiles
    draw_arrow(ax, cx, 3.73, cx, 3.35, label="Tidak", label_pos=(cx - 0.55, 3.55), fontsize=10.0)
    draw_box(ax, cx - bw / 2, 2.44, bw, 0.88,
             r"Hitung rata-rata sampel $\bar{\hat{y}}_p$, simpangan baku $s_{\hat{y}, p}$," + "\n"
             + r"dan persentil empiris $P_{q, p}$ untuk tiap piksel $p$",
             fc="#EAEAEA", fontsize=9.8)
    draw_arrow(ax, cx, 2.41, cx, 2.02)

    # 8. Decision rule & metrics
    draw_box(ax, cx - bw / 2, 0.96, bw, 1.03,
             r"Terapkan aturan keputusan $\hat{c}_p = 1$ jika $\bar{\hat{y}}_p \geq \gamma$," + "\n"
             + r"rekonstruksi peta $\hat{C}, U$, serta hitung metrik segmentasi" + "\n"
             + r"(TC-BG, TC-FG, Dice-FG) dan ketidakpastian ($\bar{\Delta}_{1-\alpha}, \bar{s}_{\hat{y}}$)",
             fc="#EFEFEF", fontsize=9.4)
    draw_arrow(ax, cx, 0.93, cx, 0.60)

    # 9. End
    draw_oval(ax, cx - 1.25, 0.02, 2.5, 0.55, "Selesai", fontsize=10.5)

    save_fig(fig, "fig_flowchart_prediksi")


# =========================================================================
# 8. fig_rep_gambar_target (Bab III.1)
# =========================================================================
def make_rep_gambar_target():
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 9.4)
    ax.axis("off")

    # --- Band 1: Normalisasi Gambar Masukan ---
    b1 = FancyBboxPatch((0.25, 6.50), 9.70, 2.60,
                        boxstyle="round,pad=0.06,rounding_size=0.14",
                        facecolor="#FAFAFA", edgecolor="#555555", linewidth=1.1, linestyle="--")
    ax.add_patch(b1)
    ax.text(5.10, 8.80, "1. Normalisasi Tensor Gambar Masukan (Kisi 2D Terjaga)",
            ha="center", va="center", fontsize=9.8, fontweight="bold")

    draw_box(ax, 0.55, 6.75, 3.65, 1.65,
             "Gambar RGB Mentah\n"
             + r"$I_{\mathrm{raw}} \in \{0,\dots,255\}^{H \times W \times 3}$" + "\n"
             + r"($N_{\mathrm{img}} = HW$ piksel)",
             fc="#EFEFEF", fontsize=9.0)
    draw_arrow(ax, 4.26, 7.58, 5.45, 7.58, label=r"$\div\,255$", label_pos=(4.85, 7.90), fontsize=9.5)
    draw_box(ax, 5.52, 6.75, 4.15, 1.65,
             "Tensor Gambar Ternormalisasi\n"
             + r"$I \in [0, 1]^{H \times W \times 3}$" + "\n"
             + "Masukan Konvolusi 2D",
             fc="#E6E6E6", fontsize=9.0)

    # --- Band 2: Target Biner & Penumpukan M Gambar ---
    b2 = FancyBboxPatch((0.25, 3.25), 9.70, 2.95,
                        boxstyle="round,pad=0.06,rounding_size=0.14",
                        facecolor="#FAFAFA", edgecolor="#555555", linewidth=1.1, linestyle="--")
    ax.add_patch(b2)
    ax.text(5.10, 5.90, r"2. Pembentukan Target Biner dan Penumpukan $M$ Gambar",
            ha="center", va="center", fontsize=9.8, fontweight="bold")

    draw_box(ax, 0.50, 3.60, 2.35, 1.85,
             "Peta Acuan\n"
             + r"$G \in \{0,\dots,255\}^{H \times W}$",
             fc="#EFEFEF", fontsize=8.8)
    draw_arrow(ax, 2.91, 4.52, 3.92, 4.52, label=r"$G_{u,v} > \tau$", label_pos=(3.41, 4.86), fontsize=8.4)

    # Mini 4x4 binary grid inside target box
    draw_box(ax, 3.98, 3.50, 2.32, 2.05, "", fc="#F4F4F4")
    ax.text(5.14, 5.28, r"Target Biner $Y_{\mathrm{2D}}$", ha="center", va="center", fontsize=8.9, fontweight="bold")
    grid_vals = [
        [0, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 0],
    ]
    gx0, gy0, cell = 4.58, 3.72, 0.28
    for r in range(4):
        for c in range(4):
            val = grid_vals[r][c]
            fc_c = "#FFFFFF" if val == 1 else "#D4D4D4"
            rect = patches.Rectangle((gx0 + c * cell, gy0 + (3 - r) * cell), cell, cell,
                                     facecolor=fc_c, edgecolor="#333333", lw=0.7)
            ax.add_patch(rect)
            ax.text(gx0 + (c + 0.5) * cell, gy0 + (3 - r + 0.5) * cell, str(val),
                    ha="center", va="center", fontsize=7.5, fontweight="bold")

    draw_arrow(ax, 6.36, 4.52, 7.42, 4.52, label="Ratakan\n& tumpuk", label_pos=(6.89, 4.98), fontsize=8.2)
    draw_box(ax, 7.48, 3.60, 2.20, 1.85,
             "Vektor Target\n"
             + r"$Y \in \{0, 1\}^{N \times 1}$" + "\n"
             + r"$N = \sum_{m=1}^{M} H_m W_m$",
             fc="#E6E6E6", fontsize=8.7)

    # --- Band 3: Pembobotan Kelas Invers-Frekuensi ---
    b3 = FancyBboxPatch((0.25, 0.25), 9.70, 2.70,
                        boxstyle="round,pad=0.06,rounding_size=0.14",
                        facecolor="#FAFAFA", edgecolor="#555555", linewidth=1.1, linestyle="--")
    ax.add_patch(b3)
    ax.text(5.10, 2.65, "3. Pembobotan Kelas Invers-Frekuensi pada Fungsi Objektif",
            ha="center", va="center", fontsize=9.8, fontweight="bold")

    draw_box(ax, 0.55, 0.55, 2.75, 1.70,
             "Hitung Banyaknya Piksel\n"
             + r"$N_0$ ($y_p = 0$, latar belakang)" + "\n"
             + r"$N_1$ ($y_p = 1$, objek)",
             fc="#EFEFEF", fontsize=8.8)
    draw_arrow(ax, 3.36, 1.40, 3.92, 1.40)
    draw_box(ax, 3.98, 0.55, 2.70, 1.70,
             "Bobot Invers-Frekuensi\n"
             + r"$w_0 = \frac{N}{2 N_0},\quad w_1 = \frac{N}{2 N_1}$",
             fc="#EAEAEA", fontsize=9.0)
    draw_arrow(ax, 6.74, 1.40, 7.38, 1.40)
    draw_box(ax, 7.45, 0.55, 2.22, 1.70,
             "Vektor Bobot\n"
             + r"$\mathbf{w} \in \mathbb{R}_{>0}^{N \times 1}$" + "\n"
             + r"(dipakai pada $\mathcal{L}$)",
             fc="#E2E2E2", fontsize=8.9)

    save_fig(fig, "fig_rep_gambar_target")


if __name__ == "__main__":
    make_conv2d_padding()
    make_aktivasi_relu_sigmoid()
    make_arsitektur_dnn()
    make_reparam_trick()
    make_arsitektur_model()
    make_flowchart_pelatihan()
    make_flowchart_prediksi()
    make_rep_gambar_target()
