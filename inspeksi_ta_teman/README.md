# Inspeksi TA Teman Bimbingan (Nabila Azizah Andien)

> [!NOTE]
> Folder ini khusus digunakan untuk menyimpan berkas milik **teman satu bimbingan** (**Nabila Azizah Andien**) guna keperluan **inspeksi dan perbandingan**.
> Isi folder ini **bukan** bagian dari progres Tugas Akhir milik Anda sendiri (yang tersimpan pada folder `01_materi_belajar/`, `02_eksperimen/`, `03_proyek_ta/`, dan `04_dokumen_ta/`).

---

## Ringkasan Perbedaan Fokus Penelitian

Pada model observasi $y = f + \varepsilon$ (Pertemuan Bimbingan #8, 27 Oktober 2026):

| Aspek | Fokus Anda (`01_`–`04_`) | Fokus Teman Anda (`inspeksi_ta_teman/`) |
| :--- | :--- | :--- |
| **Pendekatan** | *Weight-Space View* (DNN dengan bobot berdistribusi Normal) | *General Function-Space View* (*Sparse Deep Gaussian Process*) |
| **Bentuk Model** | $f = XW + \mathbf{b}$ berlapis dengan aktivasi non-linier (ReLU/Sigmoid) | Unit GP berbasis kernel RBF + *inducing points* via *K-Means* |
| **Reparameterization Trick** | Pada **bobot** ($W = M + \Sigma \odot Z$) | Pada **fungsi laten** ($f = \mu + \sigma \xi$) |
| **Parameter Dilatih** | $M^{(\ell)}, \Sigma^{(\ell)}, \mathbf{b}^{(\ell)}$ | Hyperparameter kernel ($\ell_j, \sigma_{fj}$) |

---

## Daftar Berkas

- [`progress_TA_2(1).pdf`](./progress_TA_2(1).pdf) — Penjabaran *forward* dan *backward pass* pada *Sparse Deep Gaussian Process* ($N = 50, m = 10$, *K-Means*, unit $\text{GP}_1, \text{GP}_2 \to \text{GP}_3$).
