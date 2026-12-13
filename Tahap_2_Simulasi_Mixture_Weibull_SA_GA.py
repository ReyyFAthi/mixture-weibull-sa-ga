# %% [markdown]
# # Tahap 2: Mesin Komputasi & Simulasi Monte Carlo Estimasi MLE Distribusi *Two-Component Mixture Weibull* (NR, EM, SA, dan GA)
#
# **Mata Kuliah:** Komputasi Statistika Intensif (KSI) — Tugas Akhir Topik B  
# **Rujukan Utama:** Kılıç, M. B., Şahin, Y., & Koca, M. B. (2021). *Genetic algorithm approach with an adaptive search space based on EM algorithm in two-component mixture Weibull parameter estimation*. Computational Statistics, 36(2), 1219–1242. DOI: `10.1007/s00180-020-01044-5`
#
# ---
#
# ### Alur Terstruktur Per Tahap (Setiap Bagian Langsung Menghasilkan Output Sendiri)
# Berbeda dari skrip biasa yang menumpuk seluruh hasil di akhir, program satu file ini disusun agar **setiap tahap (Bagian 1 sampai Bagian 11)** langsung menampilkan **tabel dan grafik hasil eksekusinya tepat di bawah kodenya masing-masing**:
# 1. **Bagian 1–3:** Konfigurasi skenario, model Mixture Weibull + data bangkitan mentah + histogram, serta ruang pencarian & variasi *initial solution*.
# 2. **Bagian 4–7:** Pengujian individual langkah demi langkah tiap metode (**EM**, **Newton–Raphson**, **Simulated Annealing**, serta **Genetic Algorithm Fixed & EM-Adaptive**), lengkap dengan tabel dan grafik diagnostik masing-masing metode.
# 3. **Bagian 8:** Evaluasi *Head-to-Head* kelima metode (metrik GOF & galat parameter) ditambah **Grafik 3D *Log-Likelihood Surface* & Peta Kontur 2D** posisi optimum SA vs GA.
# 4. **Bagian 9–11:** Eksperimen Monte Carlo 1, 2, dan 3 beserta tabel dan grafiknya masing-masing secara terpisah.


# %% [markdown]
# ## Bagian 1: Impor Pustaka, Pengaturan Tampilan Output, dan 4 Skenario Simulasi (Tabel 2)
#
# ### Alasan & Rasional
# - **Tampilan Output Langsung (`tampilkan_tabel` & `tampilkan_grafik`):** Setiap bagian memanggil helper ini agar seluruh tabel tidak terpotong (`...`) dan setiap grafik langsung ditampilkan melalui `plt.show()` lebih dahulu sebelum opsional disimpan ke `hasil_eksperimen/`.
# - **Dukungan Visualisasi 3D:** Mengimpor `Axes3D` agar permukaan 3 dimensi *Log-Likelihood Surface* dapat dirender langsung di Bagian 8.
# - **4 Skenario Resmi Tabel 2 Kılıç dkk. (2021):** Mencakup kondisi *well-separated*, bimodal tajam, komponen eksponensial, dan komponen *overlapping* (Skenario A–D).


# %%
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import io
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - aktifkan proyeksi 3D
import numpy as np
import pandas as pd
from scipy import optimize, stats

# Pengaturan pandas agar seluruh kolom & baris hasil tampil utuh tanpa terpotong "..."
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 500)
pd.set_option("display.width", 1000)
pd.set_option("display.precision", 5)

# ------------------------------------------------------------------------------
# Konfigurasi Direktori Output, Tampilan, & Parameter Eksperimen Global
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, "hasil_eksperimen")

# Semua tabel dan grafik SELALU ditampilkan di output terlebih dahulu.
# Ubah menjadi False apabila tidak ingin menyimpan salinan CSV/PNG ke folder hasil_eksperimen.
SIMPAN_FILE_OTOMATIS = True

# Ubah menjadi True apabila ingin menghitung ulang simulasi Monte Carlo penuh dari awal (±4 menit).
# Jika False, Bagian 9-11 menampilkan tabel tersimpan (bila ada) & langsung memplot grafik secara cepat.
HITUNG_ULANG_MONTE_CARLO = False

# Ubah menjadi True jika ingin uji cepat hitung ulang (~20 detik); False untuk penuh 20 replikasi
MODE_CEPAT = False

N_REP = 4 if MODE_CEPAT else 20              # Jumlah replikasi Monte Carlo per kondisi
MAX_EVALS = 1500                             # Anggaran evaluasi fungsi objektif (adil untuk SA & GA)
B_BOOTSTRAP = 25 if MODE_CEPAT else 50       # Jumlah sampel bootstrap EM untuk ruang pencarian adaptif GA
SAMPLE_SIZES = [30, 50, 100, 500]            # Ukuran sampel yang diuji pada Eksperimen 1


def tampilkan_tabel(
    df: pd.DataFrame,
    judul: str,
    nama_csv: Optional[str] = None,
    simpan: Optional[bool] = None,
    index: bool = False,
) -> None:
    """Menampilkan tabel DataFrame ke output terlebih dahulu, lalu opsional menyimpan salinan CSV."""
    if simpan is None:
        simpan = SIMPAN_FILE_OTOMATIS
    print(f"\n=== {judul} ===")
    if "ipykernel" in sys.modules:
        from IPython.display import display
        display(df)
    else:
        print(df.to_string(index=index))

    if simpan and nama_csv:
        os.makedirs(OUT_DIR, exist_ok=True)
        path_csv = os.path.join(OUT_DIR, nama_csv)
        df.to_csv(path_csv, index=index)
        print(f"[Info] Salinan tabel CSV disimpan ke: {path_csv}")


def _setup_mpl_style():
    """Pengaturan gaya grafik Matplotlib yang bersih dan konsisten."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#94A3B8"
    plt.rcParams["axes.linewidth"] = 0.8


def tampilkan_grafik(
    fig: plt.Figure,
    judul_info: str = "",
    nama_png: Optional[str] = None,
    simpan: Optional[bool] = None,
) -> None:
    """Menampilkan grafik Matplotlib ke output terlebih dahulu via plt.show(), lalu opsional menyimpan PNG."""
    if simpan is None:
        simpan = SIMPAN_FILE_OTOMATIS

    buf = None
    if simpan and nama_png:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, facecolor="#FFFFFF")

    if judul_info:
        print(f"\n[Menampilkan Grafik di Output] {judul_info}")
    plt.show()
    plt.close(fig)

    if buf is not None and nama_png:
        os.makedirs(OUT_DIR, exist_ok=True)
        path_png = os.path.join(OUT_DIR, nama_png)
        with open(path_png, "wb") as f:
            f.write(buf.getvalue())
        print(f"[Info] Salinan grafik 300 DPI disimpan ke: {path_png}")


PARAM_NAMES: Tuple[str, ...] = ("p", "k1", "c1", "k2", "c2")

SCENARIOS: Dict[str, Dict[str, object]] = {
    "A": {
        "label": "Skenario A (Puncak Tajam + Ekor Lebar)",
        "params": np.array([0.40, 4.0, 0.5, 2.0, 2.0], dtype=float),
    },
    "B": {
        "label": "Skenario B (Bimodal Terpisah Jelas)",
        "params": np.array([0.50, 8.0, 3.0, 2.0, 1.0], dtype=float),
    },
    "C": {
        "label": "Skenario C (Komponen Eksponensial + Puncak Kanan)",
        "params": np.array([0.60, 5.0, 3.0, 1.0, 0.5], dtype=float),
    },
    "D": {
        "label": "Skenario D (Bimodal Berdekatan / Tumpang Tindih)",
        "params": np.array([0.55, 2.0, 0.5, 4.0, 1.5], dtype=float),
    },
}


@dataclass
class OptimizationResult:
    """Struktur standar luaran seluruh metode optimasi (NR, EM, SA, dan GA)."""

    method: str
    params: np.ndarray
    log_lik: float
    iterations: int
    n_evals: int
    elapsed_sec: float
    history_best_ll: List[float] = field(default_factory=list)
    history_evals: List[int] = field(default_factory=list)
    converged: bool = True
    stop_reason: str = ""
    bounds_used: Optional[Tuple[np.ndarray, np.ndarray]] = None

# Cache hasil pengujian tunggal agar dapat dipakai ulang oleh Bagian 8
HASIL_DEMO: Dict[str, OptimizationResult] = {}

if __name__ == "__main__":
    df_skenario = pd.DataFrame([
        {
            "Skenario": sk,
            "Keterangan": SCENARIOS[sk]["label"],
            "p": SCENARIOS[sk]["params"][0],
            "k1": SCENARIOS[sk]["params"][1],
            "c1": SCENARIOS[sk]["params"][2],
            "k2": SCENARIOS[sk]["params"][3],
            "c2": SCENARIOS[sk]["params"][4],
        }
        for sk in ["A", "B", "C", "D"]
    ])
    tampilkan_tabel(df_skenario, "TAHAP 1: KONFIGURASI 4 SKENARIO SIMULASI RESMI (TABEL 2 PAPER KILIÇ DKK., 2021)")


# %% [markdown]
# ## Bagian 2: Model Distribusi *Two-Component Mixture Weibull*, Log-Likelihood, & Data Bangkitan
#
# ### Rumus Matematis (Persamaan 1–5, Kılıç dkk., 2021)
# $$f(x; \boldsymbol{\omega}) = p\, f_1(x; k_1, c_1) + (1 - p)\, f_2(x; k_2, c_2), \qquad \boldsymbol{\omega} = (p, k_1, c_1, k_2, c_2)$$
# $$f_j(x; k_j, c_j) = \frac{k_j}{c_j} \left(\frac{x}{c_j}\right)^{k_j - 1} \exp\!\left[-\left(\frac{x}{c_j}\right)^{k_j}\right], \qquad \ell(\boldsymbol{\omega} \mid \mathbf{x}) = \sum_{i=1}^{n} \ln f(x_i; \boldsymbol{\omega})$$
#
# ### Luaran Langsung Tahap Ini
# Membahas dan langsung membangkitkan data mentah *mixture sampling* ($n = 300$) untuk ke-4 skenario, menampilkan **15 baris pertama data bangkitan**, **tabel statistik deskriptif**, dan **grafik histogram 2×2 beserta kurva PDF sejati**.


# %%
def _log_weibull_pdf(x: np.ndarray, k: float, c: float) -> np.ndarray:
    """Hitung logaritma natural PDF Weibull 2-parameter secara stabil secara numerik."""
    log_x = np.log(x)
    log_c = np.log(c)
    # Penjagaan eksponen agar k*(ln x - ln c) tidak menyebabkan overflow pada exp()
    u = np.clip(k * (log_x - log_c), -500.0, 50.0)
    return np.log(k) - log_c + (k - 1.0) * (log_x - log_c) - np.exp(u)


def weibull_pdf(x: np.ndarray | float, k: float, c: float) -> np.ndarray:
    """Fungsi kepadatan peluang (PDF) distribusi Weibull 2-parameter."""
    x_arr = np.asarray(x, dtype=float)
    out = np.zeros_like(x_arr, dtype=float)
    mask = x_arr > 0.0
    if np.any(mask) and k > 0.0 and c > 0.0:
        out[mask] = np.exp(_log_weibull_pdf(x_arr[mask], float(k), float(c)))
    return out


def weibull_cdf(x: np.ndarray | float, k: float, c: float) -> np.ndarray:
    """Fungsi distribusi kumulatif (CDF) distribusi Weibull 2-parameter."""
    x_arr = np.asarray(x, dtype=float)
    out = np.zeros_like(x_arr, dtype=float)
    mask = x_arr > 0.0
    if np.any(mask) and k > 0.0 and c > 0.0:
        u = np.clip(k * (np.log(x_arr[mask]) - np.log(c)), -500.0, 50.0)
        out[mask] = 1.0 - np.exp(-np.exp(u))
    return out


def _validate_omega(omega: Sequence[float] | np.ndarray) -> Tuple[float, float, float, float, float]:
    """Ekstrak 5 parameter omega = (p, k1, c1, k2, c2) sebagai float."""
    p, k1, c1, k2, c2 = [float(v) for v in omega]
    return p, k1, c1, k2, c2


def mixture_weibull_pdf(x: np.ndarray | float, omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """PDF Two-Component Mixture Weibull (Persamaan 1 Kılıç et al., 2021)."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    return p * weibull_pdf(x, k1, c1) + (1.0 - p) * weibull_pdf(x, k2, c2)


def mixture_weibull_cdf(x: np.ndarray | float, omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """CDF Two-Component Mixture Weibull (Persamaan 2 Kılıç et al., 2021)."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    return p * weibull_cdf(x, k1, c1) + (1.0 - p) * weibull_cdf(x, k2, c2)


def mixture_weibull_survival(x: np.ndarray | float, omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Fungsi survival S(x | omega) = 1 - F(x | omega) (Persamaan 3)."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    x_arr = np.asarray(x, dtype=float)
    s1 = np.ones_like(x_arr, dtype=float)
    s2 = np.ones_like(x_arr, dtype=float)
    mask = x_arr > 0.0
    if np.any(mask):
        u1 = np.clip(k1 * (np.log(x_arr[mask]) - np.log(c1)), -500.0, 50.0)
        u2 = np.clip(k2 * (np.log(x_arr[mask]) - np.log(c2)), -500.0, 50.0)
        s1[mask] = np.exp(-np.exp(u1))
        s2[mask] = np.exp(-np.exp(u2))
    return p * s1 + (1.0 - p) * s2


def mixture_weibull_hazard(x: np.ndarray | float, omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Fungsi hazard h(x | omega) = f(x | omega) / S(x | omega) (Persamaan 4)."""
    pdf_val = mixture_weibull_pdf(x, omega)
    surv_val = np.maximum(mixture_weibull_survival(x, omega), 1e-300)
    return pdf_val / surv_val


def generate_mixture_weibull(
    n: int,
    omega: Sequence[float] | np.ndarray,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Bangkitkan n sampel acak dari distribusi Two-Component Mixture Weibull
    menggunakan skema mixture sampling:
      1. Tarik U_i ~ Uniform(0, 1).
      2. Jika U_i <= p -> bangkitkan X_i ~ Weibull(k1, c1).
      3. Jika U_i >  p -> bangkitkan X_i ~ Weibull(k2, c2).
    """
    p, k1, c1, k2, c2 = _validate_omega(omega)
    if not (0.0 < p < 1.0) or min(k1, c1, k2, c2) <= 0.0:
        raise ValueError("Parameter tidak valid: harus memenuhi 0 < p < 1 dan k1, c1, k2, c2 > 0.")

    rng = np.random.default_rng(seed)
    u_mix = rng.uniform(0.0, 1.0, size=n)
    mask1 = u_mix <= p
    n1 = int(np.sum(mask1))
    n2 = n - n1

    samples = np.empty(n, dtype=float)
    # Transformasi invers Weibull: c * (-ln(1 - U))^(1/k)
    if n1 > 0:
        u1 = np.clip(rng.uniform(0.0, 1.0, size=n1), 1e-12, 1.0 - 1e-12)
        samples[mask1] = c1 * ((-np.log(u1)) ** (1.0 / k1))
    if n2 > 0:
        u2 = np.clip(rng.uniform(0.0, 1.0, size=n2), 1e-12, 1.0 - 1e-12)
        samples[~mask1] = c2 * ((-np.log(u2)) ** (1.0 / k2))

    return np.maximum(samples, 1e-12)


def _log_likelihood_with_logx(omega: Sequence[float] | np.ndarray, log_x: np.ndarray) -> float:
    """Versi cepat log_likelihood dengan log_x yang sudah dihitung sebelumnya."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    if not (1e-6 <= p <= 1.0 - 1e-6) or min(k1, c1, k2, c2) <= 1e-6:
        return -1e12
    if not np.all(np.isfinite([p, k1, c1, k2, c2])):
        return -1e12

    lc1 = np.log(c1)
    lc2 = np.log(c2)
    d1 = log_x - lc1
    d2 = log_x - lc2
    u1 = np.clip(k1 * d1, -500.0, 50.0)
    u2 = np.clip(k2 * d2, -500.0, 50.0)
    lf1 = np.log(p) + np.log(k1) - lc1 + (k1 - 1.0) * d1 - np.exp(u1)
    lf2 = np.log(1.0 - p) + np.log(k2) - lc2 + (k2 - 1.0) * d2 - np.exp(u2)
    ll = float(np.sum(np.logaddexp(lf1, lf2)))
    return ll if np.isfinite(ll) else -1e12


def log_likelihood(omega: Sequence[float] | np.ndarray, x: np.ndarray) -> float:
    """
    Hitung fungsi objektif Log-Likelihood MLE (Persamaan 5):
        log L(omega; x) = sum_i log( p*f1(x_i) + (1-p)*f2(x_i) )
    Menggunakan logaddexp demi kestabilan numerik. Mengembalikan -1e12 bila di luar domain.
    """
    return _log_likelihood_with_logx(omega, np.log(x))


def _log_likelihood_pop_with_logx(pop: np.ndarray, log_x: np.ndarray) -> np.ndarray:
    """Versi cepat evaluasi populasi 2D dengan log_x shape (1, n) siap pakai."""
    pop = np.asarray(pop, dtype=float)
    n_pop = pop.shape[0]
    p = pop[:, 0:1]
    k1 = pop[:, 1:2]
    c1 = pop[:, 2:3]
    k2 = pop[:, 3:4]
    c2 = pop[:, 4:5]

    valid = (
        (p[:, 0] >= 1e-6)
        & (p[:, 0] <= 1.0 - 1e-6)
        & np.all(pop[:, 1:] > 1e-6, axis=1)
        & np.all(np.isfinite(pop), axis=1)
    )

    out = np.full(n_pop, -1e12, dtype=float)
    if not np.any(valid):
        return out

    pv = p[valid]
    k1v, c1v = k1[valid], c1[valid]
    k2v, c2v = k2[valid], c2[valid]

    lc1 = np.log(c1v)
    lc2 = np.log(c2v)
    d1 = log_x - lc1
    d2 = log_x - lc2
    u1 = np.clip(k1v * d1, -500.0, 50.0)
    u2 = np.clip(k2v * d2, -500.0, 50.0)

    lf1 = np.log(pv) + np.log(k1v) - lc1 + (k1v - 1.0) * d1 - np.exp(u1)
    lf2 = np.log(1.0 - pv) + np.log(k2v) - lc2 + (k2v - 1.0) * d2 - np.exp(u2)
    ll_vals = np.sum(np.logaddexp(lf1, lf2), axis=1)
    ll_vals = np.where(np.isfinite(ll_vals), ll_vals, -1e12)
    out[valid] = ll_vals
    return out


def log_likelihood_population(pop: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Evaluasi Log-Likelihood secara vektorisasi 2D untuk seluruh populasi kromosom GA
    berukuran (N_pop, 5) terhadap vektor data x berukuran (n,).
    """
    return _log_likelihood_pop_with_logx(pop, np.log(x)[None, :])


def tampilkan_data_bangkitan(
    n_contoh: int = 300,
    seed: int = 42,
    simpan_file: Optional[bool] = None,
) -> pd.DataFrame:
    """Membangkitkan dan menampilkan pratinjau data simulasi, statistik deskriptif, serta histogram 4 skenario."""
    if simpan_file is None:
        simpan_file = SIMPAN_FILE_OTOMATIS

    data_dict = {}
    x_map = {}
    ringkasan = []

    for idx, sk in enumerate(["A", "B", "C", "D"]):
        om = SCENARIOS[sk]["params"]
        x_sim = generate_mixture_weibull(n=n_contoh, omega=om, seed=seed + idx)
        x_map[sk] = x_sim
        data_dict[f"Skenario_{sk}"] = np.round(x_sim, 5)
        ringkasan.append({
            "Skenario": sk,
            "n": n_contoh,
            "Min": round(float(np.min(x_sim)), 4),
            "Q1": round(float(np.percentile(x_sim, 25)), 4),
            "Median": round(float(np.median(x_sim)), 4),
            "Mean": round(float(np.mean(x_sim)), 4),
            "Q3": round(float(np.percentile(x_sim, 75)), 4),
            "Max": round(float(np.max(x_sim)), 4),
            "SD": round(float(np.std(x_sim, ddof=1)), 4),
        })

    df_data = pd.DataFrame(data_dict)
    df_stat = pd.DataFrame(ringkasan)

    tampilkan_tabel(
        df_data.head(15),
        f"TAHAP 2A: 15 BARIS PERTAMA DATA BANGKITAN MENTAH (n = {n_contoh} per skenario)",
        simpan=False,
        index=True,
    )
    tampilkan_tabel(
        df_stat,
        "TAHAP 2B: STATISTIK DESKRIPTIF DATA BANGKITAN (SKENARIO A-D)",
        simpan=False,
    )

    if simpan_file:
        os.makedirs(OUT_DIR, exist_ok=True)
        csv_path = os.path.join(OUT_DIR, "contoh_data_bangkitan_4_skenario.csv")
        df_data.to_csv(csv_path, index_label="No")
        print(f"[Info] Data bangkitan lengkap (300 baris) disimpan ke: {csv_path}")

    _setup_mpl_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, sk in zip(axes.flat, ["A", "B", "C", "D"]):
        ax.set_facecolor("#FFFFFF")
        x_vals = x_map[sk]
        om = SCENARIOS[sk]["params"]
        xmax = float(np.percentile(x_vals, 99.5)) * 1.12
        x_grid = np.linspace(max(1e-3, float(np.min(x_vals)) * 0.5), xmax, 500)

        ax.hist(
            x_vals[x_vals <= xmax],
            bins=24,
            density=True,
            color="#CBD5E1",
            edgecolor="#94A3B8",
            alpha=0.75,
            label="Histogram Data Bangkitan",
        )
        ax.plot(x_grid, mixture_weibull_pdf(x_grid, om), color="#0F172A", linewidth=2.2, label="PDF Mixture Sejati f(x)")
        ax.plot(x_grid, om[0] * weibull_pdf(x_grid, om[1], om[2]), color="#0D9488", linestyle="--", linewidth=1.7, label="Komponen 1: p·f1(x)")
        ax.plot(x_grid, (1.0 - om[0]) * weibull_pdf(x_grid, om[3], om[4]), color="#D97706", linestyle="-.", linewidth=1.7, label="Komponen 2: (1-p)·f2(x)")

        ax.set_title(f"Skenario {sk} (n = {n_contoh})", fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Nilai Bangkitan (x)", fontsize=9.0, color="#1E293B")
        ax.set_ylabel("Kepadatan Peluang f(x)", fontsize=9.0, color="#1E293B")
        ax.grid(True, linewidth=0.35, color="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.3,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Distribusi Data Bangkitan vs Kurva PDF Mixture Weibull Sejati (Skenario A–D)",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
    tampilkan_grafik(
        fig,
        "Tahap 2: Histogram Data Bangkitan & Kurva PDF Teoretis Skenario A-D",
        nama_png="fig0_data_bangkitan_4_skenario.png",
        simpan=simpan_file,
    )
    return df_data


if __name__ == "__main__":
    df_contoh_data = tampilkan_data_bangkitan(n_contoh=300, seed=42)


# %% [markdown]
# ## Bagian 3: Penanganan *Label Switching*, Batas Ruang Pencarian, & *Initial Solution*
#
# ### Alasan & Rasional
# 1. **Identifiability (*Label Switching*):** Karena $f(x;\ p, k_1, c_1, k_2, c_2) \equiv f(x;\ 1-p, k_2, c_2, k_1, c_1)$, fungsi `align_to_reference()` digunakan saat simulasi agar perbandingan bias & galat parameter tetap adil, sedangkan `canonical_order()` mengurutkan $c_1 \le c_2$ saat parameter sejati tidak diketahui.
# 2. **Batas Pencarian Standar (*Fixed Bounds*):** Menjaga pencarian tetap berada pada domain valid ($p \in [0{,}05, 0{,}95]$, $k_j \in [0{,}30, 15{,}0]$, $c_j > 0$).
# 3. **Luaran Langsung Tahap Ini:** Menampilkan tabel batas ruang pencarian serta perbandingan 5 mode *initial solution* (`quantile`, `near`, `medium`, `far`, `random`) pada sampel Skenario B ($n = 300$).


# %%
def swap_components(omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Tukarkan label Komponen 1 <-> Komponen 2 sekaligus p <-> (1 - p)."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    return np.array([1.0 - p, k2, c2, k1, c1], dtype=float)


def align_to_reference(
    omega_est: Sequence[float] | np.ndarray,
    omega_ref: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """
    Selesaikan masalah label switching dengan memilih permutasi komponen yang paling
    dekat terhadap parameter acuan omega_ref (diukur via jarak relatif terboboti).
    Penting karena Skenario B & C memiliki c1 > c2, sedangkan A & D memiliki c1 < c2.
    """
    est = np.asarray(omega_est, dtype=float)
    ref = np.asarray(omega_ref, dtype=float)
    swapped = swap_components(est)

    scale = np.maximum(np.abs(ref), 0.1)
    d1 = float(np.sum(((est - ref) / scale) ** 2))
    d2 = float(np.sum(((swapped - ref) / scale) ** 2))
    return est.copy() if d1 <= d2 else swapped


def canonical_order(omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Urutkan komponen secara kanonik agar c1 <= c2 bila tidak ada parameter acuan."""
    est = np.asarray(omega, dtype=float)
    return est.copy() if est[2] <= est[4] else swap_components(est)


def get_default_bounds(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bentuk batas bawah dan batas atas ruang pencarian baku 5 parameter
    berdasarkan rentang data empiris x.
    """
    x_max = float(np.max(x))
    x_min = float(np.min(x))
    c_upper = max(4.0, 1.5 * x_max)
    c_lower = max(0.05, 0.3 * x_min)
    if c_lower >= c_upper:
        c_lower = 0.05

    lower = np.array([0.05, 0.30, c_lower, 0.30, c_lower], dtype=float)
    upper = np.array([0.95, 12.0, c_upper, 12.0, c_upper], dtype=float)
    return lower, upper


def _clip_to_bounds(vec: np.ndarray, bounds: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Jaga agar seluruh elemen parameter berada di dalam rentang [lower, upper]."""
    lb, ub = bounds
    return np.clip(vec, lb, ub)


def _quick_quantile_split_init(x: np.ndarray, bounds: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Inisialisasi cepat berbasis pembagian median/kuantil data x."""
    med = float(np.median(x))
    g1 = x[x <= med]
    g2 = x[x > med]
    c1_0 = float(np.mean(g1)) if len(g1) > 1 else float(np.quantile(x, 0.25))
    c2_0 = float(np.mean(g2)) if len(g2) > 1 else float(np.quantile(x, 0.75))
    k1_0 = max(0.8, min(6.0, float(np.mean(g1) / (np.std(g1) + 1e-6)))) if len(g1) > 2 else 2.0
    k2_0 = max(0.8, min(6.0, float(np.mean(g2) / (np.std(g2) + 1e-6)))) if len(g2) > 2 else 2.0
    return _clip_to_bounds(np.array([0.5, k1_0, c1_0, k2_0, c2_0], dtype=float), bounds)


def build_initial_solution(
    x: np.ndarray,
    bounds: Tuple[np.ndarray, np.ndarray],
    mode: str = "quantile",
    true_params: Optional[Sequence[float] | np.ndarray] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Bangkitkan vektor initial solution omega^(0) untuk skenario pengujian:
      - 'near'     : dekat nilai acuan / hasil kuantil (perturbasi ±10%)
      - 'medium'   : selisih sedang (±35% rentang atau perturbasi menengah)
      - 'far'      : jauh di dekat tepi batas luar ruang pencarian
      - 'quantile' : berbasis pemisahan kuantil data
      - 'random'   : acak merata di seluruh ruang batas
    """
    rng = np.random.default_rng(seed)
    lb, ub = bounds
    span = ub - lb
    mode_l = mode.lower().strip()

    if mode_l == "quantile":
        return _quick_quantile_split_init(x, bounds)

    if mode_l == "random":
        return rng.uniform(lb, ub)

    ref = np.asarray(true_params, dtype=float) if true_params is not None else _quick_quantile_split_init(x, bounds)

    if mode_l == "near":
        noise = rng.uniform(-0.10, 0.10, size=5) * np.maximum(np.abs(ref), 0.3)
        return _clip_to_bounds(ref + noise, bounds)

    if mode_l == "medium":
        signs = rng.choice([-1.0, 1.0], size=5)
        offset = signs * rng.uniform(0.18, 0.35, size=5) * span
        return _clip_to_bounds(ref + offset, bounds)

    if mode_l == "far":
        # Dorong nilai awal menjauhi pusat menuju ujung batas yang berlawanan dari ref
        mid = 0.5 * (lb + ub)
        far_vec = np.where(ref <= mid, ub - rng.uniform(0.02, 0.15, size=5) * span, lb + rng.uniform(0.02, 0.15, size=5) * span)
        return _clip_to_bounds(far_vec, bounds)

    raise ValueError(f"Mode initial solution '{mode}' tidak dikenali.")


def siapkan_sampel_demo(sk: str = "B", n: int = 300, seed: int = 42):
    """Menyiapkan sampel standar Skenario B (n=300) yang dipakai konsisten pada Tahap 3-8."""
    true_om = SCENARIOS[sk]["params"]
    x_demo = generate_mixture_weibull(n=n, omega=true_om, seed=seed)
    bounds_demo = get_default_bounds(x_demo)
    q_init = build_initial_solution(x_demo, bounds_demo, mode="quantile", seed=seed)
    return x_demo, true_om, bounds_demo, q_init


def uji_tahap_ruang_dan_inits() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menampilkan tabel batas ruang pencarian standar dan variasi Initial Solution."""
    x_demo, true_om, bounds_demo, _ = siapkan_sampel_demo()
    lb, ub = bounds_demo

    df_bounds = pd.DataFrame([
        {
            "Parameter": pname,
            "Nilai_Sejati": round(float(true_om[i]), 4),
            "Batas_Bawah": round(float(lb[i]), 4),
            "Batas_Atas": round(float(ub[i]), 4),
            "Lebar_Rentang": round(float(ub[i] - lb[i]), 4),
        }
        for i, pname in enumerate(PARAM_NAMES)
    ])
    tampilkan_tabel(df_bounds, "TAHAP 3A: BATAS RUANG PENCARIAN STANDAR (FIXED BOUNDS) SKENARIO B (n=300)", simpan=False)

    init_rows = [{
        "Mode_Initial": "True (Sejati)",
        "p": round(float(true_om[0]), 4),
        "k1": round(float(true_om[1]), 4),
        "c1": round(float(true_om[2]), 4),
        "k2": round(float(true_om[3]), 4),
        "c2": round(float(true_om[4]), 4),
        "LogLik_Awal": round(log_likelihood(true_om, x_demo), 3),
        "Jarak_L2_ke_True": 0.0,
    }]
    for mode in ["quantile", "near", "medium", "far", "random"]:
        vec = build_initial_solution(x_demo, bounds_demo, mode=mode, true_params=true_om, seed=42)
        al = align_to_reference(vec, true_om)
        init_rows.append({
            "Mode_Initial": mode,
            "p": round(float(al[0]), 4),
            "k1": round(float(al[1]), 4),
            "c1": round(float(al[2]), 4),
            "k2": round(float(al[3]), 4),
            "c2": round(float(al[4]), 4),
            "LogLik_Awal": round(log_likelihood(vec, x_demo), 3),
            "Jarak_L2_ke_True": round(float(np.linalg.norm(al - true_om)), 4),
        })

    df_inits = pd.DataFrame(init_rows)
    tampilkan_tabel(df_inits, "TAHAP 3B: PERBANDINGAN VEKTOR INITIAL SOLUTION & LOG-LIKELIHOOD AWAL (SKENARIO B, n=300)", simpan=False)
    return df_bounds, df_inits


if __name__ == "__main__":
    df_bounds_demo, df_inits_demo = uji_tahap_ruang_dan_inits()


# %% [markdown]
# ## Bagian 4: Metode 1 — Algoritma *Expectation-Maximization* (EM) & Hasil Run EM
#
# ### Rumus Matematis (Persamaan 6–9, Kılıç dkk., 2021)
# - **E-Step:** $\tau_{i1}^{(t)} = \dfrac{p^{(t)} f_1(x_i)}{p^{(t)} f_1(x_i) + (1-p^{(t)}) f_2(x_i)}$, $\tau_{i2}^{(t)} = 1 - \tau_{i1}^{(t)}$
# - **M-Step:** $p^{(t+1)} = \frac{1}{n}\sum \tau_{i1}^{(t)}$, $k_j^{(t+1)}$ dicari dari akar Eq. (7) via Newton 1D, dan $c_j^{(t+1)} = \left(\sum \tau_{ij}^{(t)} x_i^{k_j} / \sum \tau_{ij}^{(t)}\right)^{1/k_j}$.
#
# ### Luaran Langsung Tahap Ini
# Menjalankan EM pada sampel Skenario B ($n = 300$) dan langsung menampilkan **tabel estimasi EM** beserta **grafik PDF hasil EM + lintasan konvergensi monotonnya**.


# %%
def _solve_weibull_shape_eq7(log_x: np.ndarray, weights: np.ndarray, k_init: float) -> float:
    """
    Selesaikan Persamaan (7) untuk parameter bentuk k_j menggunakan metode
    Newton-Raphson 1D yang digeser rataannya (shift-invariant) agar bebas overflow,
    dengan fallback brentq bila turunan mendekati nol.
    """
    w_sum = float(weights.sum())
    if w_sum <= 1e-12:
        return float(k_init if 0.25 <= k_init <= 15.0 else (0.25 if k_init < 0.25 else 15.0))

    mean_log_x = float(weights @ log_x) / w_sum
    u = log_x - mean_log_x
    u2 = u * u

    def g(k_val: float) -> float:
        w_exp = weights * np.exp((k_val * u).clip(-60.0, 60.0))
        denom = float(w_exp.sum())
        if denom <= 1e-300:
            return 1.0 / k_val
        return (1.0 / k_val) - (float(w_exp @ u) / denom)

    k = float(k_init if 0.25 <= k_init <= 15.0 else (0.25 if k_init < 0.25 else 15.0))
    for _ in range(10):
        w_exp = weights * np.exp((k * u).clip(-60.0, 60.0))
        s0 = float(w_exp.sum())
        if s0 <= 1e-300:
            break
        s1 = float(w_exp @ u)
        s2 = float(w_exp @ u2)
        f_val = (1.0 / k) - (s1 / s0)
        df_val = -(1.0 / (k * k)) - ((s2 * s0 - s1 * s1) / (s0 * s0))
        if abs(df_val) < 1e-12:
            break
        k_new = k - f_val / df_val
        if 0.20 <= k_new <= 18.0:
            if abs(k_new - k) < 1e-5:
                return float(k_new if 0.25 <= k_new <= 15.0 else (0.25 if k_new < 0.25 else 15.0))
            k = k_new
        else:
            break

    try:
        if g(0.25) * g(15.0) < 0.0:
            k_root = optimize.brentq(g, 0.25, 15.0, xtol=1e-4, maxiter=35)
            return float(np.clip(k_root, 0.25, 15.0))
    except Exception:
        pass
    return float(np.clip(k, 0.25, 15.0))


def _log_weibull_from_logx(log_x: np.ndarray, k: float, c: float) -> np.ndarray:
    """Versi cepat _log_weibull_pdf menggunakan log_x yang sudah dihitung."""
    log_c = float(np.log(c))
    d = log_x - log_c
    return float(np.log(k)) - log_c + (k - 1.0) * d - np.exp((k * d).clip(-500.0, 50.0))


def _run_single_em(
    x: np.ndarray,
    log_x: np.ndarray,
    init_omega: Optional[np.ndarray],
    bounds: Tuple[np.ndarray, np.ndarray],
    max_iter: int,
    tol: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, int, bool, List[float], List[int]]:
    """Jalankan satu lintasan EM dari inisialisasi parameter atau z_{ij} acak."""
    n = len(x)
    lb, ub = bounds

    if init_omega is not None:
        omega = _clip_to_bounds(np.asarray(init_omega, dtype=float), bounds)
        p, k1, c1, k2, c2 = _validate_omega(omega)
        lf1 = float(np.log(p)) + _log_weibull_from_logx(log_x, k1, c1)
        lf2 = float(np.log(1.0 - p)) + _log_weibull_from_logx(log_x, k2, c2)
        log_denom = np.logaddexp(lf1, lf2)
        z1 = np.exp(lf1 - log_denom)
        z2 = 1.0 - z1
        prev_ll = float(log_denom.sum())
    else:
        z1 = rng.uniform(0.15, 0.85, size=n)
        z2 = 1.0 - z1
        k1, k2 = 1.5, 2.5
        prev_ll = -np.inf

    hist_ll: List[float] = []
    hist_evals: List[int] = []
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        sum_z1 = max(float(z1.sum()), 1e-8)
        sum_z2 = max(float(z2.sum()), 1e-8)

        # Langkah 2 (Eq. 6): proporsi pencampuran
        p = float(np.clip(sum_z1 / n, lb[0], ub[0]))

        # Langkah 3 (Eq. 7): parameter bentuk k1, k2
        k1 = float(np.clip(_solve_weibull_shape_eq7(log_x, z1, k1), lb[1], ub[1]))
        k2 = float(np.clip(_solve_weibull_shape_eq7(log_x, z2, k2), lb[3], ub[3]))

        # Langkah 4 (Eq. 8): parameter skala c1, c2 secara tertutup dengan shift-guard
        m1 = float(z1 @ log_x) / sum_z1
        m2 = float(z2 @ log_x) / sum_z2
        c1_raw = np.exp(m1) * ((float(z1 @ np.exp((k1 * (log_x - m1)).clip(-60.0, 60.0))) / sum_z1) ** (1.0 / k1))
        c2_raw = np.exp(m2) * ((float(z2 @ np.exp((k2 * (log_x - m2)).clip(-60.0, 60.0))) / sum_z2) ** (1.0 / k2))
        c1 = float(np.clip(c1_raw, lb[2], ub[2]))
        c2 = float(np.clip(c2_raw, lb[4], ub[4]))

        omega = np.array([p, k1, c1, k2, c2], dtype=float)

        # Langkah 5 (Eq. 9): E-step memperbarui z_{ij} di log-space
        lf1 = float(np.log(p)) + _log_weibull_from_logx(log_x, k1, c1)
        lf2 = float(np.log(1.0 - p)) + _log_weibull_from_logx(log_x, k2, c2)
        log_denom = np.logaddexp(lf1, lf2)
        curr_ll = float(log_denom.sum())

        hist_ll.append(curr_ll)
        hist_evals.append(it)

        # Langkah 6: Cek kriteria konvergensi |ln L^(r) - ln L^(r-1)| < tol
        if it > 1 and abs(curr_ll - prev_ll) < tol:
            converged = True
            break
        prev_ll = curr_ll

        z1 = np.exp(lf1 - log_denom).clip(1e-9, 1.0 - 1e-9)
        z2 = 1.0 - z1

    return omega, prev_ll if not hist_ll else hist_ll[-1], iters, converged, hist_ll, hist_evals


def fit_em(
    x: np.ndarray,
    init_params: Optional[Sequence[float] | np.ndarray] = None,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    max_iter: int = 200,
    tol: float = 1e-6,
    n_init: int = 3,
    seed: Optional[int] = 42,
) -> OptimizationResult:
    """
    Estimasi MLE Two-Component Mixture Weibull menggunakan Algoritma EM (Seksi 3.2).
    Bila init_params diberikan, menjalankan 1 lintasan deterministik dari init_params;
    bila None, menjalankan n_init start (1 kuantil + acak) dan mengambil yang terbaik.
    """
    t_start = time.perf_counter()
    x_arr = np.asarray(x, dtype=float)
    log_x = np.log(x_arr)
    use_bounds = bounds if bounds is not None else get_default_bounds(x_arr)
    rng = np.random.default_rng(seed)

    if init_params is not None:
        omega, ll, iters, conv, h_ll, h_ev = _run_single_em(
            x_arr, log_x, np.asarray(init_params, dtype=float), use_bounds, max_iter, tol, rng
        )
        total_evals = iters
    else:
        best_ll = -np.inf
        omega = _quick_quantile_split_init(x_arr, use_bounds)
        iters, conv, h_ll, h_ev = 0, False, [], []
        total_evals = 0
        for run_idx in range(max(1, n_init)):
            start_om = _quick_quantile_split_init(x_arr, use_bounds) if run_idx == 0 else None
            om_i, ll_i, it_i, cv_i, hl_i, _ = _run_single_em(
                x_arr, log_x, start_om, use_bounds, max_iter, tol, rng
            )
            total_evals += it_i
            if ll_i > best_ll:
                best_ll = ll_i
                omega = om_i
                iters = it_i
                conv = cv_i
                h_ll = hl_i
                h_ev = list(range(1, len(hl_i) + 1))
        ll = best_ll

    elapsed = time.perf_counter() - t_start
    reason = "Konvergen (|ΔlogL| < tol)" if conv else "Maksimum iterasi tercapai"
    return OptimizationResult(
        method="EM",
        params=omega,
        log_lik=float(ll),
        iterations=iters,
        n_evals=total_evals,
        elapsed_sec=elapsed,
        history_best_ll=h_ll,
        history_evals=h_ev,
        converged=conv,
        stop_reason=reason,
        bounds_used=use_bounds,
    )


def uji_tahap_em() -> pd.DataFrame:
    """Menjalankan dan menampilkan hasil evaluasi Metode EM beserta grafik konvergensinya."""
    x_demo, true_om, bounds_demo, _ = siapkan_sampel_demo()
    res_em = fit_em(x_demo, bounds=bounds_demo, max_iter=150, n_init=3, seed=42)
    HASIL_DEMO["EM"] = res_em
    al = align_to_reference(res_em.params, true_om)

    df_em = pd.DataFrame([
        {
            "Parameter": pname,
            "Nilai_Sejati": round(float(true_om[i]), 4),
            "Estimasi_EM": round(float(al[i]), 4),
            "Galat_Absolut": round(abs(float(al[i] - true_om[i])), 4),
        }
        for i, pname in enumerate(PARAM_NAMES)
    ])
    tampilkan_tabel(
        df_em,
        f"TAHAP 4: HASIL RUN METODE EM (LogLik={res_em.log_lik:.3f} | Iter={res_em.iterations} | Waktu={res_em.elapsed_sec:.3f} dtk)",
        simpan=False,
    )

    _setup_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    x_grid = np.linspace(0.05, max(4.2, float(np.max(x_demo)) * 1.06), 500)
    ax1.hist(x_demo, bins=22, density=True, color="#CBD5E1", edgecolor="#94A3B8", alpha=0.75, label="Data Bangkitan (n=300)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, true_om), color="#0F172A", linewidth=2.2, label="PDF Sejati (True)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, al), color="#D97706", linestyle="-", linewidth=2.1, label="PDF Estimasi EM")
    ax1.plot(x_grid, al[0] * weibull_pdf(x_grid, al[1], al[2]), color="#0D9488", linestyle="--", linewidth=1.4, label="Komponen 1 (EM)")
    ax1.plot(x_grid, (1.0 - al[0]) * weibull_pdf(x_grid, al[3], al[4]), color="#0284C7", linestyle=":", linewidth=1.6, label="Komponen 2 (EM)")
    ax1.set_title("Pencocokan Kurva PDF Metode EM (Skenario B, n = 300)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Nilai Pengamatan (x)", fontsize=9.0)
    ax1.set_ylabel("Kepadatan Peluang f(x)", fontsize=9.0)
    ax1.set_ylim(0.0, ax1.get_ylim()[1] * 1.24)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linewidth=0.35, color="#E2E8F0")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True, facecolor="#F8FAFC")

    ax2.plot(res_em.history_evals, res_em.history_best_ll, color="#D97706", marker="o", markersize=3.5, linewidth=2.0, label=f"EM (LogLik akhir: {res_em.log_lik:.2f})")
    ax2.set_title("Konvergensi Monoton Log-Likelihood EM per Iterasi", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Iterasi EM", fontsize=9.0)
    ax2.set_ylabel("Log-Likelihood", fontsize=9.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linewidth=0.35, color="#E2E8F0")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="#F8FAFC")

    plt.tight_layout(pad=1.3)
    tampilkan_grafik(fig, "Tahap 4: Pencocokan PDF & Konvergensi Metode EM", nama_png="fig_tahap4_em.png")
    return df_em


if __name__ == "__main__":
    df_hasil_em = uji_tahap_em()


# %% [markdown]
# ## Bagian 5: Metode 2 — Algoritma *Newton–Raphson* (NR) & Uji Sensitivitas Tebakan Awal
#
# ### Rumus Matematis
# $$\boldsymbol{\omega}^{(t+1)} = \boldsymbol{\omega}^{(t)} - \lambda_t \left[ \mathbf{H}\!\left(\boldsymbol{\omega}^{(t)}\right) \right]^{-1} \mathbf{g}\!\left(\boldsymbol{\omega}^{(t)}\right)$$
#
# ### Luaran Langsung Tahap Ini
# Menjalankan NR dari **2 titik awal berbeda** (tebakan awal kuantil yang baik vs tebakan awal jauh `far`) untuk memperlihatkan langsung **tabel perbandingan** serta **grafik kepekaan NR terhadap *initial solution***.


# %%
def _score_and_neg_hessian(omega: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hitung vektor skor s(omega) = d logL / d omega dan matriks informasi
    J(omega) = -d^2 logL / (d omega d omega^T) menggunakan beda hingga terpusat.
    """
    d = 5
    eps = np.maximum(1e-4, 1e-4 * np.abs(omega))
    f0 = log_likelihood(omega, x)
    grad = np.zeros(d, dtype=float)
    hess = np.zeros((d, d), dtype=float)

    for i in range(d):
        w_p = omega.copy(); w_p[i] += eps[i]
        w_m = omega.copy(); w_m[i] -= eps[i]
        fp = log_likelihood(w_p, x)
        fm = log_likelihood(w_m, x)
        grad[i] = (fp - fm) / (2.0 * eps[i])
        hess[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)

    for i in range(d):
        for j in range(i + 1, d):
            w_pp = omega.copy(); w_pp[i] += eps[i]; w_pp[j] += eps[j]
            w_pm = omega.copy(); w_pm[i] += eps[i]; w_pm[j] -= eps[j]
            w_mp = omega.copy(); w_mp[i] -= eps[i]; w_mp[j] += eps[j]
            w_mm = omega.copy(); w_mm[i] -= eps[i]; w_mm[j] -= eps[j]
            val = (
                log_likelihood(w_pp, x)
                - log_likelihood(w_pm, x)
                - log_likelihood(w_mp, x)
                + log_likelihood(w_mm, x)
            ) / (4.0 * eps[i] * eps[j])
            hess[i, j] = val
            hess[j, i] = val

    return grad, -hess  # J(omega) = -Hessian


def fit_newton_raphson(
    x: np.ndarray,
    init_params: Optional[Sequence[float] | np.ndarray] = None,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    max_iter: int = 80,
    tol: float = 1e-6,
    seed: Optional[int] = 42,
) -> OptimizationResult:
    """
    Estimasi MLE menggunakan algoritma Newton–Raphson (Seksi 3.1).
    Memperlihatkan konvergensi kuadratik bila nilai awal baik, sekaligus menunjukkan
    sensitivitas terhadap non-konkafitas / matriks informasi singular (Seksi 3.1 hlm. 1222).
    """
    t_start = time.perf_counter()
    x_arr = np.asarray(x, dtype=float)
    use_bounds = bounds if bounds is not None else get_default_bounds(x_arr)

    if init_params is not None:
        omega = _clip_to_bounds(np.asarray(init_params, dtype=float), use_bounds)
    else:
        omega = _quick_quantile_split_init(x_arr, use_bounds)

    curr_ll = log_likelihood(omega, x_arr)
    best_omega = omega.copy()
    best_ll = curr_ll

    hist_ll: List[float] = [curr_ll]
    hist_evals: List[int] = [1]
    n_evals = 1
    converged = False
    stop_reason = "Maksimum iterasi tercapai"
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        grad, info_mat = _score_and_neg_hessian(omega, x_arr)
        n_evals += 51  # 10 evaluasi gradien/diag + 40 evaluasi off-diagonal

        if float(np.linalg.norm(grad, ord=np.inf)) < tol:
            converged = True
            stop_reason = "Konvergen (||s(ω)|| < tol)"
            break

        try:
            cond = float(np.linalg.cond(info_mat))
            if not np.isfinite(cond) or cond > 1e10:
                # Regularisasi minimal untuk mencegah crash saat matriks hampir singular
                info_reg = info_mat + 1e-3 * np.eye(5)
                step = np.linalg.solve(info_reg, grad)
            else:
                step = np.linalg.solve(info_mat, grad)
        except np.linalg.LinAlgError:
            stop_reason = "Matriks informasi J(ω) singular"
            break

        if not np.all(np.isfinite(step)):
            stop_reason = "Langkah NR divergen (non-finite)"
            break

        # Backtracking line search terbatas (tetap dibatasi agar memperlihatkan sifat lokal NR)
        accepted = False
        alpha_step = 1.0
        for _ in range(8):
            cand = _clip_to_bounds(omega + alpha_step * step, use_bounds)
            cand_ll = log_likelihood(cand, x_arr)
            n_evals += 1
            if cand_ll > curr_ll:
                omega = cand
                curr_ll = cand_ll
                accepted = True
                break
            alpha_step *= 0.5

        if not accepted:
            # Tetap ambil langkah kecil teredam seperti NR klasik bila tidak naik
            cand = _clip_to_bounds(omega + 0.1 * step, use_bounds)
            cand_ll = log_likelihood(cand, x_arr)
            n_evals += 1
            if abs(cand_ll - curr_ll) < tol:
                converged = True
                stop_reason = "Konvergen lokal (|ΔlogL| < tol)"
                break
            omega = cand
            curr_ll = cand_ll

        if curr_ll > best_ll:
            best_ll = curr_ll
            best_omega = omega.copy()

        hist_ll.append(best_ll)
        hist_evals.append(n_evals)

        if len(hist_ll) >= 2 and abs(hist_ll[-1] - hist_ll[-2]) < tol and float(np.linalg.norm(step)) < 1e-4:
            converged = True
            stop_reason = "Konvergen (|ΔlogL| < tol)"
            break

    elapsed = time.perf_counter() - t_start
    return OptimizationResult(
        method="NR",
        params=best_omega,
        log_lik=float(best_ll),
        iterations=iters,
        n_evals=n_evals,
        elapsed_sec=elapsed,
        history_best_ll=hist_ll,
        history_evals=hist_evals,
        converged=converged,
        stop_reason=stop_reason,
        bounds_used=use_bounds,
    )


def uji_tahap_nr() -> pd.DataFrame:
    """Menjalankan NR dengan initial solution kuantil vs jauh agar terlihat sensitivitasnya."""
    x_demo, true_om, bounds_demo, q_init = siapkan_sampel_demo()
    init_far = build_initial_solution(x_demo, bounds_demo, mode="far", true_params=true_om, seed=42)

    res_nr_q = fit_newton_raphson(x_demo, init_params=q_init, bounds=bounds_demo, max_iter=60, seed=42)
    res_nr_far = fit_newton_raphson(x_demo, init_params=init_far, bounds=bounds_demo, max_iter=60, seed=42)
    HASIL_DEMO["NR"] = res_nr_q

    al_q = align_to_reference(res_nr_q.params, true_om)
    al_f = align_to_reference(res_nr_far.params, true_om)

    df_nr = pd.DataFrame([
        {
            "Kondisi": "True (Sejati)",
            "p": round(float(true_om[0]), 4),
            "k1": round(float(true_om[1]), 4),
            "c1": round(float(true_om[2]), 4),
            "k2": round(float(true_om[3]), 4),
            "c2": round(float(true_om[4]), 4),
            "LogLik": round(log_likelihood(true_om, x_demo), 3),
            "Galat_L2": 0.0,
            "Iterasi": 0,
            "Waktu_dtk": 0.0,
        },
        {
            "Kondisi": "NR (Init Kuantil)",
            "p": round(float(al_q[0]), 4),
            "k1": round(float(al_q[1]), 4),
            "c1": round(float(al_q[2]), 4),
            "k2": round(float(al_q[3]), 4),
            "c2": round(float(al_q[4]), 4),
            "LogLik": round(res_nr_q.log_lik, 3),
            "Galat_L2": round(float(np.linalg.norm(al_q - true_om)), 4),
            "Iterasi": res_nr_q.iterations,
            "Waktu_dtk": round(res_nr_q.elapsed_sec, 3),
        },
        {
            "Kondisi": "NR (Init Jauh)",
            "p": round(float(al_f[0]), 4),
            "k1": round(float(al_f[1]), 4),
            "c1": round(float(al_f[2]), 4),
            "k2": round(float(al_f[3]), 4),
            "c2": round(float(al_f[4]), 4),
            "LogLik": round(res_nr_far.log_lik, 3),
            "Galat_L2": round(float(np.linalg.norm(al_f - true_om)), 4),
            "Iterasi": res_nr_far.iterations,
            "Waktu_dtk": round(res_nr_far.elapsed_sec, 3),
        },
    ])
    tampilkan_tabel(df_nr, "TAHAP 5: HASIL RUN NEWTON-RAPHSON (INIT KUANTIL VS INIT JAUH, SKENARIO B, n=300)", simpan=False)

    _setup_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    x_grid = np.linspace(0.05, max(4.2, float(np.max(x_demo)) * 1.06), 500)
    ax1.hist(x_demo, bins=22, density=True, color="#CBD5E1", edgecolor="#94A3B8", alpha=0.75, label="Data Bangkitan (n=300)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, true_om), color="#0F172A", linewidth=2.2, label="PDF Sejati (True)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, al_q), color="#0D9488", linestyle="-", linewidth=2.0, label=f"NR Init Kuantil (LL: {res_nr_q.log_lik:.1f})")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, al_f), color="#DC2626", linestyle="--", linewidth=2.0, label=f"NR Init Jauh (LL: {res_nr_far.log_lik:.1f})")
    ax1.set_title("Kepekaan Kurva PDF Newton-Raphson terhadap Titik Awal", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Nilai Pengamatan (x)", fontsize=9.0)
    ax1.set_ylabel("Kepadatan Peluang f(x)", fontsize=9.0)
    ax1.set_ylim(0.0, ax1.get_ylim()[1] * 1.24)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linewidth=0.35, color="#E2E8F0")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True, facecolor="#F8FAFC")

    ax2.plot(res_nr_q.history_evals, res_nr_q.history_best_ll, color="#0D9488", marker="o", markersize=3.5, linewidth=2.0, label=f"NR Init Kuantil (akhir: {res_nr_q.log_lik:.2f})")
    ax2.plot(res_nr_far.history_evals, res_nr_far.history_best_ll, color="#DC2626", marker="x", markersize=4.5, linestyle="--", linewidth=2.0, label=f"NR Init Jauh (akhir: {res_nr_far.log_lik:.2f})")
    ax2.set_title("Lintasan Log-Likelihood Newton-Raphson", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Jumlah Evaluasi Fungsi Log-Likelihood", fontsize=9.0)
    ax2.set_ylabel("Best Log-Likelihood", fontsize=9.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linewidth=0.35, color="#E2E8F0")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#F8FAFC")

    plt.tight_layout(pad=1.3)
    tampilkan_grafik(fig, "Tahap 5: Performa Metode Newton-Raphson (Init Kuantil vs Init Jauh)", nama_png="fig_tahap5_nr.png")
    return df_nr


if __name__ == "__main__":
    df_hasil_nr = uji_tahap_nr()


# %% [markdown]
# ## Bagian 6: Metode 3 — *Simulated Annealing* (SA) & Hasil Run SA
#
# ### Rumus & Mekanisme Algoritma
# - **Perturbasi Solusi:** Menggeser 1–2 koordinat secara acak adaptif terhadap progres pendinginan.
# - **Penerimaan Metropolis:** Solusi memburuk ($\Delta E = -\Delta\ell > 0$) tetap diterima dengan peluang $P = \exp(-\Delta E / T)$ guna menghindari jebakan optimum lokal.
# - **Pendinginan Geometris:** $T_{m+1} = \alpha \cdot T_m$.
#
# ### Luaran Langsung Tahap Ini
# Menjalankan SA (`T0=5.0`, `cooling_rate=0.92`, `max_evals=1500`) pada sampel Skenario B ($n = 300$) lalu langsung menampilkan **tabel estimasi SA** dan **grafik kurva PDF + lintasan ganda (Log-Likelihood naik vs Suhu $T$ mendingin)**.


# %%
def fit_simulated_annealing(
    x: np.ndarray,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    init_params: Optional[Sequence[float] | np.ndarray] = None,
    T0: float = 5.0,
    cooling_rate: float = 0.92,
    steps_per_temp: int = 10,
    step_scale: float = 0.15,
    T_min: float = 1e-4,
    max_evals: int = 1500,
    stall_evals: int = 600,
    tol: float = 1e-6,
    seed: Optional[int] = 42,
) -> OptimizationResult:
    """
    Estimasi MLE Two-Component Mixture Weibull menggunakan Simulated Annealing (Seksi 3.3).
    Mengubah maksimasi log-likelihood menjadi minimasi E(omega) = -log L(omega)
    dengan perturbasi koordinat terkendali dan kriteria Metropolis P = exp(-(E' - E)/T).
    """
    t_start = time.perf_counter()
    x_arr = np.asarray(x, dtype=float)
    log_x = np.log(x_arr)
    use_bounds = bounds if bounds is not None else get_default_bounds(x_arr)
    lb, ub = use_bounds
    span = ub - lb
    rng = np.random.default_rng(seed)

    # Langkah 2: Solusi awal omega^(0)
    if init_params is not None:
        curr_omega = _clip_to_bounds(np.asarray(init_params, dtype=float), use_bounds)
    else:
        curr_omega = rng.uniform(lb, ub)

    curr_ll = _log_likelihood_with_logx(curr_omega, log_x)
    curr_energy = -curr_ll
    best_omega = curr_omega.copy()
    best_ll = curr_ll

    n_evals = 1
    hist_ll: List[float] = [best_ll]
    hist_evals: List[int] = [1]

    temp = float(T0)
    temp_levels = 0
    evals_since_improve = 0
    stop_reason = "Anggaran evaluasi maksimum tercapai"
    converged = False

    while n_evals < max_evals:
        if temp < T_min:
            converged = True
            stop_reason = f"Suhu minimum tercapai (T < {T_min})"
            break

        temp_levels += 1
        progress = n_evals / max(1, max_evals)
        # Skala langkah adaptif: lebar di awal untuk eksplorasi, menyempit di akhir untuk presisi
        sigma_vec = step_scale * (1.8 * (1.0 - 0.80 * progress)) * span

        for step_idx in range(steps_per_temp):
            if n_evals >= max_evals:
                break

            # Langkah 3: Bangkitkan tetangga via perturbasi 1 koordinat (atau 2 koordinat 20% peluang)
            cand_omega = curr_omega.copy()
            coord = (step_idx + temp_levels) % 5
            cand_omega[coord] += rng.normal(0.0, sigma_vec[coord])
            if rng.uniform(0.0, 1.0) < 0.20:
                coord2 = int(rng.integers(0, 5))
                cand_omega[coord2] += rng.normal(0.0, sigma_vec[coord2])
            cand_omega = _clip_to_bounds(cand_omega, use_bounds)

            cand_ll = _log_likelihood_with_logx(cand_omega, log_x)
            cand_energy = -cand_ll
            n_evals += 1

            # Langkah 4: Kriteria penerimaan Metropolis pada energi E = -log L
            delta_e = cand_energy - curr_energy
            if delta_e <= 0.0:
                accept = True
            else:
                exponent = -delta_e / max(temp, 1e-12)
                accept = rng.uniform(0.0, 1.0) < (np.exp(exponent) if exponent > -700.0 else 0.0)

            if accept:
                curr_omega = cand_omega
                curr_ll = cand_ll
                curr_energy = cand_energy

            if cand_ll > best_ll + tol:
                best_ll = cand_ll
                best_omega = cand_omega.copy()
                evals_since_improve = 0
            else:
                evals_since_improve += 1

            # Catat jejak konvergensi
            hist_ll.append(best_ll)
            hist_evals.append(n_evals)

            # Hentikan karena stall hanya setelah proses pendinginan berjalan minimal 40% anggaran
            if progress >= 0.40 and evals_since_improve >= stall_evals:
                converged = True
                stop_reason = f"Konvergen dini (tanpa perbaikan selama {stall_evals} evaluasi)"
                break

        if converged:
            break

        # Langkah 5: Pendinginan suhu geometrik T_{t+1} = alpha * T_t
        temp *= cooling_rate

    elapsed = time.perf_counter() - t_start
    return OptimizationResult(
        method="SA",
        params=best_omega,
        log_lik=float(best_ll),
        iterations=temp_levels,
        n_evals=n_evals,
        elapsed_sec=elapsed,
        history_best_ll=hist_ll,
        history_evals=hist_evals,
        converged=converged or (n_evals >= max_evals),
        stop_reason=stop_reason,
        bounds_used=use_bounds,
    )


def uji_tahap_sa() -> pd.DataFrame:
    """Menjalankan Simulated Annealing dan menampilkan tabel serta grafik pendinginan & konvergensi."""
    x_demo, true_om, bounds_demo, _ = siapkan_sampel_demo()
    T0_val, alpha_val, steps_val = 5.0, 0.92, 10
    res_sa = fit_simulated_annealing(
        x_demo,
        bounds=bounds_demo,
        T0=T0_val,
        cooling_rate=alpha_val,
        steps_per_temp=steps_val,
        step_scale=0.15,
        max_evals=MAX_EVALS,
        seed=42,
    )
    HASIL_DEMO["SA"] = res_sa
    al = align_to_reference(res_sa.params, true_om)

    df_sa_demo = pd.DataFrame([
        {
            "Parameter": pname,
            "Nilai_Sejati": round(float(true_om[i]), 4),
            "Estimasi_SA": round(float(al[i]), 4),
            "Galat_Absolut": round(abs(float(al[i] - true_om[i])), 4),
        }
        for i, pname in enumerate(PARAM_NAMES)
    ])
    tampilkan_tabel(
        df_sa_demo,
        f"TAHAP 6: HASIL RUN SIMULATED ANNEALING (LogLik={res_sa.log_lik:.3f} | Evals={res_sa.n_evals} | Waktu={res_sa.elapsed_sec:.3f} dtk)",
        simpan=False,
    )
    print(f"[Info SA] Alasan berhenti: {res_sa.stop_reason}")

    _setup_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    x_grid = np.linspace(0.05, max(4.2, float(np.max(x_demo)) * 1.06), 500)
    ax1.hist(x_demo, bins=22, density=True, color="#CBD5E1", edgecolor="#94A3B8", alpha=0.75, label="Data Bangkitan (n=300)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, true_om), color="#0F172A", linewidth=2.2, label="PDF Sejati (True)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, al), color="#0284C7", linestyle="-", linewidth=2.1, label="PDF Estimasi SA")
    ax1.set_title("Pencocokan Kurva PDF Simulated Annealing (Skenario B, n = 300)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Nilai Pengamatan (x)", fontsize=9.0)
    ax1.set_ylabel("Kepadatan Peluang f(x)", fontsize=9.0)
    ax1.set_ylim(0.0, ax1.get_ylim()[1] * 1.20)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linewidth=0.35, color="#E2E8F0")
    ax1.legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True, facecolor="#F8FAFC")

    evals = np.asarray(res_sa.history_evals, dtype=float)
    temps = np.array([T0_val if ev <= 1 else T0_val * (alpha_val ** int((ev - 2) // steps_val)) for ev in evals])

    l1 = ax2.plot(evals, res_sa.history_best_ll, color="#0284C7", linewidth=2.1, label=f"Best Log-Likelihood (akhir: {res_sa.log_lik:.2f})")
    ax2.set_title("Konvergensi SA vs Jadwal Pendinginan Suhu (T)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Jumlah Evaluasi Fungsi Log-Likelihood", fontsize=9.0)
    ax2.set_ylabel("Best Log-Likelihood", fontsize=9.0, color="#0284C7")
    ax2.set_ylim(bottom=res_sa.log_lik - 150.0, top=res_sa.log_lik + 10.0)
    ax2.tick_params(axis="y", colors="#0284C7")
    ax2.spines["top"].set_visible(False)
    ax2.grid(True, linewidth=0.35, color="#E2E8F0")

    ax2_t = ax2.twinx()
    l2 = ax2_t.plot(evals, temps, color="#D97706", linestyle="--", linewidth=1.7, label=f"Suhu Pendinginan T (T0={T0_val}, alpha={alpha_val})")
    ax2_t.set_ylabel("Suhu Annealing (T)", fontsize=9.0, color="#D97706")
    ax2_t.tick_params(axis="y", colors="#D97706")
    ax2_t.spines["top"].set_visible(False)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="center right", fontsize=7.6, frameon=True, facecolor="#F8FAFC")

    plt.tight_layout(pad=1.3)
    tampilkan_grafik(fig, "Tahap 6: Pencocokan PDF & Jadwal Pendinginan Simulated Annealing (SA)", nama_png="fig_tahap6_sa.png")
    return df_sa_demo


if __name__ == "__main__":
    df_hasil_sa = uji_tahap_sa()


# %% [markdown]
# ## Bagian 7: Metode 4 — *Genetic Algorithm* (`GA_Fixed` & `GA_Adaptive`) & Penyempitan Ruang Pencarian EM
#
# ### Rumus & Inovasi Utama Paper (Bagian 3.4, Kılıç dkk., 2021)
# - **`GA_Fixed`:** Menggunakan batas ruang pencarian standar yang lebar (*Fixed Bounds*).
# - **`GA_Adaptive`:** Menggunakan `construct_adaptive_em_bounds()` (Bootstrap EM sebanyak $B = 50$ kali) untuk membangun interval persentil adaptif $[L_d^{\text{adapt}}, U_d^{\text{adapt}}]$ yang fokus di sekitar optimum global sebelum evolusi GA dimulai.
#
# ### Luaran Langsung Tahap Ini
# 1. **Tabel 7A:** Perbandingan lebar ruang pencarian *Fixed* vs *EM-Adaptive* beserta persentase penyempitannya.
# 2. **Tabel 7B:** Perbandingan hasil estimasi `GA_Fixed` vs `GA_Adaptive` terhadap parameter sejati.
# 3. **Grafik 2-Panel:** Diagram rentang penyempitan ruang pencarian 5 parameter (kiri) dan kurva konvergensi evolusi `GA_Fixed` vs `GA_Adaptive` (kanan).


# %%
def construct_adaptive_em_bounds(
    x: np.ndarray,
    B: int = 60,
    alpha: float = 0.05,
    base_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Konstruksi Data-Based Adaptive Search Space menggunakan EM-based Bootstrap
    Percentile Interval sesuai 7 langkah pada Seksi 3.4.1 Kılıç et al. (2021):
      1. Hitung estimasi EM awal omega* pada data x.
      2–4. Lakukan B replikasi bootstrap dengan pengembalian dan hitung estimasi EM.
      5–7. Urutkan replikat per parameter dan ambil persentil (alpha/2, 1 - alpha/2).
    """
    x_arr = np.asarray(x, dtype=float)
    log_x_full = np.log(x_arr)
    n = len(x_arr)
    use_base = base_bounds if base_bounds is not None else get_default_bounds(x_arr)
    rng = np.random.default_rng(seed)

    # Langkah 1: Estimasi EM pada data asli sebagai jangkar anti-label-switching
    base_res = fit_em(x_arr, bounds=use_base, max_iter=80, tol=1e-5, n_init=2, seed=seed)
    omega_star = canonical_order(base_res.params)

    replicates = np.empty((B, 5), dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        x_b = x_arr[idx]
        log_x_b = log_x_full[idx]
        om_b, _, _, _, _, _ = _run_single_em(
            x_b, log_x_b, omega_star, use_base, max_iter=25, tol=5e-4, rng=rng
        )
        replicates[b] = align_to_reference(om_b, omega_star)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    lb_adapt = np.percentile(replicates, low_q, axis=0)
    ub_adapt = np.percentile(replicates, high_q, axis=0)

    # Pengaman lebar minimum agar populasi GA tetap memiliki keragaman eksplorasi
    min_width = np.array([0.08, 0.40, 0.20, 0.40, 0.20], dtype=float)
    width = ub_adapt - lb_adapt
    too_narrow = width < min_width
    if np.any(too_narrow):
        mid = 0.5 * (lb_adapt + ub_adapt)
        lb_adapt[too_narrow] = mid[too_narrow] - 0.5 * min_width[too_narrow]
        ub_adapt[too_narrow] = mid[too_narrow] + 0.5 * min_width[too_narrow]

    lb_adapt = np.maximum(lb_adapt, use_base[0])
    ub_adapt = np.minimum(ub_adapt, use_base[1])
    # Pastikan selalu valid lb < ub
    ub_adapt = np.maximum(ub_adapt, lb_adapt + 1e-3)
    return lb_adapt, ub_adapt


def _select_parents_roulette(fitness: np.ndarray, n_parents: int, rng: np.random.Generator) -> np.ndarray:
    """Seleksi induk Roulette Wheel (Seksi 3.4) dengan shift-scaling agar positif."""
    f_min = float(np.min(fitness))
    f_max = float(np.max(fitness))
    spread = max(f_max - f_min, 1.0)
    weights = (fitness - f_min) + 0.05 * spread
    probs = weights / np.sum(weights)
    return rng.choice(len(fitness), size=n_parents, replace=True, p=probs)


def _select_parents_tournament(
    fitness: np.ndarray, n_parents: int, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Seleksi induk Tournament Selection berukuran k."""
    n_pop = len(fitness)
    k_eff = min(k, n_pop)
    chosen = np.empty(n_parents, dtype=int)
    for i in range(n_parents):
        cands = rng.integers(0, n_pop, size=k_eff)
        chosen[i] = int(cands[int(np.argmax(fitness[cands]))])
    return chosen


def fit_genetic_algorithm(
    x: np.ndarray,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    use_adaptive_em: bool = True,
    B_bootstrap: int = 60,
    alpha_ci: float = 0.05,
    init_params: Optional[Sequence[float] | np.ndarray] = None,
    pop_size: int = 10,
    max_generations: int = 200,
    crossover_rate: float = 0.80,
    mutation_rate: float = 0.10,
    n_elite: int = 1,
    selection_method: str = "roulette",
    max_evals: int = 1500,
    stall_generations: int = 45,
    tol: float = 1e-6,
    seed: Optional[int] = 42,
) -> OptimizationResult:
    """
    Estimasi MLE Two-Component Mixture Weibull menggunakan Genetic Algorithm (Seksi 3.4).
    Mendukung dua mode ruang pencarian:
      - use_adaptive_em=True  : Adaptive Search Space berbasis EM-Bootstrap (Kılıç et al., 2021)
      - use_adaptive_em=False : Ruang batas tetap untuk perbandingan langsung head-to-head dengan SA
    """
    t_start = time.perf_counter()
    x_arr = np.asarray(x, dtype=float)
    log_x_row = np.log(x_arr)[None, :]
    base_bounds = bounds if bounds is not None else get_default_bounds(x_arr)
    rng = np.random.default_rng(seed)

    if use_adaptive_em:
        search_bounds = construct_adaptive_em_bounds(
            x_arr, B=B_bootstrap, alpha=alpha_ci, base_bounds=base_bounds, seed=seed
        )
    else:
        search_bounds = base_bounds

    lb, ub = search_bounds
    span = ub - lb

    # Langkah 1: Bangkitkan populasi awal real-coded berukuran pop_size
    pop = rng.uniform(lb, ub, size=(pop_size, 5))
    if init_params is not None:
        pop[0] = _clip_to_bounds(np.asarray(init_params, dtype=float), search_bounds)

    # Langkah 2: Evaluasi fitness (log-likelihood) populasi awal
    fitness = _log_likelihood_pop_with_logx(pop, log_x_row)
    n_evals = pop_size

    best_idx = int(np.argmax(fitness))
    best_omega = pop[best_idx].copy()
    best_ll = float(fitness[best_idx])

    hist_ll: List[float] = [best_ll]
    hist_evals: List[int] = [n_evals]

    gens_since_improve = 0
    gen = 0
    stop_reason = "Maksimum generasi tercapai"
    converged = False
    method_name = "GA_Adaptive" if use_adaptive_em else "GA_Fixed"

    while gen < max_generations and n_evals + pop_size <= max_evals:
        gen += 1
        order = np.argsort(fitness)[::-1]
        next_pop = np.empty_like(pop)

        # Pertahankan individu elitis terbaik (default Tabel 1: 1 elit)
        elite_count = min(max(0, n_elite), pop_size)
        if elite_count > 0:
            next_pop[:elite_count] = pop[order[:elite_count]]

        n_needed = pop_size - elite_count
        if selection_method.lower() == "tournament":
            p_idx = _select_parents_tournament(fitness, max(2, n_needed + 1), k=3, rng=rng)
        else:
            p_idx = _select_parents_roulette(fitness, max(2, n_needed + 1), rng=rng)

        # Langkah 4: Reproduksi anak lewat BLX-alpha crossover & mutasi Gaussian teredam
        progress = n_evals / max(1, max_evals)
        mut_sigma = (0.18 * (1.0 - 0.65 * progress)) * span

        idx_out = elite_count
        cursor = 0
        while idx_out < pop_size:
            par1 = pop[p_idx[cursor % len(p_idx)]]
            par2 = pop[p_idx[(cursor + 1) % len(p_idx)]]
            cursor += 2

            if rng.uniform(0.0, 1.0) < crossover_rate:
                # Blend crossover BLX-0.5 pada representasi real-coded
                lo_g = np.minimum(par1, par2)
                hi_g = np.maximum(par1, par2)
                diff = hi_g - lo_g
                c_a = rng.uniform(lo_g - 0.5 * diff, hi_g + 0.5 * diff)
                c_b = rng.uniform(lo_g - 0.5 * diff, hi_g + 0.5 * diff)
            else:
                c_a = par1.copy()
                c_b = par2.copy()

            for child in (c_a, c_b):
                if idx_out >= pop_size:
                    break
                mut_mask = rng.uniform(0.0, 1.0, size=5) < mutation_rate
                if np.any(mut_mask):
                    child[mut_mask] += rng.normal(0.0, mut_sigma[mut_mask])
                next_pop[idx_out] = _clip_to_bounds(child, search_bounds)
                idx_out += 1

        # Langkah 5: Evaluasi populasi generasi baru
        pop = next_pop
        fitness = _log_likelihood_pop_with_logx(pop, log_x_row)
        n_evals += pop_size

        gen_best_idx = int(np.argmax(fitness))
        gen_best_ll = float(fitness[gen_best_idx])
        if gen_best_ll > best_ll + tol:
            best_ll = gen_best_ll
            best_omega = pop[gen_best_idx].copy()
            gens_since_improve = 0
        else:
            gens_since_improve += 1

        hist_ll.append(best_ll)
        hist_evals.append(n_evals)

        if gens_since_improve >= stall_generations:
            converged = True
            stop_reason = f"Konvergen dini (tanpa perbaikan selama {stall_generations} generasi)"
            break

    if not converged and n_evals + pop_size > max_evals:
        stop_reason = f"Anggaran evaluasi tercapai (<= {max_evals})"

    elapsed = time.perf_counter() - t_start
    return OptimizationResult(
        method=method_name,
        params=best_omega,
        log_lik=float(best_ll),
        iterations=gen,
        n_evals=n_evals,
        elapsed_sec=elapsed,
        history_best_ll=hist_ll,
        history_evals=hist_evals,
        converged=converged or (gen >= max_generations),
        stop_reason=stop_reason,
        bounds_used=search_bounds,
    )


def uji_tahap_ga() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Membandingkan GA Fixed Bounds vs GA EM-Adaptive beserta visualisasi penyempitan ruang pencarian."""
    x_demo, true_om, bounds_demo, _ = siapkan_sampel_demo()
    lb_fix, ub_fix = bounds_demo

    # Konstruksi dan penyelarasan label batas adaptif EM agar sesuai urutan komponen Skenario B
    lb_ad, ub_ad = construct_adaptive_em_bounds(x_demo, B=50, base_bounds=bounds_demo, seed=42)
    mid_ad = 0.5 * (lb_ad + ub_ad)
    if np.linalg.norm(swap_components(mid_ad) - true_om) < np.linalg.norm(mid_ad - true_om):
        lb_ad_disp = np.array([1.0 - ub_ad[0], lb_ad[3], lb_ad[4], lb_ad[1], lb_ad[2]], dtype=float)
        ub_ad_disp = np.array([1.0 - lb_ad[0], ub_ad[3], ub_ad[4], ub_ad[1], ub_ad[2]], dtype=float)
    else:
        lb_ad_disp, ub_ad_disp = lb_ad.copy(), ub_ad.copy()

    df_space = pd.DataFrame([
        {
            "Parameter": pname,
            "Nilai_Sejati": round(float(true_om[i]), 4),
            "Fixed_Low": round(float(lb_fix[i]), 4),
            "Fixed_High": round(float(ub_fix[i]), 4),
            "Adapt_Low": round(float(lb_ad_disp[i]), 4),
            "Adapt_High": round(float(ub_ad_disp[i]), 4),
            "Penyempitan_Persen": round(
                100.0 * (1.0 - (float(ub_ad_disp[i] - lb_ad_disp[i]) / max(float(ub_fix[i] - lb_fix[i]), 1e-12))),
                2,
            ),
        }
        for i, pname in enumerate(PARAM_NAMES)
    ])
    tampilkan_tabel(df_space, "TAHAP 7A: PENYEMPITAN RUANG PENCARIAN FIXED VS EM-ADAPTIVE (SKENARIO B, n=300)", simpan=False)

    res_gaf = fit_genetic_algorithm(x_demo, bounds=bounds_demo, use_adaptive_em=False, max_evals=MAX_EVALS, seed=42)
    res_gaa = fit_genetic_algorithm(x_demo, bounds=bounds_demo, use_adaptive_em=True, B_bootstrap=50, max_evals=MAX_EVALS, seed=42)
    HASIL_DEMO["GA_Fixed"] = res_gaf
    HASIL_DEMO["GA_Adaptive"] = res_gaa

    al_f = align_to_reference(res_gaf.params, true_om)
    al_a = align_to_reference(res_gaa.params, true_om)

    df_ga_comp = pd.DataFrame([
        {
            "Varian_GA": "True (Sejati)",
            "p": round(float(true_om[0]), 4),
            "k1": round(float(true_om[1]), 4),
            "c1": round(float(true_om[2]), 4),
            "k2": round(float(true_om[3]), 4),
            "c2": round(float(true_om[4]), 4),
            "LogLik": round(log_likelihood(true_om, x_demo), 3),
            "Galat_L2": 0.0,
            "Generasi": 0,
            "Waktu_dtk": 0.0,
        },
        {
            "Varian_GA": "GA_Fixed",
            "p": round(float(al_f[0]), 4),
            "k1": round(float(al_f[1]), 4),
            "c1": round(float(al_f[2]), 4),
            "k2": round(float(al_f[3]), 4),
            "c2": round(float(al_f[4]), 4),
            "LogLik": round(res_gaf.log_lik, 3),
            "Galat_L2": round(float(np.linalg.norm(al_f - true_om)), 4),
            "Generasi": res_gaf.iterations,
            "Waktu_dtk": round(res_gaf.elapsed_sec, 3),
        },
        {
            "Varian_GA": "GA_Adaptive",
            "p": round(float(al_a[0]), 4),
            "k1": round(float(al_a[1]), 4),
            "c1": round(float(al_a[2]), 4),
            "k2": round(float(al_a[3]), 4),
            "c2": round(float(al_a[4]), 4),
            "LogLik": round(res_gaa.log_lik, 3),
            "Galat_L2": round(float(np.linalg.norm(al_a - true_om)), 4),
            "Generasi": res_gaa.iterations,
            "Waktu_dtk": round(res_gaa.elapsed_sec, 3),
        },
    ])
    tampilkan_tabel(df_ga_comp, "TAHAP 7B: HASIL RUN GA FIXED BOUNDS VS GA EM-ADAPTIVE (SKENARIO B, n=300)", simpan=False)

    _setup_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    y_pos = np.arange(len(PARAM_NAMES))
    span_fix = np.maximum(ub_fix - lb_fix, 1e-12)
    ad_low_pct = 100.0 * (lb_ad_disp - lb_fix) / span_fix
    ad_width_pct = 100.0 * (ub_ad_disp - lb_ad_disp) / span_fix
    true_pct = 100.0 * (true_om - lb_fix) / span_fix

    ax1.barh(y_pos, np.full(5, 100.0), height=0.52, color="#E2E8F0", edgecolor="#94A3B8", label="Ruang Fixed Bounds (0–100%)")
    ax1.barh(y_pos, ad_width_pct, left=ad_low_pct, height=0.52, color="#0D9488", alpha=0.85, edgecolor="#0F766E", label="Ruang EM-Adaptive (Bootstrap 95%)")
    ax1.scatter(true_pct, y_pos, marker="*", s=130, color="#DC2626", zorder=5, label="Posisi Parameter Sejati")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(list(PARAM_NAMES), fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(-3, 105)
    ax1.set_xlabel("Posisi Relatif terhadap Fixed Bounds (%)", fontsize=9.0)
    ax1.set_title("Efektivitas Penyempitan Ruang Pencarian EM-Adaptive", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="x", linewidth=0.35, color="#E2E8F0")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#F8FAFC")

    ax2.plot(res_gaf.history_evals, res_gaf.history_best_ll, color="#7C3AED", linestyle="--", linewidth=2.0, label=f"GA Fixed (akhir: {res_gaf.log_lik:.2f})")
    ax2.plot(res_gaa.history_evals, res_gaa.history_best_ll, color="#0D9488", linewidth=2.2, label=f"GA EM-Adaptive (akhir: {res_gaa.log_lik:.2f})")
    ax2.set_title("Kecepatan Konvergensi Evolusi GA Fixed vs EM-Adaptive", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Jumlah Evaluasi Fungsi Log-Likelihood", fontsize=9.0)
    ax2.set_ylabel("Best Log-Likelihood", fontsize=9.0)
    ax2.set_ylim(bottom=res_gaa.log_lik - 140.0, top=res_gaa.log_lik + 10.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linewidth=0.35, color="#E2E8F0")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#F8FAFC")

    plt.tight_layout(pad=1.3)
    tampilkan_grafik(fig, "Tahap 7: Penyempitan Ruang Pencarian & Evolusi Genetic Algorithm (GA)", nama_png="fig_tahap7_ga.png")
    return df_space, df_ga_comp


if __name__ == "__main__":
    df_ruang_ga, df_hasil_ga = uji_tahap_ga()


# %% [markdown]
# ## Bagian 8: Metrik Evaluasi (Persamaan 10–17), Ringkasan *Head-to-Head*, & Grafik 3D *Log-Likelihood Surface*
#
# ### Rumus Metrik Kinerja
# - **Monte Carlo (`evaluate_monte_carlo`):** Bias, Varians, MSE per parameter, serta **Deficiency gabungan** $\text{DEF} = \sum_{d=1}^{5} \text{MSE}(\hat{\omega}_d)$.
# - ***Goodness-of-Fit* (`evaluate_goodness_of_fit`):** Anderson–Darling ($A^2$), Cramér–von Mises ($W^2$), $\text{RMSE}_{\text{CDF}}$, $R^2$, dan statistik Kolmogorov–Smirnov ($D_{\text{KS}}$).
#
# ### Luaran Langsung Tahap Ini
# 1. **Tabel 8A & 8B:** Rangkuman *Head-to-Head* kelima metode (`NR`, `EM`, `SA`, `GA_Fixed`, `GA_Adaptive`) beserta seluruh metrik GOF dan galat absolutnya.
# 2. **Grafik 2D Ringkasan:** Overlay PDF gabungan & perbandingan lintasan konvergensi seluruh metode.
# 3. **Grafik 3D *Log-Likelihood Surface* & Peta Kontur 2D:** Memvisualisasikan lanskap 3 dimensi fungsi Log-Likelihood terhadap pasangan parameter skala $(c_1, c_2)$ beserta posisi solusi akhir `True`, `NR`, `EM`, `SA`, `GA_Fixed`, dan `GA_Adaptive`.


# %%
def evaluate_monte_carlo(
    estimates_list: Sequence[Sequence[float] | np.ndarray],
    true_params: Sequence[float] | np.ndarray,
) -> Dict[str, object]:
    """
    Hitung Mean, Bias (Eq. 10), Var (Eq. 12), MSE (Eq. 11), serta
    Deficiency gabungan DEF (Eq. 13) terhadap vektor parameter sejati.
    """
    true_vec = np.asarray(true_params, dtype=float)
    aligned = np.array([align_to_reference(est, true_vec) for est in estimates_list], dtype=float)
    n_rep = aligned.shape[0]

    mean_est = np.mean(aligned, axis=0)
    bias = mean_est - true_vec
    if n_rep > 1:
        var = np.sum((aligned - mean_est[None, :]) ** 2, axis=0) / (n_rep - 1)
    else:
        var = np.zeros(5, dtype=float)
    mse = var + (bias ** 2)
    deficiency = float(np.sum(mse))

    per_param = {}
    for idx, pname in enumerate(PARAM_NAMES):
        per_param[pname] = {
            "true": float(true_vec[idx]),
            "mean": float(mean_est[idx]),
            "bias": float(bias[idx]),
            "var": float(var[idx]),
            "mse": float(mse[idx]),
        }

    return {
        "n_rep": n_rep,
        "deficiency": deficiency,
        "per_param": per_param,
        "aligned_estimates": aligned,
    }


def evaluate_goodness_of_fit(
    x: np.ndarray,
    omega: Sequence[float] | np.ndarray,
) -> Dict[str, float]:
    """
    Hitung kriteria kecocokan distribusi pada data (Seksi 4.2, Eq. 14–17):
      - Log-Likelihood
      - Anderson–Darling (AD / A^2, Eq. 14)
      - Cramér–von Mises (CVM / omega_n^2, Eq. 15)
      - RMSE_CDF (Eq. 16)
      - R^2 (Eq. 17)
      - Kolmogorov–Smirnov (D_KS) dan p-value
    """
    x_sorted = np.sort(np.asarray(x, dtype=float))
    n = len(x_sorted)
    f_hat = np.clip(mixture_weibull_cdf(x_sorted, omega), 1e-12, 1.0 - 1e-12)
    i_idx = np.arange(1, n + 1, dtype=float)

    # Eq. (14): Anderson-Darling
    ad_sum = np.sum(((2.0 * i_idx - 1.0) / n) * (np.log(f_hat) + np.log(1.0 - f_hat[::-1])))
    ad_stat = float(-n - ad_sum)

    # Eq. (15): Cramer-von Mises
    cvm_stat = float((1.0 / (12.0 * n)) + np.sum((f_hat - ((2.0 * i_idx - 1.0) / (2.0 * n))) ** 2))

    # Eq. (16) & (17): RMSE & R^2
    emp_cdf = i_idx / (n + 1.0)
    ss_res = float(np.sum((f_hat - emp_cdf) ** 2))
    rmse_cdf = float(np.sqrt(ss_res / n))
    ss_tot = float(np.sum((f_hat - np.mean(f_hat)) ** 2))
    r2_val = float(1.0 - (ss_res / max(ss_tot, 1e-12)))

    # Uji Kolmogorov-Smirnov (KS)
    ks_res = stats.kstest(x_sorted, lambda t: mixture_weibull_cdf(t, omega))

    return {
        "log_lik": log_likelihood(omega, x_sorted),
        "AD": ad_stat,
        "CVM": cvm_stat,
        "RMSE_CDF": rmse_cdf,
        "R2": r2_val,
        "KS_stat": float(ks_res.statistic),
        "KS_pvalue": float(ks_res.pvalue),
    }


def uji_head_to_head_dan_3d() -> pd.DataFrame:
    """Merangkum perbandingan Head-to-Head ke-5 metode dan memvisualisasikan permukaan 3D Log-Likelihood."""
    x_demo, true_om, bounds_demo, q_init = siapkan_sampel_demo()

    # Gunakan hasil Tahap 4-7 bila sudah tersedia; hitung otomatis bila sel ini dijalankan langsung
    if "NR" not in HASIL_DEMO:
        HASIL_DEMO["NR"] = fit_newton_raphson(x_demo, init_params=q_init, bounds=bounds_demo, max_iter=60, seed=42)
    if "EM" not in HASIL_DEMO:
        HASIL_DEMO["EM"] = fit_em(x_demo, bounds=bounds_demo, max_iter=150, n_init=3, seed=42)
    if "SA" not in HASIL_DEMO:
        HASIL_DEMO["SA"] = fit_simulated_annealing(x_demo, bounds=bounds_demo, max_evals=MAX_EVALS, seed=42)
    if "GA_Fixed" not in HASIL_DEMO:
        HASIL_DEMO["GA_Fixed"] = fit_genetic_algorithm(x_demo, bounds=bounds_demo, use_adaptive_em=False, max_evals=MAX_EVALS, seed=42)
    if "GA_Adaptive" not in HASIL_DEMO:
        HASIL_DEMO["GA_Adaptive"] = fit_genetic_algorithm(x_demo, bounds=bounds_demo, use_adaptive_em=True, B_bootstrap=50, max_evals=MAX_EVALS, seed=42)

    metode_order = ["NR", "EM", "SA", "GA_Fixed", "GA_Adaptive"]
    metode_hasil = [HASIL_DEMO[m] for m in metode_order]

    gof_true = evaluate_goodness_of_fit(x_demo, true_om)
    baris = [{
        "Metode": "True (Sejati)",
        "p": round(float(true_om[0]), 4),
        "k1": round(float(true_om[1]), 4),
        "c1": round(float(true_om[2]), 4),
        "k2": round(float(true_om[3]), 4),
        "c2": round(float(true_om[4]), 4),
        "LogLik": round(gof_true["log_lik"], 3),
        "AD": round(gof_true["AD"], 4),
        "CVM": round(gof_true["CVM"], 4),
        "RMSE_CDF": round(gof_true["RMSE_CDF"], 4),
        "R2": round(gof_true["R2"], 5),
        "KS": round(gof_true["KS_stat"], 4),
        "Waktu_dtk": 0.0,
    }]
    baris_galat = []
    aligned_map = {}

    for res in metode_hasil:
        al = align_to_reference(res.params, true_om)
        aligned_map[res.method] = al
        gof = evaluate_goodness_of_fit(x_demo, res.params)
        baris.append({
            "Metode": res.method,
            "p": round(float(al[0]), 4),
            "k1": round(float(al[1]), 4),
            "c1": round(float(al[2]), 4),
            "k2": round(float(al[3]), 4),
            "c2": round(float(al[4]), 4),
            "LogLik": round(res.log_lik, 3),
            "AD": round(gof["AD"], 4),
            "CVM": round(gof["CVM"], 4),
            "RMSE_CDF": round(gof["RMSE_CDF"], 4),
            "R2": round(gof["R2"], 5),
            "KS": round(gof["KS_stat"], 4),
            "Waktu_dtk": round(res.elapsed_sec, 3),
        })
        err = np.abs(al - true_om)
        baris_galat.append({
            "Metode": res.method,
            "|p_hat - p|": round(float(err[0]), 4),
            "|k1_hat - k1|": round(float(err[1]), 4),
            "|c1_hat - c1|": round(float(err[2]), 4),
            "|k2_hat - k2|": round(float(err[3]), 4),
            "|c2_hat - c2|": round(float(err[4]), 4),
            "Total_Galat_L2": round(float(np.linalg.norm(err)), 4),
        })

    df_val = pd.DataFrame(baris)
    df_galat = pd.DataFrame(baris_galat)
    tampilkan_tabel(df_val, "TAHAP 8A: PERBANDINGAN HEAD-TO-HEAD ESTIMASI & GOODNESS-OF-FIT (SKENARIO B, n=300)", simpan=False)
    tampilkan_tabel(df_galat, "TAHAP 8B: GALAT ABSOLUT PARAMETER TERHADAP NILAI SEJATI (SKENARIO B, n=300)", simpan=False)

    # 1) Grafik Ringkasan 2D (Overlay PDF & Konvergensi Log-Likelihood)
    _setup_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    x_grid = np.linspace(0.05, max(4.2, float(np.max(x_demo)) * 1.06), 500)
    ax1.hist(x_demo, bins=22, density=True, color="#CBD5E1", edgecolor="#94A3B8", alpha=0.75, label="Data Bangkitan (n=300)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, true_om), color="#0F172A", linewidth=2.4, label="PDF Sejati (True)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, aligned_map["NR"]), color="#64748B", linestyle=":", linewidth=1.6, label="NR")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, aligned_map["EM"]), color="#D97706", linestyle="-.", linewidth=1.7, label="EM")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, aligned_map["SA"]), color="#0284C7", linestyle="--", linewidth=2.0, label="SA")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, aligned_map["GA_Fixed"]), color="#7C3AED", linestyle=":", linewidth=1.8, label="GA Fixed")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, aligned_map["GA_Adaptive"]), color="#0D9488", linestyle="-", linewidth=2.0, label="GA Adaptive")
    ax1.set_title("Overlay Histogram & Kurva PDF Gabungan (Skenario B, n = 300)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Nilai Pengamatan (x)", fontsize=9.0)
    ax1.set_ylabel("Kepadatan Peluang f(x)", fontsize=9.0)
    ax1.set_ylim(0.0, ax1.get_ylim()[1] * 1.28)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linewidth=0.35, color="#E2E8F0")
    ax1.legend(loc="upper center", ncol=3, fontsize=7.2, frameon=True, facecolor="#F8FAFC")

    r_sa, r_gaf, r_gaa = HASIL_DEMO["SA"], HASIL_DEMO["GA_Fixed"], HASIL_DEMO["GA_Adaptive"]
    r_em, r_nr = HASIL_DEMO["EM"], HASIL_DEMO["NR"]

    ax2.plot(r_sa.history_evals, r_sa.history_best_ll, color="#0284C7", linewidth=2.1, label=f"SA (akhir: {r_sa.log_lik:.2f})")
    ax2.plot(r_gaf.history_evals, r_gaf.history_best_ll, color="#7C3AED", linestyle="--", linewidth=2.0, label=f"GA Fixed (akhir: {r_gaf.log_lik:.2f})")
    ax2.plot(r_gaa.history_evals, r_gaa.history_best_ll, color="#0D9488", linewidth=2.2, label=f"GA Adaptive (akhir: {r_gaa.log_lik:.2f})")
    ax2.axhline(r_em.log_lik, color="#D97706", linestyle=":", linewidth=1.5, label=f"Baseline EM ({r_em.log_lik:.2f})")
    ax2.axhline(r_nr.log_lik, color="#64748B", linestyle="-.", linewidth=1.3, label=f"Baseline NR ({r_nr.log_lik:.2f})")
    ax2.set_title("Perbandingan Konvergensi Log-Likelihood (Skenario B, n = 300)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Jumlah Evaluasi Fungsi Log-Likelihood", fontsize=9.0)
    ax2.set_ylabel("Best Log-Likelihood", fontsize=9.0)
    ax2.set_ylim(bottom=r_em.log_lik - 140.0, top=r_em.log_lik + 10.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linewidth=0.35, color="#E2E8F0")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

    plt.tight_layout(pad=1.3)
    tampilkan_grafik(fig, "Tahap 8 (2D): Ringkasan Head-to-Head Overlay PDF & Konvergensi", nama_png="fig_validasi_cepat_skenario_B.png")

    # 2) Grafik 3D Log-Likelihood Surface + Peta Kontur 2D pada Parameter Skala (c1, c2)
    al_gaa = aligned_map["GA_Adaptive"]
    p_fix, k1_fix, k2_fix = float(al_gaa[0]), float(al_gaa[1]), float(al_gaa[3])
    c1_vals = np.linspace(max(0.25, float(true_om[2]) - 1.2), float(true_om[2]) + 0.8, 36)
    c2_vals = np.linspace(max(0.15, float(true_om[4]) - 0.6), float(true_om[4]) + 1.2, 36)
    C1, C2 = np.meshgrid(c1_vals, c2_vals)

    grid_pop = np.column_stack([
        np.full(C1.size, p_fix),
        np.full(C1.size, k1_fix),
        C1.ravel(),
        np.full(C1.size, k2_fix),
        C2.ravel(),
    ])
    LL = log_likelihood_population(grid_pop, x_demo).reshape(C1.shape)
    ll_max = float(np.max(LL))
    z_floor = ll_max - 220.0
    LL_clip = np.maximum(LL, z_floor)

    fig3d = plt.figure(figsize=(11.8, 5.1), dpi=130)
    fig3d.patch.set_facecolor("#FFFFFF")

    ax3d = fig3d.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    ax3d.set_facecolor("#FFFFFF")
    ax3d.plot_surface(C1, C2, LL_clip, cmap="viridis", alpha=0.84, rstride=1, cstride=1, linewidth=0.15, antialiased=True, zorder=1)
    ax3d.contourf(C1, C2, LL_clip, zdir="z", offset=z_floor - 18.0, levels=16, cmap="viridis", alpha=0.45, zorder=0)

    marker_specs = [
        ("True (Sejati)", true_om, "#DC2626", "*", 150),
        ("GA Adaptive", aligned_map["GA_Adaptive"], "#2DD4BF", "o", 70),
        ("GA Fixed", aligned_map["GA_Fixed"], "#C084FC", "D", 55),
        ("SA", aligned_map["SA"], "#38BDF8", "^", 75),
        ("EM", aligned_map["EM"], "#FBBF24", "s", 55),
    ]
    for lbl, vec, col, mk, sz in marker_specs:
        c1_pt = float(np.clip(vec[2], c1_vals[0], c1_vals[-1]))
        c2_pt = float(np.clip(vec[4], c2_vals[0], c2_vals[-1]))
        z_pt = max(z_floor, log_likelihood([p_fix, k1_fix, c1_pt, k2_fix, c2_pt], x_demo))
        ax3d.scatter([c1_pt], [c2_pt], [z_pt + 2.5], color=col, marker=mk, s=sz, edgecolor="#0F172A", linewidth=0.8, label=lbl, zorder=15)

    ax3d.set_zlim(z_floor - 18.0, ll_max + 12.0)
    ax3d.set_xlabel("Skala c1", fontsize=8.8, labelpad=6)
    ax3d.set_ylabel("Skala c2", fontsize=8.8, labelpad=6)
    ax3d.set_zlabel("Log-Likelihood", fontsize=8.8, labelpad=6)
    ax3d.set_title("Permukaan 3D Log-Likelihood l(c1, c2)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax3d.view_init(elev=28, azim=-52)
    ax3d.tick_params(labelsize=7.6)

    ax2d = fig3d.add_subplot(1, 2, 2)
    ax2d.set_facecolor("#FFFFFF")
    cf = ax2d.contourf(C1, C2, LL_clip, levels=22, cmap="viridis", alpha=0.90)
    ax2d.contour(C1, C2, LL_clip, levels=12, colors="#FFFFFF", linewidths=0.45, alpha=0.45)
    cbar = fig3d.colorbar(cf, ax=ax2d, pad=0.03)
    cbar.set_label("Log-Likelihood", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)

    for lbl, vec, col, mk, sz in marker_specs:
        c1_pt = float(np.clip(vec[2], c1_vals[0], c1_vals[-1]))
        c2_pt = float(np.clip(vec[4], c2_vals[0], c2_vals[-1]))
        ax2d.scatter([c1_pt], [c2_pt], color=col, marker=mk, s=sz, edgecolor="#0F172A", linewidth=0.9, label=lbl, zorder=6)

    ax2d.set_title("Peta Kontur 2D & Posisi Solusi Akhir (c1 vs c2)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax2d.set_xlabel("Parameter Skala Komponen 1 (c1)", fontsize=9.0)
    ax2d.set_ylabel("Parameter Skala Komponen 2 (c2)", fontsize=9.0)
    ax2d.tick_params(labelsize=8.2)
    ax2d.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

    fig3d.suptitle(
        "Visualisasi 3D Permukaan Log-Likelihood & Peta Kontur Ruang Parameter (Skenario B, n = 300)",
        fontsize=11.6,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    tampilkan_grafik(
        fig3d,
        "Tahap 8 (3D): Permukaan Log-Likelihood 3D & Peta Kontur Posisi Solusi SA vs GA",
        nama_png="fig_3d_loglik_surface_sa_ga.png",
    )
    return df_val


if __name__ == "__main__":
    df_validasi_h2h = uji_head_to_head_dan_3d()


# %% [markdown]
# ## Bagian 9: Eksperimen Simulasi 1 — Perbandingan 5 Metode pada 4 Skenario × 4 Ukuran Sampel
#
# ### Desain Eksperimen
# Menguji kelima metode (`NR`, `EM`, `SA`, `GA_Fixed`, `GA_Adaptive`) pada seluruh Skenario A–D dan 4 ukuran sampel $n \in \{30, 50, 100, 500\}$ sebanyak `N_REP = 20` replikasi Monte Carlo.
#
# ### Luaran Langsung Tahap Ini
# 1. **Tabel 9A (`exp1_ringkasan_def_waktu.csv`):** Ringkasan DEF, rata-rata Log-Likelihood, seluruh GOF, serta waktu komputasi (80 baris).
# 2. **Tabel 9B (`exp1_perbandingan_lengkap.csv`):** Rincian Bias & MSE untuk kelima parameter (400 baris).
# 3. **Grafik 1 & Grafik 2:** Tren DEF skala log terhadap ukuran sampel $n$ (Skenario A–D) serta *overlay* PDF & konvergensi pada $n = 150$.


# %%
def _map_tasks(func, tasks, pool: Optional[ProcessPoolExecutor] = None, chunksize: int = 4):
    """Menjalankan pemetaan tugas secara paralel jika pool tersedia, atau sekuensial di lingkungan notebook."""
    if pool is not None:
        return pool.map(func, tasks, chunksize=chunksize)
    return map(func, tasks)


def _worker_exp1(task: Tuple[str, int, int]) -> List[Dict[str, object]]:
    """Jalankan 1 replikasi Eksperimen 1 untuk 5 metode (NR, EM, SA, GA_Fixed, GA_Adaptive)."""
    sk, n, rep = task
    true_om = SCENARIOS[sk]["params"]
    data_seed = 10000 * (ord(sk) - ord("A") + 1) + 100 * n + rep
    algo_seed = 50000 + data_seed

    x = generate_mixture_weibull(n, true_om, seed=data_seed)
    bounds = get_default_bounds(x)
    q_init = build_initial_solution(x, bounds, mode="quantile", seed=data_seed)

    results = [
        fit_newton_raphson(x, init_params=q_init, bounds=bounds, max_iter=60, seed=algo_seed),
        fit_em(x, bounds=bounds, max_iter=150, n_init=3, seed=algo_seed),
        fit_simulated_annealing(x, bounds=bounds, init_params=None, max_evals=MAX_EVALS, seed=algo_seed),
        fit_genetic_algorithm(
            x, bounds=bounds, use_adaptive_em=False, init_params=None, max_evals=MAX_EVALS, seed=algo_seed
        ),
        fit_genetic_algorithm(
            x,
            bounds=bounds,
            use_adaptive_em=True,
            B_bootstrap=B_BOOTSTRAP,
            init_params=None,
            max_evals=MAX_EVALS,
            seed=algo_seed,
        ),
    ]

    records = []
    for res in results:
        gof = evaluate_goodness_of_fit(x, res.params)
        aligned = align_to_reference(res.params, true_om)
        records.append({
            "skenario": sk,
            "n": n,
            "rep": rep,
            "method": res.method,
            "p": aligned[0],
            "k1": aligned[1],
            "c1": aligned[2],
            "k2": aligned[3],
            "c2": aligned[4],
            "log_lik": res.log_lik,
            "AD": gof["AD"],
            "CVM": gof["CVM"],
            "KS": gof["KS_stat"],
            "R2": gof["R2"],
            "time_sec": res.elapsed_sec,
        })
    return records


def run_experiment_1(pool: Optional[ProcessPoolExecutor] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Eksperimen 1: Perbandingan 5 metode pada 4 Skenario × 4 Ukuran Sampel."""
    tasks = [(sk, n, rep) for sk in ["A", "B", "C", "D"] for n in SAMPLE_SIZES for rep in range(N_REP)]
    raw_rows: List[Dict[str, object]] = []
    for batch in _map_tasks(_worker_exp1, tasks, pool, chunksize=4):
        raw_rows.extend(batch)
    df_raw = pd.DataFrame(raw_rows)

    full_rows = []
    summary_rows = []
    method_order = ["NR", "EM", "SA", "GA_Fixed", "GA_Adaptive"]

    for sk in ["A", "B", "C", "D"]:
        true_om = SCENARIOS[sk]["params"]
        for n in SAMPLE_SIZES:
            for meth in method_order:
                sub = df_raw[(df_raw["skenario"] == sk) & (df_raw["n"] == n) & (df_raw["method"] == meth)]
                ests = sub[["p", "k1", "c1", "k2", "c2"]].to_numpy()
                mc = evaluate_monte_carlo(ests, true_om)

                avg_ll = float(sub["log_lik"].mean())
                avg_ad = float(sub["AD"].mean())
                avg_cvm = float(sub["CVM"].mean())
                avg_ks = float(sub["KS"].mean())
                avg_r2 = float(sub["R2"].mean())
                avg_time = float(sub["time_sec"].mean())

                summary_rows.append({
                    "Skenario": sk,
                    "n": n,
                    "Metode": meth,
                    "DEF": mc["deficiency"],
                    "Avg_LogLik": avg_ll,
                    "Avg_AD": avg_ad,
                    "Avg_CVM": avg_cvm,
                    "Avg_KS": avg_ks,
                    "Avg_R2": avg_r2,
                    "Avg_Time_s": avg_time,
                })

                for pname in PARAM_NAMES:
                    st = mc["per_param"][pname]
                    full_rows.append({
                        "Skenario": sk,
                        "n": n,
                        "Metode": meth,
                        "Parameter": pname,
                        "True": st["true"],
                        "Mean": st["mean"],
                        "Bias": st["bias"],
                        "MSE": st["mse"],
                        "DEF": mc["deficiency"],
                        "Avg_LogLik": avg_ll,
                        "Avg_Time_s": avg_time,
                    })

    df_full = pd.DataFrame(full_rows)
    df_sum = pd.DataFrame(summary_rows)
    tampilkan_tabel(
        df_sum,
        "HASIL EKSPERIMEN 1A: RINGKASAN DEF, LOG-LIKELIHOOD, GOF, & WAKTU (4 SKENARIO x 4 UKURAN SAMPEL)",
        nama_csv="exp1_ringkasan_def_waktu.csv",
    )
    tampilkan_tabel(
        df_full,
        "HASIL EKSPERIMEN 1B: RINCIAN BIAS & MSE PER PARAMETER (SKENARIO A-D)",
        nama_csv="exp1_perbandingan_lengkap.csv",
    )
    return df_full, df_sum


def plot_fig1_def_comparison(df_sum: pd.DataFrame):
    """Fig 1: Perbandingan nilai Deficiency (DEF) antar metode pada Skenario A–D."""
    _setup_mpl_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    styles = {
        "NR": ("#64748B", "s", "--", "NR (Newton–Raphson)"),
        "EM": ("#D97706", "o", "-.", "EM"),
        "SA": ("#0284C7", "^", "-", "SA (Simulated Annealing)"),
        "GA_Fixed": ("#7C3AED", "D", ":", "GA (Fixed Bounds)"),
        "GA_Adaptive": ("#0D9488", "*", "-", "GA (EM-Adaptive)"),
    }

    for ax, sk in zip(axes.flat, ["A", "B", "C", "D"]):
        ax.set_facecolor("#FFFFFF")
        for meth, (col, mk, ls, lbl) in styles.items():
            sub = df_sum[(df_sum["Skenario"] == sk) & (df_sum["Metode"] == meth)].sort_values("n")
            ax.plot(
                [str(v) for v in sub["n"]],
                sub["DEF"],
                color=col,
                marker=mk,
                linestyle=ls,
                linewidth=2.0,
                markersize=6.5 if mk != "*" else 9.0,
                label=lbl,
            )

        ax.set_yscale("log")
        ax.set_title(f"Skenario {sk}", fontsize=11, fontweight="bold", color="#0F172A", pad=7)
        ax.set_xlabel("Ukuran Sampel (n)", fontsize=9.5, color="#1E293B")
        ax.set_ylabel("Deficiency (DEF, skala log)", fontsize=9.5, color="#1E293B")
        ax.grid(True, which="major", linestyle="-", linewidth=0.4, color="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Perbandingan Nilai Deficiency (DEF) Kelima Metode pada Empat Skenario Simulasi",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.94])
    tampilkan_grafik(
        fig,
        "Grafik 1: Perbandingan Nilai Deficiency (DEF) Kelima Metode pada Skenario A-D",
        nama_png="fig1_perbandingan_def_skenario.png",
    )


def plot_fig2_overlay_and_convergence():
    """Fig 2: Overlay kurva PDF hasil estimasi & lintasan konvergensi Log-Likelihood."""
    _setup_mpl_style()
    true_om = SCENARIOS["B"]["params"]
    x = generate_mixture_weibull(150, true_om, seed=77)
    bounds = get_default_bounds(x)
    q_init = build_initial_solution(x, bounds, mode="quantile", seed=77)

    res_nr = fit_newton_raphson(x, init_params=q_init, bounds=bounds)
    res_em = fit_em(x, bounds=bounds, seed=77)
    res_sa = fit_simulated_annealing(x, bounds=bounds, max_evals=1500, seed=77)
    res_ga_f = fit_genetic_algorithm(x, bounds=bounds, use_adaptive_em=False, max_evals=1500, seed=77)
    res_ga_a = fit_genetic_algorithm(x, bounds=bounds, use_adaptive_em=True, B_bootstrap=50, max_evals=1500, seed=77)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel Kiri: Histogram + Overlay PDF
    x_grid = np.linspace(0.05, max(5.0, float(np.max(x)) * 1.08), 500)
    ax1.hist(x, bins=22, density=True, color="#CBD5E1", edgecolor="#94A3B8", alpha=0.75, label="Data Simulasi (n=150)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, true_om), color="#0F172A", linewidth=2.4, label="PDF Sejati (True)")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, res_nr.params), color="#64748B", linestyle=":", linewidth=1.6, label="NR")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, res_em.params), color="#D97706", linestyle="-.", linewidth=1.7, label="EM")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, res_sa.params), color="#0284C7", linestyle="--", linewidth=2.0, label="SA")
    ax1.plot(x_grid, mixture_weibull_pdf(x_grid, res_ga_a.params), color="#0D9488", linestyle="-", linewidth=2.0, label="GA (EM-Adaptive)")
    ax1.set_title("Overlay Histogram & Kurva PDF (Skenario B, n = 150)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Nilai Pengamatan (x)", fontsize=9.5)
    ax1.set_ylabel("Kepadatan Peluang f(x)", fontsize=9.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linewidth=0.35, color="#E2E8F0")
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

    # Panel Kanan: Lintasan Konvergensi Log-Likelihood
    ax2.plot(res_sa.history_evals, res_sa.history_best_ll, color="#0284C7", linewidth=2.1, label=f"SA (akhir: {res_sa.log_lik:.2f})")
    ax2.plot(res_ga_f.history_evals, res_ga_f.history_best_ll, color="#7C3AED", linestyle="--", linewidth=2.0, label=f"GA Fixed (akhir: {res_ga_f.log_lik:.2f})")
    ax2.plot(res_ga_a.history_evals, res_ga_a.history_best_ll, color="#0D9488", linewidth=2.2, label=f"GA EM-Adaptive (akhir: {res_ga_a.log_lik:.2f})")
    ax2.axhline(res_em.log_lik, color="#D97706", linestyle=":", linewidth=1.5, label=f"Baseline EM ({res_em.log_lik:.2f})")
    ax2.set_title("Kurva Konvergensi Log-Likelihood vs Evaluasi Fungsi", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Jumlah Evaluasi Fungsi Log-Likelihood", fontsize=9.5)
    ax2.set_ylabel("Best Log-Likelihood", fontsize=9.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linewidth=0.35, color="#E2E8F0")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#F8FAFC")

    plt.tight_layout(pad=1.3)
    tampilkan_grafik(
        fig,
        "Grafik 2: Overlay Kurva PDF & Lintasan Konvergensi Log-Likelihood (Skenario B, n=150)",
        nama_png="fig2_overlay_pdf_dan_konvergensi.png",
    )


def eksekusi_tahap_eksperimen_1() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan atau memuat Eksperimen 1 serta langsung menampilkan tabel & Grafik 1-2 di sel ini."""
    p_sum = os.path.join(OUT_DIR, "exp1_ringkasan_def_waktu.csv")
    p_full = os.path.join(OUT_DIR, "exp1_perbandingan_lengkap.csv")

    if (not HITUNG_ULANG_MONTE_CARLO) and os.path.exists(p_sum) and os.path.exists(p_full):
        df_sum = pd.read_csv(p_sum)
        df_full = pd.read_csv(p_full)
        tampilkan_tabel(df_sum, "TAHAP 9A: RINGKASAN DEF, LOG-LIKELIHOOD, GOF, & WAKTU (4 SKENARIO x 4 UKURAN SAMPEL)", simpan=False)
        tampilkan_tabel(df_full, "TAHAP 9B: RINCIAN BIAS & MSE PER PARAMETER (SKENARIO A-D)", simpan=False)
    else:
        pakai_paralel = ("ipykernel" not in sys.modules) and ("__file__" in globals())
        if pakai_paralel:
            with ProcessPoolExecutor(max_workers=4) as pool:
                df_full, df_sum = run_experiment_1(pool)
        else:
            df_full, df_sum = run_experiment_1(None)

    plot_fig1_def_comparison(df_sum)
    plot_fig2_overlay_and_convergence()
    return df_full, df_sum


if __name__ == "__main__":
    df_full_exp1, df_sum_exp1 = eksekusi_tahap_eksperimen_1()


# %% [markdown]
# ## Bagian 10: Eksperimen Simulasi 2 — Pengaruh Variasi *Initial Solution* (Dekat, Sedang, Jauh)
#
# ### Desain Eksperimen
# Menguji ketangguhan metode klasik berbasis turunan (`NR`) dibanding metaheuristik (`SA` dan `GA_Fixed`) pada Skenario B dan Skenario D ($n = 100$) ketika diberikan titik awal **Dekat**, **Sedang**, hingga **Jauh**.
#
# ### Luaran Langsung Tahap Ini
# 1. **Tabel 10 (`exp2_pengaruh_initial_solution.csv`):** Perbandingan DEF, rata-rata & SD Log-Likelihood, dan waktu komputasi (18 kondisi).
# 2. **Grafik 3:** Diagram batang skala log yang menunjukkan kestabilan SA dan GA dibanding kejatuhan NR saat tebakan awal menjauh.


# %%
def _worker_exp2(task: Tuple[str, str, int]) -> List[Dict[str, object]]:
    """Jalankan 1 replikasi Eksperimen 2 untuk variasi initial solution (near/medium/far)."""
    sk, init_mode, rep = task
    n = 100
    true_om = SCENARIOS[sk]["params"]
    data_seed = 200000 + 1000 * (ord(sk) - ord("A") + 1) + rep
    algo_seed = 300000 + 100 * (ord(sk) - ord("A") + 1) + rep

    x = generate_mixture_weibull(n, true_om, seed=data_seed)
    bounds = get_default_bounds(x)
    init_vec = build_initial_solution(x, bounds, mode=init_mode, true_params=true_om, seed=algo_seed)

    results = [
        fit_newton_raphson(x, init_params=init_vec, bounds=bounds, max_iter=60, seed=algo_seed),
        fit_simulated_annealing(x, bounds=bounds, init_params=init_vec, max_evals=MAX_EVALS, seed=algo_seed),
        fit_genetic_algorithm(
            x, bounds=bounds, use_adaptive_em=False, init_params=init_vec, max_evals=MAX_EVALS, seed=algo_seed
        ),
    ]

    records = []
    for res in results:
        aligned = align_to_reference(res.params, true_om)
        records.append({
            "skenario": sk,
            "init_mode": init_mode,
            "rep": rep,
            "method": res.method,
            "p": aligned[0],
            "k1": aligned[1],
            "c1": aligned[2],
            "k2": aligned[3],
            "c2": aligned[4],
            "log_lik": res.log_lik,
            "time_sec": res.elapsed_sec,
        })
    return records


def run_experiment_2(pool: Optional[ProcessPoolExecutor] = None) -> pd.DataFrame:
    """Eksperimen 2: Pengaruh variasi Initial Solution (Dekat vs Sedang vs Jauh)."""
    mode_labels = {"near": "Dekat", "medium": "Sedang", "far": "Jauh"}
    tasks = [(sk, mode, rep) for sk in ["B", "D"] for mode in ["near", "medium", "far"] for rep in range(N_REP)]
    raw_rows: List[Dict[str, object]] = []
    for batch in _map_tasks(_worker_exp2, tasks, pool, chunksize=4):
        raw_rows.extend(batch)
    df_raw = pd.DataFrame(raw_rows)

    out_rows = []
    for sk in ["B", "D"]:
        true_om = SCENARIOS[sk]["params"]
        for mode in ["near", "medium", "far"]:
            for meth in ["NR", "SA", "GA_Fixed"]:
                sub = df_raw[(df_raw["skenario"] == sk) & (df_raw["init_mode"] == mode) & (df_raw["method"] == meth)]
                ests = sub[["p", "k1", "c1", "k2", "c2"]].to_numpy()
                mc = evaluate_monte_carlo(ests, true_om)
                out_rows.append({
                    "Skenario": sk,
                    "n": 100,
                    "Initial_Solution": mode_labels[mode],
                    "Metode": meth,
                    "DEF": mc["deficiency"],
                    "Avg_LogLik": float(sub["log_lik"].mean()),
                    "SD_LogLik": float(sub["log_lik"].std(ddof=1)),
                    "Avg_Time_s": float(sub["time_sec"].mean()),
                })

    df_exp2 = pd.DataFrame(out_rows)
    tampilkan_tabel(
        df_exp2,
        "HASIL EKSPERIMEN 2: PENGARUH INITIAL SOLUTION (DEKAT, SEDANG, JAUH)",
        nama_csv="exp2_pengaruh_initial_solution.csv",
    )
    return df_exp2


def plot_fig3_initial_solution(df_exp2: pd.DataFrame):
    """Fig 3: Pengaruh Initial Solution (Dekat, Sedang, Jauh) terhadap DEF & Log-Likelihood."""
    _setup_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    modes = ["Dekat", "Sedang", "Jauh"]
    x_pos = np.arange(len(modes))
    width = 0.25
    colors = {"NR": "#64748B", "SA": "#0284C7", "GA_Fixed": "#0D9488"}
    labels = {"NR": "NR (Newton–Raphson)", "SA": "SA (Simulated Annealing)", "GA_Fixed": "GA (Fixed Bounds)"}

    for ax, sk in zip(axes, ["B", "D"]):
        ax.set_facecolor("#FFFFFF")
        for idx, meth in enumerate(["NR", "SA", "GA_Fixed"]):
            vals = []
            for m in modes:
                sub = df_exp2[(df_exp2["skenario" if "skenario" in df_exp2.columns else "Skenario"] == sk) & (df_exp2["Initial_Solution"] == m) & (df_exp2["Metode"] == meth)]
                vals.append(float(sub["DEF"].iloc[0]))
            bars = ax.bar(x_pos + (idx - 1) * width, vals, width=width, color=colors[meth], label=labels[meth], edgecolor="#1E293B", linewidth=0.5)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2.0, h * 1.06, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color="#0F172A")

        ax.set_yscale("log")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(modes, fontsize=9.5, fontweight="bold")
        ax.set_title(f"Skenario {sk} (n = 100)", fontsize=11, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Kondisi Initial Solution", fontsize=9.5)
        ax.set_ylabel("Deficiency (DEF, skala log)", fontsize=9.5)
        ax.set_ylim(bottom=0.2, top=max(axes[0].get_ylim()[1], 400.0))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linewidth=0.35, color="#E2E8F0")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Pengaruh Variasi Initial Solution terhadap Stabilitas Estimasi (DEF)", fontsize=12, fontweight="bold", color="#0F172A", y=0.97)
    plt.tight_layout(rect=[0.0, 0.10, 1.0, 0.93])
    tampilkan_grafik(
        fig,
        "Grafik 3: Pengaruh Variasi Initial Solution (Dekat, Sedang, Jauh) terhadap DEF",
        nama_png="fig3_pengaruh_initial_solution.png",
    )


def eksekusi_tahap_eksperimen_2() -> pd.DataFrame:
    """Menjalankan atau memuat Eksperimen 2 serta langsung menampilkan tabel & Grafik 3 di sel ini."""
    p_exp2 = os.path.join(OUT_DIR, "exp2_pengaruh_initial_solution.csv")
    if (not HITUNG_ULANG_MONTE_CARLO) and os.path.exists(p_exp2):
        df_exp2 = pd.read_csv(p_exp2)
        tampilkan_tabel(df_exp2, "TAHAP 10: HASIL EKSPERIMEN 2 — PENGARUH INITIAL SOLUTION (DEKAT, SEDANG, JAUH)", simpan=False)
    else:
        pakai_paralel = ("ipykernel" not in sys.modules) and ("__file__" in globals())
        if pakai_paralel:
            with ProcessPoolExecutor(max_workers=4) as pool:
                df_exp2 = run_experiment_2(pool)
        else:
            df_exp2 = run_experiment_2(None)

    plot_fig3_initial_solution(df_exp2)
    return df_exp2


if __name__ == "__main__":
    df_hasil_exp2 = eksekusi_tahap_eksperimen_2()


# %% [markdown]
# ## Bagian 11: Eksperimen Simulasi 3 — Analisis Sensitivitas Parameter SA & GA
#
# ### Desain Eksperimen (*One-Factor-at-a-Time*, Skenario B, $n = 100$)
# - **Parameter SA:** Suhu awal $T_0 \in \{0{,}5, 2, 5, 15, 40\}$, laju pendinginan $\alpha \in \{0{,}80, 0{,}88, 0{,}92, 0{,}96, 0{,}99\}$, dan skala langkah $\sigma_{\text{step}} \in \{0{,}03, 0{,}08, 0{,}15, 0{,}25, 0{,}40\}$.
# - **Parameter GA:** Ukuran populasi $N_{\text{pop}} \in \{10, 15, 20, 30, 50\}$, laju crossover $P_c \in \{0{,}50, 0{,}65, 0{,}80, 0{,}90, 0{,}98\}$, dan laju mutasi $P_m \in \{0{,}01, 0{,}05, 0{,}10, 0{,}20, 0{,}35\}$.
#
# ### Luaran Langsung Tahap Ini
# Menampilkan **Tabel 11A (Sensitivitas SA)**, **Tabel 11B (Sensitivitas GA)**, dan **Grafik 4 (*dual-axis* 6 panel)** langsung di sel terakhir ini.


# %%
def _worker_exp3_sa(task: Tuple[str, float, int]) -> Dict[str, object]:
    """Jalankan 1 replikasi uji sensitivitas parameter SA pada Skenario B (n=100)."""
    param_tested, val, rep = task
    true_om = SCENARIOS["B"]["params"]
    data_seed = 400000 + rep
    algo_seed = 450000 + rep
    x = generate_mixture_weibull(100, true_om, seed=data_seed)
    bounds = get_default_bounds(x)

    kwargs = {"T0": 5.0, "cooling_rate": 0.92, "step_scale": 0.15}
    kwargs[param_tested] = val

    res = fit_simulated_annealing(
        x,
        bounds=bounds,
        T0=kwargs["T0"],
        cooling_rate=kwargs["cooling_rate"],
        step_scale=kwargs["step_scale"],
        max_evals=MAX_EVALS,
        seed=algo_seed,
    )
    aligned = align_to_reference(res.params, true_om)
    return {
        "parameter": param_tested,
        "value": val,
        "rep": rep,
        "p": aligned[0],
        "k1": aligned[1],
        "c1": aligned[2],
        "k2": aligned[3],
        "c2": aligned[4],
        "log_lik": res.log_lik,
        "n_evals": res.n_evals,
        "time_sec": res.elapsed_sec,
    }


def _worker_exp3_ga(task: Tuple[str, float, int]) -> Dict[str, object]:
    """Jalankan 1 replikasi uji sensitivitas parameter GA (Fixed bounds) pada Skenario B (n=100)."""
    param_tested, val, rep = task
    true_om = SCENARIOS["B"]["params"]
    data_seed = 400000 + rep
    algo_seed = 550000 + rep
    x = generate_mixture_weibull(100, true_om, seed=data_seed)
    bounds = get_default_bounds(x)

    kwargs = {"pop_size": 10, "crossover_rate": 0.80, "mutation_rate": 0.10}
    kwargs[param_tested] = int(val) if param_tested == "pop_size" else float(val)

    res = fit_genetic_algorithm(
        x,
        bounds=bounds,
        use_adaptive_em=False,
        pop_size=int(kwargs["pop_size"]),
        crossover_rate=float(kwargs["crossover_rate"]),
        mutation_rate=float(kwargs["mutation_rate"]),
        max_evals=MAX_EVALS,
        seed=algo_seed,
    )
    aligned = align_to_reference(res.params, true_om)
    return {
        "parameter": param_tested,
        "value": val,
        "rep": rep,
        "p": aligned[0],
        "k1": aligned[1],
        "c1": aligned[2],
        "k2": aligned[3],
        "c2": aligned[4],
        "log_lik": res.log_lik,
        "n_evals": res.n_evals,
        "time_sec": res.elapsed_sec,
    }


def run_experiment_3(pool: Optional[ProcessPoolExecutor] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Eksperimen 3: Analisis sensitivitas parameter SA & GA (One-Factor-at-a-Time)."""
    true_om = SCENARIOS["B"]["params"]

    sa_grid = [
        ("T0", [0.5, 2.0, 5.0, 15.0, 40.0]),
        ("cooling_rate", [0.80, 0.88, 0.92, 0.96, 0.99]),
        ("step_scale", [0.03, 0.08, 0.15, 0.25, 0.40]),
    ]
    sa_tasks = [(pname, v, rep) for pname, vals in sa_grid for v in vals for rep in range(N_REP)]
    sa_raw = pd.DataFrame(list(_map_tasks(_worker_exp3_sa, sa_tasks, pool, chunksize=5)))

    sa_rows = []
    for pname, vals in sa_grid:
        for v in vals:
            sub = sa_raw[(sa_raw["parameter"] == pname) & (sa_raw["value"] == v)]
            mc = evaluate_monte_carlo(sub[["p", "k1", "c1", "k2", "c2"]].to_numpy(), true_om)
            sa_rows.append({
                "Algoritma": "SA",
                "Parameter": pname,
                "Nilai": v,
                "DEF": mc["deficiency"],
                "Avg_LogLik": float(sub["log_lik"].mean()),
                "Avg_Evals": float(sub["n_evals"].mean()),
                "Avg_Time_s": float(sub["time_sec"].mean()),
            })
    df_sa = pd.DataFrame(sa_rows)
    tampilkan_tabel(
        df_sa,
        "HASIL EKSPERIMEN 3A: SENSITIVITAS PARAMETER SIMULATED ANNEALING (SA)",
        nama_csv="exp3_sensitivitas_sa.csv",
    )

    ga_grid = [
        ("pop_size", [10, 15, 20, 30, 50]),
        ("crossover_rate", [0.50, 0.65, 0.80, 0.90, 0.98]),
        ("mutation_rate", [0.01, 0.05, 0.10, 0.20, 0.35]),
    ]
    ga_tasks = [(pname, v, rep) for pname, vals in ga_grid for v in vals for rep in range(N_REP)]
    ga_raw = pd.DataFrame(list(_map_tasks(_worker_exp3_ga, ga_tasks, pool, chunksize=5)))

    ga_rows = []
    for pname, vals in ga_grid:
        for v in vals:
            sub = ga_raw[(ga_raw["parameter"] == pname) & (ga_raw["value"] == v)]
            mc = evaluate_monte_carlo(sub[["p", "k1", "c1", "k2", "c2"]].to_numpy(), true_om)
            ga_rows.append({
                "Algoritma": "GA_Fixed",
                "Parameter": pname,
                "Nilai": v,
                "DEF": mc["deficiency"],
                "Avg_LogLik": float(sub["log_lik"].mean()),
                "Avg_Evals": float(sub["n_evals"].mean()),
                "Avg_Time_s": float(sub["time_sec"].mean()),
            })
    df_ga = pd.DataFrame(ga_rows)
    tampilkan_tabel(
        df_ga,
        "HASIL EKSPERIMEN 3B: SENSITIVITAS PARAMETER GENETIC ALGORITHM (GA)",
        nama_csv="exp3_sensitivitas_ga.csv",
    )
    return df_sa, df_ga


def plot_fig4_parameter_sensitivity(df_sa: pd.DataFrame, df_ga: pd.DataFrame):
    """Fig 4: Analisis sensitivitas variasi parameter SA (baris atas) & GA (baris bawah)."""
    _setup_mpl_style()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    sa_specs = [
        ("T0", "SA: Suhu Awal ($T_0$)"),
        ("cooling_rate", "SA: Laju Pendinginan ($\\alpha$)"),
        ("step_scale", "SA: Skala Langkah ($\\sigma_{step}$)"),
    ]
    for ax, (p, title) in zip(axes[0], sa_specs):
        sub = df_sa[df_sa["Parameter"] == p].sort_values("Nilai")
        x_lbls = [f"{v:g}" for v in sub["Nilai"]]
        ax.plot(x_lbls, sub["DEF"], color="#0284C7", marker="o", linewidth=2.0, label="DEF")
        ax.set_title(title, fontsize=10, fontweight="bold", color="#0F172A")
        ax.set_ylabel("Deficiency (DEF)", fontsize=8.8, color="#0284C7")
        ax.tick_params(labelsize=8.2)
        ax.grid(True, linewidth=0.35, color="#E2E8F0")
        ax.spines["top"].set_visible(False)

        ax_t = ax.twinx()
        ax_t.plot(x_lbls, sub["Avg_Time_s"], color="#D97706", marker="^", linestyle="--", linewidth=1.4, label="Waktu (dtk)")
        ax_t.set_ylabel("Waktu (dtk)", fontsize=8.2, color="#D97706")
        ax_t.tick_params(axis="y", labelsize=7.8, colors="#D97706")
        ax_t.spines["top"].set_visible(False)

    ga_specs = [
        ("pop_size", "GA: Ukuran Populasi ($N_{pop}$)"),
        ("crossover_rate", "GA: Laju Crossover ($P_c$)"),
        ("mutation_rate", "GA: Laju Mutasi ($P_m$)"),
    ]
    for ax, (p, title) in zip(axes[1], ga_specs):
        sub = df_ga[df_ga["Parameter"] == p].sort_values("Nilai")
        x_lbls = [f"{v:g}" for v in sub["Nilai"]]
        ax.plot(x_lbls, sub["DEF"], color="#0D9488", marker="s", linewidth=2.0, label="DEF")
        ax.set_title(title, fontsize=10, fontweight="bold", color="#0F172A")
        ax.set_ylabel("Deficiency (DEF)", fontsize=8.8, color="#0D9488")
        ax.tick_params(labelsize=8.2)
        ax.grid(True, linewidth=0.35, color="#E2E8F0")
        ax.spines["top"].set_visible(False)

        ax_t = ax.twinx()
        ax_t.plot(x_lbls, sub["Avg_Time_s"], color="#D97706", marker="^", linestyle="--", linewidth=1.4, label="Waktu (dtk)")
        ax_t.set_ylabel("Waktu (dtk)", fontsize=8.2, color="#D97706")
        ax_t.tick_params(axis="y", labelsize=7.8, colors="#D97706")
        ax_t.spines["top"].set_visible(False)

    fig.suptitle(
        "Analisis Sensitivitas Parameter SA & GA terhadap DEF (Garis Solid) dan Waktu Komputasi (Garis Putus)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], h_pad=1.6, w_pad=1.8)
    tampilkan_grafik(
        fig,
        "Grafik 4: Analisis Sensitivitas Parameter SA & GA terhadap DEF dan Waktu Komputasi",
        nama_png="fig4_sensitivitas_parameter_sa_ga.png",
    )


def eksekusi_tahap_eksperimen_3() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan atau memuat Eksperimen 3 serta langsung menampilkan tabel SA/GA & Grafik 4 di sel ini."""
    p_sa = os.path.join(OUT_DIR, "exp3_sensitivitas_sa.csv")
    p_ga = os.path.join(OUT_DIR, "exp3_sensitivitas_ga.csv")

    if (not HITUNG_ULANG_MONTE_CARLO) and os.path.exists(p_sa) and os.path.exists(p_ga):
        df_sa = pd.read_csv(p_sa)
        df_ga = pd.read_csv(p_ga)
        tampilkan_tabel(df_sa, "TAHAP 11A: HASIL EKSPERIMEN 3 — SENSITIVITAS PARAMETER SIMULATED ANNEALING (SA)", simpan=False)
        tampilkan_tabel(df_ga, "TAHAP 11B: HASIL EKSPERIMEN 3 — SENSITIVITAS PARAMETER GENETIC ALGORITHM (GA)", simpan=False)
    else:
        pakai_paralel = ("ipykernel" not in sys.modules) and ("__file__" in globals())
        if pakai_paralel:
            with ProcessPoolExecutor(max_workers=4) as pool:
                df_sa, df_ga = run_experiment_3(pool)
        else:
            df_sa, df_ga = run_experiment_3(None)

    plot_fig4_parameter_sensitivity(df_sa, df_ga)
    return df_sa, df_ga


if __name__ == "__main__":
    df_hasil_exp3_sa, df_hasil_exp3_ga = eksekusi_tahap_eksperimen_3()
