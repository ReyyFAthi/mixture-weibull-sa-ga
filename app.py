"""
app.py
======
Aplikasi Web Dashboard Interaktif (1 File Tunggal / Standalone)
Estimasi Parameter Maximum Likelihood Estimation (MLE) Distribusi Two-Component
Mixture Weibull Menggunakan Simulated Annealing (SA) dan Genetic Algorithm (GA)
Berbasis Adaptive Search Space (EM-Bootstrap).

Pengembang : Reisaldy F.J.T (NRP 6003252005)
Mata Kuliah: Komputasi Statistika Intensif (KSI) — Tugas Akhir Topik B
Rujukan    : Kılıç, M. B., Şahin, Y., & Koca, M. B. (2021). Computational Statistics,
             36(2), 1219–1242. https://doi.org/10.1007/s00180-020-01044-5

Cara Menjalankan:
    streamlit run app.py
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import optimize, stats
import streamlit as st


# ==============================================================================
# BOOTSTRAP TEMA TERANG (AGAR KONSISTEN DI CLOUD TANPA .streamlit/config.toml)
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.join(BASE_DIR, "hasil_eksperimen")


def _ensure_light_theme_config() -> None:
    """Mengunci konfigurasi tema Soft-UI terang secara terprogram di runtime/cloud."""
    theme_defaults = {
        "theme.base": "light",
        "theme.primaryColor": "#6C5CE7",
        "theme.backgroundColor": "#F4F6FB",
        "theme.secondaryBackgroundColor": "#FFFFFF",
        "theme.textColor": "#1E293B",
    }
    try:
        from streamlit import config as st_config

        for opt_key, opt_val in theme_defaults.items():
            if st_config.get_option(opt_key) is None:
                st_config.set_option(opt_key, opt_val)
    except Exception:
        pass

    try:
        cfg_dir = os.path.join(BASE_DIR, ".streamlit")
        cfg_path = os.path.join(cfg_dir, "config.toml")
        if not os.path.exists(cfg_path):
            os.makedirs(cfg_dir, exist_ok=True)
            with open(cfg_path, "w", encoding="utf-8") as fh:
                fh.write(
                    '[theme]\n'
                    'base = "light"\n'
                    'primaryColor = "#6C5CE7"\n'
                    'backgroundColor = "#F4F6FB"\n'
                    'secondaryBackgroundColor = "#FFFFFF"\n'
                    'textColor = "#1E293B"\n'
                    'font = "sans serif"\n'
                )
    except Exception:
        pass


_ensure_light_theme_config()


# ==============================================================================
# KONFIGURASI HALAMAN & IDENTITAS PENGEMBANG
# ==============================================================================

st.set_page_config(
    page_title="Mixture Weibull SA & GA Studio — Reisaldy F.J.T",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

STUDENT_NAME = "Reisaldy F.J.T"
STUDENT_NRP = "6003252005"

PARAM_NAMES: Tuple[str, ...] = ("p", "k1", "c1", "k2", "c2")
PARAM_LABELS_PRETTY: Dict[str, str] = {
    "p": "p (Proporsi)",
    "k1": "k₁ (Shape 1)",
    "c1": "c₁ (Scale 1)",
    "k2": "k₂ (Shape 2)",
    "c2": "c₂ (Scale 2)",
}

# 4 Skenario Simulasi Resmi sesuai Tabel 2 Kılıç dkk. (2021)
SCENARIOS: Dict[str, Dict[str, object]] = {
    "A": {
        "label": "Skenario A — Puncak Tajam + Ekor Lebar",
        "params": np.array([0.40, 4.0, 0.5, 2.0, 2.0], dtype=float),
    },
    "B": {
        "label": "Skenario B — Bimodal Terpisah Jelas",
        "params": np.array([0.50, 8.0, 3.0, 2.0, 1.0], dtype=float),
    },
    "C": {
        "label": "Skenario C — Eksponensial + Puncak Kanan",
        "params": np.array([0.60, 5.0, 3.0, 1.0, 0.5], dtype=float),
    },
    "D": {
        "label": "Skenario D — Bimodal Berdekatan (Overlapping)",
        "params": np.array([0.55, 2.0, 0.5, 4.0, 1.5], dtype=float),
    },
}


@dataclass
class OptimizationResult:
    """Struktur standar hasil optimasi seluruh solver beserta jejak animasi."""

    method: str
    params: np.ndarray
    log_lik: float
    iterations: int
    n_evals: int
    elapsed_sec: float
    history_best_ll: List[float] = field(default_factory=list)
    history_evals: List[int] = field(default_factory=list)
    history_best_params: List[np.ndarray] = field(default_factory=list)
    history_frames: List[Dict[str, object]] = field(default_factory=list)
    converged: bool = True
    stop_reason: str = ""
    bounds_used: Optional[Tuple[np.ndarray, np.ndarray]] = None


# ==============================================================================
# BAGIAN 1: FUNGSI DISTRIBUSI TWO-COMPONENT MIXTURE WEIBULL (EQ. 1–5)
# ==============================================================================

def _log_weibull_pdf(x: np.ndarray, k: float, c: float) -> np.ndarray:
    """Hitung ln PDF Weibull 2-parameter dengan penjagaan eksponen agar stabil."""
    log_x = np.log(x)
    log_c = np.log(c)
    u = np.clip(k * (log_x - log_c), -500.0, 50.0)
    return np.log(k) - log_c + (k - 1.0) * (log_x - log_c) - np.exp(u)


def weibull_pdf(x: np.ndarray | float, k: float, c: float) -> np.ndarray:
    """Fungsi kepadatan peluang (PDF) distribusi Weibull komponen tunggal."""
    x_arr = np.asarray(x, dtype=float)
    out = np.zeros_like(x_arr, dtype=float)
    mask = x_arr > 0.0
    if np.any(mask) and k > 0.0 and c > 0.0:
        out[mask] = np.exp(_log_weibull_pdf(x_arr[mask], float(k), float(c)))
    return out


def weibull_cdf(x: np.ndarray | float, k: float, c: float) -> np.ndarray:
    """Fungsi distribusi kumulatif (CDF) distribusi Weibull komponen tunggal."""
    x_arr = np.asarray(x, dtype=float)
    out = np.zeros_like(x_arr, dtype=float)
    mask = x_arr > 0.0
    if np.any(mask) and k > 0.0 and c > 0.0:
        u = np.clip(k * (np.log(x_arr[mask]) - np.log(c)), -500.0, 50.0)
        out[mask] = 1.0 - np.exp(-np.exp(u))
    return out


def _validate_omega(omega: Sequence[float] | np.ndarray) -> Tuple[float, float, float, float, float]:
    """Ekstrak kelima parameter omega = (p, k1, c1, k2, c2) sebagai float."""
    p, k1, c1, k2, c2 = [float(v) for v in omega]
    return p, k1, c1, k2, c2


def mixture_weibull_pdf(x: np.ndarray | float, omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """PDF Two-Component Mixture Weibull: f(x) = p*f1(x) + (1-p)*f2(x) (Persamaan 1)."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    return p * weibull_pdf(x, k1, c1) + (1.0 - p) * weibull_pdf(x, k2, c2)


def mixture_weibull_cdf(x: np.ndarray | float, omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """CDF Two-Component Mixture Weibull: F(x) = p*F1(x) + (1-p)*F2(x) (Persamaan 2)."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    return p * weibull_cdf(x, k1, c1) + (1.0 - p) * weibull_cdf(x, k2, c2)


def mixture_weibull_survival(x: np.ndarray | float, omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Fungsi Survival S(x) = 1 - F(x) (Persamaan 3)."""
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
    """Fungsi Hazard h(x) = f(x) / S(x) (Persamaan 4)."""
    pdf_val = mixture_weibull_pdf(x, omega)
    surv_val = np.maximum(mixture_weibull_survival(x, omega), 1e-300)
    return pdf_val / surv_val


def generate_mixture_weibull(n: int, omega: Sequence[float] | np.ndarray, seed: Optional[int] = None) -> np.ndarray:
    """
    Membangkitkan n sampel acak Two-Component Mixture Weibull via mixture sampling:
      1. Tarik U_i ~ Uniform(0, 1); jika U_i <= p pilih Komponen 1, selainnya Komponen 2.
      2. Terapkan invers CDF Weibull: X_i = c_j * (-ln(U))^(1/k_j).
    """
    p, k1, c1, k2, c2 = _validate_omega(omega)
    rng = np.random.default_rng(seed)
    mask1 = rng.uniform(0.0, 1.0, size=n) <= p
    n1 = int(np.sum(mask1))
    n2 = n - n1

    samples = np.empty(n, dtype=float)
    if n1 > 0:
        u1 = np.clip(rng.uniform(0.0, 1.0, size=n1), 1e-12, 1.0 - 1e-12)
        samples[mask1] = c1 * ((-np.log(u1)) ** (1.0 / k1))
    if n2 > 0:
        u2 = np.clip(rng.uniform(0.0, 1.0, size=n2), 1e-12, 1.0 - 1e-12)
        samples[~mask1] = c2 * ((-np.log(u2)) ** (1.0 / k2))
    return np.maximum(samples, 1e-12)


def _log_likelihood_with_logx(omega: Sequence[float] | np.ndarray, log_x: np.ndarray) -> float:
    """Evaluasi Log-Likelihood menggunakan trik Log-Sum-Exp agar bebas underflow."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    if not (1e-6 <= p <= 1.0 - 1e-6) or min(k1, c1, k2, c2) <= 1e-6:
        return -1e12
    if not np.all(np.isfinite([p, k1, c1, k2, c2])):
        return -1e12

    lc1, lc2 = np.log(c1), np.log(c2)
    d1, d2 = log_x - lc1, log_x - lc2
    lf1 = np.log(p) + np.log(k1) - lc1 + (k1 - 1.0) * d1 - np.exp(np.clip(k1 * d1, -500.0, 50.0))
    lf2 = np.log(1.0 - p) + np.log(k2) - lc2 + (k2 - 1.0) * d2 - np.exp(np.clip(k2 * d2, -500.0, 50.0))
    ll = float(np.sum(np.logaddexp(lf1, lf2)))
    return ll if np.isfinite(ll) else -1e12


def log_likelihood(omega: Sequence[float] | np.ndarray, x: np.ndarray) -> float:
    """Fungsi objektif Log-Likelihood MLE (Persamaan 5)."""
    return _log_likelihood_with_logx(omega, np.log(x))


def _log_likelihood_pop_with_logx(pop: np.ndarray, log_x: np.ndarray) -> np.ndarray:
    """Evaluasi vektorisasi 2D Log-Likelihood untuk seluruh populasi/grid sekaligus."""
    pop = np.asarray(pop, dtype=float)
    n_pop = pop.shape[0]
    p = pop[:, 0:1]
    k1, c1 = pop[:, 1:2], pop[:, 2:3]
    k2, c2 = pop[:, 3:4], pop[:, 4:5]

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

    lc1, lc2 = np.log(c1v), np.log(c2v)
    d1, d2 = log_x - lc1, log_x - lc2
    lf1 = np.log(pv) + np.log(k1v) - lc1 + (k1v - 1.0) * d1 - np.exp(np.clip(k1v * d1, -500.0, 50.0))
    lf2 = np.log(1.0 - pv) + np.log(k2v) - lc2 + (k2v - 1.0) * d2 - np.exp(np.clip(k2v * d2, -500.0, 50.0))
    ll_vals = np.sum(np.logaddexp(lf1, lf2), axis=1)
    out[valid] = np.where(np.isfinite(ll_vals), ll_vals, -1e12)
    return out


def log_likelihood_population(pop: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluasi Log-Likelihood vektorisasi pada matriks kandidat (N, 5)."""
    return _log_likelihood_pop_with_logx(pop, np.log(x)[None, :])


# ==============================================================================
# BAGIAN 2: LABEL SWITCHING, BATAS RUANG PENCARIAN, & INITIAL SOLUTION
# ==============================================================================

def swap_components(omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Menukar Komponen 1 <-> Komponen 2 sekaligus p <-> (1 - p)."""
    p, k1, c1, k2, c2 = _validate_omega(omega)
    return np.array([1.0 - p, k2, c2, k1, c1], dtype=float)


def align_to_reference(omega_est: Sequence[float] | np.ndarray, omega_ref: Sequence[float] | np.ndarray) -> np.ndarray:
    """Selesaikan label switching dengan memilih permutasi terdekat terhadap parameter acuan."""
    est = np.asarray(omega_est, dtype=float)
    ref = np.asarray(omega_ref, dtype=float)
    swapped = swap_components(est)
    scale = np.maximum(np.abs(ref), 0.1)
    d1 = float(np.sum(((est - ref) / scale) ** 2))
    d2 = float(np.sum(((swapped - ref) / scale) ** 2))
    return est.copy() if d1 <= d2 else swapped


def canonical_order(omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Urutkan komponen secara kanonik (c1 <= c2) saat parameter sejati tidak diketahui."""
    est = np.asarray(omega, dtype=float)
    return est.copy() if est[2] <= est[4] else swap_components(est)


def get_default_bounds(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Membentuk batas bawah dan batas atas ruang pencarian baku berbasis data empiris."""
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
    """Menjaga agar seluruh elemen parameter berada di dalam rentang [lb, ub]."""
    return np.clip(vec, bounds[0], bounds[1])


def _quick_quantile_split_init(x: np.ndarray, bounds: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Membentuk solusi awal heuristik lewat pemisahan median data."""
    med = float(np.median(x))
    g1, g2 = x[x <= med], x[x > med]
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
    """Membangkitkan vektor tebakan awal untuk mode quantile/random/near/medium/far."""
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
        return _clip_to_bounds(ref + signs * rng.uniform(0.18, 0.35, size=5) * span, bounds)
    if mode_l == "far":
        mid = 0.5 * (lb + ub)
        far_vec = np.where(ref <= mid, ub - rng.uniform(0.02, 0.15, size=5) * span, lb + rng.uniform(0.02, 0.15, size=5) * span)
        return _clip_to_bounds(far_vec, bounds)
    return _quick_quantile_split_init(x, bounds)


def _subsample_frames(frames: List[Dict[str, object]], n_target: int = 20) -> List[Dict[str, object]]:
    """Menyaring jejak frame menjadi paling banyak n_target frame secara merata untuk animasi."""
    if len(frames) <= n_target:
        return frames
    idx = np.unique(np.linspace(0, len(frames) - 1, n_target, dtype=int))
    return [frames[int(i)] for i in idx]


# ==============================================================================
# BAGIAN 3: SOLVER EM, NEWTON-RAPHSON, SIMULATED ANNEALING, DAN GENETIC ALGORITHM
# ==============================================================================

def _solve_weibull_shape_eq7(log_x: np.ndarray, weights: np.ndarray, k_init: float) -> float:
    """Menyelesaikan persamaan parameter bentuk k_j pada M-step EM via Newton 1D."""
    w_sum = float(weights.sum())
    if w_sum <= 1e-12:
        return float(np.clip(k_init, 0.25, 15.0))

    mean_log_x = float(weights @ log_x) / w_sum
    u = log_x - mean_log_x
    u2 = u * u

    def g(k_val: float) -> float:
        w_exp = weights * np.exp((k_val * u).clip(-60.0, 60.0))
        denom = float(w_exp.sum())
        return (1.0 / k_val) if denom <= 1e-300 else (1.0 / k_val) - (float(w_exp @ u) / denom)

    k = float(np.clip(k_init, 0.25, 15.0))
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
                return float(np.clip(k_new, 0.25, 15.0))
            k = k_new
        else:
            break

    try:
        if g(0.25) * g(15.0) < 0.0:
            return float(np.clip(optimize.brentq(g, 0.25, 15.0, xtol=1e-4, maxiter=35), 0.25, 15.0))
    except Exception:
        pass
    return float(np.clip(k, 0.25, 15.0))


def _log_weibull_from_logx(log_x: np.ndarray, k: float, c: float) -> np.ndarray:
    """Menghitung ln PDF Weibull dari log_x agar iterasi EM sangat cepat."""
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
    """Menjalankan satu lintasan algoritma Expectation-Maximization."""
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

    hist_ll, hist_evals = [], []
    converged, iters = False, 0

    for it in range(1, max_iter + 1):
        iters = it
        sum_z1 = max(float(z1.sum()), 1e-8)
        sum_z2 = max(float(z2.sum()), 1e-8)

        p = float(np.clip(sum_z1 / n, lb[0], ub[0]))
        k1 = float(np.clip(_solve_weibull_shape_eq7(log_x, z1, k1), lb[1], ub[1]))
        k2 = float(np.clip(_solve_weibull_shape_eq7(log_x, z2, k2), lb[3], ub[3]))

        m1 = float(z1 @ log_x) / sum_z1
        m2 = float(z2 @ log_x) / sum_z2
        c1_raw = np.exp(m1) * ((float(z1 @ np.exp((k1 * (log_x - m1)).clip(-60.0, 60.0))) / sum_z1) ** (1.0 / k1))
        c2_raw = np.exp(m2) * ((float(z2 @ np.exp((k2 * (log_x - m2)).clip(-60.0, 60.0))) / sum_z2) ** (1.0 / k2))
        c1 = float(np.clip(c1_raw, lb[2], ub[2]))
        c2 = float(np.clip(c2_raw, lb[4], ub[4]))

        omega = np.array([p, k1, c1, k2, c2], dtype=float)
        lf1 = float(np.log(p)) + _log_weibull_from_logx(log_x, k1, c1)
        lf2 = float(np.log(1.0 - p)) + _log_weibull_from_logx(log_x, k2, c2)
        log_denom = np.logaddexp(lf1, lf2)
        curr_ll = float(log_denom.sum())

        hist_ll.append(curr_ll)
        hist_evals.append(it)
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
    max_iter: int = 150,
    tol: float = 1e-6,
    n_init: int = 3,
    seed: Optional[int] = 42,
) -> OptimizationResult:
    """Estimasi MLE menggunakan algoritma Expectation-Maximization (EM)."""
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
        iters, conv, h_ll, h_ev, total_evals = 0, False, [], [], 0
        for run_idx in range(max(1, n_init)):
            start_om = _quick_quantile_split_init(x_arr, use_bounds) if run_idx == 0 else None
            om_i, ll_i, it_i, cv_i, hl_i, _ = _run_single_em(
                x_arr, log_x, start_om, use_bounds, max_iter, tol, rng
            )
            total_evals += it_i
            if ll_i > best_ll:
                best_ll = ll_i
                omega, iters, conv = om_i, it_i, cv_i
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


def _score_and_neg_hessian(omega: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Menghitung vektor gradien (score) dan negatif matriks Hessian."""
    d = 5
    eps = np.maximum(1e-4, 1e-4 * np.abs(omega))
    f0 = log_likelihood(omega, x)
    grad = np.zeros(d, dtype=float)
    hess = np.zeros((d, d), dtype=float)

    for i in range(d):
        w_p = omega.copy(); w_p[i] += eps[i]
        w_m = omega.copy(); w_m[i] -= eps[i]
        fp, fm = log_likelihood(w_p, x), log_likelihood(w_m, x)
        grad[i] = (fp - fm) / (2.0 * eps[i])
        hess[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)

    for i in range(d):
        for j in range(i + 1, d):
            w_pp = omega.copy(); w_pp[i] += eps[i]; w_pp[j] += eps[j]
            w_pm = omega.copy(); w_pm[i] += eps[i]; w_pm[j] -= eps[j]
            w_mp = omega.copy(); w_mp[i] -= eps[i]; w_mp[j] += eps[j]
            w_mm = omega.copy(); w_mm[i] -= eps[i]; w_mm[j] -= eps[j]
            val = (log_likelihood(w_pp, x) - log_likelihood(w_pm, x) - log_likelihood(w_mp, x) + log_likelihood(w_mm, x)) / (4.0 * eps[i] * eps[j])
            hess[i, j] = hess[j, i] = val

    return grad, -hess


def fit_newton_raphson(
    x: np.ndarray,
    init_params: Optional[Sequence[float] | np.ndarray] = None,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    max_iter: int = 60,
    tol: float = 1e-6,
    seed: Optional[int] = 42,
) -> OptimizationResult:
    """Estimasi MLE klasik menggunakan Newton-Raphson (berbasis turunan kedua)."""
    t_start = time.perf_counter()
    x_arr = np.asarray(x, dtype=float)
    use_bounds = bounds if bounds is not None else get_default_bounds(x_arr)
    omega = _clip_to_bounds(np.asarray(init_params, dtype=float), use_bounds) if init_params is not None else _quick_quantile_split_init(x_arr, use_bounds)

    curr_ll = log_likelihood(omega, x_arr)
    best_omega, best_ll = omega.copy(), curr_ll
    hist_ll, hist_evals = [curr_ll], [1]
    n_evals, converged, iters = 1, False, 0
    stop_reason = "Maksimum iterasi tercapai"

    for it in range(1, max_iter + 1):
        iters = it
        grad, info_mat = _score_and_neg_hessian(omega, x_arr)
        n_evals += 51

        if float(np.linalg.norm(grad, ord=np.inf)) < tol:
            converged = True
            stop_reason = "Konvergen (||s(ω)|| < tol)"
            break

        try:
            cond = float(np.linalg.cond(info_mat))
            step = np.linalg.solve(info_mat + (1e-3 * np.eye(5) if (not np.isfinite(cond) or cond > 1e10) else 0.0), grad)
        except np.linalg.LinAlgError:
            stop_reason = "Matriks informasi J(ω) singular"
            break

        if not np.all(np.isfinite(step)):
            stop_reason = "Langkah NR divergen (non-finite)"
            break

        accepted, alpha_step = False, 1.0
        for _ in range(8):
            cand = _clip_to_bounds(omega + alpha_step * step, use_bounds)
            cand_ll = log_likelihood(cand, x_arr)
            n_evals += 1
            if cand_ll > curr_ll:
                omega, curr_ll, accepted = cand, cand_ll, True
                break
            alpha_step *= 0.5

        if not accepted:
            cand = _clip_to_bounds(omega + 0.1 * step, use_bounds)
            cand_ll = log_likelihood(cand, x_arr)
            n_evals += 1
            if abs(cand_ll - curr_ll) < tol:
                converged = True
                stop_reason = "Konvergen lokal (|ΔlogL| < tol)"
                break
            omega, curr_ll = cand, cand_ll

        if curr_ll > best_ll:
            best_ll, best_omega = curr_ll, omega.copy()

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
    Estimasi MLE menggunakan Simulated Annealing (Seksi 3.3) beserta perekaman
    lintasan posisi dan suhu pada setiap level pendinginan untuk animasi web.
    """
    t_start = time.perf_counter()
    x_arr = np.asarray(x, dtype=float)
    log_x = np.log(x_arr)
    use_bounds = bounds if bounds is not None else get_default_bounds(x_arr)
    lb, ub = use_bounds
    span = ub - lb
    rng = np.random.default_rng(seed)

    curr_omega = _clip_to_bounds(np.asarray(init_params, dtype=float), use_bounds) if init_params is not None else rng.uniform(lb, ub)
    curr_ll = _log_likelihood_with_logx(curr_omega, log_x)
    curr_energy = -curr_ll
    best_omega, best_ll = curr_omega.copy(), curr_ll

    n_evals = 1
    hist_ll: List[float] = [best_ll]
    hist_evals: List[int] = [1]
    hist_best_params: List[np.ndarray] = [best_omega.copy()]
    temp = float(T0)
    raw_frames: List[Dict[str, object]] = [{
        "eval": 1,
        "temp": temp,
        "curr": curr_omega.copy(),
        "best": best_omega.copy(),
        "best_ll": best_ll,
    }]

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
        sigma_vec = step_scale * (1.8 * (1.0 - 0.80 * progress)) * span

        for step_idx in range(steps_per_temp):
            if n_evals >= max_evals:
                break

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

            delta_e = cand_energy - curr_energy
            if delta_e <= 0.0:
                accept = True
            else:
                exponent = -delta_e / max(temp, 1e-12)
                accept = rng.uniform(0.0, 1.0) < (np.exp(exponent) if exponent > -700.0 else 0.0)

            if accept:
                curr_omega, curr_ll, curr_energy = cand_omega, cand_ll, cand_energy

            if cand_ll > best_ll + tol:
                best_ll = cand_ll
                best_omega = cand_omega.copy()
                evals_since_improve = 0
            else:
                evals_since_improve += 1

            hist_ll.append(best_ll)
            hist_evals.append(n_evals)
            hist_best_params.append(best_omega.copy())

            if progress >= 0.40 and evals_since_improve >= stall_evals:
                converged = True
                stop_reason = f"Konvergen ({stall_evals} eval stagnan)"
                break

        raw_frames.append({
            "eval": n_evals,
            "temp": temp,
            "curr": curr_omega.copy(),
            "best": best_omega.copy(),
            "best_ll": best_ll,
        })
        if converged:
            break
        temp *= cooling_rate

    if not converged and n_evals >= max_evals:
        stop_reason = f"Batas {max_evals} eval tercapai"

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
        history_best_params=hist_best_params,
        history_frames=_subsample_frames(raw_frames, n_target=20),
        converged=converged or (n_evals >= max_evals),
        stop_reason=stop_reason,
        bounds_used=use_bounds,
    )


def construct_adaptive_em_bounds(
    x: np.ndarray,
    B: int = 50,
    alpha: float = 0.05,
    base_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Konstruksi EM-Adaptive Search Space via Bootstrap EM (Seksi 3.4.1 Kılıç dkk., 2021)."""
    x_arr = np.asarray(x, dtype=float)
    log_x_full = np.log(x_arr)
    n = len(x_arr)
    use_base = base_bounds if base_bounds is not None else get_default_bounds(x_arr)
    rng = np.random.default_rng(seed)

    base_res = fit_em(x_arr, bounds=use_base, max_iter=80, tol=1e-5, n_init=2, seed=seed)
    omega_star = canonical_order(base_res.params)

    replicates = np.empty((B, 5), dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        om_b, _, _, _, _, _ = _run_single_em(
            x_arr[idx], log_x_full[idx], omega_star, use_base, max_iter=25, tol=5e-4, rng=rng
        )
        replicates[b] = align_to_reference(om_b, omega_star)

    lb_adapt = np.percentile(replicates, 100.0 * (alpha / 2.0), axis=0)
    ub_adapt = np.percentile(replicates, 100.0 * (1.0 - alpha / 2.0), axis=0)

    min_width = np.array([0.08, 0.40, 0.20, 0.40, 0.20], dtype=float)
    width = ub_adapt - lb_adapt
    too_narrow = width < min_width
    if np.any(too_narrow):
        mid = 0.5 * (lb_adapt + ub_adapt)
        lb_adapt[too_narrow] = mid[too_narrow] - 0.5 * min_width[too_narrow]
        ub_adapt[too_narrow] = mid[too_narrow] + 0.5 * min_width[too_narrow]

    lb_adapt = np.maximum(lb_adapt, use_base[0])
    ub_adapt = np.minimum(ub_adapt, use_base[1])
    ub_adapt = np.maximum(ub_adapt, lb_adapt + 1e-3)
    return lb_adapt, ub_adapt


def _select_parents_roulette(fitness: np.ndarray, n_parents: int, rng: np.random.Generator) -> np.ndarray:
    """Seleksi induk Roulette Wheel dengan shift-scaling agar probabilitas positif."""
    f_min, f_max = float(np.min(fitness)), float(np.max(fitness))
    spread = max(f_max - f_min, 1.0)
    weights = (fitness - f_min) + 0.05 * spread
    probs = weights / np.sum(weights)
    return rng.choice(len(fitness), size=n_parents, replace=True, p=probs)


def _select_parents_tournament(fitness: np.ndarray, n_parents: int, k: int, rng: np.random.Generator) -> np.ndarray:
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
    B_bootstrap: int = 50,
    alpha_ci: float = 0.05,
    init_params: Optional[Sequence[float] | np.ndarray] = None,
    pop_size: int = 20,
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
    Estimasi MLE menggunakan Genetic Algorithm (Fixed Bounds atau EM-Adaptive)
    beserta perekaman snapshot populasi tiap generasi untuk animasi pergerakan web.
    """
    t_start = time.perf_counter()
    x_arr = np.asarray(x, dtype=float)
    log_x_row = np.log(x_arr)[None, :]
    base_bounds = bounds if bounds is not None else get_default_bounds(x_arr)
    rng = np.random.default_rng(seed)

    search_bounds = (
        construct_adaptive_em_bounds(x_arr, B=B_bootstrap, alpha=alpha_ci, base_bounds=base_bounds, seed=seed)
        if use_adaptive_em
        else base_bounds
    )
    lb, ub = search_bounds
    span = ub - lb

    pop = rng.uniform(lb, ub, size=(pop_size, 5))
    if init_params is not None:
        pop[0] = _clip_to_bounds(np.asarray(init_params, dtype=float), search_bounds)

    fitness = _log_likelihood_pop_with_logx(pop, log_x_row)
    n_evals = pop_size

    best_idx = int(np.argmax(fitness))
    best_omega = pop[best_idx].copy()
    best_ll = float(fitness[best_idx])

    hist_ll: List[float] = [best_ll]
    hist_evals: List[int] = [n_evals]
    hist_best_params: List[np.ndarray] = [best_omega.copy()]
    raw_frames: List[Dict[str, object]] = [{
        "eval": n_evals,
        "gen": 0,
        "pop": pop.copy(),
        "best": best_omega.copy(),
        "best_ll": best_ll,
    }]

    gens_since_improve, gen = 0, 0
    stop_reason = "Maksimum generasi tercapai"
    converged = False
    method_name = "GA_Adaptive" if use_adaptive_em else "GA_Fixed"

    while gen < max_generations and n_evals + pop_size <= max_evals:
        gen += 1
        order = np.argsort(fitness)[::-1]
        next_pop = np.empty_like(pop)

        elite_count = min(max(0, n_elite), pop_size)
        if elite_count > 0:
            next_pop[:elite_count] = pop[order[:elite_count]]

        n_needed = pop_size - elite_count
        p_idx = (
            _select_parents_tournament(fitness, max(2, n_needed + 1), k=3, rng=rng)
            if selection_method.lower() == "tournament"
            else _select_parents_roulette(fitness, max(2, n_needed + 1), rng=rng)
        )

        progress = n_evals / max(1, max_evals)
        mut_sigma = (0.18 * (1.0 - 0.65 * progress)) * span
        idx_out, cursor = elite_count, 0

        while idx_out < pop_size:
            par1 = pop[p_idx[cursor % len(p_idx)]]
            par2 = pop[p_idx[(cursor + 1) % len(p_idx)]]
            cursor += 2

            if rng.uniform(0.0, 1.0) < crossover_rate:
                lo_g, hi_g = np.minimum(par1, par2), np.maximum(par1, par2)
                diff = hi_g - lo_g
                c_a = rng.uniform(lo_g - 0.5 * diff, hi_g + 0.5 * diff)
                c_b = rng.uniform(lo_g - 0.5 * diff, hi_g + 0.5 * diff)
            else:
                c_a, c_b = par1.copy(), par2.copy()

            for child in (c_a, c_b):
                if idx_out >= pop_size:
                    break
                mut_mask = rng.uniform(0.0, 1.0, size=5) < mutation_rate
                if np.any(mut_mask):
                    child[mut_mask] += rng.normal(0.0, mut_sigma[mut_mask])
                next_pop[idx_out] = _clip_to_bounds(child, search_bounds)
                idx_out += 1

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
        hist_best_params.append(best_omega.copy())
        raw_frames.append({
            "eval": n_evals,
            "gen": gen,
            "pop": pop.copy(),
            "best": best_omega.copy(),
            "best_ll": best_ll,
        })

        if gens_since_improve >= stall_generations:
            converged = True
            stop_reason = f"Konvergen ({stall_generations} gen stagnan)"
            break

    if not converged and n_evals + pop_size > max_evals:
        stop_reason = f"Batas {max_evals} eval tercapai"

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
        history_best_params=hist_best_params,
        history_frames=_subsample_frames(raw_frames, n_target=20),
        converged=converged or (gen >= max_generations),
        stop_reason=stop_reason,
        bounds_used=search_bounds,
    )


def evaluate_monte_carlo(estimates_list: Sequence[Sequence[float] | np.ndarray], true_params: Sequence[float] | np.ndarray) -> Dict[str, object]:
    """Hitung Bias, Var, MSE, dan Deficiency gabungan (Eq. 10–13)."""
    true_vec = np.asarray(true_params, dtype=float)
    aligned = np.array([align_to_reference(est, true_vec) for est in estimates_list], dtype=float)
    n_rep = aligned.shape[0]
    mean_est = np.mean(aligned, axis=0)
    bias = mean_est - true_vec
    var = np.sum((aligned - mean_est[None, :]) ** 2, axis=0) / (n_rep - 1) if n_rep > 1 else np.zeros(5, dtype=float)
    mse = var + (bias ** 2)
    return {
        "n_rep": n_rep,
        "deficiency": float(np.sum(mse)),
        "bias": bias,
        "mse": mse,
        "mean": mean_est,
    }


def evaluate_goodness_of_fit(x: np.ndarray, omega: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Menghitung seluruh kriteria kecocokan distribusi AD, CVM, RMSE_CDF, R², dan KS (Eq. 14–17)."""
    x_sorted = np.sort(np.asarray(x, dtype=float))
    n = len(x_sorted)
    f_hat = np.clip(mixture_weibull_cdf(x_sorted, omega), 1e-12, 1.0 - 1e-12)
    i_idx = np.arange(1, n + 1, dtype=float)

    ad_sum = np.sum(((2.0 * i_idx - 1.0) / n) * (np.log(f_hat) + np.log(1.0 - f_hat[::-1])))
    ad_stat = float(-n - ad_sum)
    cvm_stat = float((1.0 / (12.0 * n)) + np.sum((f_hat - ((2.0 * i_idx - 1.0) / (2.0 * n))) ** 2))

    emp_cdf = i_idx / (n + 1.0)
    ss_res = float(np.sum((f_hat - emp_cdf) ** 2))
    rmse_cdf = float(np.sqrt(ss_res / n))
    ss_tot = float(np.sum((f_hat - np.mean(f_hat)) ** 2))
    r2_val = float(1.0 - (ss_res / max(ss_tot, 1e-12)))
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


# ==============================================================================
# BAGIAN 4: STYLING CSS PINTEREST SOFT-UI DASHBOARD
# ==============================================================================

def inject_soft_ui_css() -> None:
    """Menyuntikkan tema Soft-UI gradasi ungu-indigo, kartu putih melayang, & KPI gradasi."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root, html, body, .stApp {
    color-scheme: light !important;
    color: #1E293B;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
}

.stApp {
    background-color: #F4F6FB !important;
    color: #1E293B !important;
}

[data-testid="stHeader"] {
    background: rgba(244, 246, 251, 0.85) !important;
    backdrop-filter: blur(8px);
}

[data-testid="stHeader"] button,
[data-testid="stHeader"] a,
[data-testid="stHeader"] svg {
    color: #334155 !important;
    fill: #334155 !important;
}

[data-testid="stMainBlockContainer"],
.stMainBlockContainer,
.block-container {
    padding-top: 1.15rem !important;
    padding-bottom: 2.2rem !important;
    padding-left: 1.6rem !important;
    padding-right: 1.6rem !important;
    max-width: 1520px !important;
    width: 100% !important;
}

/* ---------------- Sidebar Ungu-Indigo Gradasi Ala Mockup ---------------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #7C4DFF 0%, #5B3CC4 65%, #482FA8 100%) !important;
    border-right: none !important;
    box-shadow: 6px 0 28px rgba(91, 60, 196, 0.16);
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] span {
    color: #F3EEFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.22) !important;
}

/* Proteksi Kontras Input Dropdown/Number/File di Sidebar agar selalu terbaca jelas */
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input[type="number"],
[data-testid="stSidebar"] input[type="text"],
[data-testid="stSidebar"] [data-testid="stNumberInput"] > div > div {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255,255,255,0.6) !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] input {
    color: #1E293B !important;
    -webkit-text-fill-color: #1E293B !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] svg,
[data-testid="stSidebar"] [data-baseweb="select"] svg path {
    fill: #5B3CC4 !important;
    color: #5B3CC4 !important;
    opacity: 1 !important;
}

/* Expander di dalam Sidebar */
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.11) !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 14px !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.94) !important;
    border-radius: 12px !important;
}

[data-testid="stSidebar"] [data-baseweb="file-uploader"] *,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: #1E293B !important;
}

/* Tombol Aksi Utama di Sidebar */
[data-testid="stSidebar"] button[kind="primary"] {
    background: linear-gradient(135deg, #FF7675 0%, #FF9F43 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 700 !important;
    padding: 0.60rem 1.2rem !important;
    box-shadow: 0 8px 20px rgba(255, 118, 117, 0.42) !important;
    transition: transform 0.15s ease;
}

[data-testid="stSidebar"] button[kind="primary"]:hover {
    transform: translateY(-1px);
}

/* ---------------- Main Area: Floating White Cards ---------------- */
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border-radius: 20px !important;
    border: 1px solid #EAEFF8 !important;
    box-shadow: 0 10px 28px rgba(92, 99, 138, 0.08) !important;
    padding: 16px 20px !important;
}

/* ---------------- Soft-UI Pill Tabs ---------------- */
[data-testid="stMain"] [data-testid="stTabs"] [role="tablist"],
[data-testid="stMain"] [role="tablist"],
.stTabs div[data-baseweb="tab-list"],
div[data-baseweb="tab-list"] {
    background: #FFFFFF !important;
    padding: 6px !important;
    border-radius: 16px !important;
    box-shadow: 0 6px 20px rgba(92, 99, 138, 0.07) !important;
    gap: 6px !important;
    border: 1px solid #EAEFF8 !important;
    flex-wrap: wrap !important;
}

[data-testid="stMain"] [data-testid="stTabs"] [data-testid="stTab"],
[data-testid="stMain"] button[role="tab"],
.stTabs button[data-baseweb="tab"],
button[data-baseweb="tab"] {
    border-radius: 12px !important;
    padding: 8px 14px !important;
    font-weight: 600 !important;
    color: #475569 !important;
    border-bottom: none !important;
    white-space: nowrap !important;
    background: transparent !important;
}

[data-testid="stMain"] [data-testid="stTabs"] [data-testid="stTab"]:not([aria-selected="true"]),
[data-testid="stMain"] [data-testid="stTabs"] [data-testid="stTab"]:not([aria-selected="true"]) *,
[data-testid="stMain"] button[role="tab"]:not([aria-selected="true"]),
[data-testid="stMain"] button[role="tab"]:not([aria-selected="true"]) *,
.stTabs button[data-baseweb="tab"]:not([aria-selected="true"]),
.stTabs button[data-baseweb="tab"]:not([aria-selected="true"]) * {
    color: #475569 !important;
}

[data-testid="stMain"] [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
[data-testid="stMain"] button[role="tab"][aria-selected="true"],
.stTabs button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #6C5CE7 0%, #8E78FF 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 5px 14px rgba(108, 92, 231, 0.30) !important;
}

[data-testid="stMain"] [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] *,
[data-testid="stMain"] [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p,
[data-testid="stMain"] button[role="tab"][aria-selected="true"] *,
.stTabs button[data-baseweb="tab"][aria-selected="true"] *,
button[data-baseweb="tab"][aria-selected="true"] * {
    color: #FFFFFF !important;
}

[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
[data-testid="stTabs"] div[data-baseweb="tab-border"],
.stTabs div[data-baseweb="tab-highlight"],
.stTabs div[data-baseweb="tab-border"],
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* ---------------- Proteksi Kontras Dark Mode di Area Utama ---------------- */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] h5,
[data-testid="stMain"] h6 {
    color: #1E293B !important;
}

[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] em {
    color: #1E293B !important;
}

[data-testid="stMain"] [data-testid="stMarkdownContainer"] code {
    background-color: #F1F5F9 !important;
    color: #5B3CC4 !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
}

[data-testid="stMain"] .katex,
[data-testid="stMain"] .katex * {
    color: #1E293B !important;
}

[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] *,
[data-testid="stMain"] [role="radiogroup"] *,
[data-testid="stMain"] [data-testid="stSlider"] * {
    color: #1E293B !important;
}

[data-testid="stMain"] [data-testid="stAlert"] p,
[data-testid="stMain"] [data-testid="stAlert"] li {
    color: #1E293B !important;
}

[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] input {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}

[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] div {
    color: #1E293B !important;
    -webkit-text-fill-color: #1E293B !important;
}

[data-testid="stMain"] [data-baseweb="select"] svg,
[data-testid="stMain"] [data-baseweb="select"] svg path {
    fill: #5B3CC4 !important;
    color: #5B3CC4 !important;
}

/* Portal Dropdown Menu Popover (menjaga kontras putih-gelap saat Dark Mode) */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="menu"],
ul[data-testid="stSelectboxVirtualDropdown"],
ul[role="listbox"],
li[role="option"] {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: #F3EEFF !important;
    color: #5B3CC4 !important;
}

[data-testid="stMain"] .stButton > button {
    background: linear-gradient(135deg, #6C5CE7 0%, #8E78FF 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    box-shadow: 0 6px 16px rgba(108, 92, 231, 0.28) !important;
}

[data-testid="stMain"] .stButton > button * {
    color: #FFFFFF !important;
}

[data-testid="stMain"] .stDownloadButton > button {
    background: #F8FAFF !important;
    color: #482FA8 !important;
    border: 1px solid #D6D0FA !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
}

[data-testid="stMain"] .stDownloadButton > button * {
    color: #482FA8 !important;
}

/* ---------------- Header Bar & KPI Cards ---------------- */
.dash-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
    flex-wrap: wrap;
    gap: 10px;
}
.dash-title,
[data-testid="stMain"] h1.dash-title {
    font-size: 1.52rem;
    font-weight: 800;
    color: #1E293B !important;
    margin: 0;
    letter-spacing: -0.02em;
}
.dash-sub,
[data-testid="stMain"] p.dash-sub {
    font-size: 0.86rem;
    color: #64748B !important;
    margin: 2px 0 0 0;
}
.header-pills {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
}
.header-pill {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 7px 13px;
    font-size: 0.80rem;
    font-weight: 600;
    color: #334155 !important;
    box-shadow: 0 4px 12px rgba(92, 99, 138, 0.06);
}

.kpi-card {
    border-radius: 18px;
    padding: 13px 13px;
    color: #FFFFFF !important;
    display: flex;
    align-items: center;
    gap: 9px;
    box-shadow: 0 10px 24px rgba(72, 61, 139, 0.14);
    margin-bottom: 14px;
    min-height: 92px;
    height: calc(100% - 14px);
    box-sizing: border-box;
    overflow: hidden;
}
.kpi-purple { background: linear-gradient(135deg, #A29BFE 0%, #7C5CFA 100%); }
.kpi-blue   { background: linear-gradient(135deg, #2E86DE 0%, #54A0FF 100%); }
.kpi-coral  { background: linear-gradient(135deg, #FF7675 0%, #FB6E8E 100%); }
.kpi-orange { background: linear-gradient(135deg, #FF9F43 0%, #FDCB6E 100%); }

.kpi-icon {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.24);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.02rem;
    flex-shrink: 0;
}
.kpi-val {
    font-size: clamp(0.82rem, 1.08vw, 1.22rem);
    font-weight: 800;
    line-height: 1.15;
    white-space: nowrap;
}
.kpi-lbl {
    font-size: 0.74rem;
    opacity: 0.94;
    font-weight: 500;
    margin-top: 3px;
    line-height: 1.25;
}

/* Strip 4 Mini Metric Badges di Bawah Grafik Utama */
.mini-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-top: 8px;
    padding-top: 10px;
    border-top: 1px dashed #E2E8F0;
}
.mini-item {
    display: flex;
    align-items: center;
    gap: 10px;
}
.mini-dot {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF !important;
    font-size: 0.85rem;
    font-weight: 700;
    flex-shrink: 0;
}
.mini-lbl {
    font-size: 0.72rem;
    color: #64748B;
    line-height: 1.1;
}
.mini-val {
    font-size: 0.94rem;
    font-weight: 800;
    color: #1E293B;
}

/* Timeline Status & Konvergensi Metode */
.act-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 2px;
    border-bottom: 1px solid #F1F5F9;
}
.act-row:last-child { border-bottom: none; }
.act-left {
    display: flex;
    align-items: center;
    gap: 11px;
}
.act-badge {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF !important;
    font-size: 0.78rem;
    font-weight: 800;
    flex-shrink: 0;
}
.act-name {
    font-size: 0.86rem;
    font-weight: 700;
    color: #1E293B;
}
.act-desc {
    font-size: 0.74rem;
    color: #64748B;
}
.act-time {
    font-size: 0.76rem;
    font-weight: 700;
    color: #475569;
    white-space: nowrap;
}

/* Styled Status Table Ala Pinterest */
.soft-table-wrap {
    width: 100%;
    overflow-x: auto;
    background: #FFFFFF !important;
}
.soft-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    background: #FFFFFF !important;
}
.soft-table th {
    text-align: left;
    color: #64748B !important;
    font-weight: 700;
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 9px 10px;
    border-bottom: 2px solid #EEF2F8;
    background: #FFFFFF !important;
    position: sticky;
    top: 0;
    z-index: 1;
}
.soft-table td {
    padding: 10px 10px;
    border-bottom: 1px solid #F1F5F9;
    color: #1E293B !important;
    font-weight: 600;
}
.soft-table tr:hover td {
    background-color: #F8FAFF !important;
}
.pill-status {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    color: #FFFFFF !important;
    text-align: center;
}

/* Proteksi teks putih kartu berwarna setelah aturan umum stMain */
[data-testid="stMain"] .kpi-card,
[data-testid="stMain"] .kpi-card *,
[data-testid="stMain"] .mini-dot,
[data-testid="stMain"] .act-badge,
[data-testid="stMain"] .pill-status,
[data-testid="stMain"] .best-method-pill,
[data-testid="stMain"] .best-method-pill * {
    color: #FFFFFF !important;
}

/* Kartu Profil Mahasiswa di Bawah Sidebar */
.profile-card {
    margin-top: 14px;
    padding: 12px 13px;
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    display: flex;
    align-items: center;
    gap: 11px;
}
.profile-avatar {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background: linear-gradient(135deg, #FFEAA7 0%, #FDCB6E 100%);
    color: #482FA8 !important;
    -webkit-text-fill-color: #482FA8 !important;
    font-weight: 800;
    font-size: 0.92rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
</style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# BAGIAN 5: EKSEKUSI SIMULASI TUNGGAL UNTUK DASHBOARD
# ==============================================================================

def run_dashboard_pipeline(
    x_data: np.ndarray,
    true_om: Optional[np.ndarray],
    data_label: str,
    init_mode: str,
    max_evals: int,
    sa_cfg: Dict[str, float],
    ga_cfg: Dict[str, object],
    seed: int,
) -> Dict[str, object]:
    """Menjalankan ke-5 solver secara sinkron dan merapikan metrik serta frame animasi."""
    bounds = get_default_bounds(x_data)
    q_init = build_initial_solution(x_data, bounds, mode=init_mode, true_params=true_om, seed=seed)

    res_nr = fit_newton_raphson(x_data, init_params=q_init, bounds=bounds, max_iter=60, seed=seed)
    res_em = fit_em(x_data, bounds=bounds, max_iter=150, n_init=3, seed=seed)
    res_sa = fit_simulated_annealing(
        x_data,
        bounds=bounds,
        init_params=None if init_mode == "random" else q_init,
        T0=float(sa_cfg["T0"]),
        cooling_rate=float(sa_cfg["cooling_rate"]),
        steps_per_temp=int(sa_cfg["steps_per_temp"]),
        step_scale=float(sa_cfg["step_scale"]),
        max_evals=int(max_evals),
        seed=seed,
    )
    res_gaf = fit_genetic_algorithm(
        x_data,
        bounds=bounds,
        use_adaptive_em=False,
        init_params=None if init_mode == "random" else q_init,
        pop_size=int(ga_cfg["pop_size"]),
        crossover_rate=float(ga_cfg["crossover_rate"]),
        mutation_rate=float(ga_cfg["mutation_rate"]),
        selection_method=str(ga_cfg["selection_method"]),
        max_evals=int(max_evals),
        seed=seed,
    )
    res_gaa = fit_genetic_algorithm(
        x_data,
        bounds=bounds,
        use_adaptive_em=True,
        B_bootstrap=int(ga_cfg["B_bootstrap"]),
        init_params=None,
        pop_size=int(ga_cfg["pop_size"]),
        crossover_rate=float(ga_cfg["crossover_rate"]),
        mutation_rate=float(ga_cfg["mutation_rate"]),
        selection_method=str(ga_cfg["selection_method"]),
        max_evals=int(max_evals),
        seed=seed,
    )

    results = {
        "GA_Adaptive": res_gaa,
        "GA_Fixed": res_gaf,
        "SA": res_sa,
        "EM": res_em,
        "NR": res_nr,
    }

    # Referensi untuk menyelaraskan komponen agar animasi & tabel konsisten
    ref_vec = true_om.copy() if true_om is not None else canonical_order(res_gaa.params)

    aligned_params: Dict[str, np.ndarray] = {}
    gofs: Dict[str, Dict[str, float]] = {}
    rows: List[Dict[str, object]] = []

    if true_om is not None:
        gof_true = evaluate_goodness_of_fit(x_data, true_om)
        gofs["True"] = gof_true
        rows.append({
            "Metode": "True (Sejati)",
            "p": true_om[0],
            "k1": true_om[1],
            "c1": true_om[2],
            "k2": true_om[3],
            "c2": true_om[4],
            "LogLik": gof_true["log_lik"],
            "AD": gof_true["AD"],
            "CVM": gof_true["CVM"],
            "RMSE_CDF": gof_true["RMSE_CDF"],
            "R2": gof_true["R2"],
            "KS": gof_true["KS_stat"],
            "KS_pval": gof_true["KS_pvalue"],
            "Waktu": 0.0,
            "Galat_L2": 0.0,
        })

    for m_key in ["GA_Adaptive", "GA_Fixed", "SA", "EM", "NR"]:
        res = results[m_key]
        al = align_to_reference(res.params, ref_vec)
        aligned_params[m_key] = al
        gof = evaluate_goodness_of_fit(x_data, res.params)
        gofs[m_key] = gof
        galat_l2 = float(np.linalg.norm(al - ref_vec)) if true_om is not None else np.nan
        rows.append({
            "Metode": m_key,
            "p": al[0],
            "k1": al[1],
            "c1": al[2],
            "k2": al[3],
            "c2": al[4],
            "LogLik": res.log_lik,
            "AD": gof["AD"],
            "CVM": gof["CVM"],
            "RMSE_CDF": gof["RMSE_CDF"],
            "R2": gof["R2"],
            "KS": gof["KS_stat"],
            "KS_pval": gof["KS_pvalue"],
            "Waktu": res.elapsed_sec,
            "Galat_L2": galat_l2,
        })

    # Selaraskan batas EM-Adaptive ke orientasi ref_vec agar selaras pada grafik
    lb_ad, ub_ad = res_gaa.bounds_used if res_gaa.bounds_used is not None else bounds
    mid_ad = 0.5 * (lb_ad + ub_ad)
    if np.linalg.norm(swap_components(mid_ad) - ref_vec) < np.linalg.norm(mid_ad - ref_vec):
        lb_ad_al = np.array([1.0 - ub_ad[0], lb_ad[3], lb_ad[4], lb_ad[1], lb_ad[2]], dtype=float)
        ub_ad_al = np.array([1.0 - lb_ad[0], ub_ad[3], ub_ad[4], ub_ad[1], ub_ad[2]], dtype=float)
    else:
        lb_ad_al, ub_ad_al = lb_ad.copy(), ub_ad.copy()

    lb_fix, ub_fix = bounds
    shrink_pcts = 100.0 * (1.0 - ((ub_ad_al - lb_ad_al) / np.maximum(ub_fix - lb_fix, 1e-12)))

    # Tentukan metode pemenang murni berdasarkan puncak fungsi objektif MLE (Log-Likelihood).
    # Apabila beberapa metode konvergen ke puncak global yang sama (selisih <= 0.005),
    # prioritaskan metode utama studi (GA_Adaptive -> SA -> GA_Fixed -> EM -> NR).
    max_ll = max(r.log_lik for r in results.values())
    kandidat_puncak = [k for k, r in results.items() if (max_ll - r.log_lik) <= 0.005]
    prioritas = ["GA_Adaptive", "SA", "GA_Fixed", "EM", "NR"]
    best_method = min(kandidat_puncak, key=lambda k: prioritas.index(k))

    return {
        "x_data": x_data,
        "true_om": true_om,
        "ref_vec": ref_vec,
        "data_label": data_label,
        "bounds": bounds,
        "adapt_bounds": (lb_ad_al, ub_ad_al),
        "shrink_pcts": shrink_pcts,
        "results": results,
        "aligned": aligned_params,
        "gofs": gofs,
        "df_summary": pd.DataFrame(rows),
        "best_method": best_method,
        "sa_cfg": sa_cfg,
    }


# ==============================================================================
# BAGIAN 6: GENERATOR GRAFIK PLOTLY INTERAKTIF, 3D, & ANIMASI
# ==============================================================================

SOFT_CONTOUR_SCALE = [
    [0.00, "#EEF2FF"],
    [0.25, "#A29BFE"],
    [0.55, "#6C5CE7"],
    [0.80, "#FF7675"],
    [1.00, "#FF9F43"],
]


def build_main_curve_chart(bundle: Dict[str, object], curve_kind: str) -> go.Figure:
    """Membuat grafik kurva utama bergaya Soft-UI (PDF, CDF, Survival, atau Hazard)."""
    x_data: np.ndarray = bundle["x_data"]
    true_om: Optional[np.ndarray] = bundle["true_om"]
    aligned: Dict[str, np.ndarray] = bundle["aligned"]

    x_max_plot = float(np.percentile(x_data, 98.5)) * 1.12 if curve_kind == "Hazard h(x)" else max(float(np.max(x_data)) * 1.06, 1.5)
    x_grid = np.linspace(max(1e-3, float(np.min(x_data)) * 0.45), x_max_plot, 350)

    fig = go.Figure()

    if curve_kind == "PDF & Komponen":
        fig.add_trace(
            go.Histogram(
                x=x_data,
                histnorm="probability density",
                nbinsx=24,
                name="Histogram Data",
                marker=dict(color="rgba(203, 213, 225, 0.42)", line=dict(color="rgba(148, 163, 184, 0.55)", width=1)),
            )
        )
        fn_map = {
            "GA_Adaptive": lambda g: mixture_weibull_pdf(g, aligned["GA_Adaptive"]),
            "SA": lambda g: mixture_weibull_pdf(g, aligned["SA"]),
            "EM": lambda g: mixture_weibull_pdf(g, aligned["EM"]),
            "NR": lambda g: mixture_weibull_pdf(g, aligned["NR"]),
        }
        y_true = mixture_weibull_pdf(x_grid, true_om) if true_om is not None else None
        y_title = "Kepadatan Peluang f(x)"
    elif curve_kind == "CDF Empiris vs Model":
        x_sorted = np.sort(x_data)
        emp_y = np.arange(1, len(x_sorted) + 1) / (len(x_sorted) + 1.0)
        fig.add_trace(
            go.Scatter(
                x=x_sorted,
                y=emp_y,
                mode="markers",
                name="CDF Empiris Data",
                marker=dict(size=5, color="rgba(100, 116, 139, 0.55)"),
            )
        )
        fn_map = {
            "GA_Adaptive": lambda g: mixture_weibull_cdf(g, aligned["GA_Adaptive"]),
            "SA": lambda g: mixture_weibull_cdf(g, aligned["SA"]),
            "EM": lambda g: mixture_weibull_cdf(g, aligned["EM"]),
            "NR": lambda g: mixture_weibull_cdf(g, aligned["NR"]),
        }
        y_true = mixture_weibull_cdf(x_grid, true_om) if true_om is not None else None
        y_title = "Probabilitas Kumulatif F(x)"
    elif curve_kind == "Survival S(x)":
        fn_map = {
            "GA_Adaptive": lambda g: mixture_weibull_survival(g, aligned["GA_Adaptive"]),
            "SA": lambda g: mixture_weibull_survival(g, aligned["SA"]),
            "EM": lambda g: mixture_weibull_survival(g, aligned["EM"]),
            "NR": lambda g: mixture_weibull_survival(g, aligned["NR"]),
        }
        y_true = mixture_weibull_survival(x_grid, true_om) if true_om is not None else None
        y_title = "Fungsi Survival S(x)"
    else:
        fn_map = {
            "GA_Adaptive": lambda g: mixture_weibull_hazard(g, aligned["GA_Adaptive"]),
            "SA": lambda g: mixture_weibull_hazard(g, aligned["SA"]),
            "EM": lambda g: mixture_weibull_hazard(g, aligned["EM"]),
            "NR": lambda g: mixture_weibull_hazard(g, aligned["NR"]),
        }
        y_true = mixture_weibull_hazard(x_grid, true_om) if true_om is not None else None
        y_title = "Laju Hazard h(x)"

    if y_true is not None:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_true,
                mode="lines",
                name="Sejati (True)",
                line=dict(color="#1E293B", width=2.4, dash="dash"),
            )
        )

    # Kurva SA dengan area oranye lembut & GA Adaptive dengan area ungu lembut (matching Pinterest)
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=fn_map["SA"](x_grid),
            mode="lines",
            name="SA (Simulated Annealing)",
            line=dict(color="#FF9F43", width=2.8, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(255, 159, 67, 0.16)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=fn_map["GA_Adaptive"](x_grid),
            mode="lines",
            name="GA (EM-Adaptive)",
            line=dict(color="#6C5CE7", width=3.0, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(108, 92, 231, 0.16)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=fn_map["EM"](x_grid),
            mode="lines",
            name="EM (Klasik)",
            line=dict(color="#00B894", width=1.8, dash="dot"),
            visible="legendonly",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=fn_map["NR"](x_grid),
            mode="lines",
            name="NR (Newton-Raphson)",
            line=dict(color="#64748B", width=1.6, dash="dashdot"),
            visible="legendonly",
        )
    )

    fig.update_layout(
        height=345,
        margin=dict(l=55, r=18, t=14, b=82),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155", size=11.5),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, bgcolor="rgba(255,255,255,0.7)", font=dict(size=10.5)),
        xaxis=dict(title=dict(text="Nilai Pengamatan (x)", standoff=6), automargin=True, showgrid=True, gridcolor="#EEF2F8", zeroline=False),
        yaxis=dict(title=dict(text=y_title, standoff=8), automargin=True, showgrid=True, gridcolor="#EEF2F8", zeroline=False),
        hovermode="x unified",
    )
    return fig


def build_donut_analytics_chart(bundle: Dict[str, object]) -> go.Figure:
    """Membuat Ring/Donut Chart akurasi R² & komposisi efisiensi metode seperti panel kanan Pinterest."""
    gofs: Dict[str, Dict[str, float]] = bundle["gofs"]
    best_m: str = bundle["best_method"]
    best_r2 = max(0.0, min(1.0, gofs[best_m]["R2"]))

    # Proporsi kontribusi kualitas (R² relatif terhadap baseline + gap ke 100%)
    scores = [
        max(0.01, gofs["GA_Adaptive"]["R2"]),
        max(0.01, gofs["SA"]["R2"]),
        max(0.01, gofs["EM"]["R2"]),
        max(0.01, gofs["NR"]["R2"]),
    ]
    labels = ["GA Adaptive", "SA", "EM", "NR"]
    colors = ["#6C5CE7", "#FF7675", "#FFCA3A", "#54A0FF"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=scores,
                hole=0.71,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=3)),
                textinfo="none",
                hovertemplate="<b>%{label}</b><br>Skor Relatif: %{percent}<extra></extra>",
                sort=False,
            )
        ]
    )
    fig.update_layout(
        height=290,
        margin=dict(l=10, r=10, t=12, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E293B"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5, font=dict(size=11)),
        annotations=[
            dict(
                text=f"<b>{best_r2 * 100:.2f}%</b><br><span style='font-size:12px;color:#64748B;'>Skor R² ({best_m})</span>",
                x=0.5,
                y=0.5,
                font=dict(size=22, color="#1E293B"),
                showarrow=False,
            )
        ],
    )
    return fig


def _compute_surface_grid(
    x_data: np.ndarray,
    ref_vec: np.ndarray,
    bounds: Tuple[np.ndarray, np.ndarray],
    idx_x: int,
    idx_y: int,
    n_grid: int = 34,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Menghitung permukaan Log-Likelihood 2D/3D pada pasangan koordinat (idx_x, idx_y)."""
    lb, ub = bounds
    span_x = min(max(0.6, abs(ref_vec[idx_x]) * 0.75), 0.5 * (ub[idx_x] - lb[idx_x]))
    span_y = min(max(0.6, abs(ref_vec[idx_y]) * 0.75), 0.5 * (ub[idx_y] - lb[idx_y]))
    if idx_x == 0:
        x_lo, x_hi = max(0.06, ref_vec[0] - 0.35), min(0.94, ref_vec[0] + 0.35)
    else:
        x_lo = max(float(lb[idx_x]), float(ref_vec[idx_x]) - span_x)
        x_hi = min(float(ub[idx_x]), float(ref_vec[idx_x]) + span_x)
    if idx_y == 0:
        y_lo, y_hi = max(0.06, ref_vec[0] - 0.35), min(0.94, ref_vec[0] + 0.35)
    else:
        y_lo = max(float(lb[idx_y]), float(ref_vec[idx_y]) - span_y)
        y_hi = min(float(ub[idx_y]), float(ref_vec[idx_y]) + span_y)

    xs = np.linspace(x_lo, max(x_lo + 0.2, x_hi), n_grid)
    ys = np.linspace(y_lo, max(y_lo + 0.2, y_hi), n_grid)
    XX, YY = np.meshgrid(xs, ys)

    cand = np.tile(ref_vec, (XX.size, 1))
    cand[:, idx_x] = XX.ravel()
    cand[:, idx_y] = YY.ravel()
    LL = log_likelihood_population(cand, x_data).reshape(XX.shape)
    ll_max = float(np.max(LL))
    LL_clip = np.maximum(LL, ll_max - 180.0)
    return xs, ys, LL_clip, LL


def build_3d_surface_chart(bundle: Dict[str, object], idx_x: int, idx_y: int) -> go.Figure:
    """Membuat Permukaan 3D Log-Likelihood Surface yang dapat diputar 360° dengan jejak SA & GA."""
    x_data: np.ndarray = bundle["x_data"]
    ref_vec: np.ndarray = bundle["ref_vec"]
    true_om: Optional[np.ndarray] = bundle["true_om"]
    aligned: Dict[str, np.ndarray] = bundle["aligned"]
    res_sa: OptimizationResult = bundle["results"]["SA"]

    xs, ys, ZZ, _ = _compute_surface_grid(x_data, ref_vec, bundle["bounds"], idx_x, idx_y, n_grid=34)
    z_floor = float(np.min(ZZ))

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=ZZ,
            colorscale=SOFT_CONTOUR_SCALE,
            opacity=0.88,
            colorbar=dict(title="Log-Lik", thickness=14, len=0.72),
            contours=dict(z=dict(show=True, usecolormap=True, highlightcolor="#FFFFFF", project_z=True)),
            hovertemplate=f"{PARAM_NAMES[idx_x]}: %{{x:.3f}}<br>{PARAM_NAMES[idx_y]}: %{{y:.3f}}<br>Log-Lik: %{{z:.2f}}<extra></extra>",
        )
    )

    def eval_slice_z(vx: float, vy: float) -> float:
        vec = ref_vec.copy()
        vec[idx_x] = np.clip(vx, xs[0], xs[-1])
        vec[idx_y] = np.clip(vy, ys[0], ys[-1])
        return max(z_floor, log_likelihood(vec, x_data)) + 1.5

    # Tambahkan garis lintasan SA pada irisan parameter
    sa_trail = [align_to_reference(fr["curr"], ref_vec) for fr in res_sa.history_frames]
    if len(sa_trail) >= 2:
        tx = [float(np.clip(v[idx_x], xs[0], xs[-1])) for v in sa_trail]
        ty = [float(np.clip(v[idx_y], ys[0], ys[-1])) for v in sa_trail]
        tz = [eval_slice_z(px, py) for px, py in zip(tx, ty)]
        fig.add_trace(
            go.Scatter3d(
                x=tx,
                y=ty,
                z=tz,
                mode="lines+markers",
                name="Lintasan SA",
                line=dict(color="#0284C7", width=4),
                marker=dict(size=3.5, color="#38BDF8"),
            )
        )

    # Titik solusi akhir seluruh metode
    pts = [
        ("GA Adaptive", aligned["GA_Adaptive"], "#6C5CE7", "diamond", 8),
        ("GA Fixed", aligned["GA_Fixed"], "#A29BFE", "square", 7),
        ("SA", aligned["SA"], "#FF9F43", "circle", 8),
        ("EM", aligned["EM"], "#00B894", "cross", 7),
    ]
    if true_om is not None:
        pts.insert(0, ("True (Sejati)", true_om, "#FF4757", "diamond-open", 9))

    for lbl, vec, col, sym, sz in pts:
        px = float(np.clip(vec[idx_x], xs[0], xs[-1]))
        py = float(np.clip(vec[idx_y], ys[0], ys[-1]))
        pz = eval_slice_z(px, py) + 1.0
        fig.add_trace(
            go.Scatter3d(
                x=[px],
                y=[py],
                z=[pz],
                mode="markers",
                name=lbl,
                marker=dict(size=sz, color=col, symbol=sym, line=dict(color="#FFFFFF", width=1.5)),
            )
        )

    fig.update_layout(
        height=490,
        margin=dict(l=0, r=0, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E293B"),
        legend=dict(orientation="h", yanchor="bottom", y=0.98, xanchor="center", x=0.5),
        scene=dict(
            xaxis_title=PARAM_LABELS_PRETTY[PARAM_NAMES[idx_x]],
            yaxis_title=PARAM_LABELS_PRETTY[PARAM_NAMES[idx_y]],
            zaxis_title="Log-Likelihood l(ω)",
            camera=dict(eye=dict(x=1.45, y=1.45, z=0.95)),
            xaxis=dict(backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            yaxis=dict(backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            zaxis=dict(backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
        ),
    )
    return fig


def _encode_contour_png_data_uri(ZZ: np.ndarray) -> str:
    """Mengubah matriks Log-Likelihood ZZ menjadi gambar PNG base64 dengan garis kontur halus."""
    # Interpolasi bilinear agar peta kontur terlihat sangat halus (170x170 piksel)
    h_src, w_src = ZZ.shape
    h_out, w_out = 170, 170
    yi = np.linspace(0, h_src - 1, h_out)
    xi = np.linspace(0, w_src - 1, w_out)
    y0 = np.floor(yi).astype(int)
    x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, h_src - 1)
    x1 = np.minimum(x0 + 1, w_src - 1)
    wy = (yi - y0)[:, None]
    wx = (xi - x0)[None, :]
    z_fine = (
        ZZ[np.ix_(y0, x0)] * (1 - wy) * (1 - wx)
        + ZZ[np.ix_(y0, x1)] * (1 - wy) * wx
        + ZZ[np.ix_(y1, x0)] * wy * (1 - wx)
        + ZZ[np.ix_(y1, x1)] * wy * wx
    )

    z_min, z_max = float(np.min(z_fine)), float(np.max(z_fine))
    t = np.clip((z_fine - z_min) / max(z_max - z_min, 1e-9), 0.0, 1.0)
    # Balik sumbu y karena gambar PNG dimulai dari baris paling atas
    t = t[::-1, :]

    # Palet SOFT_CONTOUR_SCALE: #EEF2FF -> #A29BFE -> #6C5CE7 -> #FF7675 -> #FF9F43
    stops = np.array([0.00, 0.25, 0.55, 0.80, 1.00])
    rgb_stops = np.array([
        [238, 242, 255],
        [162, 155, 254],
        [108, 92, 231],
        [255, 118, 117],
        [255, 159, 67],
    ], dtype=float)
    r = np.interp(t, stops, rgb_stops[:, 0])
    g = np.interp(t, stops, rgb_stops[:, 1])
    b = np.interp(t, stops, rgb_stops[:, 2])

    # Tambahkan garis isoline halus setiap 1/12 rentang nilai agar pola kontur terbaca jelas
    levels = np.floor(t * 14.0)
    is_edge = np.zeros_like(t, dtype=bool)
    is_edge[:-1, :] |= (levels[:-1, :] != levels[1:, :])
    is_edge[:, :-1] |= (levels[:, :-1] != levels[:, 1:])
    r = np.where(is_edge, r * 0.82 + 255.0 * 0.18, r)
    g = np.where(is_edge, g * 0.82 + 255.0 * 0.18, g)
    b = np.where(is_edge, b * 0.82 + 255.0 * 0.18, b)

    rgba = np.empty((h_out, w_out, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 225

    raw = b"".join(b"\x00" + rgba[row].tobytes() for row in range(h_out))

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w_out, h_out, 8, 6, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(raw, 6)) + png_chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def build_animated_contour_chart(bundle: Dict[str, object], idx_x: int, idx_y: int) -> go.Figure:
    """Membuat animasi bergerak ▶ Play/Pause titik SA vs kawanan populasi GA di peta kontur."""
    x_data: np.ndarray = bundle["x_data"]
    ref_vec: np.ndarray = bundle["ref_vec"]
    true_om: Optional[np.ndarray] = bundle["true_om"]
    sa_frames = bundle["results"]["SA"].history_frames
    ga_frames = bundle["results"]["GA_Adaptive"].history_frames

    xs, ys, ZZ, _ = _compute_surface_grid(x_data, ref_vec, bundle["bounds"], idx_x, idx_y, n_grid=34)
    contour_uri = _encode_contour_png_data_uri(ZZ)
    n_f = max(len(sa_frames), len(ga_frames), 1)

    sa_aligned = [align_to_reference(fr["curr"], ref_vec) for fr in sa_frames]
    ga_pop_aligned = [[align_to_reference(ind, ref_vec) for ind in fr["pop"]] for fr in ga_frames]
    ga_best_aligned = [align_to_reference(fr["best"], ref_vec) for fr in ga_frames]

    def get_frame_vecs(k: int):
        is_a = min(k, len(sa_aligned) - 1)
        ig_a = min(k, len(ga_pop_aligned) - 1)
        trail = sa_aligned[: is_a + 1]
        tx = [float(np.clip(v[idx_x], xs[0], xs[-1])) for v in trail]
        ty = [float(np.clip(v[idx_y], ys[0], ys[-1])) for v in trail]
        sx, sy = tx[-1], ty[-1]
        pop_k = ga_pop_aligned[ig_a]
        px = [float(np.clip(v[idx_x], xs[0], xs[-1])) for v in pop_k]
        py = [float(np.clip(v[idx_y], ys[0], ys[-1])) for v in pop_k]
        gbx = float(np.clip(ga_best_aligned[ig_a][idx_x], xs[0], xs[-1]))
        gby = float(np.clip(ga_best_aligned[ig_a][idx_y], ys[0], ys[-1]))
        ev_sa = sa_frames[is_a]["eval"]
        gen_ga = ga_frames[ig_a]["gen"]
        return tx, ty, sx, sy, px, py, gbx, gby, ev_sa, gen_ga

    tx0, ty0, sx0, sy0, px0, py0, gbx0, gby0, ev0, gen0 = get_frame_vecs(0)

    data_traces = []
    dyn_start = 0
    if true_om is not None:
        data_traces.append(
            go.Scatter(
                x=[float(np.clip(true_om[idx_x], xs[0], xs[-1]))],
                y=[float(np.clip(true_om[idx_y], ys[0], ys[-1]))],
                mode="markers",
                name="Target Sejati",
                marker=dict(symbol="star", size=16, color="#FF4757", line=dict(color="#FFFFFF", width=1.6)),
            )
        )
        dyn_start = 1

    data_traces.extend([
        go.Scatter(x=tx0, y=ty0, mode="lines", name="Jejak SA", line=dict(color="#0284C7", width=2.4, dash="dot")),
        go.Scatter(x=[sx0], y=[sy0], mode="markers", name="Titik SA", marker=dict(symbol="triangle-up", size=14, color="#FF9F43", line=dict(color="#1E293B", width=1.5))),
        go.Scatter(x=px0, y=py0, mode="markers", name="Populasi GA", marker=dict(symbol="circle", size=8, color="#6C5CE7", opacity=0.90, line=dict(color="#FFFFFF", width=1.0))),
        go.Scatter(x=[gbx0], y=[gby0], mode="markers", name="Best GA", marker=dict(symbol="diamond", size=13, color="#00B894", line=dict(color="#FFFFFF", width=1.5))),
    ])

    frames = []
    slider_steps = []
    for k in range(n_f):
        tx, ty, sx, sy, px, py, gbx, gby, ev_sa, gen_ga = get_frame_vecs(k)
        fname = f"f{k}"
        frames.append(
            go.Frame(
                name=fname,
                traces=[dyn_start, dyn_start + 1, dyn_start + 2, dyn_start + 3],
                data=[
                    go.Scatter(x=tx, y=ty),
                    go.Scatter(x=[sx], y=[sy]),
                    go.Scatter(x=px, y=py),
                    go.Scatter(x=[gbx], y=[gby]),
                ],
                layout=go.Layout(title_text=f"Pergerakan SA vs GA • Langkah {k + 1}/{n_f} (SA Eval={ev_sa} | GA Gen={gen_ga})"),
            )
        )
        slider_steps.append({
            "method": "animate",
            "label": str(k + 1),
            "args": [[fname], {"frame": {"duration": 260, "redraw": True}, "mode": "immediate"}],
        })

    fig = go.Figure(data=data_traces, frames=frames)
    # Sematkan peta kontur sebagai background layout image agar tidak pernah hilang saat animasi Play berjalan
    fig.add_layout_image(
        dict(
            source=contour_uri,
            xref="x",
            yref="y",
            x=float(xs[0]),
            y=float(ys[-1]),
            sizex=float(xs[-1] - xs[0]),
            sizey=float(ys[-1] - ys[0]),
            sizing="stretch",
            opacity=0.90,
            layer="below",
        )
    )
    fig.update_layout(
        height=470,
        title=dict(text=f"Pergerakan SA vs GA • Langkah 1/{n_f} (SA Eval={ev0} | GA Gen={gen0})", x=0.5, y=0.97, yanchor="top", font=dict(size=13, color="#1E293B")),
        margin=dict(l=60, r=20, t=50, b=145),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=10.5)),
        xaxis=dict(title=dict(text=PARAM_LABELS_PRETTY[PARAM_NAMES[idx_x]], standoff=6), range=[xs[0], xs[-1]], automargin=True, showgrid=False),
        yaxis=dict(title=dict(text=PARAM_LABELS_PRETTY[PARAM_NAMES[idx_y]], standoff=8), range=[ys[0], ys[-1]], automargin=True, showgrid=False),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "x": 0.0,
            "y": -0.35,
            "xanchor": "left",
            "yanchor": "top",
            "direction": "left",
            "buttons": [
                {"label": "▶ Play", "method": "animate", "args": [None, {"frame": {"duration": 300, "redraw": True}, "fromcurrent": True}]},
                {"label": "⏸ Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
            ],
        }],
        sliders=[{
            "active": 0,
            "x": 0.28,
            "len": 0.72,
            "y": -0.33,
            "pad": {"t": 4},
            "currentvalue": {"prefix": "Tahap: ", "visible": True, "font": {"size": 11}},
            "steps": slider_steps,
        }],
    )
    return fig


def build_animated_pdf_chart(bundle: Dict[str, object]) -> go.Figure:
    """Membuat animasi perubahan bentuk kurva PDF SA & GA menempel ke histogram data."""
    x_data: np.ndarray = bundle["x_data"]
    true_om: Optional[np.ndarray] = bundle["true_om"]
    ref_vec: np.ndarray = bundle["ref_vec"]
    sa_frames = bundle["results"]["SA"].history_frames
    ga_frames = bundle["results"]["GA_Adaptive"].history_frames
    n_f = max(len(sa_frames), len(ga_frames), 1)

    x_grid = np.linspace(max(1e-3, float(np.min(x_data)) * 0.45), max(float(np.max(x_data)) * 1.06, 1.5), 220)
    hist_vals, hist_edges = np.histogram(x_data, bins=22, density=True)
    y_max_ref = max(float(np.max(hist_vals)), float(np.max(mixture_weibull_pdf(x_grid, ref_vec)))) * 1.28

    # Gambar histogram sebagai kurva tangga (step area) berbasis Scatter agar tetap tampil di semua frame animasi
    hist_x = np.concatenate([[hist_edges[0]], np.repeat(hist_edges, 2)[1:-1], [hist_edges[-1]]])
    hist_y = np.concatenate([[0.0], np.repeat(hist_vals, 2), [0.0]])

    sa_bests = [fr["best"] for fr in sa_frames]
    ga_bests = [fr["best"] for fr in ga_frames]

    data_traces = [
        go.Scatter(
            x=hist_x,
            y=hist_y,
            mode="lines",
            name="Histogram Data",
            line=dict(color="rgba(108, 92, 231, 0.42)", width=1.2),
            fill="tozeroy",
            fillcolor="rgba(162, 155, 254, 0.28)",
        )
    ]
    dyn_start = 1
    if true_om is not None:
        data_traces.append(
            go.Scatter(
                x=x_grid,
                y=mixture_weibull_pdf(x_grid, true_om),
                mode="lines",
                name="PDF Sejati",
                line=dict(color="#1E293B", width=2.2, dash="dash"),
            )
        )
        dyn_start = 2

    y_sa0 = mixture_weibull_pdf(x_grid, sa_bests[0])
    y_ga0 = mixture_weibull_pdf(x_grid, ga_bests[0])
    data_traces.extend([
        go.Scatter(x=x_grid, y=y_sa0, mode="lines", name="Kurva SA", line=dict(color="#FF9F43", width=2.8)),
        go.Scatter(x=x_grid, y=y_ga0, mode="lines", name="Kurva GA Adaptive", line=dict(color="#6C5CE7", width=3.0), fill="tozeroy", fillcolor="rgba(108, 92, 231, 0.14)"),
    ])

    frames = []
    slider_steps = []
    for k in range(n_f):
        is_idx = min(k, len(sa_bests) - 1)
        ig_idx = min(k, len(ga_bests) - 1)
        y_sak = mixture_weibull_pdf(x_grid, sa_bests[is_idx])
        y_gak = mixture_weibull_pdf(x_grid, ga_bests[ig_idx])
        ll_sa = float(sa_frames[is_idx]["best_ll"])
        ll_ga = float(ga_frames[ig_idx]["best_ll"])
        fname = f"p{k}"
        frames.append(
            go.Frame(
                name=fname,
                traces=[dyn_start, dyn_start + 1],
                data=[go.Scatter(x=x_grid, y=y_sak), go.Scatter(x=x_grid, y=y_gak)],
                layout=go.Layout(title_text=f"Tahap {k + 1}/{n_f} • LL SA={ll_sa:.1f} | LL GA={ll_ga:.1f}"),
            )
        )
        slider_steps.append({
            "method": "animate",
            "label": str(k + 1),
            "args": [[fname], {"frame": {"duration": 260, "redraw": True}, "mode": "immediate"}],
        })

    fig = go.Figure(data=data_traces, frames=frames)
    fig.update_layout(
        height=470,
        title=dict(text=f"Evolusi Kurva PDF • Tahap 1/{n_f} (LL SA={float(sa_frames[0]['best_ll']):.1f} | LL GA={float(ga_frames[0]['best_ll']):.1f})", x=0.5, y=0.97, yanchor="top", font=dict(size=13, color="#1E293B")),
        margin=dict(l=60, r=20, t=50, b=145),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=10.5)),
        xaxis=dict(title=dict(text="Nilai Pengamatan (x)", standoff=6), automargin=True, showgrid=True, gridcolor="#EEF2F8"),
        yaxis=dict(title=dict(text="Kepadatan Peluang f(x)", standoff=8), automargin=True, range=[0.0, y_max_ref], showgrid=True, gridcolor="#EEF2F8"),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "x": 0.0,
            "y": -0.35,
            "xanchor": "left",
            "yanchor": "top",
            "direction": "left",
            "buttons": [
                {"label": "▶ Play", "method": "animate", "args": [None, {"frame": {"duration": 300, "redraw": True}, "fromcurrent": True}]},
                {"label": "⏸ Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
            ],
        }],
        sliders=[{
            "active": 0,
            "x": 0.28,
            "len": 0.72,
            "y": -0.33,
            "pad": {"t": 4},
            "currentvalue": {"prefix": "Tahap: ", "visible": True, "font": {"size": 11}},
            "steps": slider_steps,
        }],
    )
    return fig


def build_adaptive_space_chart(bundle: Dict[str, object]) -> go.Figure:
    """Visualisasi batang horizontal penyempitan ruang pencarian oleh EM-Adaptive Bootstrap."""
    lb_fix, ub_fix = bundle["bounds"]
    lb_ad, ub_ad = bundle["adapt_bounds"]
    true_om: Optional[np.ndarray] = bundle["true_om"]
    span = np.maximum(ub_fix - lb_fix, 1e-12)

    low_pct = 100.0 * (lb_ad - lb_fix) / span
    width_pct = 100.0 * (ub_ad - lb_ad) / span
    y_lbls = [PARAM_LABELS_PRETTY[p] for p in PARAM_NAMES]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=y_lbls,
            x=[100.0] * 5,
            orientation="h",
            name="Ruang Fixed Bounds (0–100%)",
            marker=dict(color="#E2E8F0", line=dict(color="#CBD5E1", width=1)),
        )
    )
    fig.add_trace(
        go.Bar(
            y=y_lbls,
            x=width_pct,
            base=low_pct,
            orientation="h",
            name="Ruang EM-Adaptive (95% Bootstrap)",
            marker=dict(color="#6C5CE7"),
            text=[f"Sempit {s:.1f}%" for s in bundle["shrink_pcts"]],
            textposition="inside",
            textfont=dict(color="#FFFFFF", size=11),
        )
    )
    if true_om is not None:
        true_pct = 100.0 * (true_om - lb_fix) / span
        fig.add_trace(
            go.Scatter(
                x=true_pct,
                y=y_lbls,
                mode="markers",
                name="Parameter Sejati",
                marker=dict(symbol="star", size=15, color="#FF4757", line=dict(color="#FFFFFF", width=1.4)),
            )
        )

    fig.update_layout(
        barmode="overlay",
        height=355,
        margin=dict(l=85, r=18, t=54, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="center", x=0.5, font=dict(size=10)),
        xaxis=dict(title=dict(text="Posisi Relatif vs Fixed Bounds (%)", standoff=8), range=[-3, 104], automargin=True, showgrid=True, gridcolor="#EEF2F8"),
        yaxis=dict(autorange="reversed", automargin=True),
    )
    return fig


def build_convergence_cooling_chart(bundle: Dict[str, object]) -> go.Figure:
    """Kurva perbandingan konvergensi Log-Likelihood GA vs SA beserta penurunan suhu T."""
    r_sa: OptimizationResult = bundle["results"]["SA"]
    r_gaf: OptimizationResult = bundle["results"]["GA_Fixed"]
    r_gaa: OptimizationResult = bundle["results"]["GA_Adaptive"]
    r_em: OptimizationResult = bundle["results"]["EM"]
    sa_cfg: Dict[str, float] = bundle["sa_cfg"]

    T0_val = float(sa_cfg["T0"])
    alpha_val = float(sa_cfg["cooling_rate"])
    steps_val = int(sa_cfg["steps_per_temp"])

    evals_sa = np.asarray(r_sa.history_evals, dtype=float)
    temps = np.array([T0_val if ev <= 1 else T0_val * (alpha_val ** int((ev - 2) // steps_val)) for ev in evals_sa])

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=r_gaa.history_evals, y=r_gaa.history_best_ll, name="GA EM-Adaptive", line=dict(color="#6C5CE7", width=2.8)), secondary_y=False)
    fig.add_trace(go.Scatter(x=r_gaf.history_evals, y=r_gaf.history_best_ll, name="GA Fixed Bounds", line=dict(color="#A29BFE", width=2.2, dash="dash")), secondary_y=False)
    fig.add_trace(go.Scatter(x=evals_sa, y=r_sa.history_best_ll, name="SA Best Log-Lik", line=dict(color="#00B894", width=2.4)), secondary_y=False)
    fig.add_hline(y=r_em.log_lik, line_dash="dot", line_color="#64748B", annotation_text=f"Baseline EM ({r_em.log_lik:.1f})")
    fig.add_trace(go.Scatter(x=evals_sa, y=temps, name="Suhu Pendinginan SA (T)", line=dict(color="#FF9F43", width=1.8, dash="dot")), secondary_y=True)

    y_top = max(r_gaa.log_lik, r_sa.log_lik, r_em.log_lik) + 8.0
    fig.update_yaxes(title_text="Best Log-Likelihood", title_standoff=8, automargin=True, range=[r_em.log_lik - 140.0, y_top], secondary_y=False, showgrid=True, gridcolor="#EEF2F8")
    fig.update_yaxes(title_text="Suhu Annealing T", title_standoff=8, automargin=True, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Evaluasi Fungsi Objektif", title_standoff=8, automargin=True, showgrid=True, gridcolor="#EEF2F8")
    fig.update_layout(
        height=355,
        margin=dict(l=62, r=55, t=58, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="center", x=0.5, font=dict(size=9.8)),
    )
    return fig


# ==============================================================================
# BAGIAN 7: MUAT DATA EKSPERIMEN BAB IV & ANTARMUKA STREAMLIT UTAMA
# ==============================================================================

_EMBEDDED_EXPERIMENT_CSVS_B64: Dict[str, str] = {
    "exp1_sum": (
        "eNpdml2vbUltRd+R+p/c3lr1XfXYoSEPgTxAlFeERAu1UCBKEMrPzxh27XOO6K/b99y913LZ09PTdv3+Lz/99Y//8/Pf"
        "vv31229/+vvf/vTTtx9/9etvP/zjz3/4zd/+/Juf/xL/+8OP8csv//O38eu//T5++V2NX/7j5//66Q//+90vfvjWnm//"
        "/rtv4zVO262sWtqsu9Zv39fzGm31s+Ze/KA/9dvzqme20lYpe57VxtP52cOn5th9tzWftdcz/eE+p7en91lHXXUffnb2"
        "aGPMuZ5e19nb57Xz9LYe/xp9rWvRr36LRX32Zz78h//yLxat11m785A5njl3vL0+s/V6nnYOBtQwqC5sPOsppZa6Rtoz"
        "+pirrt5XX6f3sOf0stYuT+OPS+NHhf+Z+5TBG3vju9eg3//wrZzX5k+eWTuvORX7v6/7NfYez97r1KeecNGqtc6zH/x2"
        "dj/hodPm6mWstgeme/Ln4ISncDDcx3dGGIQLatu9nzLHieP1ckbf9fBX4znXnn/94Q+//vn/fvrTN6K0eO7ztNorppUe"
        "Vh39Tyg7lj1VB/DlUTvn6ocPY5A29MabGo7vg0A9b7vOmQ9+LrsT0LCrEsxSZqkBBh/Hbxqo6Bq2yvy064c//fG///7z"
        "P376tl7rlOOjcXfdq0QE8cgsc3n0eWY4zADjhdOB2uRZEcLZ9qlzlFp3ewJ7jwDDZ7wQ9z8rIXXC1UevnuahBqF8xipC"
        "qtfRtWwEyMtrdt76BIbr09e373t/YVvv/EasBCZbnyBiPKNyROIV9uC1NQYI3hWkDL3yAB2Q357C2Ra5EvaQKhO/Ee5E"
        "1HMANmmD1RhY57r2AHHswexWB8cfgpPY9fYCC2eQXvOp4zkjswSjat+YWrAoIPVswoj/dy3T3PGHfAtjQBHeJGKBKZD6"
        "DH7ovycwxUOxhJBi0tptlmsSIK8vXtUIM28+z1kjXARC6iYZN49MGsDtHJQEI4PKuhg3DiRU5UCnh5GLxxD51kYTCRGx"
        "QwQWvjsdCBx/hMeeNfkQESv+2bXnE+TtdUYh8clrzgaUMWu+xiCcVdzvUYMMjP0C03sOHhiB0498AYsfg7kjyUlzkIRx"
        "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"
    ),
    "exp1_full": (
        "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"
        "iKdKn8jw9F+wXtZAFEvHZv9Acv4/+BSthQ=="
    ),
    "exp2": (
        "eNpdlEtvIwUQhO8r7T+ZjPr9OAaFRaCFA+EeRYqVtbLYEmQRP5/qcbzBdi7xY6q7v66u+5fd4fGv/XE5LD8f9q/7x68P"
        "98ev3173x8Py6+71+LRb7n78tNz+8/zw+fj8ef+y3N+d/5sP/9j/uXv4++OHHxYmWu52L4+vy2+/L7yKaIUzi4pqiy43"
        "zL0KU1eWegaTLL6GJYc2B6kkPqGV1YXUIYdXWMWl+P3tIiuEhYRbs5ldfMQLT3JJC2t3aiy2Oid3sEWoFTvExSglel7l"
        "88Wl+E+3D5/2/+6eUEKro4mbHGJueSqBpzECCXrltCkhhFpVqVWuqKBETNpkKMHtfS5wv3t6PDwPG8mVvcPxy6BIE0ib"
        "4jOrTMfnZZmQtnASQhNk4g1pEyvSlOk+MOaVNMgosDuRFxroqHPTLVIENjlDTdMDgUEqMQwP9HmbBVp4YZIr5e9YeG1W"
        "GfiFIun1Rl6IddAoCoCzrZBT/IE+lZcNF02ACkJ7AER8LvHL47cvQ0Vj9VC1IKkKG7rAglUbXlhkOOxkmLAj1ciBMEG5"
        "Zqse4hbYLXRR9kJ6o+KR7bAdpYW5yptfMDvMiA0k07bMojaDOeEbuHC4pFJhitkmELJdaP/PLjaGLeEab+cbFo1mCkXr"
        "3Sd9dMecKmwcNVQwi0F3vO4t/vHD3fUhGZjKTEgQgsJyEwzbaUeAgAUK+hJrZIp7CsjAGjyHlHhbtXkdd+RX4tshwXGV"
        "sC/4NC4qNnFsEZrJhr5ZDeLKOBe4GgsK2GjA4CTwSE7jUJC8FP9OhtY2aFjBXuSY/NS/VGMW1A0GpKnQpOwlWCMG2fwC"
        "r2LMIa8GaOcC74eEPMmkxNc4SiCFPW5a1wTiKCtVxZEuc1qIhfaYiy5c0ziGsKhJDrQvWVfaQMO8EjaD+tJwdtkJjQMM"
        "IibaJHC4wA5PmE7oTJHYAsAIpXwaNxjPrsTfj8nBlebi8SMOeBolEDxoFFAysHiazeJqYMIW5IviIqYEwgx+sSmBvNA4"
        "lzgfUwBMIzrQJsLXGoaPxibIHBsDfIy0QU9cUyNWciISykhnB88tIWGt8Avl4UJrFvIIgQrHIR+3nhNXbknGEkgPKHOi"
        "PTxn2DGMtO0TqFKyT+klF8LvTGxtrBR3qGLtuqmD9jxTADFaQ4TAHAx8wjF9y8YGr9x+STkb/Q9Hq3+l"
    ),
    "exp3_sa": (
        "eNqVlMtqG1EQRPeB/Mlk6PdjaYizMiEQ740IwojIcbCNvz9170jOwtpYIBju40x1VfdcHe8fnw4vD7vlx+5p97B/2T8t"
        "3w/H3WH5ev1tuXq9v7t5vL85/J6P16+74/N8uj087O+eP3/6ebXc0kKrL7qmWGVLuWhrqS5fmH0VZ+50YWJtW5iU13FD"
        "sNJqat1NHiFnmGBbVxzDJetQSVybKCrCORMlLZaFOWXViap24+qJKrYzyieKWSQ5tL2JrU6sJDFVYkitXFhaIHXA3FMp"
        "hPDDlTOKN5ZTWXGjJDxV5xmG45WRmSqo0c41ZnkyjxJb9U2W0WQJOQQMC0xb3lBYQuXC3o4aLWmtgaowDZZpV8OHCfv1"
        "+Hg8/Lm/e9q97JdxUFbsUYtnO1IQPZXrgwtdHc5ki/UmkBqB6SiGWEg9L1JrM5Hxr7YSttioDC0oIDK4bCnfoFxKGbVJ"
        "zY66BG35eDIoP0vxSkLrFPtFbozm6R4ZEHrCok/Ylgg0HFPBFxgbuZJvzqZABDwgh/d2EduwVgZPwmAUJJ670qJMwRa0"
        "ZgAM01fb9AoXRw6whdsW2fPL/u/d86/dcWBJl1jhJ84VcojUnnJzde4xHg670SHDhdh6PbHTyaM9iV0vMGdc0OpwC31p"
        "hnxPHhhmk6LUKsoHlNYcUpFANc0BavWS91T2D+cFU9JCafRBVOZ7qEwoRgcSMTrF/z8bnMRchSUyNDFL9FZ/oB6EMNPq"
        "oAum2oB2dLubYgIRz4TCaXyi0D+YLQzwMNXjFFXHBM+oaLj6D1OuIns="
    ),
    "exp3_ga": (
        "eNqVlM1qG0EQhO8Gv8lmmf7vPhpi52JCDrkLkQizxIqMpJiQp0/NSkoUIgQeEKyWmW+rq6vn7vlps5326+Xwabldrlf7"
        "1Xb4OD0vp+H9/cNw9/q0eNw8PU7f5sf71+Xzbn76PK1Xi93tzYe7xcP0c/V1eNm8LHbTr9VAbWyDjFTpHCas4s1oeEdk"
        "I4Vmtkz3iOYDWeub26hmUk1aYYmG20WwYS+PTtkiOKhVKyY5kLmCxbU0+/GBNG0MA1oIX3cnBTq9LpL5IBlnvIl5tYAw"
        "jQNZjQ0vWCxNqZN11ixE6aLesIRE9BJZOplGQVWaXJ6A8SzZR2hvIgleI0j9Y4a0cJLyrlgDhV0CW9+rIwnsKGcKnPEC"
        "GLUYa7UGsfAz9C+Y8YqpZXeZguiM+2W72e02r6vtYrvcr7DX4LRyMczTkiDQ7dRDFB0eaGNanMvWJA3Ff3jnLNfw3vno"
        "jDKQ1Ss+2U0FL4vZg+Er7LY62q2tzGY8Ou3X6PnW/ImzF1LSe1mcV50pwJERAwDts8hGfqS74WwVouIEZ9Rt7BFEIxy6"
        "vfse4nGVnjAmqXc1quA6zh6d4dazLcyBzGQPIh3wzolZaAfxxmf49Y/9cj9tvp/ojQZDsdEsEEX4b8gH4DmWlpdCeGtp"
        "ed7VcmsZs3b71/f/6L2pocpc+GFaEE4/ZN0wnhgikFLlDK+FQYY5vauQcQVOb75TCDEJmY3pFVxTzoBjEsUT0TWU7CfT"
        "BYuLYBYLQbhEzqZLzqbPwoVNrsDFOp3MHPkwXF6Idx7o8BVTy2WeEUgM/D3m0TAH83WYPU+3N78BoQVehw=="
    ),
}

@st.cache_data(show_spinner=False)
def load_experiment_csvs() -> Dict[str, Optional[pd.DataFrame]]:
    """Memuat tabel eksperimen Bab IV dari disk atau fallback tertanam di app.py."""
    files = {
        "exp1_sum": "exp1_ringkasan_def_waktu.csv",
        "exp1_full": "exp1_perbandingan_lengkap.csv",
        "exp2": "exp2_pengaruh_initial_solution.csv",
        "exp3_sa": "exp3_sensitivitas_sa.csv",
        "exp3_ga": "exp3_sensitivitas_ga.csv",
    }
    out: Dict[str, Optional[pd.DataFrame]] = {}
    for k, fname in files.items():
        path_exp = os.path.join(EXP_DIR, fname)
        path_base = os.path.join(BASE_DIR, fname)
        if os.path.exists(path_exp):
            out[k] = pd.read_csv(path_exp)
        elif os.path.exists(path_base):
            out[k] = pd.read_csv(path_base)
        elif k in _EMBEDDED_EXPERIMENT_CSVS_B64:
            raw_bytes = zlib.decompress(base64.b64decode(_EMBEDDED_EXPERIMENT_CSVS_B64[k]))
            out[k] = pd.read_csv(io.BytesIO(raw_bytes))
        else:
            out[k] = None
    return out


def render_sidebar() -> Tuple[np.ndarray, Optional[np.ndarray], str, str, int, Dict[str, float], Dict[str, object], int, bool]:
    """Membangun Sidebar Gradasi Ungu-Indigo beserta seluruh kontrol parameter."""
    st.sidebar.markdown(
        """
<div style="display:flex;align-items:center;gap:10px;padding:4px 2px 12px 2px;">
  <div style="width:40px;height:40px;border-radius:12px;background:rgba(255,255,255,0.22);display:flex;align-items:center;justify-content:center;font-size:1.3rem;">☁️</div>
  <div>
    <div style="font-size:1.05rem;font-weight:800;line-height:1.15;color:#FFFFFF;">Mixture Weibull</div>
    <div style="font-size:0.74rem;opacity:0.88;color:#EFEAFF;">SA &amp; GA MLE Studio</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("##### 1. Sumber Data Pengamatan")
    data_mode = st.sidebar.selectbox(
        "Sumber Data",
        ["Skenario Paper (A–D)", "Parameter Kustom", "Upload Data CSV"],
        index=0,
    )

    true_om: Optional[np.ndarray] = None
    data_label = ""
    seed = 42

    if data_mode == "Skenario Paper (A–D)":
        sk = st.sidebar.selectbox(
            "Pilih Skenario (Tabel 2 Kılıç dkk., 2021)",
            ["A", "B", "C", "D"],
            index=1,
            format_func=lambda k: str(SCENARIOS[k]["label"]),
        )
        n_samp = st.sidebar.slider("Ukuran Sampel (n)", min_value=30, max_value=1000, value=300, step=10)
        seed = int(st.sidebar.number_input("Random Seed", min_value=1, max_value=99999, value=42, step=1))
        true_om = SCENARIOS[sk]["params"]
        x_data = generate_mixture_weibull(n_samp, true_om, seed=seed)
        data_label = f"Simulasi Skenario {sk} (n={n_samp})"

    elif data_mode == "Parameter Kustom":
        p_c = st.sidebar.slider("Proporsi Campuran (p)", 0.10, 0.90, 0.50, 0.05)
        c1, c2 = st.sidebar.columns(2)
        k1_c = c1.number_input("Shape k₁", min_value=0.4, max_value=15.0, value=6.0, step=0.5)
        c1_c = c2.number_input("Scale c₁", min_value=0.2, max_value=8.0, value=3.0, step=0.2)
        k2_c = c1.number_input("Shape k₂", min_value=0.4, max_value=15.0, value=2.0, step=0.5)
        c2_c = c2.number_input("Scale c₂", min_value=0.2, max_value=8.0, value=1.0, step=0.2)
        n_samp = st.sidebar.slider("Ukuran Sampel (n)", 30, 1000, 300, 10)
        seed = int(st.sidebar.number_input("Random Seed", 1, 99999, 42, 1))
        true_om = np.array([p_c, k1_c, c1_c, k2_c, c2_c], dtype=float)
        x_data = generate_mixture_weibull(n_samp, true_om, seed=seed)
        data_label = f"Simulasi Kustom (n={n_samp})"

    else:
        up = st.sidebar.file_uploader("Unggah berkas CSV (data bernilai positif > 0)", type=["csv"])
        if up is not None:
            df_up = pd.read_csv(up)
            num_cols = df_up.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                st.sidebar.warning("Tidak ada kolom numerik; menggunakan Skenario B bawaan.")
                true_om = SCENARIOS["B"]["params"]
                x_data = generate_mixture_weibull(300, true_om, seed=42)
                data_label = "Fallback Skenario B (n=300)"
            else:
                col_pick = st.sidebar.selectbox("Pilih Kolom Data", num_cols, index=0)
                vals = pd.to_numeric(df_up[col_pick], errors="coerce").dropna().to_numpy(dtype=float)
                vals = vals[vals > 0.0]
                if len(vals) < 10:
                    st.sidebar.warning("Data positif < 10 baris; menggunakan Skenario B bawaan.")
                    true_om = SCENARIOS["B"]["params"]
                    x_data = generate_mixture_weibull(300, true_om, seed=42)
                    data_label = "Fallback Skenario B (n=300)"
                else:
                    x_data = vals
                    data_label = f"Upload CSV: {up.name} (n={len(x_data)})"
        else:
            st.sidebar.info("Menampilkan contoh bawaan Skenario B sambil menunggu file CSV.")
            true_om = SCENARIOS["B"]["params"]
            x_data = generate_mixture_weibull(300, true_om, seed=42)
            data_label = "Contoh CSV (Skenario B, n=300)"
        seed = int(st.sidebar.number_input("Seed Algoritma", 1, 99999, 42, 1))

    st.sidebar.markdown("---")
    st.sidebar.markdown("##### 2. Inisialisasi & Stopping Criteria")
    init_mode = st.sidebar.selectbox(
        "Mode Initial Solution",
        ["quantile", "random", "near", "medium", "far"],
        index=0,
    )
    max_evals = st.sidebar.slider("Maksimum Evaluasi Fungsi", 400, 3500, 1500, 100)

    with st.sidebar.expander("Parameter Simulated Annealing (SA)", expanded=False):
        t0_val = st.slider("Suhu Awal (T₀)", 0.5, 40.0, 5.0, 0.5)
        alpha_val = st.slider("Laju Pendinginan (α)", 0.75, 0.99, 0.92, 0.01)
        steps_val = st.slider("Iterasi per Tingkat Suhu", 5, 30, 10, 1)
        step_scale_val = st.slider("Skala Perturbasi (σ)", 0.03, 0.45, 0.15, 0.01)

    with st.sidebar.expander("Parameter Genetic Algorithm (GA)", expanded=False):
        pop_val = st.slider("Ukuran Populasi (N_pop)", 10, 50, 20, 2)
        pc_val = st.slider("Laju Crossover (P_c)", 0.40, 0.99, 0.80, 0.05)
        pm_val = st.slider("Laju Mutasi (P_m)", 0.01, 0.40, 0.10, 0.01)
        sel_val = st.selectbox("Metode Seleksi", ["roulette", "tournament"], index=0)
        b_boot = st.slider("Bootstrap EM Adaptif (B)", 20, 80, 50, 5)

    run_clicked = st.sidebar.button("🚀 Jalankan & Perbarui Grafik", type="primary", width="stretch")

    st.sidebar.markdown(
        f"""
<div class="profile-card">
  <div class="profile-avatar">RF</div>
  <div>
    <div style="font-size:0.88rem;font-weight:800;color:#FFFFFF;line-height:1.15;">{STUDENT_NAME}</div>
    <div style="font-size:0.75rem;color:#EFEAFF;">NRP {STUDENT_NRP}</div>
    <div style="font-size:0.68rem;color:#DDD6FE;">Statistika • KSI ITS</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    sa_cfg = {
        "T0": float(t0_val),
        "cooling_rate": float(alpha_val),
        "steps_per_temp": float(steps_val),
        "step_scale": float(step_scale_val),
    }
    ga_cfg = {
        "pop_size": int(pop_val),
        "crossover_rate": float(pc_val),
        "mutation_rate": float(pm_val),
        "selection_method": str(sel_val),
        "B_bootstrap": int(b_boot),
    }
    return x_data, true_om, data_label, init_mode, max_evals, sa_cfg, ga_cfg, seed, run_clicked


def render_overview_tab(bundle: Dict[str, object]) -> None:
    """Tab 1: Menyajikan tata letak dashboard bergaya Soft-UI (Kurva, Donut, Status, Tabel)."""
    gofs: Dict[str, Dict[str, float]] = bundle["gofs"]
    results: Dict[str, OptimizationResult] = bundle["results"]
    best_m: str = bundle["best_method"]
    best_gof = gofs[best_m]
    x_data: np.ndarray = bundle["x_data"]
    df_sum: pd.DataFrame = bundle["df_summary"]

    col_left, col_right = st.columns([2.05, 1.0], gap="medium")

    with col_left:
        with st.container(border=True):
            top_a, top_b = st.columns([1.05, 1.35])
            with top_a:
                st.markdown(
                    f"""
<div style="font-size:0.86rem;font-weight:700;color:#1E293B;">Ringkasan Kecocokan Model</div>
<div style="font-size:0.76rem;color:#64748B;margin-bottom:8px;">{bundle['data_label']}</div>
<div style="font-size:1.92rem;font-weight:800;color:#1E293B;line-height:1.1;">{best_gof['log_lik']:.2f}</div>
<div style="font-size:0.76rem;color:#64748B;margin-bottom:10px;">Log-Likelihood Tertinggi ({best_m})</div>
<span class="best-method-pill" style="display:inline-block;background:linear-gradient(135deg,#6C5CE7,#8E78FF);color:#FFF;padding:6px 14px;border-radius:999px;font-size:0.76rem;font-weight:700;box-shadow:0 5px 14px rgba(108,92,231,0.28);">
  ✨ Metode Terbaik: {best_m}
</span>
                    """,
                    unsafe_allow_html=True,
                )
            with top_b:
                curve_kind = st.radio(
                    "Pilih Jenis Kurva",
                    ["PDF & Komponen", "CDF Empiris vs Model", "Survival S(x)", "Hazard h(x)"],
                    horizontal=True,
                    index=0,
                )

            fig_main = build_main_curve_chart(bundle, curve_kind)
            st.plotly_chart(fig_main, width="stretch", theme=None, config={"displayModeBar": False})

            # Strip 4 mini badge metrik GOF di bagian bawah kartu
            st.markdown(
                f"""
<div class="mini-strip">
  <div class="mini-item">
    <div class="mini-dot" style="background:linear-gradient(135deg,#FF7675,#FB6E8E);">A²</div>
    <div><div class="mini-lbl">Anderson-Darling</div><div class="mini-val">{best_gof['AD']:.4f}</div></div>
  </div>
  <div class="mini-item">
    <div class="mini-dot" style="background:linear-gradient(135deg,#A29BFE,#6C5CE7);">W²</div>
    <div><div class="mini-lbl">Cramer-von Mises</div><div class="mini-val">{best_gof['CVM']:.4f}</div></div>
  </div>
  <div class="mini-item">
    <div class="mini-dot" style="background:linear-gradient(135deg,#54A0FF,#2E86DE);">ε</div>
    <div><div class="mini-lbl">RMSE CDF</div><div class="mini-val">{best_gof['RMSE_CDF']:.4f}</div></div>
  </div>
  <div class="mini-item">
    <div class="mini-dot" style="background:linear-gradient(135deg,#00CEC9,#00B894);">KS</div>
    <div><div class="mini-lbl">D_KS (p={best_gof['KS_pvalue']:.2f})</div><div class="mini-val">{best_gof['KS_stat']:.4f}</div></div>
  </div>
</div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        with st.container(border=True):
            st.markdown(
                "<div style='font-size:0.95rem;font-weight:800;color:#1E293B;margin-bottom:2px;'>Analytics &amp; Kualitas Suai</div>"
                "<div style='font-size:0.76rem;color:#64748B;'>Proporsi skor kebaikan suai antar metode</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_donut_analytics_chart(bundle), width="stretch", theme=None, config={"displayModeBar": False})

            avg_shrink = float(np.mean(bundle["shrink_pcts"]))
            st.markdown(
                f"""
<div style="margin-top:8px;padding:10px 14px;border-radius:14px;background:#F8FAFF;border:1px solid #EAEFF8;">
  <div style="font-size:0.75rem;color:#64748B;">Rata-rata Reduksi Ruang EM-Adaptive</div>
  <div style="font-size:1.15rem;font-weight:800;color:#6C5CE7;">{avg_shrink:.1f}% lebih sempit</div>
  <div style="font-size:0.72rem;color:#64748B;margin-top:2px;">Membantu GA langsung fokus di sekitar optimum global.</div>
</div>
                """,
                unsafe_allow_html=True,
            )

    # Baris Bawah: Kartu Status Konvergensi + Kartu Tabel Estimasi
    col_act, col_tbl = st.columns([1.05, 2.05], gap="medium")

    with col_act:
        with st.container(border=True):
            st.markdown(
                "<div style='font-size:0.95rem;font-weight:800;color:#1E293B;margin-bottom:6px;'>Status Konvergensi Metode</div>",
                unsafe_allow_html=True,
            )
            badge_colors = {
                "GA_Adaptive": "#6C5CE7",
                "GA_Fixed": "#A29BFE",
                "SA": "#FF9F43",
                "EM": "#00B894",
                "NR": "#FF7675",
            }
            badge_abbr = {"GA_Adaptive": "GA+", "GA_Fixed": "GA", "SA": "SA", "EM": "EM", "NR": "NR"}
            rows_html = []
            for m_key in ["GA_Adaptive", "GA_Fixed", "SA", "EM", "NR"]:
                r = results[m_key]
                rows_html.append(
                    f"<div class='act-row'>"
                    f"<div class='act-left'>"
                    f"<div class='act-badge' style='background:{badge_colors[m_key]};'>{badge_abbr[m_key]}</div>"
                    f"<div><div class='act-name'>{m_key}</div>"
                    f"<div class='act-desc'>{r.n_evals} evals • {r.stop_reason}</div></div>"
                    f"</div>"
                    f"<div class='act-time'>{r.elapsed_sec * 1000:.0f} ms</div>"
                    f"</div>"
                )
            st.markdown("".join(rows_html), unsafe_allow_html=True)

    with col_tbl:
        with st.container(border=True):
            st.markdown(
                "<div style='font-size:0.95rem;font-weight:800;color:#1E293B;margin-bottom:4px;'>Perbandingan Estimasi Parameter &amp; GOF</div>"
                "<div style='font-size:0.76rem;color:#64748B;margin-bottom:8px;'>Hasil estimasi 5 parameter ω = (p, k₁, c₁, k₂, c₂), Log-Likelihood, dan status performa</div>",
                unsafe_allow_html=True,
            )

            pill_cfg = {
                "True (Sejati)": ("Acuan", "#334155"),
                "GA_Adaptive": ("Unggul" if best_m == "GA_Adaptive" else "Adaptif", "#6C5CE7"),
                "GA_Fixed": ("Terbaik" if best_m == "GA_Fixed" else "Global", "#8E78FF"),
                "SA": ("Terbaik" if best_m == "SA" else "Stabil", "#FF9F43"),
                "EM": ("Terbaik" if best_m == "EM" else "Monoton", "#00B894"),
                "NR": ("Terbaik" if best_m == "NR" else "Klasik", "#FF7675"),
            }
            if best_m in pill_cfg:
                pill_cfg[best_m] = ("Terbaik", "#FF5E8E")

            trs = []
            for _, row in df_sum.iterrows():
                mname = str(row["Metode"])
                st_lbl, st_col = pill_cfg.get(mname, ("Selesai", "#64748B"))
                trs.append(
                    f"<tr>"
                    f"<td><b>{mname}</b></td>"
                    f"<td>{row['p']:.3f}</td>"
                    f"<td>{row['k1']:.3f}</td>"
                    f"<td>{row['c1']:.3f}</td>"
                    f"<td>{row['k2']:.3f}</td>"
                    f"<td>{row['c2']:.3f}</td>"
                    f"<td>{row['LogLik']:.2f}</td>"
                    f"<td>{row['AD']:.3f}</td>"
                    f"<td>{row['R2']:.4f}</td>"
                    f"<td>{row['Waktu']:.3f}s</td>"
                    f"<td><span class='pill-status' style='background:{st_col};'>{st_lbl}</span></td>"
                    f"</tr>"
                )
            table_html = (
                "<div class='soft-table-wrap'><table class='soft-table'>"
                "<thead><tr><th>Metode</th><th>p</th><th>k₁</th><th>c₁</th><th>k₂</th><th>c₂</th>"
                "<th>Log-Lik</th><th>AD</th><th>R²</th><th>Waktu</th><th>Status</th></tr></thead>"
                f"<tbody>{''.join(trs)}</tbody></table></div>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            dl_a, dl_b = st.columns(2)
            with dl_a:
                st.download_button(
                    "⬇️ Unduh Tabel Perbandingan (.csv)",
                    data=df_sum.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_estimasi_mixture_weibull.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl_b:
                df_raw_x = pd.DataFrame({"No": np.arange(1, len(x_data) + 1), "x": np.round(x_data, 6)})
                st.download_button(
                    "⬇️ Unduh Data Bangkitan (.csv)",
                    data=df_raw_x.to_csv(index=False).encode("utf-8"),
                    file_name="data_mixture_weibull.csv",
                    mime="text/csv",
                    width="stretch",
                )


def render_3d_animation_tab(bundle: Dict[str, object]) -> None:
    """Tab 2: Grafik 3D Interaktif, Animasi Bergerak ▶ Play/Pause, & Diagnostik Metaheuristik."""
    pair_options = {
        "Skala Komponen 1 vs Skala Komponen 2 (c₁ vs c₂)": (2, 4),
        "Bentuk Komponen 1 vs Skala Komponen 1 (k₁ vs c₁)": (1, 2),
        "Bentuk Komponen 2 vs Skala Komponen 2 (k₂ vs c₂)": (3, 4),
        "Proporsi Campuran vs Skala Komponen 1 (p vs c₁)": (0, 2),
    }

    with st.container(border=True):
        c_top1, c_top2 = st.columns([1.4, 1.1])
        with c_top1:
            st.markdown(
                "<div style='font-size:1.05rem;font-weight:800;color:#1E293B;'>Permukaan 3D Interaktif Log-Likelihood Surface</div>"
                "<div style='font-size:0.78rem;color:#64748B;'>Putar 360°, zoom, dan arahkan kursor untuk melihat puncak Log-Likelihood serta posisi solusi SA &amp; GA.</div>",
                unsafe_allow_html=True,
            )
        with c_top2:
            chosen_pair = st.selectbox("Pilih Pasangan Sumbu Parameter (3D & Kontur)", list(pair_options.keys()), index=0)
        idx_x, idx_y = pair_options[chosen_pair]
        st.plotly_chart(build_3d_surface_chart(bundle, idx_x, idx_y), width="stretch", theme=None)

    with st.container(border=True):
        st.markdown(
            "<div style='font-size:1.05rem;font-weight:800;color:#1E293B;'>Arena Animasi Bergerak SA vs GA (Tekan Tombol ▶ Play)</div>"
            "<div style='font-size:0.78rem;color:#64748B;margin-bottom:8px;'>Atas: pergerakan titik SA vs kawanan populasi GA di peta kontur. Bawah: perubahan bentuk kurva PDF menempel ke data.</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_animated_contour_chart(bundle, idx_x, idx_y), width="stretch", theme=None, config={"displayModeBar": False})
        st.markdown("<hr style='border:none;border-top:1px dashed #E2E8F0;margin:8px 0 12px 0;'/>", unsafe_allow_html=True)
        st.plotly_chart(build_animated_pdf_chart(bundle), width="stretch", theme=None, config={"displayModeBar": False})

    diag_l, diag_r = st.columns(2, gap="medium")
    with diag_l:
        with st.container(border=True):
            st.markdown(
                "<div style='font-size:0.95rem;font-weight:800;color:#1E293B;'>Penyempitan Ruang Pencarian EM-Adaptive</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_adaptive_space_chart(bundle), width="stretch", theme=None, config={"displayModeBar": False})
    with diag_r:
        with st.container(border=True):
            st.markdown(
                "<div style='font-size:0.95rem;font-weight:800;color:#1E293B;'>Konvergensi Log-Likelihood &amp; Jadwal Pendinginan SA</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_convergence_cooling_chart(bundle), width="stretch", theme=None, config={"displayModeBar": False})


def render_soft_dataframe(df: pd.DataFrame, max_height_px: int = 340) -> None:
    """Merender DataFrame sebagai tabel HTML Soft-UI terang agar kebal Dark Mode."""
    from html import escape

    cols = list(df.columns)
    ths = "".join(f"<th>{escape(str(c))}</th>" for c in cols)
    trs = []
    for row in df.itertuples(index=False, name=None):
        tds = []
        for col_name, val in zip(cols, row):
            if pd.isna(val):
                cell_txt = "-"
            elif isinstance(val, (int, np.integer)):
                cell_txt = str(int(val))
            elif isinstance(val, (float, np.floating)):
                cell_txt = f"{float(val):.4f}"
            else:
                cell_txt = str(val)
            if col_name == "Metode":
                tds.append(f"<td><b>{escape(cell_txt)}</b></td>")
            else:
                tds.append(f"<td>{escape(cell_txt)}</td>")
        trs.append(f"<tr>{''.join(tds)}</tr>")

    html_table = (
        f"<div class='soft-table-wrap' style='max-height:{max_height_px}px;overflow-y:auto;'>"
        "<table class='soft-table'>"
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody>"
        "</table></div>"
    )
    st.markdown(html_table, unsafe_allow_html=True)


def render_experiments_tab() -> None:
    """Tab 3: Menampilkan Hasil Simulasi Monte Carlo Lengkap & Analisis Sensitivitas Parameter (Bab IV)."""
    csvs = load_experiment_csvs()
    df_sum = csvs["exp1_sum"]
    df_exp2 = csvs["exp2"]
    df_sa = csvs["exp3_sa"]
    df_ga = csvs["exp3_ga"]

    if df_sum is None or df_exp2 is None or df_sa is None or df_ga is None:
        st.warning(
            "Berkas CSV hasil eksperimen penuh belum ditemukan di folder `hasil_eksperimen/`. "
            "Jalankan `Tahap_2_Simulasi_Mixture_Weibull_SA_GA.py` terlebih dahulu atau gunakan Mini Monte Carlo di bawah."
        )
    else:
        with st.container(border=True):
            c_h1, c_h2 = st.columns([1.6, 1.0])
            with c_h1:
                st.markdown(
                    "<div style='font-size:1.05rem;font-weight:800;color:#1E293B;'>Eksperimen 1: Perbandingan Nilai Deficiency (DEF) Kelima Metode</div>"
                    "<div style='font-size:0.78rem;color:#64748B;'>4 Skenario Simulasi (A–D) × 4 Ukuran Sampel (n = 30, 50, 100, 500) × 20 Replikasi Monte Carlo.</div>",
                    unsafe_allow_html=True,
                )
            with c_h2:
                sk_filter = st.selectbox("Pilih Skenario untuk Detail Tabel", ["Semua", "A", "B", "C", "D"], index=0)

            fig1 = make_subplots(rows=2, cols=2, subplot_titles=("Skenario A", "Skenario B", "Skenario C", "Skenario D"), vertical_spacing=0.16, horizontal_spacing=0.15)
            styles = {
                "NR": ("#64748B", "dot"),
                "EM": ("#FF9F43", "dashdot"),
                "SA": ("#54A0FF", "dash"),
                "GA_Fixed": ("#A29BFE", "dot"),
                "GA_Adaptive": ("#6C5CE7", "solid"),
            }
            for idx, sk in enumerate(["A", "B", "C", "D"]):
                r, c = divmod(idx, 2)
                for meth, (col, dsh) in styles.items():
                    sub = df_sum[(df_sum["Skenario"] == sk) & (df_sum["Metode"] == meth)].sort_values("n")
                    fig1.add_trace(
                        go.Scatter(
                            x=[f"n={v}" for v in sub["n"]],
                            y=sub["DEF"],
                            mode="lines+markers",
                            name=meth,
                            legendgroup=meth,
                            showlegend=(idx == 0),
                            line=dict(color=col, width=2.4, dash=dsh),
                            marker=dict(size=7),
                        ),
                        row=r + 1,
                        col=c + 1,
                    )
                fig1.update_yaxes(type="log", title_text="DEF (log)", title_standoff=6, automargin=True, row=r + 1, col=c + 1, showgrid=True, gridcolor="#EEF2F8")
                fig1.update_xaxes(automargin=True, showgrid=True, gridcolor="#EEF2F8", row=r + 1, col=c + 1)

            fig1.update_layout(
                height=560,
                margin=dict(l=62, r=20, t=58, b=46),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
                legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig1, width="stretch", theme=None, config={"displayModeBar": False})

            df_show = df_sum if sk_filter == "Semua" else df_sum[df_sum["Skenario"] == sk_filter]
            render_soft_dataframe(df_show, max_height_px=340)

        exp2_col, exp3_col = st.columns([1.0, 1.35], gap="medium")
        with exp2_col:
            with st.container(border=True):
                st.markdown(
                    "<div style='font-size:0.98rem;font-weight:800;color:#1E293B;'>Eksperimen 2: Pengaruh Initial Solution</div>"
                    "<div style='font-size:0.76rem;color:#64748B;margin-bottom:6px;'>Bukti ketahanan SA &amp; GA ketika titik awal menjauh (Sedang/Jauh) dibanding NR yang anjlok.</div>",
                    unsafe_allow_html=True,
                )
                sk_e2 = st.radio("Skenario Uji", ["B", "D"], horizontal=True, index=0)
                sub_e2 = df_exp2[df_exp2["Skenario"] == sk_e2]
                fig2 = go.Figure()
                col_e2 = {"NR": "#FF7675", "SA": "#54A0FF", "GA_Fixed": "#6C5CE7"}
                for meth in ["NR", "SA", "GA_Fixed"]:
                    s = sub_e2[sub_e2["Metode"] == meth]
                    fig2.add_trace(go.Bar(x=s["Initial_Solution"], y=s["DEF"], name=meth, marker_color=col_e2[meth], text=[f"{v:.2f}" for v in s["DEF"]], textposition="outside"))
                fig2.update_yaxes(type="log", title_text="DEF (log)", title_standoff=8, automargin=True, showgrid=True, gridcolor="#EEF2F8")
                fig2.update_xaxes(automargin=True)
                fig2.update_layout(
                    barmode="group",
                    height=355,
                    margin=dict(l=58, r=18, t=44, b=48),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig2, width="stretch", theme=None, config={"displayModeBar": False})

        with exp3_col:
            with st.container(border=True):
                st.markdown(
                    "<div style='font-size:0.98rem;font-weight:800;color:#1E293B;'>Eksperimen 3: Sensitivitas Parameter SA &amp; GA</div>"
                    "<div style='font-size:0.76rem;color:#64748B;margin-bottom:6px;'>Trade-off akurasi (DEF) vs waktu komputasi pada Skenario B (n = 100).</div>",
                    unsafe_allow_html=True,
                )
                algo_sens = st.radio("Pilih Algoritma", ["SA (Simulated Annealing)", "GA (Genetic Algorithm)"], horizontal=True)
                df_target = df_sa if algo_sens.startswith("SA") else df_ga
                param_pick = st.selectbox("Pilih Parameter Kendali", df_target["Parameter"].unique().tolist())
                sub_s = df_target[df_target["Parameter"] == param_pick].sort_values("Nilai")

                fig3 = make_subplots(specs=[[{"secondary_y": True}]])
                x_lbl = [f"{v:g}" for v in sub_s["Nilai"]]
                fig3.add_trace(go.Scatter(x=x_lbl, y=sub_s["DEF"], name="Deficiency (DEF)", mode="lines+markers", line=dict(color="#6C5CE7", width=2.8), marker=dict(size=8)), secondary_y=False)
                fig3.add_trace(go.Scatter(x=x_lbl, y=sub_s["Avg_Time_s"], name="Waktu Rata-rata (dtk)", mode="lines+markers", line=dict(color="#FF9F43", width=2.2, dash="dash"), marker=dict(size=7)), secondary_y=True)
                fig3.update_yaxes(title_text="DEF", title_standoff=8, automargin=True, secondary_y=False, showgrid=True, gridcolor="#EEF2F8")
                fig3.update_yaxes(title_text="Waktu (dtk)", title_standoff=8, automargin=True, secondary_y=True, showgrid=False)
                fig3.update_xaxes(title_text=f"Nilai {param_pick}", title_standoff=8, automargin=True)
                fig3.update_layout(
                    height=320,
                    margin=dict(l=55, r=52, t=44, b=48),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Plus Jakarta Sans, sans-serif", color="#334155"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig3, width="stretch", theme=None, config={"displayModeBar": False})

    # Mini Monte Carlo Langsung saat Demo
    with st.container(border=True):
        st.markdown(
            "<div style='font-size:0.98rem;font-weight:800;color:#1E293B;'>Simulasi Monte Carlo Langsung (Live Mini-Benchmark)</div>"
            "<div style='font-size:0.76rem;color:#64748B;margin-bottom:8px;'>Uji cepat langsung di browser untuk membuktikan perhitungan Bias, MSE, dan DEF secara real-time saat demonstrasi.</div>",
            unsafe_allow_html=True,
        )
        mc_c1, mc_c2, mc_c3, mc_c4 = st.columns([0.9, 0.9, 0.9, 1.35])
        mc_sk = mc_c1.selectbox("Skenario MC", ["A", "B", "C", "D"], index=1, key="mc_sk")
        mc_n = mc_c2.selectbox("Ukuran Sampel (n)", [30, 50, 100, 300], index=2, key="mc_n")
        mc_rep = mc_c3.slider("Jumlah Replikasi", 2, 10, 4, 1, key="mc_rep")
        mc_btn = mc_c4.button("▶️ Jalankan Monte Carlo", width="stretch")

        if mc_btn:
            true_mc = SCENARIOS[mc_sk]["params"]
            est_sa_list, est_gaa_list, est_em_list = [], [], []
            prog = st.progress(0.0, text="Menjalankan replikasi Monte Carlo...")
            for r in range(mc_rep):
                x_r = generate_mixture_weibull(mc_n, true_mc, seed=900 + r)
                b_r = get_default_bounds(x_r)
                est_em_list.append(fit_em(x_r, bounds=b_r, max_iter=100, n_init=2, seed=900 + r).params)
                est_sa_list.append(fit_simulated_annealing(x_r, bounds=b_r, max_evals=1000, seed=900 + r).params)
                est_gaa_list.append(fit_genetic_algorithm(x_r, bounds=b_r, use_adaptive_em=True, B_bootstrap=30, max_evals=1000, seed=900 + r).params)
                prog.progress((r + 1) / mc_rep)
            prog.empty()

            mc_rows = []
            for mname, lst in [("EM", est_em_list), ("SA", est_sa_list), ("GA_Adaptive", est_gaa_list)]:
                ev = evaluate_monte_carlo(lst, true_mc)
                mc_rows.append({
                    "Metode": mname,
                    "Replikasi": mc_rep,
                    "DEF_Gabungan": round(ev["deficiency"], 4),
                    "Bias_p": round(float(ev["bias"][0]), 4),
                    "Bias_k1": round(float(ev["bias"][1]), 4),
                    "Bias_c1": round(float(ev["bias"][2]), 4),
                    "Bias_k2": round(float(ev["bias"][3]), 4),
                    "Bias_c2": round(float(ev["bias"][4]), 4),
                })
            render_soft_dataframe(pd.DataFrame(mc_rows), max_height_px=260)


def render_manual_tab() -> None:
    """Tab 4: Help / User Manual & Penjelasan Metodologi Lengkap."""
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown("### 📐 Model Matematika Mixture Weibull")
            st.markdown(
                "Distribusi *Two-Component Mixture Weibull* memodelkan data heterogen atau dua sub-populasi dengan vektor parameter **ω** = (*p*, *k*₁, *c*₁, *k*₂, *c*₂):"
            )
            st.latex(r"\begin{aligned} f(x;\boldsymbol{\omega}) &= p\,f_1(x) + (1-p)\,f_2(x) \\ f_j(x) &= \frac{k_j}{c_j}\!\left(\frac{x}{c_j}\right)^{k_j-1}\!\! e^{-(x/c_j)^{k_j}} \\ \ell(\boldsymbol{\omega}) &= \sum_{i=1}^{n} \ln f(x_i;\boldsymbol{\omega}) \end{aligned}")
            st.markdown(
                "**Rujukan Utama:** Kılıç, M. B., Şahin, Y., & Koca, M. B. (2021). *Genetic algorithm approach with an adaptive search space based on EM algorithm in two-component mixture Weibull parameter estimation*. *Computational Statistics*, 36(2), 1219–1242."
            )

        with st.container(border=True):
            st.markdown("### ⚙️ Perbandingan Mekanisme SA vs GA")
            st.markdown(
                """
- **Simulated Annealing (SA):** Bekerja pada satu lintasan titik (*trajectory*). Jika solusi tetangga menurunkan Log-Likelihood (ΔE > 0), SA tetap dapat menerimanya dengan probabilitas Metropolis *P* = exp(−ΔE / *T*) selama suhu *T* masih tinggi, lalu mendingin secara geometris *T*ₘ₊₁ = α·*T*ₘ.
- **Genetic Algorithm (GA):** Bekerja dengan populasi kromosom paralel lewat seleksi induk (*Roulette/Tournament*), perkawinan silang **BLX-0.5**, mutasi Gaussian teredam, serta elitisme.
- **Inovasi EM-Adaptive Search Space:** Memakai *B* replikasi *bootstrap* algoritma EM guna mempersempit batas bawah & atas pencarian GA ke wilayah paling menjanjikan.
                """
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 🧭 Panduan Penggunaan Aplikasi (User Manual)")
            st.markdown(
                f"""
1. **Pilih Sumber Data di Sidebar Kiri:** Gunakan *Skenario Paper (A–D)* untuk uji simulasi resmi, *Parameter Kustom* untuk kurva bebas, atau *Upload Data CSV* untuk data riil bernilai positif ($x > 0$).
2. **Atur Initial Solution & Stopping Criteria:** Pilih `quantile`, `near`, `medium`, `far`, atau `random` dan tentukan anggaran evaluasi fungsi objektif (bawaan `1500`).
3. **Sesuaikan Parameter SA & GA:** Buka *expander* di sidebar untuk mengubah $T_0, \\alpha, \\sigma_{{\\text{{step}}}}$ (SA) maupun $N_{{\\text{{pop}}}}, P_c, P_m, B$ (GA).
4. **Klik `🚀 Jalankan & Perbarui Grafik`:** Dashboard memperbarui seluruh kurva, metrik GOF, permukaan **3D**, dan **animasi bergerak ▶ Play/Pause** secara langsung.
5. **Unduh Hasil:** Gunakan tombol unduh `.csv` pada Tab Overview untuk menyimpan data bangkitan atau tabel perbandingan.

---
**Pengembang Aplikasi:** {STUDENT_NAME} (NRP `{STUDENT_NRP}`) • Tugas Akhir Komputasi Statistika Intensif (Topik B).
                """
            )

        with st.container(border=True):
            st.markdown("### 📊 Interpretasi Metrik Evaluasi")
            st.markdown(
                """
- **Log-Likelihood ($\\ell$):** Semakin **tinggi (mendekati 0)**, semakin cocok parameter dengan data sampel.
- **Deficiency (DEF = $\\sum \\text{MSE}$):** Mengukur total galat gabungan 5 parameter saat simulasi; **semakin kecil semakin akurat**.
- **Anderson–Darling ($A^2$), Cramér–von Mises ($W^2$), RMSE, $D_{\\text{KS}}$:** Semakin **kecil semakin baik** ($p$-value KS > 0,05 menandakan sebaran konsisten dengan model).
- **Koefisien Determinasi ($R^2$):** Mendekati **1,00 (100%)** menandakan kesesuaian sangat tinggi antara CDF empiris dan CDF teoretis.
                """
            )


# ==============================================================================
# MAIN ENTRYPOINT DASHBOARD
# ==============================================================================

def main() -> None:
    inject_soft_ui_css()

    x_data, true_om, data_label, init_mode, max_evals, sa_cfg, ga_cfg, seed, run_clicked = render_sidebar()

    # Gunakan signature masukan agar estimasi otomatis terbarui saat parameter berubah atau tombol ditekan
    x_sig = (len(x_data), round(float(np.mean(x_data)), 6), round(float(np.std(x_data)), 6))
    curr_sig = (
        data_label,
        x_sig,
        init_mode,
        max_evals,
        tuple(sorted(sa_cfg.items())),
        tuple(sorted(ga_cfg.items())),
        seed,
    )

    if run_clicked or st.session_state.get("last_sig") != curr_sig or "run_bundle" not in st.session_state:
        with st.spinner("Mengoptimasi parameter Mixture Weibull (NR, EM, SA, GA Fixed, GA Adaptive)..."):
            st.session_state["run_bundle"] = run_dashboard_pipeline(
                x_data=x_data,
                true_om=true_om,
                data_label=data_label,
                init_mode=init_mode,
                max_evals=max_evals,
                sa_cfg=sa_cfg,
                ga_cfg=ga_cfg,
                seed=seed,
            )
            st.session_state["last_sig"] = curr_sig

    bundle: Dict[str, object] = st.session_state["run_bundle"]
    best_m: str = bundle["best_method"]
    gofs: Dict[str, Dict[str, float]] = bundle["gofs"]
    results: Dict[str, OptimizationResult] = bundle["results"]

    # Header Dashboard
    st.markdown(
        f"""
<div class="dash-header">
  <div>
    <h1 class="dash-title">Dashboard Optimasi Mixture Weibull — SA &amp; GA</h1>
    <p class="dash-sub">Estimasi MLE 5 Parameter (p, k₁, c₁, k₂, c₂) • Perbandingan Metode Klasik vs Metaheuristik</p>
  </div>
  <div class="header-pills">
    <div class="header-pill">📦 {bundle['data_label']}</div>
    <div class="header-pill">🎯 Init: {init_mode}</div>
    <div class="header-pill">👤 {STUDENT_NAME} • {STUDENT_NRP}</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # 4 Kartu KPI Gradasi Atas (Ungu, Biru, Coral, Oranye)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    avg_shrink = float(np.mean(bundle["shrink_pcts"]))
    fast_meta_t = min(results["SA"].elapsed_sec, results["GA_Fixed"].elapsed_sec, results["GA_Adaptive"].elapsed_sec)

    with k1:
        st.markdown(
            f"""
<div class="kpi-card kpi-purple">
  <div class="kpi-icon">🏆</div>
  <div>
    <div class="kpi-val">{best_m}</div>
    <div class="kpi-lbl">Best Log-Lik: {gofs[best_m]['log_lik']:.2f}</div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
<div class="kpi-card kpi-blue">
  <div class="kpi-icon">📈</div>
  <div>
    <div class="kpi-val">{gofs[best_m]['R2'] * 100:.2f}%</div>
    <div class="kpi-lbl">Kebaikan Suai R² • AD: {gofs[best_m]['AD']:.3f}</div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
<div class="kpi-card kpi-coral">
  <div class="kpi-icon">🎯</div>
  <div>
    <div class="kpi-val">{avg_shrink:.1f}%</div>
    <div class="kpi-lbl">Reduksi Ruang EM-Adaptive</div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
<div class="kpi-card kpi-orange">
  <div class="kpi-icon">⚡</div>
  <div>
    <div class="kpi-val">{fast_meta_t:.3f} dtk</div>
    <div class="kpi-lbl">Metaheuristik Tercepat (SA: {results['SA'].elapsed_sec:.2f}s)</div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Overview & Kurva",
        "🌐 3D & Animasi Bergerak",
        "🧪 Eksperimen Bab IV",
        "📖 Panduan & Rumus",
    ])

    with tab1:
        render_overview_tab(bundle)
    with tab2:
        render_3d_animation_tab(bundle)
    with tab3:
        render_experiments_tab()
    with tab4:
        render_manual_tab()


if __name__ == "__main__":
    main()
