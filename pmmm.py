"""
run_experiments_tahap2.py
=======================
Skrip eksekusi eksperimen simulasi Monte Carlo secara otomatis dan paralel (Tahap 2)
untuk menghasilkan tabel hasil CSV serta grafik resolusi tinggi (300 DPI) bagi
keperluan analisis Bab IV dan Slide Presentasi Tugas Akhir KSI.

Luaran disimpan di folder: program_aplikasi/hasil_eksperimen/
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mixture_weibull_engine as mwe


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "hasil_eksperimen")

N_REP = 20
MAX_EVALS = 1500
B_BOOTSTRAP = 50
SAMPLE_SIZES = [30, 50, 100, 500]


# ==============================================================================
# Worker Fungsi Paralel (Harus Top-Level untuk Windows Spawn Multiprocessing)
# ==============================================================================

def _worker_exp1(task: Tuple[str, int, int]) -> List[Dict[str, object]]:
    """Jalankan 1 replikasi Eksperimen 1 untuk 5 metode (NR, EM, SA, GA_Fixed, GA_Adaptive)."""
    sk, n, rep = task
    true_om = mwe.SCENARIOS[sk]["params"]
    data_seed = 10000 * (ord(sk) - ord("A") + 1) + 100 * n + rep
    algo_seed = 50000 + data_seed

    x = mwe.generate_mixture_weibull(n, true_om, seed=data_seed)
    bounds = mwe.get_default_bounds(x)
    q_init = mwe.build_initial_solution(x, bounds, mode="quantile", seed=data_seed)

    results = [
        mwe.fit_newton_raphson(x, init_params=q_init, bounds=bounds, max_iter=60, seed=algo_seed),
        mwe.fit_em(x, bounds=bounds, max_iter=150, n_init=3, seed=algo_seed),
        mwe.fit_simulated_annealing(x, bounds=bounds, init_params=None, max_evals=MAX_EVALS, seed=algo_seed),
        mwe.fit_genetic_algorithm(
            x, bounds=bounds, use_adaptive_em=False, init_params=None, max_evals=MAX_EVALS, seed=algo_seed
        ),
        mwe.fit_genetic_algorithm(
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
        gof = mwe.evaluate_goodness_of_fit(x, res.params)
        aligned = mwe.align_to_reference(res.params, true_om)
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


def _worker_exp2(task: Tuple[str, str, int]) -> List[Dict[str, object]]:
    """Jalankan 1 replikasi Eksperimen 2 untuk variasi initial solution (near/medium/far)."""
    sk, init_mode, rep = task
    n = 100
    true_om = mwe.SCENARIOS[sk]["params"]
    data_seed = 200000 + 1000 * (ord(sk) - ord("A") + 1) + rep
    algo_seed = 300000 + 100 * (ord(sk) - ord("A") + 1) + rep

    x = mwe.generate_mixture_weibull(n, true_om, seed=data_seed)
    bounds = mwe.get_default_bounds(x)
    init_vec = mwe.build_initial_solution(x, bounds, mode=init_mode, true_params=true_om, seed=algo_seed)

    results = [
        mwe.fit_newton_raphson(x, init_params=init_vec, bounds=bounds, max_iter=60, seed=algo_seed),
        mwe.fit_simulated_annealing(x, bounds=bounds, init_params=init_vec, max_evals=MAX_EVALS, seed=algo_seed),
        mwe.fit_genetic_algorithm(
            x, bounds=bounds, use_adaptive_em=False, init_params=init_vec, max_evals=MAX_EVALS, seed=algo_seed
        ),
    ]

    records = []
    for res in results:
        aligned = mwe.align_to_reference(res.params, true_om)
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


def _worker_exp3_sa(task: Tuple[str, float, int]) -> Dict[str, object]:
    """Jalankan 1 replikasi uji sensitivitas parameter SA pada Skenario B (n=100)."""
    param_tested, val, rep = task
    true_om = mwe.SCENARIOS["B"]["params"]
    data_seed = 400000 + rep
    algo_seed = 450000 + rep
    x = mwe.generate_mixture_weibull(100, true_om, seed=data_seed)
    bounds = mwe.get_default_bounds(x)

    kwargs = {"T0": 5.0, "cooling_rate": 0.92, "step_scale": 0.15}
    kwargs[param_tested] = val

    res = mwe.fit_simulated_annealing(
        x,
        bounds=bounds,
        T0=kwargs["T0"],
        cooling_rate=kwargs["cooling_rate"],
        step_scale=kwargs["step_scale"],
        max_evals=MAX_EVALS,
        seed=algo_seed,
    )
    aligned = mwe.align_to_reference(res.params, true_om)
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
    true_om = mwe.SCENARIOS["B"]["params"]
    data_seed = 400000 + rep
    algo_seed = 550000 + rep
    x = mwe.generate_mixture_weibull(100, true_om, seed=data_seed)
    bounds = mwe.get_default_bounds(x)

    kwargs = {"pop_size": 10, "crossover_rate": 0.80, "mutation_rate": 0.10}
    kwargs[param_tested] = int(val) if param_tested == "pop_size" else float(val)

    res = mwe.fit_genetic_algorithm(
        x,
        bounds=bounds,
        use_adaptive_em=False,
        pop_size=int(kwargs["pop_size"]),
        crossover_rate=float(kwargs["crossover_rate"]),
        mutation_rate=float(kwargs["mutation_rate"]),
        max_evals=MAX_EVALS,
        seed=algo_seed,
    )
    aligned = mwe.align_to_reference(res.params, true_om)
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


# ==============================================================================
# Agregasi Tabel Eksperimen 1, 2, dan 3
# ==============================================================================

def run_experiment_1(pool: ProcessPoolExecutor) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Eksperimen 1: Perbandingan 5 metode pada 4 Skenario × 4 Ukuran Sampel."""
    tasks = [(sk, n, rep) for sk in ["A", "B", "C", "D"] for n in SAMPLE_SIZES for rep in range(N_REP)]
    raw_rows: List[Dict[str, object]] = []
    for batch in pool.map(_worker_exp1, tasks, chunksize=4):
        raw_rows.extend(batch)
    df_raw = pd.DataFrame(raw_rows)

    full_rows = []
    summary_rows = []
    method_order = ["NR", "EM", "SA", "GA_Fixed", "GA_Adaptive"]

    for sk in ["A", "B", "C", "D"]:
        true_om = mwe.SCENARIOS[sk]["params"]
        for n in SAMPLE_SIZES:
            for meth in method_order:
                sub = df_raw[(df_raw["skenario"] == sk) & (df_raw["n"] == n) & (df_raw["method"] == meth)]
                ests = sub[["p", "k1", "c1", "k2", "c2"]].to_numpy()
                mc = mwe.evaluate_monte_carlo(ests, true_om)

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

                for pname in mwe.PARAM_NAMES:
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
    df_full.to_csv(os.path.join(OUT_DIR, "exp1_perbandingan_lengkap.csv"), index=False)
    df_sum.to_csv(os.path.join(OUT_DIR, "exp1_ringkasan_def_waktu.csv"), index=False)
    return df_full, df_sum


def run_experiment_2(pool: ProcessPoolExecutor) -> pd.DataFrame:
    """Eksperimen 2: Pengaruh variasi Initial Solution (Dekat vs Sedang vs Jauh)."""
    mode_labels = {"near": "Dekat", "medium": "Sedang", "far": "Jauh"}
    tasks = [(sk, mode, rep) for sk in ["B", "D"] for mode in ["near", "medium", "far"] for rep in range(N_REP)]
    raw_rows: List[Dict[str, object]] = []
    for batch in pool.map(_worker_exp2, tasks, chunksize=4):
        raw_rows.extend(batch)
    df_raw = pd.DataFrame(raw_rows)

    out_rows = []
    for sk in ["B", "D"]:
        true_om = mwe.SCENARIOS[sk]["params"]
        for mode in ["near", "medium", "far"]:
            for meth in ["NR", "SA", "GA_Fixed"]:
                sub = df_raw[(df_raw["skenario"] == sk) & (df_raw["init_mode"] == mode) & (df_raw["method"] == meth)]
                ests = sub[["p", "k1", "c1", "k2", "c2"]].to_numpy()
                mc = mwe.evaluate_monte_carlo(ests, true_om)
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
    df_exp2.to_csv(os.path.join(OUT_DIR, "exp2_pengaruh_initial_solution.csv"), index=False)
    return df_exp2


def run_experiment_3(pool: ProcessPoolExecutor) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Eksperimen 3: Analisis sensitivitas parameter SA & GA (One-Factor-at-a-Time)."""
    true_om = mwe.SCENARIOS["B"]["params"]

    sa_grid = [
        ("T0", [0.5, 2.0, 5.0, 15.0, 40.0]),
        ("cooling_rate", [0.80, 0.88, 0.92, 0.96, 0.99]),
        ("step_scale", [0.03, 0.08, 0.15, 0.25, 0.40]),
    ]
    sa_tasks = [(pname, v, rep) for pname, vals in sa_grid for v in vals for rep in range(N_REP)]
    sa_raw = pd.DataFrame(list(pool.map(_worker_exp3_sa, sa_tasks, chunksize=5)))

    sa_rows = []
    for pname, vals in sa_grid:
        for v in vals:
            sub = sa_raw[(sa_raw["parameter"] == pname) & (sa_raw["value"] == v)]
            mc = mwe.evaluate_monte_carlo(sub[["p", "k1", "c1", "k2", "c2"]].to_numpy(), true_om)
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
    df_sa.to_csv(os.path.join(OUT_DIR, "exp3_sensitivitas_sa.csv"), index=False)

    ga_grid = [
        ("pop_size", [10, 15, 20, 30, 50]),
        ("crossover_rate", [0.50, 0.65, 0.80, 0.90, 0.98]),
        ("mutation_rate", [0.01, 0.05, 0.10, 0.20, 0.35]),
    ]
    ga_tasks = [(pname, v, rep) for pname, vals in ga_grid for v in vals for rep in range(N_REP)]
    ga_raw = pd.DataFrame(list(pool.map(_worker_exp3_ga, ga_tasks, chunksize=5)))

    ga_rows = []
    for pname, vals in ga_grid:
        for v in vals:
            sub = ga_raw[(ga_raw["parameter"] == pname) & (ga_raw["value"] == v)]
            mc = mwe.evaluate_monte_carlo(sub[["p", "k1", "c1", "k2", "c2"]].to_numpy(), true_om)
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
    df_ga.to_csv(os.path.join(OUT_DIR, "exp3_sensitivitas_ga.csv"), index=False)
    return df_sa, df_ga


# ==============================================================================
# Pembuatan 4 Grafik Publikasi Resolusi Tinggi (300 DPI) untuk Bab IV & PPT
# ==============================================================================

def _setup_mpl_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#94A3B8"
    plt.rcParams["axes.linewidth"] = 0.8


def plot_fig1_def_comparison(df_sum: pd.DataFrame):
    """Fig 1: Perbandingan nilai Deficiency (DEF) antar metode pada Skenario A–D."""
    _setup_mpl_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=300)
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
    fig.savefig(os.path.join(OUT_DIR, "fig1_perbandingan_def_skenario.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def plot_fig2_overlay_and_convergence():
    """Fig 2: Overlay kurva PDF hasil estimasi & lintasan konvergensi Log-Likelihood."""
    _setup_mpl_style()
    true_om = mwe.SCENARIOS["B"]["params"]
    x = mwe.generate_mixture_weibull(150, true_om, seed=77)
    bounds = mwe.get_default_bounds(x)
    q_init = mwe.build_initial_solution(x, bounds, mode="quantile", seed=77)

    res_nr = mwe.fit_newton_raphson(x, init_params=q_init, bounds=bounds)
    res_em = mwe.fit_em(x, bounds=bounds, seed=77)
    res_sa = mwe.fit_simulated_annealing(x, bounds=bounds, max_evals=1500, seed=77)
    res_ga_f = mwe.fit_genetic_algorithm(x, bounds=bounds, use_adaptive_em=False, max_evals=1500, seed=77)
    res_ga_a = mwe.fit_genetic_algorithm(x, bounds=bounds, use_adaptive_em=True, B_bootstrap=50, max_evals=1500, seed=77)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel Kiri: Histogram + Overlay PDF
    x_grid = np.linspace(0.05, max(5.0, float(np.max(x)) * 1.08), 500)
    ax1.hist(x, bins=22, density=True, color="#CBD5E1", edgecolor="#94A3B8", alpha=0.75, label="Data Simulasi (n=150)")
    ax1.plot(x_grid, mwe.mixture_weibull_pdf(x_grid, true_om), color="#0F172A", linewidth=2.4, label="PDF Sejati (True)")
    ax1.plot(x_grid, mwe.mixture_weibull_pdf(x_grid, res_nr.params), color="#64748B", linestyle=":", linewidth=1.6, label="NR")
    ax1.plot(x_grid, mwe.mixture_weibull_pdf(x_grid, res_em.params), color="#D97706", linestyle="-.", linewidth=1.7, label="EM")
    ax1.plot(x_grid, mwe.mixture_weibull_pdf(x_grid, res_sa.params), color="#0284C7", linestyle="--", linewidth=2.0, label="SA")
    ax1.plot(x_grid, mwe.mixture_weibull_pdf(x_grid, res_ga_a.params), color="#0D9488", linestyle="-", linewidth=2.0, label="GA (EM-Adaptive)")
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
    fig.savefig(os.path.join(OUT_DIR, "fig2_overlay_pdf_dan_konvergensi.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def plot_fig3_initial_solution(df_exp2: pd.DataFrame):
    """Fig 3: Pengaruh Initial Solution (Dekat, Sedang, Jauh) terhadap DEF & Log-Likelihood."""
    _setup_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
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
    fig.savefig(os.path.join(OUT_DIR, "fig3_pengaruh_initial_solution.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def plot_fig4_parameter_sensitivity(df_sa: pd.DataFrame, df_ga: pd.DataFrame):
    """Fig 4: Analisis sensitivitas variasi parameter SA (baris atas) & GA (baris bawah)."""
    _setup_mpl_style()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), dpi=300)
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
    fig.savefig(os.path.join(OUT_DIR, "fig4_sensitivitas_parameter_sa_ga.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=4) as pool:
        print("[1/4] Menjalankan Eksperimen 1 (4 Skenario x 4 Ukuran Sampel x 20 Replikasi)...")
        t1 = time.perf_counter()
        _, df_sum = run_experiment_1(pool)
        print(f"      Selesai dalam {time.perf_counter() - t1:.2f} detik.")

        print("[2/4] Menjalankan Eksperimen 2 (Variasi Initial Solution: Dekat, Sedang, Jauh)...")
        t2 = time.perf_counter()
        df_exp2 = run_experiment_2(pool)
        print(f"      Selesai dalam {time.perf_counter() - t2:.2f} detik.")

        print("[3/4] Menjalankan Eksperimen 3 (Analisis Sensitivitas Parameter SA & GA)...")
        t3 = time.perf_counter()
        df_sa, df_ga = run_experiment_3(pool)
        print(f"      Selesai dalam {time.perf_counter() - t3:.2f} detik.")

    print("[4/4] Menghasilkan 4 grafik resolusi 300 DPI...")
    plot_fig1_def_comparison(df_sum)
    plot_fig2_overlay_and_convergence()
    plot_fig3_initial_solution(df_exp2)
    plot_fig4_parameter_sensitivity(df_sa, df_ga)

    total_t = time.perf_counter() - t0
    print(f"\nSELESAI SEMUA EKSPERIMEN TAHAP 2 dalam {total_t:.2f} detik.")
    print(f"Seluruh berkas tersimpan di: {OUT_DIR}")


if __name__ == "__main__":
    main()
