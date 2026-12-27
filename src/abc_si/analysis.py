"""Numerical analysis, uncertainty quantification, complexity scaling, and main figures.

All analytical calculations live here in src/ (never inside notebooks) so that
`python scripts/run_all.py --config config.yaml` reproduces every table and figure
in results/ deterministically.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-abcsi"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from .registry import PROBLEM_SPECS


def bootstrap_ci(
    values: np.ndarray,
    level: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute sample mean, std, Student-t CI, and percentile bootstrap CI."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "t_lo": float("nan"), "t_hi": float("nan"),
                "boot_lo": float("nan"), "boot_hi": float("nan")}
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    alpha = 1.0 - level
    if n > 1 and sd > 0.0:
        half = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1) * sd / np.sqrt(n))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_resamples, n))
        means = np.mean(arr[idx], axis=1)
        boot_lo, boot_hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    else:
        half = 0.0
        boot_lo, boot_hi = mu, mu
    return {
        "n": int(n),
        "mean": mu,
        "std": sd,
        "t_lo": mu - half,
        "t_hi": mu + half,
        "boot_lo": float(boot_lo),
        "boot_hi": float(boot_hi),
    }


def estimate_loglog_slope(sizes: np.ndarray, values: np.ndarray) -> Tuple[float, float, float]:
    """Fit log10(y) = slope * log10(x) + intercept; return (slope, intercept, r2)."""
    x = np.asarray(sizes, dtype=float)
    y = np.asarray(values, dtype=float)
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if np.sum(ok) < 2:
        return float("nan"), float("nan"), float("nan")
    lx, ly = np.log10(x[ok]), np.log10(y[ok])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
    return float(slope), float(intercept), float(r2)


def export_error_and_ci_table(
    rows: List[Dict[str, str]],
    out_csv: Path,
    target_budget: int = 10000,
    level: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> List[Dict[str, object]]:
    """Separate error components & compute 95% CIs per problem at `target_budget`."""
    out_rows: List[Dict[str, object]] = []
    for idx, spec in enumerate(PROBLEM_SPECS):
        rej = [r for r in rows if r["problem"] == spec.name and int(r["budget"]) == target_budget and r["method"] == "REJ-ABC"]
        oas = [r for r in rows if r["problem"] == spec.name and int(r["budget"]) == target_budget and r["method"] == "ABC-OASIS"]
        if not rej or not oas:
            continue
        rej_by_obs = {int(r["obs"]): r for r in rej}
        oas_by_obs = {int(r["obs"]): r for r in oas}
        common_obs = sorted(set(rej_by_obs) & set(oas_by_obs))

        rej_c2st = np.array([float(rej_by_obs[o]["c2st"]) for o in common_obs])
        oas_c2st = np.array([float(oas_by_obs[o]["c2st"]) for o in common_obs])
        diff_c2st = oas_c2st - rej_c2st

        ci_rej = bootstrap_ci(rej_c2st, level=level, n_resamples=n_resamples, seed=seed + idx * 10 + 1)
        ci_oas = bootstrap_ci(oas_c2st, level=level, n_resamples=n_resamples, seed=seed + idx * 10 + 2)
        ci_diff = bootstrap_ci(diff_c2st, level=level, n_resamples=n_resamples, seed=seed + idx * 10 + 3)

        eps_mean = float(np.mean([float(rej_by_obs[o]["eps"]) for o in common_obs]))
        rej_nacc = float(np.mean([float(rej_by_obs[o]["n_acc"]) for o in common_obs]))
        oas_nacc = float(np.mean([float(oas_by_obs[o]["n_acc"]) for o in common_obs]))
        reg_mass = float(np.mean([float(oas_by_obs[o]["region_mass"]) for o in common_obs]))
        reg_frac = float(np.mean([float(oas_by_obs[o]["region_frac"]) for o in common_obs]))

        out_rows.append({
            "problem": spec.name,
            "dim": spec.dim,
            "budget": target_budget,
            "eps_mean": round(eps_mean, 5),
            "truncation_loss": round(1.0 - reg_mass, 4),
            "region_mass": round(reg_mass, 4),
            "region_frac": round(reg_frac, 4),
            "rej_n_acc": round(rej_nacc, 1),
            "oas_n_acc": round(oas_nacc, 1),
            "n_acc_speedup": round(oas_nacc / max(rej_nacc, 1.0), 3),
            "mc_se_ratio": round(np.sqrt(max(rej_nacc, 1.0) / max(oas_nacc, 1.0)), 3),
            "rej_c2st_mean": round(ci_rej["mean"], 4),
            "rej_c2st_ci95_lo": round(ci_rej["boot_lo"], 4),
            "rej_c2st_ci95_hi": round(ci_rej["boot_hi"], 4),
            "oas_c2st_mean": round(ci_oas["mean"], 4),
            "oas_c2st_ci95_lo": round(ci_oas["boot_lo"], 4),
            "oas_c2st_ci95_hi": round(ci_oas["boot_hi"], 4),
            "diff_c2st_mean": round(ci_diff["mean"], 4),
            "diff_c2st_ci95_lo": round(ci_diff["boot_lo"], 4),
            "diff_c2st_ci95_hi": round(ci_diff["boot_hi"], 4),
        })

    if out_rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)
    return out_rows


def export_complexity_table_and_figure(
    rows: List[Dict[str, str]],
    out_csv: Path,
    out_png: Path,
) -> List[Dict[str, object]]:
    """Estimate empirical log-log scaling slopes across >=4 budgets and plot scaling curves."""
    budgets = sorted({int(r["budget"]) for r in rows})
    slope_rows: List[Dict[str, object]] = []

    for spec in PROBLEM_SPECS:
        for method in ("REJ-ABC", "ABC-OASIS"):
            b_list, t_list, m_list, c_list, n_list = [], [], [], [], []
            for b in budgets:
                sub = [r for r in rows if r["problem"] == spec.name and int(r["budget"]) == b and r["method"] == method]
                if not sub:
                    continue
                b_list.append(b)
                t_list.append(float(np.mean([float(x["time_s"]) for x in sub])))
                c_list.append(float(np.mean([float(x["c2st"]) for x in sub])))
                n_list.append(float(np.mean([float(x["n_acc"]) for x in sub])))
                mem_vals = [float(x["peak_mem_bytes"]) for x in sub if x.get("peak_mem_bytes", "") != ""]
                m_list.append(float(np.mean(mem_vals)) if mem_vals else float("nan"))
            t_slope, _, t_r2 = estimate_loglog_slope(np.array(b_list), np.array(t_list))
            e_slope, _, e_r2 = estimate_loglog_slope(np.array(b_list), np.maximum(np.array(c_list) - 0.5, 1e-4))
            n_slope, _, n_r2 = estimate_loglog_slope(np.array(b_list), np.array(n_list))
            slope_rows.append({
                "problem": spec.name,
                "dim": spec.dim,
                "method": method,
                "n_budgets": len(b_list),
                "time_loglog_slope": round(t_slope, 3),
                "time_r2": round(t_r2, 3),
                "excess_c2st_slope": round(e_slope, 3),
                "excess_c2st_r2": round(e_r2, 3),
                "n_acc_loglog_slope": round(n_slope, 3),
                "n_acc_r2": round(n_r2, 3),
                "time_at_max_B_s": round(t_list[-1], 4) if t_list else float("nan"),
                "mem_at_max_B_kb": round(m_list[-1] / 1024.0, 1) if m_list and np.isfinite(m_list[-1]) else float("nan"),
            })

    if slope_rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(slope_rows[0].keys()))
            writer.writeheader()
            writer.writerows(slope_rows)

    # Plot representative scaling across the 3 structural regimes (P01 1D, P07 2D, P14 ODE, P05 10D)
    reps = ["P01_Bernoulli_Beta", "P07_Two_Moons", "P14_Lotka_Volterra", "P05_Gaussian_Linear_Uniform"]
    avail_reps = [p for p in reps if any(r["problem"] == p for r in rows)]
    if not avail_reps:
        avail_reps = sorted({r["problem"] for r in rows})[:4]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)
    colors = {"P01_Bernoulli_Beta": "#1B4965", "P07_Two_Moons": "#C9184A",
              "P14_Lotka_Volterra": "#2C6E49", "P05_Gaussian_Linear_Uniform": "#D97706"}

    for p in avail_reps:
        col = colors.get(p, "tab:gray")
        short = p.split("_")[0]
        for method, ls, mk in (("REJ-ABC", "--", "s"), ("ABC-OASIS", "-", "o")):
            bs, ts, cs, ns = [], [], [], []
            for b in budgets:
                sub = [r for r in rows if r["problem"] == p and int(r["budget"]) == b and r["method"] == method]
                if sub:
                    bs.append(b)
                    ts.append(float(np.mean([float(x["time_s"]) for x in sub])))
                    cs.append(float(np.mean([float(x["c2st"]) for x in sub])))
                    ns.append(float(np.mean([float(x["n_acc"]) for x in sub])))
            if len(bs) < 2:
                continue
            sl_t, _, _ = estimate_loglog_slope(np.array(bs), np.array(ts))
            lab = f"{short} {'OAS' if method == 'ABC-OASIS' else 'REJ'} (slope={sl_t:.2f})"
            axes[0].loglog(bs, np.maximum(ts, 1e-4), linestyle=ls, marker=mk, color=col, lw=1.7, label=lab)
            axes[1].semilogx(bs, cs, linestyle=ls, marker=mk, color=col, lw=1.7,
                             label=f"{short} {'OAS' if method == 'ABC-OASIS' else 'REJ'}")
            axes[2].loglog(bs, np.maximum(ns, 1.0), linestyle=ls, marker=mk, color=col, lw=1.7)

    axes[0].set_title("Thời gian chạy theo ngân sách B (log-log)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Ngân sách mô phỏng B"); axes[0].set_ylabel("Thời gian (giây)")
    axes[0].legend(fontsize=7.2, ncol=1, loc="best"); axes[0].grid(True, which="both", alpha=0.22)

    axes[1].axhline(0.5, color="k", ls=":", lw=1.0)
    axes[1].set_title("Hội tụ sai số C2ST theo B (0.5 = lý tưởng)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Ngân sách mô phỏng B"); axes[1].set_ylabel("C2ST")
    axes[1].grid(True, which="both", alpha=0.22)

    axes[2].set_title("Số mẫu chấp nhận n_acc theo B (log-log)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Ngân sách mô phỏng B"); axes[2].set_ylabel("Số mẫu chấp nhận")
    axes[2].grid(True, which="both", alpha=0.22)

    fig.suptitle("Phân tích độ phức tạp & Hội tụ trên 4 kích cỡ ngân sách (nét liền = ABC-OASIS, nét đứt = REJ-ABC)",
                 fontsize=11, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return slope_rows


def generate_main_result_figure(
    ci_rows: List[Dict[str, object]],
    out_png: Path,
    target_budget: int = 10000,
) -> None:
    """Generate the group's designated MAIN RESULT figure (`results/main_result.png`)."""
    if not ci_rows:
        return

    labels = [str(r["problem"]).replace("_", " ") for r in ci_rows]
    y_pos = np.arange(len(ci_rows))
    h = 0.36

    rej_c2st = np.array([float(r["rej_c2st_mean"]) for r in ci_rows])
    oas_c2st = np.array([float(r["oas_c2st_mean"]) for r in ci_rows])
    rej_err_lo = np.maximum(0.0, rej_c2st - np.array([float(r["rej_c2st_ci95_lo"]) for r in ci_rows]))
    rej_err_hi = np.maximum(0.0, np.array([float(r["rej_c2st_ci95_hi"]) for r in ci_rows]) - rej_c2st)
    oas_err_lo = np.maximum(0.0, oas_c2st - np.array([float(r["oas_c2st_ci95_lo"]) for r in ci_rows]))
    oas_err_hi = np.maximum(0.0, np.array([float(r["oas_c2st_ci95_hi"]) for r in ci_rows]) - oas_c2st)

    speedup = np.array([float(r["n_acc_speedup"]) for r in ci_rows])
    reg_mass = np.array([float(r["region_mass"]) for r in ci_rows])
    reg_frac = np.array([float(r["region_frac"]) for r in ci_rows])

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4), sharey=True, constrained_layout=True)

    # Panel 1: C2ST with 95% Bootstrap CI
    axes[0].barh(y_pos - h / 2, rej_c2st, h, xerr=[rej_err_lo, rej_err_hi], capsize=2.5,
                 color="#1B4965", alpha=0.88, label="REJ-ABC (95% CI)")
    axes[0].barh(y_pos + h / 2, oas_c2st, h, xerr=[oas_err_lo, oas_err_hi], capsize=2.5,
                 color="#C9184A", alpha=0.88, label="ABC-OASIS (95% CI)")
    axes[0].axvline(0.5, color="k", ls="--", lw=1.0, label="Lý tưởng = 0.50")
    axes[0].set_xlim(0.45, 1.03)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("C2ST (thấp hơn = tốt hơn)")
    axes[0].set_title("(a) Sai số phân phối C2ST kèm KTC 95%", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="x", alpha=0.22)

    # Panel 2: Sample Efficiency Speedup (OASIS n_acc / REJ n_acc)
    bar_cols = ["#2C6E49" if s >= 1.5 else ("#62B6CB" if s >= 1.0 else "#B56576") for s in speedup]
    bars = axes[1].barh(y_pos, speedup, height=0.62, color=bar_cols, alpha=0.9)
    axes[1].axvline(1.0, color="k", ls="--", lw=1.1, label="Hòa vốn = 1.0x")
    for bar, val in zip(bars, speedup):
        axes[1].text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}x",
                     va="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    axes[1].set_xlim(0, max(speedup.max() * 1.18, 2.0))
    axes[1].set_xlabel("Hệ số tăng số mẫu (OASIS n_acc / REJ n_acc)")
    axes[1].set_title("(b) Hiệu suất sinh mẫu hậu nghiệm", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(axis="x", alpha=0.22)

    # Panel 3: Stage-1 SVM quality (region_mass vs region_frac)
    axes[2].barh(y_pos - h / 2, reg_mass, h, color="#2A9D8F", label="region_mass (độ phủ hậu nghiệm)")
    axes[2].barh(y_pos + h / 2, reg_frac, h, color="#E9C46A", label="region_frac (tỷ lệ thể tích hộp)")
    axes[2].set_xlim(0.0, 1.08)
    axes[2].set_xlabel("Tỷ lệ [0, 1]")
    axes[2].set_title("(c) Độ phủ vs. Độ nén của miền SVM Giai đoạn 1", fontsize=10, fontweight="bold")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(axis="x", alpha=0.22)

    fig.suptitle(
        f"KẾT QUẢ CHÍNH: Đối sánh REJ-ABC và ABC-OASIS trên 10 bài toán chuẩn (B = {target_budget:,}, 5 quan sát/bài)",
        fontsize=11.5,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
