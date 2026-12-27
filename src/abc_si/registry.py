"""Registry, isolated loader, and mandatory results exporter for all 10 benchmark problems.

Exports:
    results/ket_qua.csv              Mandatory 7-column table (Section 5.3)
    results/summary.csv              Full detailed metrics across all runs
    results/SUMMARY.txt              Human-readable comparison summary
    results/phan_tich_sai_so_va_ci.csv  Error decomposition + 95% CIs (T3)
    results/do_phuc_tap.csv          Log-log complexity slopes across >=4 budgets (T4)
    results/main_result.png          Designated MAIN RESULT figure
    results/complexity_scaling.png   Empirical complexity & convergence figure
"""

from __future__ import annotations

import csv
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import PROJECT_ROOT
from .base import Problem
from .runner import FIELDS

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = PROJECT_ROOT / "results"

# Exact 7 mandatory column names required by Section 5.3 of the course specification
KET_QUA_FIELDS = [
    "phuong_an",
    "bai_toan",
    "kich_co",
    "sai_so",
    "thoi_gian_s",
    "bo_nho_byte",
    "ghi_chu",
]


@dataclass(frozen=True)
class ProblemSpec:
    code: str
    name: str
    group: str
    group_label: str
    dim: int
    description: str

    @property
    def folder(self) -> Path:
        return EXPERIMENTS_DIR / self.group / self.name

    @property
    def results_dir(self) -> Path:
        return self.folder / "Results"

    @property
    def problem_file(self) -> Path:
        return self.folder / "Functions" / "problem.py"


PROBLEM_SPECS: List[ProblemSpec] = [
    ProblemSpec("P01", "P01_Bernoulli_Beta", "Group1_1D_Analytical",
                "Nhóm 1: 1D Cơ sở & Trạng thái ẩn", 1, "Beta-Binomial (N=20), hậu nghiệm giải tích Beta"),
    ProblemSpec("P02", "P02_Gaussian_Mean", "Group1_1D_Analytical",
                "Nhóm 1: 1D Cơ sở & Trạng thái ẩn", 1, "Gaussian Mean liên hợp, thống kê đủ sample mean"),
    ProblemSpec("P09", "P09_HMM", "Group4_Latent_Dynamical",
                "Nhóm 1: 1D Cơ sở & Trạng thái ẩn", 1, "Hidden Markov Model 2 trạng thái (thống kê không đủ)"),
    ProblemSpec("P03", "P03_Gaussian_Mean_Variance", "Group2_2D_Nonlinear_Multimodal",
                "Nhóm 2: 2D Phi tuyến, Đa đỉnh & ODE", 2, "Gaussian (mu, sigma) phụ thuộc, hậu nghiệm lưới 2D"),
    ProblemSpec("P06", "P06_Gaussian_Mixture", "Group2_2D_Nonlinear_Multimodal",
                "Nhóm 2: 2D Phi tuyến, Đa đỉnh & ODE", 2, "Hỗn hợp Gaussian hai thang độ (sigma=1.0 và 0.1)"),
    ProblemSpec("P07", "P07_Two_Moons", "Group2_2D_Nonlinear_Multimodal",
                "Nhóm 2: 2D Phi tuyến, Đa đỉnh & ODE", 2, "Hai mode hình lưỡi liềm đối xứng (sbibm)"),
    ProblemSpec("P14", "P14_Lotka_Volterra", "Group4_Latent_Dynamical",
                "Nhóm 2: 2D Phi tuyến, Đa đỉnh & ODE", 2, "Hệ ODE Lotka-Volterra (RK4, quỹ đạo 16D nhiễu)"),
    ProblemSpec("P04", "P04_Gaussian_Linear", "Group3_HighDim_SBIBM",
                "Nhóm 3: Cao chiều sbibm (5D-10D)", 10, "Gaussian 10D tiên nghiệm N(0, 0.1 I_10)"),
    ProblemSpec("P05", "P05_Gaussian_Linear_Uniform", "Group3_HighDim_SBIBM",
                "Nhóm 3: Cao chiều sbibm (5D-10D)", 10, "Gaussian 10D tiên nghiệm đều U(-1, 1)^10"),
    ProblemSpec("P10", "P10_SLCP", "Group3_HighDim_SBIBM",
                "Nhóm 3: Cao chiều sbibm (5D-10D)", 5, "SLCP 5D, 4 mode đối xứng phi tuyến, x in R^8"),
]

GROUPS: List[str] = list(dict.fromkeys(s.group for s in PROBLEM_SPECS))


def list_problems(group: Optional[str] = None, prefixes: Optional[List[str]] = None) -> List[ProblemSpec]:
    """Return problem specs optionally filtered by group name/prefix or problem code/prefix."""
    specs = list(PROBLEM_SPECS)
    if group:
        g_low = group.lower()
        specs = [s for s in specs if s.group.lower().startswith(g_low) or g_low in s.group.lower()]
    if prefixes:
        p_low = [p.lower() for p in prefixes]
        specs = [s for s in specs if any(s.name.lower().startswith(p) or s.code.lower() == p for p in p_low)]
    return specs


def get_problem_spec(key: str) -> ProblemSpec:
    """Resolve a problem by code ('P07') or full name ('P07_Two_Moons')."""
    k = key.lower()
    for s in PROBLEM_SPECS:
        if s.code.lower() == k or s.name.lower() == k or s.name.lower().startswith(k):
            return s
    raise KeyError(f"Unknown problem '{key}'. Available: {[s.code for s in PROBLEM_SPECS]}")


def load_problem_factory(key: str):
    """Load the isolated make_problem() callable without polluting sys.modules."""
    spec = get_problem_spec(key)
    mod_name = f"abc_si_problem_{spec.code}"
    module_spec = importlib.util.spec_from_file_location(mod_name, str(spec.problem_file))
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Cannot load {spec.problem_file}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.make_problem


def load_problem(key: str) -> Problem:
    """Instantiate a Problem object by code or name."""
    return load_problem_factory(key)()


def collect_all_rows() -> List[Dict[str, str]]:
    """Collect all rows from every problem's Results/CSV/results.csv in deterministic order."""
    rows: List[Dict[str, str]] = []
    for spec in PROBLEM_SPECS:
        csv_path = spec.results_dir / "CSV" / "results.csv"
        if csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
    return rows


def format_summary_table(rows: Optional[List[Dict[str, str]]] = None) -> str:
    """Format the combined comparison table across all problems and budgets."""
    if rows is None:
        rows = collect_all_rows()
    header = (
        f"{'problem':<28} {'B':>6} | {'REJ C2ST':>8} {'OAS C2ST':>8} | "
        f"{'REJ n_acc':>9} {'OAS n_acc':>9} | {'REJ err':>7} {'OAS err':>7} | "
        f"{'region mass':>11} {'region frac':>11}"
    )
    out = [header]
    order_map = {s.name: i for i, s in enumerate(PROBLEM_SPECS)}
    keys = sorted({(r["problem"], int(r["budget"])) for r in rows}, key=lambda k: (order_map.get(k[0], 99), k[1]))
    for pr, b in keys:
        def g(m: str, k: str) -> float:
            vals = [
                float(r[k])
                for r in rows
                if r["problem"] == pr and int(r["budget"]) == b and r["method"] == m and r.get(k, "") != ""
            ]
            return float(np.nanmean(vals)) if vals else float("nan")

        out.append(
            f"{pr:<28} {b:>6} | {g('REJ-ABC', 'c2st'):>8.3f} {g('ABC-OASIS', 'c2st'):>8.3f} | "
            f"{g('REJ-ABC', 'n_acc'):>9.0f} {g('ABC-OASIS', 'n_acc'):>9.0f} | "
            f"{g('REJ-ABC', 'mean_err'):>7.3f} {g('ABC-OASIS', 'mean_err'):>7.3f} | "
            f"{g('ABC-OASIS', 'region_mass'):>11.3f} {g('ABC-OASIS', 'region_frac'):>11.3f}"
        )
    return "\n".join(out)


def _to_ket_qua_rows(rows: List[Dict[str, str]], owners: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Convert internal detailed rows to the mandatory 7-column `ket_qua.csv` schema."""
    out: List[Dict[str, Any]] = []
    for r in rows:
        owner_val = (owners or {}).get(r["method"], r.get("owner", ""))
        parts = [
            f"obs={r.get('obs', '')}",
            f"seed={r.get('seed', '')}",
            f"n_acc={r.get('n_acc', '')}",
            f"mean_err={float(r['mean_err']):.6f}" if r.get("mean_err", "") not in ("", "nan") else "mean_err=nan",
            f"eps={float(r['eps']):.6g}" if r.get("eps", "") != "" else "eps=",
        ]
        if r.get("region_mass", "") != "":
            parts.append(f"region_mass={float(r['region_mass']):.4f}")
        if r.get("region_frac", "") != "":
            parts.append(f"region_frac={float(r['region_frac']):.4f}")
        if owner_val:
            parts.append(f"phu_trach={owner_val}")

        out.append({
            "phuong_an": r["method"],
            "bai_toan": r["problem"],
            "kich_co": int(r["budget"]),
            "sai_so": f"{float(r['c2st']):.6f}",
            "thoi_gian_s": f"{float(r['time_s']):.6f}",
            "bo_nho_byte": int(float(r["peak_mem_bytes"])) if r.get("peak_mem_bytes", "") != "" else "",
            "ghi_chu": ";".join(parts),
        })
    return out


def export_summary(cfg_dict: Optional[Dict[str, Any]] = None) -> str:
    """Write all global outputs in results/ (ket_qua.csv, summary.csv, SUMMARY.txt, CI/complexity tables & figures)."""
    from .analysis import (
        export_complexity_table_and_figure,
        export_error_and_ci_table,
        generate_main_result_figure,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect_all_rows()
    text = format_summary_table(rows)
    (RESULTS_DIR / "SUMMARY.txt").write_text(text + "\n", encoding="utf-8")

    owners_map = (cfg_dict or {}).get("owners")
    if owners_map:
        for r in rows:
            if r.get("method") in owners_map:
                r["owner"] = owners_map[r["method"]]

    # Detailed full CSV
    with open(RESULTS_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Mandatory 7-column `results/ket_qua.csv` (Section 5.3)
    kq_rows = _to_ket_qua_rows(rows, owners=owners_map)
    with open(RESULTS_DIR / "ket_qua.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=KET_QUA_FIELDS)
        writer.writeheader()
        writer.writerows(kq_rows)

    exp_cfg = (cfg_dict or {}).get("experiment", {})
    unc_cfg = (cfg_dict or {}).get("uncertainty", {})
    budgets_present = sorted({int(r["budget"]) for r in rows}) if rows else [10000]
    target_b = int(exp_cfg.get("main_budget", max(budgets_present)))
    if target_b not in budgets_present and budgets_present:
        target_b = max(budgets_present)

    ci_rows = export_error_and_ci_table(
        rows,
        RESULTS_DIR / "phan_tich_sai_so_va_ci.csv",
        target_budget=target_b,
        level=float(unc_cfg.get("confidence_level", 0.95)),
        n_resamples=int(unc_cfg.get("bootstrap_resamples", 2000)),
        seed=int(unc_cfg.get("bootstrap_seed", 2026)),
    )
    export_complexity_table_and_figure(
        rows,
        RESULTS_DIR / "do_phuc_tap.csv",
        RESULTS_DIR / "complexity_scaling.png",
    )
    generate_main_result_figure(
        ci_rows,
        RESULTS_DIR / "main_result.png",
        target_budget=target_b,
    )
    return text
