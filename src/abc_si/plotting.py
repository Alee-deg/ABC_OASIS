"""Figures from saved results (Points/*.pkl and CSV/results.csv)."""

from __future__ import annotations

import csv
import glob
import os
import pickle
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-abcsi"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_results(problem_name: str, out_dir: str, param_names=None):
    fig_dir = os.path.join(out_dir, "Figures")
    os.makedirs(fig_dir, exist_ok=True)

    for pk in sorted(glob.glob(os.path.join(out_dir, "Points", "points_B*.pkl"))):
        with open(pk, "rb") as f:
            P = pickle.load(f)
        ref, rej, oas = P["ref"], P["REJ-ABC"], P["ABC-OASIS"]
        d = ref.shape[1]
        B = P["budget"]
        pnames = param_names or P.get("param_names") or [f"theta{i+1}" for i in range(d)]
        if d == 1:
            fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
            lo = min(ref.min(), rej.min() if len(rej) else ref.min(), oas.min() if len(oas) else ref.min())
            hi = max(ref.max(), rej.max() if len(rej) else ref.max(), oas.max() if len(oas) else ref.max())
            bins = np.linspace(lo, hi, 40)
            if "psi_1d" in P:
                gx, psi1 = P["psi_1d"]
                ax.fill_between(gx, 0, 1, where=(psi1 >= 0), color="limegreen", alpha=0.13,
                                transform=ax.get_xaxis_transform(), label="OASIS region (psi >= 0)")
            ax.hist(ref[:, 0], bins, density=True, color="0.82", label="exact posterior")
            if len(rej):
                ax.hist(rej[:, 0], bins, density=True, histtype="step", lw=1.8, color="tab:blue", label=f"REJ-ABC (n={len(rej)})")
            if len(oas):
                ax.hist(oas[:, 0], bins, density=True, histtype="step", lw=1.8, color="tab:red", label=f"ABC-OASIS (n={len(oas)})")
            if "oasis_stage1" in P:
                X, y = P["oasis_stage1"]
                ax.scatter(X[y > 0, 0], np.zeros(np.sum(y > 0)), marker="|", s=45, c="#2ca02c", label="stage-1 inside")
            ax.axvline(P["theta_true"][0], color="k", ls="--", lw=1, label="theta_true")
            ax.set_xlabel(pnames[0]); ax.set_ylabel("density")
            ax.legend(fontsize=7.5)
        else:
            fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True, sharex=True, sharey=True)
            for a, (title, S, col) in zip(ax, [("REJ-ABC", rej, "tab:blue"), ("ABC-OASIS", oas, "tab:red")] + [("OASIS stage-1 points", None, None)]):
                a.scatter(ref[:, 0], ref[:, 1], s=4, c="0.82", label="exact posterior")
                if S is not None and len(S):
                    a.scatter(S[:, 0], S[:, 1], s=7, c=col, alpha=0.6, label=f"{title} (n={len(S)})")
                elif S is None and "oasis_stage1" in P:
                    X, y = P["oasis_stage1"]
                    a.scatter(X[y < 0, 0], X[y < 0, 1], s=8, c="#7a9cff", label="outside")
                    a.scatter(X[y > 0, 0], X[y > 0, 1], s=8, c="#d62728", label="inside")
                if "psi_grid" in P:
                    gx, gy, psi = P["psi_grid"]
                    a.contour(gx, gy, psi.T, levels=[0], colors="green", linewidths=1.6)
                a.scatter(*P["theta_true"][:2], marker="*", s=120, c="k")
                a.set_title(title if d == 2 else f"{title} ({pnames[0]}, {pnames[1]} proj.)")
                a.set_xlabel(pnames[0])
                a.legend(fontsize=7, loc="upper right")
            ax[0].set_ylabel(pnames[1])
        fig.suptitle(f"{problem_name}  budget={B}  eps={P['eps']:.3g}")
        fig.savefig(os.path.join(fig_dir, f"posterior_B{B}.png"), dpi=140)
        plt.close(fig)

    csv_path = os.path.join(out_dir, "CSV", "results.csv")
    if os.path.exists(csv_path):
        rows = list(csv.DictReader(open(csv_path)))
        budgets = sorted({int(r["budget"]) for r in rows})
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
        for m, c in (("REJ-ABC", "tab:blue"), ("ABC-OASIS", "tab:red")):
            for k, key, lab in ((0, "c2st", "C2ST (lower = better, 0.5 ideal)"), (1, "mean_err", "normalised mean error"), (2, "n_acc", "accepted samples")):
                mu, sd = [], []
                for b in budgets:
                    v = np.array([float(r[key]) for r in rows if int(r["budget"]) == b and r["method"] == m])
                    mu.append(np.nanmean(v)); sd.append(np.nanstd(v))
                ax[k].errorbar(budgets, mu, yerr=sd, marker="o", color=c, label=m, capsize=3)
                ax[k].set_xscale("log"); ax[k].set_xlabel("simulation budget"); ax[k].set_title(lab, fontsize=9)
        ax[2].set_yscale("log")
        ax[0].legend()
        fig.suptitle(problem_name)
        fig.savefig(os.path.join(fig_dir, "metrics_vs_budget.png"), dpi=140)
        plt.close(fig)
