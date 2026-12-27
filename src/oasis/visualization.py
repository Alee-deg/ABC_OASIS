"""Visualization utilities for 2D set-inversion regions, active samples, and slices.

Responsibility:
    Produces publication-style figures corresponding to Figures 2, 3, 5, 6, 7, and 8
    of Nguyen et al. (2021):
    - Side-by-side Ground Truth vs OASIS reconstructed pre-image `P = F^{-1}(U)`
    - Spatial distribution of initial passive samples vs actively queried boundary points
    - 2D cross-sectional slices of high-dimensional pre-images (`s >= 3`)
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Optional, Sequence, Tuple, Union

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-oasis"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from .active_learner import OASISResult
from .domain import StateSpace
from .oracle import SetInversionOracle


_REGION_CMAP = ListedColormap(["#0022ff", "#ff1100"])  # Blue (-1 outside), Red (+1 inside)


def plot_2d_comparison(
    result: OASISResult,
    domain: StateSpace,
    ground_truth_oracle: SetInversionOracle,
    resolution: int = 301,
    title: str = "Set Inversion",
    xlabel: str = "x1",
    ylabel: str = "x2",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot 3-panel comparison: Ground Truth, OASIS Reconstruction, and Active Samples."""
    if domain.dim != 2:
        raise ValueError(f"plot_2d_comparison requires a 2D domain, got dim={domain.dim}.")

    grid_X, axes = domain.meshgrid(resolution=resolution)
    xx, yy = np.meshgrid(axes[0], axes[1], indexing="ij")

    y_true = np.atleast_1d(ground_truth_oracle(grid_X)).reshape(xx.shape)
    psi_pred = result.decision_function(grid_X).reshape(xx.shape)
    y_pred = np.where(psi_pred > 0.0, 1, -1)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    # Panel 1: Ground Truth
    axs[0].pcolormesh(xx, yy, y_true, cmap=_REGION_CMAP, vmin=-1, vmax=1, shading="auto")
    axs[0].set_title(f"{title} — Ground Truth")
    axs[0].set_xlabel(xlabel)
    axs[0].set_ylabel(ylabel)

    # Panel 2: OASIS Reconstructed Pre-image
    axs[1].pcolormesh(xx, yy, y_pred, cmap=_REGION_CMAP, vmin=-1, vmax=1, shading="auto")
    axs[1].set_title(f"{title} — OASIS (N={len(result.X)})")
    axs[1].set_xlabel(xlabel)
    axs[1].set_ylabel(ylabel)

    # Panel 3: Initial vs Actively Sampled Points + Manifold psi_N(x) = 0
    axs[2].contour(xx, yy, psi_pred, levels=[0.0], colors="#1b8a2e", linewidths=1.8)
    X_init, y_init = result.X_initial, result.y_initial
    X_act, y_act = result.X_active, result.y_active

    axs[2].scatter(
        X_init[y_init == -1, 0],
        X_init[y_init == -1, 1],
        c="#1f5bff",
        s=16,
        alpha=0.55,
        marker="o",
        label="Initial (-1)",
    )
    axs[2].scatter(
        X_init[y_init == 1, 0],
        X_init[y_init == 1, 1],
        c="#ff2a1a",
        s=16,
        alpha=0.55,
        marker="o",
        label="Initial (+1)",
    )
    if len(X_act) > 0:
        axs[2].scatter(
            X_act[y_act == -1, 0],
            X_act[y_act == -1, 1],
            c="#0018a8",
            s=22,
            marker="^",
            label="Active (-1)",
        )
        axs[2].scatter(
            X_act[y_act == 1, 0],
            X_act[y_act == 1, 1],
            c="#b80000",
            s=22,
            marker="^",
            label="Active (+1)",
        )

    axs[2].set_xlim(float(domain.bounds[0, 0]), float(domain.bounds[0, 1]))
    axs[2].set_ylim(float(domain.bounds[1, 0]), float(domain.bounds[1, 1]))
    axs[2].set_title(f"{title} — Sampled Points & ∂P")
    axs[2].set_xlabel(xlabel)
    axs[2].set_ylabel(ylabel)
    axs[2].legend(loc="upper right", fontsize=8, framealpha=0.85)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)

    return fig


def plot_2d_slice(
    result: OASISResult,
    domain: StateSpace,
    axes_indices: Tuple[int, int] = (0, 1),
    fixed_values: Optional[Sequence[float]] = None,
    resolution: int = 201,
    title: str = "High-D Pre-image 2D Slice",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Visualize a 2D cross-section of a high-dimensional OASIS classifier (`s >= 3`)."""
    i, j = axes_indices
    if not (0 <= i < domain.dim and 0 <= j < domain.dim and i != j):
        raise ValueError(f"Invalid slice axes {axes_indices} for dim={domain.dim}.")

    base = (
        np.asarray(fixed_values, dtype=float)
        if fixed_values is not None
        else domain.center.copy()
    )
    ax_i = np.linspace(float(domain.bounds[i, 0]), float(domain.bounds[i, 1]), resolution)
    ax_j = np.linspace(float(domain.bounds[j, 0]), float(domain.bounds[j, 1]), resolution)
    xx, yy = np.meshgrid(ax_i, ax_j, indexing="ij")

    pts = np.tile(base, (xx.size, 1))
    pts[:, i] = xx.ravel()
    pts[:, j] = yy.ravel()

    psi = result.decision_function(pts).reshape(xx.shape)
    pred = np.where(psi > 0.0, 1, -1)

    fig, ax = plt.subplots(figsize=(5.5, 4.8), constrained_layout=True)
    ax.pcolormesh(xx, yy, pred, cmap=_REGION_CMAP, vmin=-1, vmax=1, shading="auto")
    ax.contour(xx, yy, psi, levels=[0.0], colors="white", linewidths=1.5)
    ax.set_title(title)
    ax.set_xlabel(f"x_{i + 1}")
    ax.set_ylabel(f"x_{j + 1}")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)

    return fig
