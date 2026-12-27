"""Problem API shared by every experiment.

A simulator is split into a deterministic `core(theta)` and a cheap `apply_noise(core, noise)`.
This split makes common random numbers (CRN) exact: for fixed noise draws the map
theta -> simulated data is a deterministic function, which is what OASIS (set inversion)
requires of a forward function F.  `noise` must broadcast over rows: shape (1, ...) or (n, ...).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class Problem:
    name = "problem"
    param_names: Optional[list] = None
    box: np.ndarray = None          # (d, 2) working domain handed to OASIS
    bounded_prior = True            # True -> KDE resampling is restricted to `box`
    region_quantile = 0.25          # share of initial points labelled "inside" by OASIS

    @property
    def dim(self) -> int:
        return int(self.box.shape[0])

    # ---- model -------------------------------------------------------------------------
    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def sample_noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def core(self, theta: np.ndarray) -> np.ndarray:
        return theta

    def apply_noise(self, core: np.ndarray, noise: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def simulate(self, theta: np.ndarray, noise: np.ndarray) -> np.ndarray:
        return self.apply_noise(self.core(theta), noise)

    def summary(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return x.reshape(x.shape[0], -1)

    # ---- data & ground truth ---------------------------------------------------------------
    def draw_observation(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        th = self.sample_prior(1, rng)
        x = self.simulate(th, self.sample_noise(1, rng))
        return th[0], x[0]

    def reference(self, x_obs: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """Samples from the exact (likelihood-based) posterior."""
        raise NotImplementedError

    # ---- helpers -------------------------------------------------------------------------
    def in_box(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(theta)
        return np.all((th >= self.box[:, 0]) & (th <= self.box[:, 1]), axis=1)


def grid_posterior_samples(logp: np.ndarray, axes, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a 2-D grid posterior (cell-uniform jitter). logp has shape (len(ax0), len(ax1))."""
    p = np.exp(logp - logp.max())
    p = (p / p.sum()).ravel()
    idx = rng.choice(p.size, size=n, p=p)
    i, j = np.unravel_index(idx, logp.shape)
    h0 = axes[0][1] - axes[0][0]
    h1 = axes[1][1] - axes[1][0]
    lo = np.array([axes[0][0], axes[1][0]])
    hi = np.array([axes[0][-1], axes[1][-1]])
    out = np.column_stack([axes[0][i] + (rng.random(n) - 0.5) * h0, axes[1][j] + (rng.random(n) - 0.5) * h1])
    return np.clip(out, lo, hi)
