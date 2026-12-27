"""Evaluation: C2ST (Lueckmann et al. 2021), KDE resampling, normalised mean error."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neural_network import MLPClassifier


def kde_resample(samples: np.ndarray, n: int, rng: np.random.Generator,
                 box: Optional[np.ndarray] = None, max_tries: int = 60) -> Optional[np.ndarray]:
    """Gaussian-KDE resampling (Scott bandwidth), as the benchmark does for ABC outputs.

    Returns None if fewer than 2 samples exist (the method failed to produce a posterior).
    """
    X = np.asarray(samples, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        return None
    m, d = X.shape
    cov = np.atleast_2d(np.cov(X.T))
    cov = cov + np.eye(d) * 1e-9 * max(float(np.trace(cov)) / d, 1e-12)
    h = m ** (-1.0 / (d + 4))
    L = np.linalg.cholesky(h * h * cov)
    out, got = [], 0
    for _ in range(max_tries):
        Z = X[rng.integers(0, m, size=2 * n)] + rng.standard_normal((2 * n, d)) @ L.T
        if box is not None:
            Z = Z[np.all((Z >= box[:, 0]) & (Z <= box[:, 1]), axis=1)]
        out.append(Z)
        got += len(Z)
        if got >= n:
            break
    return np.vstack(out)[:n] if got else X


def c2st(X: np.ndarray, Y: np.ndarray, seed: int = 0, n_folds: int = 5) -> float:
    """Classifier two-sample test accuracy (0.5 = indistinguishable, 1.0 = fully separable)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    d = X.shape[1]
    Z = np.vstack([X, Y])
    mu, sd = Y.mean(0), Y.std(0) + 1e-12
    Z = (Z - mu) / sd
    lab = np.r_[np.zeros(len(X)), np.ones(len(Y))]
    clf = MLPClassifier(hidden_layer_sizes=(10 * d, 10 * d), max_iter=300, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sc = cross_val_score(clf, Z, lab, cv=KFold(n_folds, shuffle=True, random_state=seed), scoring="accuracy")
    return float(np.mean(sc))


def norm_mean_error(samples: np.ndarray, ref: np.ndarray) -> float:
    """||mean(samples) - mean(ref)|| in units of the reference std, averaged over dimensions."""
    if samples is None or len(samples) == 0:
        return float("nan")
    s = ref.std(0) + 1e-12
    return float(np.linalg.norm((samples.mean(0) - ref.mean(0)) / s) / np.sqrt(ref.shape[1]))
