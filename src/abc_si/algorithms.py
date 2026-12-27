"""ABC-rejection and the two-stage ABC-OASIS.

ABC-OASIS (valid for stochastic simulators):
  Stage 1  Learn a *region* with OASIS.  Forward function (common random numbers, deterministic):
               F(theta) = (1/K) sum_k rho( S(sim(theta, u_k)), S(x_obs) ),   U = [0, delta]
           so P = F^{-1}(U) is a set inversion problem.  delta is the `region_quantile`
           quantile of F over the initial space-filling points.
  Stage 2  Draw FRESH prior samples (independent of the active points), keep those inside the
           learned region (the SVM is free), simulate them once, accept if rho <= eps.
           This is ABC-rejection restricted to the region -> unbiased for the posterior
           truncated to the region.  The active-learning points are never used as samples.

Both methods use the SAME eps and the SAME total simulation budget B (stage 1 counts K
simulations per evaluated theta; stage 2 counts one per candidate).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.stats import qmc

from . import OASIS_PATH  # noqa: F401  (adds OASIS to sys.path)
from .base import Problem


@dataclass
class Calib:
    s_obs: np.ndarray
    scale: np.ndarray
    pilot_dists: np.ndarray   # sorted

    def dist(self, S: np.ndarray) -> np.ndarray:
        return np.linalg.norm((S - self.s_obs) / self.scale, axis=1)

    def epsilon(self, budget: int, n_target: int = 100) -> float:
        """Benchmark-style tolerance: the n_target/budget quantile of prior-predictive distances."""
        q = min(1.0, n_target / float(budget))
        return float(np.quantile(self.pilot_dists, q))


def calibrate(problem: Problem, x_obs: np.ndarray, rng: np.random.Generator, n_pilot: int = 50_000,
              batch: int = 20_000) -> Calib:
    """Pilot prior simulations -> summary scale (MAD) and distance distribution.  Not counted in budgets."""
    s_obs = problem.summary(np.asarray(x_obs)[None])[0]
    S_list, done = [], 0
    while done < n_pilot:
        m = min(batch, n_pilot - done)
        th = problem.sample_prior(m, rng)
        S_list.append(problem.summary(problem.simulate(th, problem.sample_noise(m, rng))))
        done += m
    S = np.vstack(S_list)
    S = np.nan_to_num(S, nan=1e6, posinf=1e6, neginf=-1e6)
    mad = np.median(np.abs(S - np.median(S, axis=0)), axis=0) * 1.4826
    mad[mad < 1e-12] = 1.0
    cal = Calib(s_obs=s_obs, scale=mad, pilot_dists=np.empty(0))
    cal.pilot_dists = np.sort(cal.dist(S))
    return cal


def _sim_dist(problem: Problem, calib: Calib, th: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    S = problem.summary(problem.simulate(th, problem.sample_noise(len(th), rng)))
    return calib.dist(np.nan_to_num(S, nan=1e6, posinf=1e6, neginf=-1e6))


def abc_rejection(problem: Problem, calib: Calib, eps: float, budget: int, rng: np.random.Generator,
                  batch: int = 20_000) -> Dict:
    t0, acc, done = time.perf_counter(), [], 0
    while done < budget:
        m = min(batch, budget - done)
        th = problem.sample_prior(m, rng)
        acc.append(th[_sim_dist(problem, calib, th, rng) <= eps])
        done += m
    samples = np.vstack(acc) if acc else np.empty((0, problem.dim))
    return {"samples": samples, "n_sims": budget, "time": time.perf_counter() - t0}


class CRN:
    """Deterministic forward map F(theta) = mean_k rho(S(sim(theta, u_k)), S(x_obs))."""

    def __init__(self, problem: Problem, calib: Calib, K: int, rng: np.random.Generator):
        self.problem, self.calib, self.K = problem, calib, K
        self.noises = [problem.sample_noise(1, rng) for _ in range(K)]
        self.n_evals = 0

    def __call__(self, th: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(th)
        core = self.problem.core(th)
        acc = np.zeros(len(th))
        for nz in self.noises:
            S = self.problem.summary(self.problem.apply_noise(core, nz))
            acc += self.calib.dist(np.nan_to_num(S, nan=1e6, posinf=1e6, neginf=-1e6))
        self.n_evals += len(th)
        return acc / self.K


def abc_oasis(problem: Problem, calib: Calib, eps: float, budget: int, rng: np.random.Generator,
              n_crn: int = 8, stage1_fraction: float = 0.4, max_total: int = 250,
              init_fraction: float = 0.4, min_init: int = 10, max_prior_draws: int = 1_000_000,
              chunk: int = 50_000, seed: int = 0) -> Dict:
    from oasis import BoxDomain, BoxTargetSet, OASIS, OASISConfig, SetInversionOracle

    t0 = time.perf_counter()
    d = problem.dim
    n_total = int(min(max_total, stage1_fraction * budget / n_crn))
    n_init = int(max(min_init, init_fraction * n_total))
    n_total = max(n_total, n_init + 1)

    crn = CRN(problem, calib, n_crn, rng)
    domain = BoxDomain(problem.box)
    X0 = domain.sample(n_init, strategy="lhs", rng=rng)
    F0 = crn(X0)
    delta = float(np.quantile(F0, problem.region_quantile))
    y0 = np.where(F0 <= delta, 1, -1)

    oracle = SetInversionOracle(crn, BoxTargetSet.interval(0.0, delta), vectorized=True)
    cfg = OASISConfig(n_initial=n_init, n_total=n_total, init_sampling="lhs", random_state=seed)
    learner = OASIS(domain, oracle, cfg)
    res = learner.fit(X_init=X0, y_init=y0)
    clf = res.classifier
    stage1_sims = crn.n_evals * n_crn
    t_stage1 = time.perf_counter() - t0

    # ---- stage 2: fresh prior samples filtered by the (free) classifier, then simulated once ----
    remaining = max(0, budget - stage1_sims)
    acc, sims, draws, n_in = [], 0, 0, 0
    while sims < remaining and draws < max_prior_draws:
        th = problem.sample_prior(chunk, rng)
        draws += chunk
        inb = problem.in_box(th)
        keep = np.zeros(len(th), dtype=bool)
        if inb.any():
            keep[inb] = np.atleast_1d(clf.predict(th[inb])) == 1
        th_in = th[keep]
        n_in += len(th_in)
        th_in = th_in[: remaining - sims]
        if len(th_in):
            acc.append(th_in[_sim_dist(problem, calib, th_in, rng) <= eps])
            sims += len(th_in)
    samples = np.vstack(acc) if acc else np.empty((0, d))

    out = {"samples": samples, "n_sims": stage1_sims + sims, "stage1_sims": stage1_sims,
           "n_prior_draws": draws, "region_frac": n_in / max(draws, 1), "delta": delta,
           "n_total": n_total, "n_init": n_init, "time": time.perf_counter() - t0,
           "time_stage1": t_stage1, "X": res.X, "y": res.y, "clf": clf}
    return out
