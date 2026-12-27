"""P01 - Bernoulli-Beta.  theta = P(heads) ~ U(0,1); N=20 tosses; summary = #heads.
Exact posterior: Beta(1+k, 1+N-k).  Distance |k_sim - k_obs|."""

import numpy as np
from scipy.stats import beta as beta_dist

from abc_si.base import Problem

N_TOSS = 20


class Bernoulli_Beta(Problem):
    name = "P01_Bernoulli_Beta"
    param_names = ["theta"]
    box = np.array([[0.0, 1.0]])
    region_quantile = 0.4

    def sample_prior(self, n, rng):
        return rng.random((n, 1))

    def sample_noise(self, n, rng):
        return rng.random((n, N_TOSS))

    def apply_noise(self, core, noise):
        return (noise < core).sum(axis=1, keepdims=True).astype(float)

    def reference(self, x_obs, n, rng):
        k = int(round(float(x_obs[0])))
        return beta_dist.rvs(1 + k, 1 + N_TOSS - k, size=(n, 1), random_state=rng)


def make_problem():
    return Bernoulli_Beta()
