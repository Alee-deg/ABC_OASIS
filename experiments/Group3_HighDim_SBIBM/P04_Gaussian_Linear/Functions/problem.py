"""P04 - Gaussian Linear (sbibm).  theta ~ N(0, 0.1 I_10); x|theta ~ N(theta, 0.1 I_10); x in R^10.
Exact posterior N(x/2, 0.05 I)."""

import numpy as np

from abc_si.base import Problem

D, VAR = 10, 0.1


class Gaussian_Linear(Problem):
    name = "P04_Gaussian_Linear"
    param_names = [f"theta{i + 1}" for i in range(D)]
    box = np.tile(np.array([[-3.5 * np.sqrt(VAR), 3.5 * np.sqrt(VAR)]]), (D, 1))
    bounded_prior = False
    region_quantile = 0.3

    def sample_prior(self, n, rng):
        return np.sqrt(VAR) * rng.standard_normal((n, D))

    def sample_noise(self, n, rng):
        return rng.standard_normal((n, D))

    def apply_noise(self, core, noise):
        return core + np.sqrt(VAR) * noise

    def reference(self, x_obs, n, rng):
        return x_obs / 2.0 + np.sqrt(0.05) * rng.standard_normal((n, D))


def make_problem():
    return Gaussian_Linear()
