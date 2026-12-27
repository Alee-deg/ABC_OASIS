"""P06 - Gaussian Mixture (sbibm).  theta ~ U(-10,10)^2; x ~ 0.5 N(theta, I) + 0.5 N(theta, 0.01 I).
Exact posterior: the same mixture centred at x, truncated to the box."""

import numpy as np

from abc_si.base import Problem


class Gaussian_Mixture(Problem):
    name = "P06_Gaussian_Mixture"
    param_names = ["theta1", "theta2"]
    box = np.array([[-10.0, 10.0], [-10.0, 10.0]])
    region_quantile = 0.15

    def sample_prior(self, n, rng):
        return rng.uniform(-10.0, 10.0, size=(n, 2))

    def sample_noise(self, n, rng):
        return np.column_stack([rng.standard_normal((n, 2)), rng.random(n)])   # z1, z2, component u

    def apply_noise(self, core, noise):
        sd = np.where(noise[:, 2] < 0.5, 1.0, 0.1)[:, None]
        return core + sd * noise[:, :2]

    def reference(self, x_obs, n, rng):
        out, got = [], 0
        for _ in range(200):
            sd = np.where(rng.random(200_000) < 0.5, 1.0, 0.1)[:, None]
            Z = x_obs + sd * rng.standard_normal((200_000, 2))
            Z = Z[self.in_box(Z)]
            out.append(Z)
            got += len(Z)
            if got >= n:
                break
        return np.vstack(out)[:n]


def make_problem():
    return Gaussian_Mixture()
