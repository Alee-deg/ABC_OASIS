"""P14 - Lotka-Volterra, 2-parameter version (Toni et al. 2009).
dx/dt = a x - x y ,  dy/dt = b x y - y ,  (x0, y0) = (1, 0.5),  theta=(a,b) ~ U(0,3)^2.
Data: x(t), y(t) at t = 1.1, 2.4, 3.9, 5.7, 7.5, 9.6, 11.9, 14.5 plus N(0, 0.5^2) noise -> x in R^16.
Trajectories use a vectorised RK4 (dt=0.01).  Exact posterior from the Gaussian likelihood on a 2-D grid."""

import numpy as np

from abc_si.base import Problem, grid_posterior_samples

SIGMA, DT = 0.5, 0.01
T_OBS = np.array([1.1, 2.4, 3.9, 5.7, 7.5, 9.6, 11.9, 14.5])
IDX = {int(round(t / DT)): k for k, t in enumerate(T_OBS)}
N_STEPS = int(round(T_OBS[-1] / DT))


def lv_traj(th):
    a, b = th[:, 0], th[:, 1]
    n = len(a)
    x, y = np.ones(n), np.full(n, 0.5)
    ox, oy = np.empty((n, 8)), np.empty((n, 8))
    f = lambda x, y: (a * x - x * y, b * x * y - y)
    with np.errstate(all="ignore"):
        for step in range(1, N_STEPS + 1):
            k1x, k1y = f(x, y)
            k2x, k2y = f(x + 0.5 * DT * k1x, y + 0.5 * DT * k1y)
            k3x, k3y = f(x + 0.5 * DT * k2x, y + 0.5 * DT * k2y)
            k4x, k4y = f(x + DT * k3x, y + DT * k3y)
            x = x + DT / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            y = y + DT / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
            if step in IDX:
                ox[:, IDX[step]], oy[:, IDX[step]] = x, y
    return np.nan_to_num(np.concatenate([ox, oy], axis=1), nan=1e6, posinf=1e6, neginf=-1e6)


class Lotka_Volterra(Problem):
    name = "P14_Lotka_Volterra"
    param_names = ["a", "b"]
    box = np.array([[0.0, 3.0], [0.0, 3.0]])
    region_quantile = 0.15

    def sample_prior(self, n, rng):
        return rng.uniform(0.0, 3.0, size=(n, 2))

    def core(self, theta):
        return lv_traj(theta)

    def sample_noise(self, n, rng):
        return rng.standard_normal((n, 16))

    def apply_noise(self, core, noise):
        return core + SIGMA * noise

    def draw_observation(self, rng):
        while True:                                    # avoid pathological, exploding trajectories
            th = self.sample_prior(1, rng)
            tr = lv_traj(th)
            if np.abs(tr).max() < 30:
                return th[0], (tr + SIGMA * rng.standard_normal((1, 16)))[0]

    def reference(self, x_obs, n, rng):
        g = np.linspace(0.0, 3.0, 201)
        G = np.array([[a, b] for a in g for b in g])
        tr = lv_traj(G)
        logp = -np.sum((tr - x_obs) ** 2, axis=1) / (2 * SIGMA**2)
        return grid_posterior_samples(logp.reshape(201, 201), (g, g), n, rng)


def make_problem():
    return Lotka_Volterra()
