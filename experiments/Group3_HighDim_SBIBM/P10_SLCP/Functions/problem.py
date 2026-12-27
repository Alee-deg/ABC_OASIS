"""P10 - SLCP (sbibm).  theta ~ U(-3,3)^5; x = 4 iid 2-D points ~ N(m, S):
m=(th1,th2), s1=th3^2, s2=th4^2, rho=tanh(th5), S=[[s1^2, rho s1 s2],[rho s1 s2, s2^2]].  x in R^8.
Posterior has 4 symmetric modes (signs of th3, th4).
Reference: sampling-importance-resampling from the prior with 2e7 likelihood evaluations,
allocated hierarchically over chunks (keeps duplicates low)."""

import numpy as np

from abc_si.base import Problem


def loglik(th, pts):
    m = th[:, :2]
    s1, s2 = th[:, 2] ** 2 + 1e-12, th[:, 3] ** 2 + 1e-12
    rho = np.tanh(th[:, 4])
    om = 1.0 - rho**2
    ll = np.zeros(len(th))
    for i in range(4):
        u1 = (pts[i, 0] - m[:, 0]) / s1
        u2 = (pts[i, 1] - m[:, 1]) / s2
        ll += -np.log(2 * np.pi * s1 * s2 * np.sqrt(om)) - (u1**2 - 2 * rho * u1 * u2 + u2**2) / (2 * om)
    return ll


class SLCP(Problem):
    name = "P10_SLCP"
    param_names = [f"theta{i + 1}" for i in range(5)]
    box = np.tile(np.array([[-3.0, 3.0]]), (5, 1))
    region_quantile = 0.15

    def sample_prior(self, n, rng):
        return rng.uniform(-3.0, 3.0, size=(n, 5))

    def sample_noise(self, n, rng):
        return rng.standard_normal((n, 4, 2))

    def apply_noise(self, core, noise):
        s1 = core[:, 2:3] ** 2
        s2 = core[:, 3:4] ** 2
        rho = np.tanh(core[:, 4:5])
        z1, z2 = noise[:, :, 0], noise[:, :, 1]
        x1 = core[:, 0:1] + s1 * z1
        x2 = core[:, 1:2] + s2 * (rho * z1 + np.sqrt(1 - rho**2) * z2)
        return np.stack([x1, x2], axis=2).reshape(len(x1), 8)

    def reference(self, x_obs, n, rng, n_draws=20_000_000, chunk=1_000_000):
        pts = np.asarray(x_obs).reshape(4, 2)
        keep_th, keep_lw = [], []
        for _ in range(n_draws // chunk):
            th = rng.uniform(-3, 3, size=(chunk, 5))
            lw = loglik(th, pts)
            top = np.argsort(lw)[-20000:]                 # only the heavy tail can matter
            keep_th.append(th[top]); keep_lw.append(lw[top])
        th = np.vstack(keep_th); lw = np.concatenate(keep_lw)
        w = np.exp(lw - lw.max())
        idx = rng.choice(len(th), size=n, p=w / w.sum())
        return th[idx]


def make_problem():
    return SLCP()
