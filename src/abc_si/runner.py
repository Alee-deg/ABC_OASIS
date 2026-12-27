"""Experiment loop: runs REJ-ABC and two-stage ABC-OASIS at equal epsilon and equal
simulation budget, scores deterministically against the exact posterior, tracks peak
memory, and writes CSV + pickled points.
"""

from __future__ import annotations

import csv
import os
import pickle
import resource
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from .algorithms import abc_oasis, abc_rejection, calibrate
from .metrics import c2st, kde_resample, norm_mean_error


@dataclass
class ExperimentConfig:
    budgets: List[int] = field(default_factory=lambda: [500, 1000, 3000, 10000])
    n_obs: int = 5
    n_crn: int = 8
    stage1_fraction: float = 0.4
    max_total_1d: int = 80
    max_total: int = 250
    init_fraction: float = 0.4
    min_init: int = 10
    max_prior_draws: int = 1_000_000
    chunk: int = 50_000
    n_target_accept: int = 100
    n_ref: int = 1000
    n_eval: int = 1000
    n_pilot: int = 50_000
    seed: int = 2026
    owners: Dict[str, str] = field(
        default_factory=lambda: {"REJ-ABC": "Thanh_vien_1", "ABC-OASIS": "Thanh_vien_2"}
    )

    @classmethod
    def from_yaml_dict(cls, cfg_dict: Dict[str, Any]) -> "ExperimentConfig":
        proj = cfg_dict.get("project", {})
        exp = cfg_dict.get("experiment", {})
        oas = cfg_dict.get("oasis", {})
        owners = cfg_dict.get("owners", {"REJ-ABC": "Thanh_vien_1", "ABC-OASIS": "Thanh_vien_2"})
        n_ref = int(exp.get("n_ref", 1000))
        return cls(
            budgets=[int(b) for b in exp.get("budgets", [500, 1000, 3000, 10000])],
            n_obs=int(exp.get("n_obs", 5)),
            n_crn=int(oas.get("n_crn", 8)),
            stage1_fraction=float(oas.get("stage1_fraction", 0.4)),
            max_total_1d=int(oas.get("max_total_1d", 80)),
            max_total=int(oas.get("max_total", 250)),
            init_fraction=float(oas.get("init_fraction", 0.4)),
            min_init=int(oas.get("min_init", 10)),
            max_prior_draws=int(oas.get("max_prior_draws", 1_000_000)),
            chunk=int(oas.get("chunk", 50_000)),
            n_target_accept=int(exp.get("n_target_accept", 100)),
            n_ref=n_ref,
            n_eval=n_ref,
            n_pilot=int(exp.get("n_pilot", 50_000)),
            seed=int(proj.get("seed", 2026)),
            owners=dict(owners),
        )


FIELDS = [
    "problem",
    "obs",
    "seed",
    "budget",
    "method",
    "owner",
    "eps",
    "n_sims",
    "n_acc",
    "c2st",
    "mean_err",
    "time_s",
    "peak_mem_bytes",
    "region_frac",
    "region_mass",
    "stage1_sims",
    "n_prior_draws",
    "n_active_total",
]


def _run_with_peak_memory(fn):
    """Execute `fn()` and return `(result, peak_rss_bytes)` with zero interpreter overhead."""
    res = fn()
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(ru) if sys.platform == "darwin" else int(ru) * 1024
    return res, peak_bytes


def _score(problem, samples, ref, rng, seed):
    box = problem.box if problem.bounded_prior else None
    rs = kde_resample(samples, len(ref), rng, box)
    c = 1.0 if rs is None else c2st(rs, ref, seed=seed)
    return c, norm_mean_error(samples, ref)


def run_experiment(make_problem, cfg: ExperimentConfig, out_dir: str, verbose: bool = True):
    problem = make_problem()
    os.makedirs(os.path.join(out_dir, "CSV"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "Points"), exist_ok=True)
    csv_path = os.path.join(out_dir, "CSV", "results.csv")
    rows = []

    max_total_eff = cfg.max_total_1d if problem.dim == 1 else cfg.max_total

    for o in range(cfg.n_obs):
        obs_seed = cfg.seed * 1000 + o
        rng_obs = np.random.default_rng(obs_seed)
        theta_true, x_obs = problem.draw_observation(rng_obs)
        ref = problem.reference(x_obs, cfg.n_ref, rng_obs)
        calib = calibrate(problem, x_obs, rng_obs, cfg.n_pilot)

        for b_idx, B in enumerate(cfg.budgets):
            eps = calib.epsilon(B, cfg.n_target_accept)
            # Independent per-(obs, budget, method) RNGs guarantee 100% determinism
            rej_seed = obs_seed * 100 + b_idx * 10 + 1
            oas_seed = obs_seed * 100 + b_idx * 10 + 2
            score_seed_base = obs_seed * 100 + b_idx * 10 + 5

            runs = {}
            peaks = {}
            try:
                runs["REJ-ABC"], peaks["REJ-ABC"] = _run_with_peak_memory(
                    lambda: abc_rejection(problem, calib, eps, B, np.random.default_rng(rej_seed))
                )
                runs["ABC-OASIS"], peaks["ABC-OASIS"] = _run_with_peak_memory(
                    lambda: abc_oasis(
                        problem,
                        calib,
                        eps,
                        B,
                        np.random.default_rng(oas_seed),
                        n_crn=cfg.n_crn,
                        stage1_fraction=cfg.stage1_fraction,
                        max_total=max_total_eff,
                        init_fraction=cfg.init_fraction,
                        min_init=cfg.min_init,
                        max_prior_draws=cfg.max_prior_draws,
                        chunk=cfg.chunk,
                        seed=oas_seed,
                    )
                )
            except Exception as e:
                print(f"[{problem.name}] obs {o} B {B} failed: {e!r}", flush=True)
                continue

            points = {
                "ref": ref,
                "theta_true": theta_true,
                "eps": eps,
                "budget": B,
                "param_names": problem.param_names,
                "box": problem.box,
            }
            for m_idx, (name, r) in enumerate(runs.items()):
                score_rng = np.random.default_rng(score_seed_base + m_idx)
                c, me = _score(problem, r["samples"], ref, score_rng, seed=score_seed_base + m_idx)
                row = {
                    "problem": problem.name,
                    "obs": o,
                    "seed": obs_seed,
                    "budget": B,
                    "method": name,
                    "owner": cfg.owners.get(name, ""),
                    "eps": eps,
                    "n_sims": r["n_sims"],
                    "n_acc": len(r["samples"]),
                    "c2st": c,
                    "mean_err": me,
                    "time_s": r["time"],
                    "peak_mem_bytes": peaks[name],
                    "region_frac": "",
                    "region_mass": "",
                    "stage1_sims": "",
                    "n_prior_draws": "",
                    "n_active_total": "",
                }
                if name == "ABC-OASIS":
                    inb = problem.in_box(ref)
                    pred = np.zeros(len(ref), dtype=bool)
                    if inb.any():
                        pred[inb] = np.atleast_1d(r["clf"].predict(ref[inb])) == 1
                    row.update(
                        region_frac=r["region_frac"],
                        region_mass=float(pred.mean()),
                        stage1_sims=r["stage1_sims"],
                        n_prior_draws=r["n_prior_draws"],
                        n_active_total=r["n_total"],
                    )
                    if problem.dim == 1 and o == 0:
                        gx = np.linspace(*problem.box[0], 300)
                        points["psi_1d"] = (gx, np.atleast_1d(r["clf"].decision_function(gx[:, None])).ravel())
                    elif problem.dim == 2 and o == 0:
                        gx = np.linspace(*problem.box[0], 120)
                        gy = np.linspace(*problem.box[1], 120)
                        G = np.array([[a, b] for a in gx for b in gy])
                        points["psi_grid"] = (gx, gy, r["clf"].decision_function(G).reshape(120, 120))
                    points["oasis_stage1"] = (r["X"], r["y"])
                rows.append(row)
                points[name] = r["samples"]

            if o == 0:
                with open(os.path.join(out_dir, "Points", f"points_B{B}.pkl"), "wb") as f:
                    pickle.dump(points, f)
            if verbose:
                a = [x for x in rows if x["obs"] == o and x["budget"] == B]
                print(
                    f"[{problem.name}] obs {o} B {B:>6} eps {eps:.4g} | "
                    + " | ".join(f"{x['method']}: C2ST {x['c2st']:.3f} n_acc {x['n_acc']}" for x in a),
                    flush=True,
                )
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
    return rows


def summarize(rows):
    import collections

    g = collections.defaultdict(list)
    for r in rows:
        g[(r["budget"], r["method"])].append(r)
    lines = [f"{'budget':>7} {'method':<10} {'C2ST':>7} {'mean_err':>9} {'n_acc':>7} {'time_s':>7} {'region_mass':>11}"]
    for (b, m), rs in sorted(g.items()):
        rm = [float(x["region_mass"]) for x in rs if x["region_mass"] != ""]
        lines.append(
            f"{b:>7} {m:<10} {np.mean([float(x['c2st']) for x in rs]):>7.3f} "
            f"{np.nanmean([float(x['mean_err']) for x in rs]):>9.3f} {np.mean([float(x['n_acc']) for x in rs]):>7.0f} "
            f"{np.mean([float(x['time_s']) for x in rs]):>7.2f} {(np.mean(rm) if rm else float('nan')):>11.3f}"
        )
    return "\n".join(lines)
