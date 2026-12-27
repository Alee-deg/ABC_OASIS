#!/usr/bin/env python3
"""P05_Gaussian_Linear_Uniform: ABC-rejection vs two-stage ABC-OASIS (loads parameters from config.yaml)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, HERE)

from abc_si.config_loader import load_config                             # noqa: E402
from abc_si.runner import ExperimentConfig, run_experiment, summarize    # noqa: E402
from Functions.problem import make_problem                               # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=os.path.join(REPO_ROOT, "config.yaml"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-obs", type=int, default=None)
    ap.add_argument("--budgets", type=int, nargs="+", default=None)
    a = ap.parse_args()
    cfg = ExperimentConfig.from_yaml_dict(load_config(a.config))
    if a.quick:
        cfg.budgets = [min(cfg.budgets)]
        cfg.n_obs = min(2, cfg.n_obs)
    if a.budgets:
        cfg.budgets = a.budgets
    if a.n_obs is not None:
        cfg.n_obs = a.n_obs
    rows = run_experiment(make_problem, cfg, os.path.join(HERE, "Results"))
    print("\n" + summarize(rows))
