#!/usr/bin/env python3
"""Single reproducible entry point for the entire benchmark suite (Section 5.2).

Standard reproduction command from the project root:
    python scripts/run_all.py --config config.yaml

Additional convenient options:
    python scripts/run_all.py --config config.yaml --quick
    python scripts/run_all.py --config config.yaml --only P01 P07 --jobs 2
    python scripts/run_all.py --config config.yaml --summary-only
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from abc_si.config_loader import load_config  # noqa: E402
from abc_si.plotting import plot_results  # noqa: E402
from abc_si.registry import (  # noqa: E402
    RESULTS_DIR,
    export_summary,
    list_problems,
    load_problem_factory,
)
from abc_si.runner import ExperimentConfig, run_experiment, summarize  # noqa: E402


def _worker_run(args: Tuple[str, Dict[str, Any], bool]) -> Tuple[str, int, float]:
    """Run one problem in an isolated worker process (1 BLAS thread per worker)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    code, cfg_dict, quick = args
    t0 = time.perf_counter()
    from abc_si.registry import get_problem_spec

    spec = get_problem_spec(code)
    exp_cfg = ExperimentConfig.from_yaml_dict(cfg_dict)
    if quick:
        exp_cfg.budgets = [min(exp_cfg.budgets)]
        exp_cfg.n_obs = min(2, exp_cfg.n_obs)

    out_dir = spec.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = spec.folder / "Results_log.txt"

    make_problem = load_problem_factory(spec.code)
    rows = run_experiment(make_problem, exp_cfg, str(out_dir), verbose=False)
    plot_results(spec.name, str(out_dir))

    # Copy per-problem figures into global results/figures/<problem>/ so results/ is complete
    dst_fig = RESULTS_DIR / "figures" / spec.name
    dst_fig.mkdir(parents=True, exist_ok=True)
    src_fig = out_dir / "Figures"
    if src_fig.exists():
        for png in src_fig.glob("*.png"):
            shutil.copy2(png, dst_fig / png.name)

    elapsed = time.perf_counter() - t0
    log_path.write_text(summarize(rows) + f"\nElapsed: {elapsed:.2f}s\n", encoding="utf-8")
    return f"{spec.group}/{spec.name}", 0, elapsed


def _library_versions() -> str:
    import importlib.metadata as md

    pkgs = ["numpy", "scipy", "scikit-learn", "matplotlib", "pytest", "PyYAML"]
    parts = [f"Python {platform.python_version()}"]
    for p in pkgs:
        try:
            parts.append(f"{p}=={md.version(p)}")
        except md.PackageNotFoundError:
            parts.append(f"{p}=not-installed")
    return ", ".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Reproduce all ABC-rejection vs ABC-OASIS results.")
    ap.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config (relative to repo root)")
    ap.add_argument("--quick", action="store_true", help="Quick smoke test (smallest budget, 2 obs)")
    ap.add_argument("--jobs", type=int, default=None, help="Override parallel worker count")
    ap.add_argument("--group", type=str, default=None, help="Filter by group name/prefix")
    ap.add_argument("--only", nargs="*", default=None, help="Filter by problem codes, e.g. P01 P07")
    ap.add_argument("--summary-only", action="store_true", help="Only rebuild global tables/figures from saved CSVs")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_dict = load_config(cfg_path)

    t_start = time.perf_counter()
    log_lines = [
        f"Config   : {cfg_path.relative_to(ROOT) if cfg_path.is_relative_to(ROOT) else cfg_path}",
        f"Env      : {_library_versions()}",
        f"Seed     : {cfg_dict.get('project', {}).get('seed')}",
        f"Budgets  : {cfg_dict.get('experiment', {}).get('budgets')}",
        f"N_obs    : {cfg_dict.get('experiment', {}).get('n_obs')}",
    ]

    if not args.summary_only:
        cfg_problems = cfg_dict.get("experiment", {}).get("problems")
        prefixes = args.only if args.only else cfg_problems
        specs = list_problems(group=args.group, prefixes=prefixes)
        if not specs:
            print("No matching problems found.", file=sys.stderr)
            sys.exit(1)

        n_jobs = args.jobs or int(cfg_dict.get("runtime", {}).get("jobs", 4))
        tasks = [(s.code, cfg_dict, args.quick) for s in specs]

        if n_jobs <= 1 or len(tasks) == 1:
            results = [_worker_run(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                results = list(ex.map(_worker_run, tasks))

        for label, rc, sec in results:
            msg = f"{label}: exit {rc} ({sec:.1f}s)"
            print(msg, flush=True)
            log_lines.append(msg)

    text = export_summary(cfg_dict)
    total_s = time.perf_counter() - t_start
    log_lines.append(f"Total wall-clock time: {total_s:.2f}s")
    log_lines.append("\n" + text)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    print("\n" + text)
    print(f"\nCompleted in {total_s:.2f}s -> results/ket_qua.csv & results/main_result.png ready.")


if __name__ == "__main__":
    main()
