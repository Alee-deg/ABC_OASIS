"""abc_si: shared core for ABC-rejection vs two-stage ABC-OASIS experiments.

Modules (one responsibility per file):
    base.py        Problem API (prior, simulator split into core + noise, summary, exact posterior)
    algorithms.py  pilot MAD calibration, REJ-ABC, two-stage ABC-OASIS
    metrics.py     C2ST (5-fold MLP), KDE resampling, normalised mean error
    runner.py      experiment loop -> CSV + pickled points
    plotting.py    posterior & metric figures from saved results
    registry.py    discovery and isolated loading of all 10 grouped benchmark problems
"""

import os
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent

# Prefer the bundled src/oasis package so the project is 100% self-contained.
OASIS_PATH = os.environ.get("OASIS_PATH", str(SRC_DIR))
for _p in (str(SRC_DIR), OASIS_PATH):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)
