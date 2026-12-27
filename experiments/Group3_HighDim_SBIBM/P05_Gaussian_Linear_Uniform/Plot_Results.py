#!/usr/bin/env python3
"""P05_Gaussian_Linear_Uniform: figures from Results/ (run Train_Models.py first)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
sys.path.insert(0, HERE)

from abc_si.plotting import plot_results   # noqa: E402

if __name__ == "__main__":
    plot_results("P05_Gaussian_Linear_Uniform", os.path.join(HERE, "Results"))
    print("figures written to", os.path.join(HERE, "Results", "Figures"))
