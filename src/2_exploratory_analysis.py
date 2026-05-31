"""Compatibility wrapper for stage 2 exploratory analysis module."""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.exploratory_analysis import *  # noqa: F401,F403
from src.utils import load_data


if __name__ == "__main__":
    dataset = load_data("data/hr_data.csv")
    ExploratoryAnalysis(dataset).run_all_analyses()
