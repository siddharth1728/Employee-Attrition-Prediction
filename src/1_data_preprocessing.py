"""Compatibility wrapper for stage 1 preprocessing module."""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import *  # noqa: F401,F403


if __name__ == "__main__":
    preprocess_pipeline("data/hr_data.csv")
