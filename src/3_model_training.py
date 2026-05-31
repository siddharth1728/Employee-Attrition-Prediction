"""Compatibility wrapper for stage 3 model training module."""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model_training import *  # noqa: F401,F403
from src.data_preprocessing import preprocess_pipeline


if __name__ == "__main__":
    _, encoded = preprocess_pipeline("data/hr_data.csv")
    ModelTrainer(encoded).training_pipeline()
