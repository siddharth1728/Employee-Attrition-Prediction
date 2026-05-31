"""Compatibility wrapper for stage 5 feature importance module."""

import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import preprocess_pipeline
from src.feature_importance import *  # noqa: F401,F403
from src.model_training import ModelTrainer


if __name__ == "__main__":
    df_raw, encoded = preprocess_pipeline("data/hr_data.csv")
    training_data = ModelTrainer(encoded).training_pipeline()

    with open("models/random_forest_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    analyzer = FeatureImportanceAnalysis(rf_model, training_data["X_all"], df_raw)
    analyzer.analysis_pipeline()
