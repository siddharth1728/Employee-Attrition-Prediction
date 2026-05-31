"""Compatibility wrapper for stage 4 model evaluation module."""

import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import preprocess_pipeline
from src.model_evaluation import *  # noqa: F401,F403
from src.model_training import ModelTrainer


if __name__ == "__main__":
    _, encoded = preprocess_pipeline("data/hr_data.csv")
    training_data = ModelTrainer(encoded).training_pipeline()

    with open("models/logistic_regression_model.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open("models/random_forest_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    evaluator = ModelEvaluator(
        lr_model,
        rf_model,
        training_data["X_train_scaled"],
        training_data["X_test_scaled"],
        training_data["X_train"],
        training_data["X_test"],
        training_data["y_train"],
        training_data["y_test"],
    )
    evaluator.evaluation_pipeline()
