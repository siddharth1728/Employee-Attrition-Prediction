"""Compatibility wrapper for stage 6 executive report module."""

import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import preprocess_pipeline
from src.feature_importance import FeatureImportanceAnalysis
from src.generate_report import *  # noqa: F401,F403
from src.model_evaluation import ModelEvaluator
from src.model_training import ModelTrainer


if __name__ == "__main__":
    df_raw, encoded = preprocess_pipeline("data/hr_data.csv")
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
    metrics = evaluator.evaluation_pipeline()

    analyzer = FeatureImportanceAnalysis(rf_model, training_data["X_all"], df_raw)
    importance_results = analyzer.analysis_pipeline()

    report = ExecutiveSummaryReport(
        importance_results["feature_importance"],
        importance_results["watch_list"],
        metrics,
        df_raw,
        risk_df=importance_results["risk_df"],
    )
    report.generate_full_report()
