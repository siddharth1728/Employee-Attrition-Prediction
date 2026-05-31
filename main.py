"""
Main orchestration script for the HR attrition analysis pipeline.
"""

from __future__ import annotations

import pickle
import sys

from src.data_preprocessing import preprocess_pipeline
from src.exploratory_analysis import ExploratoryAnalysis
from src.feature_importance import FeatureImportanceAnalysis
from src.generate_report import ExecutiveSummaryReport
from src.model_evaluation import ModelEvaluator
from src.model_training import ModelTrainer
from src.utils import ensure_directories


def main() -> bool:
    """Run the complete HR attrition analysis pipeline."""
    print("\n" + "=" * 80)
    print("HR EMPLOYEE ATTRITION ANALYSIS")
    print("Complete Data Science Pipeline")
    print("=" * 80)

    try:
        ensure_directories("models", "reports")

        print("\n[Stage 1/6] Data preprocessing and encoding")
        df, df_encoded = preprocess_pipeline("data/hr_data.csv")
        print("[OK] Stage 1 complete")

        print("\n[Stage 2/6] Exploratory data analysis")
        eda = ExploratoryAnalysis(df)
        eda.run_all_analyses()
        print("[OK] Stage 2 complete")

        print("\n[Stage 3/6] Model training")
        trainer = ModelTrainer(df_encoded)
        training_data = trainer.training_pipeline()
        print("[OK] Stage 3 complete")

        print("\n[Stage 4/6] Model evaluation")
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
        print("[OK] Stage 4 complete")

        print("\n[Stage 5/6] Feature importance and risk profiling")
        analyzer = FeatureImportanceAnalysis(rf_model, training_data["X_all"], df)
        importance_results = analyzer.analysis_pipeline()
        print("[OK] Stage 5 complete")

        print("\n[Stage 6/6] Executive report generation")
        report_gen = ExecutiveSummaryReport(
            importance_results["feature_importance"],
            importance_results["watch_list"],
            metrics,
            df,
            risk_df=importance_results["risk_df"],
        )
        report_gen.generate_full_report()
        print("[OK] Stage 6 complete")

        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE")
        print("=" * 80)
        print("Generated outputs:")
        print("- Models: models/logistic_regression_model.pkl, models/random_forest_model.pkl, models/scaler.pkl")
        print("- Report: reports/HR_Attrition_Executive_Report.txt")
        print("- Watch list: reports/At_Risk_Employees_Watch_List.csv")
        print("- Charts: reports/*.png")
        return True

    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        print("Check data file, dependencies, and write permissions for models/reports directories.")
        return False


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
