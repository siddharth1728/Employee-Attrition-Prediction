"""
Stage 4: Model evaluation and comparison.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from src.utils import print_section, save_figure


class ModelEvaluator:
    def __init__(
        self,
        lr_model,
        rf_model,
        X_train_scaled,
        X_test_scaled,
        X_train,
        X_test,
        y_train,
        y_test,
    ) -> None:
        self.lr_model = lr_model
        self.rf_model = rf_model
        self.X_train_scaled = X_train_scaled
        self.X_test_scaled = X_test_scaled
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.metrics = {}

    def evaluate_model(self, model, model_name, X_train, X_test) -> dict:
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)[:, 1]

        return {
            "Model": model_name,
            "Train Accuracy": accuracy_score(self.y_train, y_train_pred),
            "Test Accuracy": accuracy_score(self.y_test, y_test_pred),
            "Precision": precision_score(self.y_test, y_test_pred, zero_division=0),
            "Recall": recall_score(self.y_test, y_test_pred, zero_division=0),
            "F1-Score": f1_score(self.y_test, y_test_pred, zero_division=0),
            "Predictions": y_test_pred,
            "Probabilities": y_test_proba,
        }

    def print_metrics(self) -> None:
        print_section("LOGISTIC REGRESSION PERFORMANCE")
        lr_metrics = self.evaluate_model(
            self.lr_model,
            "Logistic Regression",
            self.X_train_scaled,
            self.X_test_scaled,
        )
        self.metrics["LR"] = lr_metrics

        print(f"Train Accuracy: {lr_metrics['Train Accuracy']:.4f}")
        print(f"Test Accuracy: {lr_metrics['Test Accuracy']:.4f}")
        print(f"Precision: {lr_metrics['Precision']:.4f}")
        print(f"Recall: {lr_metrics['Recall']:.4f}")
        print(f"F1-Score: {lr_metrics['F1-Score']:.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_test, lr_metrics["Predictions"], target_names=["Stayed", "Left"], zero_division=0))

        print_section("RANDOM FOREST PERFORMANCE")
        rf_metrics = self.evaluate_model(
            self.rf_model,
            "Random Forest",
            self.X_train,
            self.X_test,
        )
        self.metrics["RF"] = rf_metrics

        print(f"Train Accuracy: {rf_metrics['Train Accuracy']:.4f}")
        print(f"Test Accuracy: {rf_metrics['Test Accuracy']:.4f}")
        print(f"Precision: {rf_metrics['Precision']:.4f}")
        print(f"Recall: {rf_metrics['Recall']:.4f}")
        print(f"F1-Score: {rf_metrics['F1-Score']:.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_test, rf_metrics["Predictions"], target_names=["Stayed", "Left"], zero_division=0))

    def confusion_matrices(self) -> None:
        print_section("CONFUSION MATRICES")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        cm_lr = confusion_matrix(self.y_test, self.metrics["LR"]["Predictions"])
        sns.heatmap(cm_lr, annot=True, fmt="d", cmap="Blues", ax=axes[0], cbar_kws={"label": "Count"})
        axes[0].set_title("Logistic Regression - Confusion Matrix")
        axes[0].set_ylabel("True Label")
        axes[0].set_xlabel("Predicted Label")
        axes[0].set_xticklabels(["Stayed", "Left"])
        axes[0].set_yticklabels(["Stayed", "Left"])

        cm_rf = confusion_matrix(self.y_test, self.metrics["RF"]["Predictions"])
        sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Greens", ax=axes[1], cbar_kws={"label": "Count"})
        axes[1].set_title("Random Forest - Confusion Matrix")
        axes[1].set_ylabel("True Label")
        axes[1].set_xlabel("Predicted Label")
        axes[1].set_xticklabels(["Stayed", "Left"])
        axes[1].set_yticklabels(["Stayed", "Left"])

        plt.tight_layout()
        save_figure("confusion_matrices.png")
        plt.close()

    def compare_models(self) -> pd.DataFrame:
        print_section("MODEL COMPARISON")

        comparison_df = pd.DataFrame(
            {
                "Metric": ["Train Accuracy", "Test Accuracy", "Precision", "Recall", "F1-Score"],
                "Logistic Regression": [
                    self.metrics["LR"]["Train Accuracy"],
                    self.metrics["LR"]["Test Accuracy"],
                    self.metrics["LR"]["Precision"],
                    self.metrics["LR"]["Recall"],
                    self.metrics["LR"]["F1-Score"],
                ],
                "Random Forest": [
                    self.metrics["RF"]["Train Accuracy"],
                    self.metrics["RF"]["Test Accuracy"],
                    self.metrics["RF"]["Precision"],
                    self.metrics["RF"]["Recall"],
                    self.metrics["RF"]["F1-Score"],
                ],
            }
        )

        print(comparison_df.to_string(index=False))

        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(comparison_df["Metric"]))
        width = 0.35

        bars1 = ax.bar(x - width / 2, comparison_df["Logistic Regression"], width, label="Logistic Regression", color="#3498db")
        bars2 = ax.bar(x + width / 2, comparison_df["Random Forest"], width, label="Random Forest", color="#e74c3c")

        ax.set_ylabel("Score")
        ax.set_title("Model Performance Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df["Metric"])
        ax.legend()
        ax.set_ylim([0, 1.1])

        for bars in (bars1, bars2):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, height, f"{height:.3f}", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        save_figure("model_comparison.png")
        plt.close()

        winner = "Random Forest" if self.metrics["RF"]["Test Accuracy"] >= self.metrics["LR"]["Test Accuracy"] else "Logistic Regression"
        print(f"\nWinner by test accuracy: {winner}")
        return comparison_df

    def roc_curves(self) -> None:
        print_section("ROC CURVE ANALYSIS")

        fig, ax = plt.subplots(figsize=(10, 8))

        fpr_lr, tpr_lr, _ = roc_curve(self.y_test, self.metrics["LR"]["Probabilities"])
        auc_lr = auc(fpr_lr, tpr_lr)
        ax.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.3f})", linewidth=2, color="#3498db")

        fpr_rf, tpr_rf, _ = roc_curve(self.y_test, self.metrics["RF"]["Probabilities"])
        auc_rf = auc(fpr_rf, tpr_rf)
        ax.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.3f})", linewidth=2, color="#e74c3c")

        ax.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.5)", linewidth=1)

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve Comparison")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_figure("roc_curves.png")
        plt.close()

    def evaluation_pipeline(self) -> dict:
        print("\n" + "=" * 60)
        print("STAGE 4: MODEL EVALUATION & COMPARISON")
        print("=" * 60)

        self.print_metrics()
        self.confusion_matrices()
        self.compare_models()
        self.roc_curves()
        return self.metrics


if __name__ == "__main__":
    import pickle

    from src.data_preprocessing import preprocess_pipeline
    from src.model_training import ModelTrainer

    _, encoded = preprocess_pipeline("data/hr_data.csv")
    trainer = ModelTrainer(encoded)
    data = trainer.training_pipeline()

    with open("models/logistic_regression_model.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open("models/random_forest_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    evaluator = ModelEvaluator(
        lr_model,
        rf_model,
        data["X_train_scaled"],
        data["X_test_scaled"],
        data["X_train"],
        data["X_test"],
        data["y_train"],
        data["y_test"],
    )
    evaluator.evaluation_pipeline()
