"""
Stage 5: Feature importance and risk profiling.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import print_section, save_figure


class FeatureImportanceAnalysis:
    def __init__(self, rf_model, X_all: pd.DataFrame, df_original: pd.DataFrame) -> None:
        self.rf_model = rf_model
        self.X_all = X_all
        self.df_original = df_original
        self.feature_importance = None
        self.risk_df = None

    def extract_importance(self) -> pd.DataFrame:
        print_section("FEATURE IMPORTANCE EXTRACTION")

        importances = self.rf_model.feature_importances_
        self.feature_importance = pd.DataFrame(
            {
                "Feature": self.X_all.columns,
                "Importance": importances,
            }
        ).sort_values("Importance", ascending=False)

        print("Top 15 most important features:")
        print(self.feature_importance.head(15))
        return self.feature_importance

    def visualize_importance(self) -> None:
        print_section("FEATURE IMPORTANCE VISUALIZATION")

        top_features = self.feature_importance.head(15)

        fig, ax = plt.subplots(figsize=(12, 8))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))
        bars = ax.barh(range(len(top_features)), top_features["Importance"], color=colors)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features["Feature"])
        ax.set_xlabel("Importance Score")
        ax.set_title("Top 15 Feature Importance for Predicting Attrition")
        ax.invert_yaxis()

        for i, (_, row) in enumerate(top_features.iterrows()):
            ax.text(row["Importance"], i, f" {row['Importance']:.4f}", va="center", fontsize=9)

        plt.tight_layout()
        save_figure("feature_importance.png")
        plt.close()

    def top_drivers(self) -> pd.DataFrame:
        print_section("TOP 3 DRIVERS OF ATTRITION")
        top_3 = self.feature_importance.head(3)

        for idx, (_, row) in enumerate(top_3.iterrows(), 1):
            share = row["Importance"] / self.feature_importance["Importance"].sum() * 100
            print(f"{idx}. {row['Feature']} | importance={row['Importance']:.4f} | share={share:.1f}%")

        return top_3

    def risk_prediction(self) -> pd.DataFrame:
        print_section("EMPLOYEE RISK PREDICTION")

        risk_scores = self.rf_model.predict_proba(self.X_all)[:, 1]
        if len(risk_scores) != len(self.df_original):
            raise ValueError(
                "Risk score length mismatch: feature rows and original data rows do not match."
            )

        self.risk_df = self.df_original.copy()
        self.risk_df["AttritionRisk"] = risk_scores
        self.risk_df["RiskCategory"] = pd.cut(
            self.risk_df["AttritionRisk"],
            bins=[0.0, 0.3, 0.6, 1.0],
            labels=["Low", "Medium", "High"],
            include_lowest=True,
        )

        print("Risk category distribution:")
        print(self.risk_df["RiskCategory"].value_counts())
        return self.risk_df

    def watch_list(self, risk_threshold: float = 0.6) -> pd.DataFrame:
        print_section(f"WATCH LIST: RISK SCORE > {risk_threshold:.2f}")

        risk_df = self.risk_prediction() if self.risk_df is None else self.risk_df
        watch_list = risk_df[risk_df["AttritionRisk"] > risk_threshold].copy()
        watch_list = watch_list.sort_values("AttritionRisk", ascending=False)

        print(f"At-risk employees: {len(watch_list)} / {len(risk_df)}")
        return watch_list

    def risk_by_department(self) -> pd.DataFrame:
        print_section("RISK BY DEPARTMENT")

        risk_df = self.risk_prediction() if self.risk_df is None else self.risk_df

        dept_risk = risk_df.groupby("Department").agg(
            avg_risk=("AttritionRisk", "mean"),
            median_risk=("AttritionRisk", "median"),
            max_risk=("AttritionRisk", "max"),
            min_risk=("AttritionRisk", "min"),
            employee_count=("Department", "count"),
        ).sort_values("avg_risk", ascending=False)

        print(dept_risk.round(4))

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ["#e74c3c" if x > 0.5 else "#f39c12" if x > 0.4 else "#2ecc71" for x in dept_risk["avg_risk"]]
        bars = ax.bar(dept_risk.index, dept_risk["avg_risk"], color=colors)
        ax.set_ylabel("Average Attrition Risk Score")
        ax.set_title("Average Employee Attrition Risk by Department")
        ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="High Risk Threshold")
        ax.legend()

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, height, f"{height:.3f}", ha="center", va="bottom", fontsize=10)

        plt.tight_layout()
        save_figure("risk_by_department.png")
        plt.close()

        return dept_risk

    def risk_by_tenure(self) -> pd.DataFrame:
        print_section("RISK BY TENURE")

        risk_df = self.risk_prediction() if self.risk_df is None else self.risk_df

        tenure_risk = risk_df.groupby("YearsAtCompany").agg(
            avg_risk=("AttritionRisk", "mean"),
            employee_count=("YearsAtCompany", "count"),
        )

        print(tenure_risk.round(4))

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(tenure_risk.index, tenure_risk["avg_risk"], marker="o", linewidth=2, markersize=8, color="#e74c3c")
        ax.fill_between(tenure_risk.index, tenure_risk["avg_risk"], alpha=0.25, color="#e74c3c")
        ax.set_xlabel("Years at Company")
        ax.set_ylabel("Average Attrition Risk")
        ax.set_title("Employee Attrition Risk by Tenure")
        ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="High Risk Threshold")
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        save_figure("risk_by_tenure.png")
        plt.close()

        return tenure_risk

    def risk_distribution(self) -> None:
        print_section("RISK DISTRIBUTION")

        risk_df = self.risk_prediction() if self.risk_df is None else self.risk_df

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(risk_df["AttritionRisk"], bins=20, color="#3498db", edgecolor="black", alpha=0.7)
        axes[0].set_xlabel("Attrition Risk Score")
        axes[0].set_ylabel("Number of Employees")
        axes[0].set_title("Distribution of Attrition Risk Scores")
        axes[0].axvline(x=0.6, color="red", linestyle="--", linewidth=2, label="High Risk Threshold")
        axes[0].legend()

        risk_counts = risk_df["RiskCategory"].value_counts().reindex(["Low", "Medium", "High"])
        axes[1].pie(risk_counts, labels=risk_counts.index, autopct="%1.1f%%", colors=["#2ecc71", "#f39c12", "#e74c3c"], startangle=90)
        axes[1].set_title("Employee Distribution by Risk Category")

        plt.tight_layout()
        save_figure("risk_distribution.png")
        plt.close()

    def analysis_pipeline(self) -> dict:
        print("\n" + "=" * 60)
        print("STAGE 5: FEATURE IMPORTANCE & RISK PROFILING")
        print("=" * 60)

        self.extract_importance()
        self.visualize_importance()
        top_3 = self.top_drivers()
        risk_df = self.risk_prediction()
        watch_list = self.watch_list(risk_threshold=0.6)
        self.risk_by_department()
        self.risk_by_tenure()
        self.risk_distribution()

        return {
            "feature_importance": self.feature_importance,
            "top_3_drivers": top_3,
            "risk_df": risk_df,
            "watch_list": watch_list,
        }


if __name__ == "__main__":
    import pickle

    from src.data_preprocessing import preprocess_pipeline
    from src.model_training import ModelTrainer

    df_raw, encoded = preprocess_pipeline("data/hr_data.csv")
    training = ModelTrainer(encoded).training_pipeline()

    with open("models/random_forest_model.pkl", "rb") as f:
        rf_model = pickle.load(f)

    analyzer = FeatureImportanceAnalysis(rf_model, training["X_all"], df_raw)
    analyzer.analysis_pipeline()
