"""
Stage 2: Exploratory Data Analysis (EDA).
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import print_section, save_figure


class ExploratoryAnalysis:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def _finalize_figure(self, filename: str) -> None:
        plt.tight_layout()
        save_figure(filename)
        plt.close()

    def attrition_overview(self) -> None:
        print_section("KEY INSIGHT 1: OVERALL ATTRITION RATE")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        attrition_counts = self.df["Attrition"].value_counts()

        axes[0].pie(attrition_counts, labels=["No", "Yes"], autopct="%1.1f%%", colors=["#2ecc71", "#e74c3c"])
        axes[0].set_title("Overall Attrition Rate", fontsize=14, fontweight="bold")

        attrition_counts.plot(kind="bar", ax=axes[1], color=["#2ecc71", "#e74c3c"])
        axes[1].set_title("Attrition Count", fontsize=14, fontweight="bold")
        axes[1].set_ylabel("Number of Employees")
        axes[1].set_xticklabels(["No", "Yes"], rotation=0)

        self._finalize_figure("1_attrition_overview.png")

    def attrition_by_department(self) -> None:
        print_section("KEY INSIGHT 2: ATTRITION BY DEPARTMENT")

        fig, ax = plt.subplots(figsize=(12, 6))
        dept_attrition = pd.crosstab(self.df["Department"], self.df["Attrition"], normalize="index") * 100
        dept_attrition.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
        ax.set_title("Attrition Rate by Department", fontsize=14, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("Department")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        ax.legend(["Stayed", "Left"], title="Status")

        self._finalize_figure("2_attrition_by_department.png")

    def income_analysis(self) -> None:
        print_section("KEY INSIGHT 3: INCOME ANALYSIS")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.boxplot(
            x="Attrition",
            y="MonthlyIncome",
            hue="Attrition",
            data=self.df,
            ax=axes[0],
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            dodge=False,
        )
        if axes[0].legend_ is not None:
            axes[0].legend_.remove()
        axes[0].set_title("Monthly Income vs Attrition", fontsize=12, fontweight="bold")
        axes[0].set_ylabel("Monthly Income ($)")

        self.df[self.df["Attrition"] == "No"]["MonthlyIncome"].hist(ax=axes[1], bins=20, alpha=0.6, label="Stayed", color="#2ecc71")
        self.df[self.df["Attrition"] == "Yes"]["MonthlyIncome"].hist(ax=axes[1], bins=20, alpha=0.6, label="Left", color="#e74c3c")
        axes[1].set_title("Income Distribution by Attrition", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Monthly Income ($)")
        axes[1].set_ylabel("Frequency")
        axes[1].legend()

        self._finalize_figure("3_income_analysis.png")

    def overtime_analysis(self) -> None:
        print_section("KEY INSIGHT 4: OVERTIME IMPACT")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        overtime_attrition = pd.crosstab(self.df["OverTime"], self.df["Attrition"], normalize="index") * 100
        overtime_attrition.plot(kind="bar", ax=axes[0], color=["#2ecc71", "#e74c3c"])
        axes[0].set_title("Attrition Rate by OverTime Status", fontsize=12, fontweight="bold")
        axes[0].set_ylabel("Percentage (%)")
        axes[0].set_xticklabels(["No OverTime", "OverTime"], rotation=0)
        axes[0].legend(["Stayed", "Left"])

        overtime_counts = pd.crosstab(self.df["OverTime"], self.df["Attrition"])
        overtime_counts.plot(kind="bar", ax=axes[1], color=["#2ecc71", "#e74c3c"])
        axes[1].set_title("Employee Count by OverTime", fontsize=12, fontweight="bold")
        axes[1].set_ylabel("Count")
        axes[1].set_xticklabels(["No OverTime", "OverTime"], rotation=0)
        axes[1].legend(["Stayed", "Left"])

        self._finalize_figure("4_overtime_analysis.png")

    def distance_analysis(self) -> None:
        print_section("KEY INSIGHT 5: DISTANCE FROM HOME")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.boxplot(
            x="Attrition",
            y="DistanceFromHome",
            hue="Attrition",
            data=self.df,
            ax=axes[0],
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            dodge=False,
        )
        if axes[0].legend_ is not None:
            axes[0].legend_.remove()
        axes[0].set_title("Distance from Home vs Attrition", fontsize=12, fontweight="bold")
        axes[0].set_ylabel("Distance (miles)")

        self.df[self.df["Attrition"] == "No"]["DistanceFromHome"].hist(ax=axes[1], bins=20, alpha=0.6, label="Stayed", color="#2ecc71")
        self.df[self.df["Attrition"] == "Yes"]["DistanceFromHome"].hist(ax=axes[1], bins=20, alpha=0.6, label="Left", color="#e74c3c")
        axes[1].set_title("Distance Distribution by Attrition", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Distance (miles)")
        axes[1].set_ylabel("Frequency")
        axes[1].legend()

        self._finalize_figure("5_distance_analysis.png")

    def satisfaction_analysis(self) -> None:
        print_section("KEY INSIGHT 6: JOB SATISFACTION")

        fig, ax = plt.subplots(figsize=(12, 6))
        satisfaction_attrition = pd.crosstab(self.df["JobSatisfaction"], self.df["Attrition"], normalize="index") * 100
        satisfaction_attrition.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
        ax.set_title("Attrition Rate by Job Satisfaction", fontsize=14, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("Job Satisfaction (1=Low, 4=High)")
        ax.set_xticklabels(["Low (1)", "Medium (2)", "Medium-High (3)", "High (4)"], rotation=45)
        ax.legend(["Stayed", "Left"])

        self._finalize_figure("6_satisfaction_analysis.png")

    def tenure_analysis(self) -> None:
        print_section("KEY INSIGHT 7: TENURE CLIFF")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.boxplot(
            x="Attrition",
            y="YearsAtCompany",
            hue="Attrition",
            data=self.df,
            ax=axes[0],
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            dodge=False,
        )
        if axes[0].legend_ is not None:
            axes[0].legend_.remove()
        axes[0].set_title("Tenure vs Attrition", fontsize=12, fontweight="bold")
        axes[0].set_ylabel("Years at Company")

        tenure_attrition = self.df.groupby("YearsAtCompany")["Attrition"].apply(lambda x: (x == "Yes").mean() * 100)
        tenure_attrition.plot(kind="line", ax=axes[1], marker="o", color="#e74c3c", linewidth=2)
        axes[1].set_title("Attrition Rate (%) by Tenure", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Years at Company")
        axes[1].set_ylabel("Attrition Rate (%)")
        axes[1].grid(True, alpha=0.3)

        self._finalize_figure("7_tenure_analysis.png")

    def age_analysis(self) -> None:
        print_section("KEY INSIGHT 8: AGE ANALYSIS")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.boxplot(
            x="Attrition",
            y="Age",
            hue="Attrition",
            data=self.df,
            ax=axes[0],
            palette={"No": "#2ecc71", "Yes": "#e74c3c"},
            dodge=False,
        )
        if axes[0].legend_ is not None:
            axes[0].legend_.remove()
        axes[0].set_title("Age vs Attrition", fontsize=12, fontweight="bold")

        self.df[self.df["Attrition"] == "No"]["Age"].hist(ax=axes[1], bins=15, alpha=0.6, label="Stayed", color="#2ecc71")
        self.df[self.df["Attrition"] == "Yes"]["Age"].hist(ax=axes[1], bins=15, alpha=0.6, label="Left", color="#e74c3c")
        axes[1].set_title("Age Distribution by Attrition", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Age")
        axes[1].set_ylabel("Frequency")
        axes[1].legend()

        self._finalize_figure("8_age_analysis.png")

    def correlation_analysis(self) -> None:
        print_section("KEY INSIGHT 9: CORRELATION HEATMAP")

        fig, ax = plt.subplots(figsize=(12, 8))
        corr = self.df.select_dtypes(include=["number"]).corr()
        sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
        ax.set_title("Numeric Feature Correlation Heatmap", fontsize=14, fontweight="bold")

        self._finalize_figure("9_correlation_heatmap.png")

    def run_all_analyses(self) -> None:
        """Run all EDA steps used in the pipeline."""
        print("\n" + "=" * 60)
        print("STAGE 2: EXPLORATORY DATA ANALYSIS")
        print("=" * 60)

        self.attrition_overview()
        self.attrition_by_department()
        self.income_analysis()
        self.overtime_analysis()
        self.distance_analysis()
        self.satisfaction_analysis()
        self.tenure_analysis()
        self.age_analysis()
        self.correlation_analysis()


if __name__ == "__main__":
    from src.utils import load_data

    dataset = load_data("data/hr_data.csv")
    ExploratoryAnalysis(dataset).run_all_analyses()
