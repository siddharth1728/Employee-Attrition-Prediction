"""
Stage 6: Executive summary report generation.
"""

from __future__ import annotations

from datetime import datetime

from src.utils import ensure_directories, print_section


class ExecutiveSummaryReport:
    def __init__(self, feature_importance, watch_list, metrics, df_original, risk_df=None):
        self.feature_importance = feature_importance
        self.watch_list = watch_list
        self.metrics = metrics
        self.df = df_original
        self.risk_df = risk_df if risk_df is not None else watch_list

    def generate_text_report(self) -> str:
        print_section("EXECUTIVE SUMMARY REPORT")

        attrition_rate = (self.df["Attrition"] == "Yes").mean() * 100
        top_3 = self.feature_importance.head(3)

        report_lines = [
            "=" * 80,
            "HR EMPLOYEE ATTRITION ANALYSIS - EXECUTIVE SUMMARY",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 80,
            "",
            "1. EXECUTIVE OVERVIEW",
            "-" * 80,
            "This analysis identifies key drivers of employee attrition and highlights",
            "high-risk employees for proactive retention interventions.",
            "",
            f"- Total Employees Analyzed: {len(self.df)}",
            f"- Employees Who Left: {(self.df['Attrition'] == 'Yes').sum()}",
            f"- Attrition Rate: {attrition_rate:.1f}%",
            f"- High-Risk Employees (>60%): {len(self.watch_list)}",
            "",
            "2. TOP 3 DRIVERS OF ATTRITION",
            "-" * 80,
        ]

        for idx, (_, row) in enumerate(top_3.iterrows(), 1):
            share = row["Importance"] / self.feature_importance["Importance"].sum() * 100
            report_lines.extend(
                [
                    f"{idx}. {row['Feature']}",
                    f"   - Importance Score: {row['Importance']:.4f}",
                    f"   - Relative Impact: {share:.1f}%",
                ]
            )

        report_lines.extend(
            [
                "",
                "3. MODEL PERFORMANCE",
                "-" * 80,
                "Random Forest (selected model):",
                f"- Test Accuracy: {self.metrics['RF']['Test Accuracy']:.1%}",
                f"- Precision: {self.metrics['RF']['Precision']:.1%}",
                f"- Recall: {self.metrics['RF']['Recall']:.1%}",
                f"- F1-Score: {self.metrics['RF']['F1-Score']:.3f}",
                "",
                "4. RISK DISTRIBUTION",
                "-" * 80,
            ]
        )

        low_count = len(self.risk_df[self.risk_df["AttritionRisk"] < 0.3])
        medium_count = len(self.risk_df[(self.risk_df["AttritionRisk"] >= 0.3) & (self.risk_df["AttritionRisk"] < 0.6)])
        high_count = len(self.risk_df[self.risk_df["AttritionRisk"] >= 0.6])

        report_lines.extend(
            [
                f"- Low Risk (<30%): {low_count}",
                f"- Medium Risk (30-60%): {medium_count}",
                f"- High Risk (>60%): {high_count}",
                "",
                "5. DEPARTMENTAL INSIGHTS",
                "-" * 80,
            ]
        )

        dept_risk = self.risk_df.groupby("Department")["AttritionRisk"].mean().sort_values(ascending=False)
        for dept, risk in dept_risk.items():
            risk_level = "HIGH" if risk > 0.5 else "MEDIUM" if risk > 0.4 else "LOW"
            report_lines.append(f"- {dept}: {risk:.1%} average risk [{risk_level}]")

        report_lines.extend(
            [
                "",
                "6. TENURE CLIFF ANALYSIS",
                "-" * 80,
                "Employees in their first two years show elevated attrition risk, making",
                "early-tenure engagement a priority intervention window.",
                "",
                "7. STRATEGIC RECOMMENDATIONS",
                "-" * 80,
                "Immediate (0-3 months):",
                "- Strengthen onboarding and mentorship for new hires",
                "- Review compensation for high-risk roles",
                "- Conduct stay interviews with high-risk employees",
                "",
                "Medium-term (3-6 months):",
                "- Improve work-life balance policies (especially overtime)",
                "- Create clearer growth and promotion pathways",
                "- Address department-specific retention issues",
                "",
                "Long-term (6-12 months):",
                "- Run continuous engagement surveys",
                "- Refresh predictive model quarterly with new HR data",
                "- Track retention initiative outcomes against attrition trends",
                "",
                "8. NEXT STEPS",
                "-" * 80,
                "1. Share the watch list with department managers",
                "2. Schedule targeted retention conversations",
                "3. Execute top recommendations and track monthly impact",
                "4. Re-train and re-evaluate the model quarterly",
                "",
                "=" * 80,
                "END OF REPORT",
                "=" * 80,
            ]
        )

        return "\n".join(report_lines)

    def save_report(self, filename: str = "reports/HR_Attrition_Executive_Report.txt") -> str:
        ensure_directories("reports")
        report_text = self.generate_text_report()
        with open(filename, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"[OK] Report saved to: {filename}")
        return report_text

    def save_watch_list_csv(self, filename: str = "reports/At_Risk_Employees_Watch_List.csv") -> None:
        ensure_directories("reports")

        output_cols = [
            "EmployeeID",
            "Age",
            "Department",
            "JobRole",
            "MonthlyIncome",
            "YearsAtCompany",
            "JobSatisfaction",
            "OverTime",
            "AttritionRisk",
        ]
        available_cols = [col for col in output_cols if col in self.watch_list.columns]

        watch_list_sorted = self.watch_list.sort_values("AttritionRisk", ascending=False)
        watch_list_sorted[available_cols].to_csv(filename, index=False)
        print(f"[OK] Watch list saved to: {filename}")

    def print_summary(self) -> str:
        report_text = self.generate_text_report()
        print(report_text)
        return report_text

    def generate_full_report(self) -> None:
        print("\n" + "=" * 60)
        print("STAGE 6: EXECUTIVE SUMMARY REPORT")
        print("=" * 60)

        self.print_summary()
        self.save_report()
        self.save_watch_list_csv()


if __name__ == "__main__":
    import pickle

    from src.data_preprocessing import preprocess_pipeline
    from src.feature_importance import FeatureImportanceAnalysis
    from src.model_evaluation import ModelEvaluator
    from src.model_training import ModelTrainer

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

    report_gen = ExecutiveSummaryReport(
        importance_results["feature_importance"],
        importance_results["watch_list"],
        metrics,
        df_raw,
        risk_df=importance_results["risk_df"],
    )
    report_gen.generate_full_report()
