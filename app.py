"""
Streamlit dashboard for HR attrition analysis.
Enhanced with reviewer-friendly analytics while staying beginner-friendly.
"""

from __future__ import annotations

import pickle
from datetime import datetime
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.data_preprocessing import encode_data


st.set_page_config(
    page_title="HR Attrition Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_models_and_data():
    with open("models/logistic_regression_model.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open("models/random_forest_model.pkl", "rb") as f:
        rf_model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    df = pd.read_csv("data/hr_data.csv")

    feature_columns = list(getattr(rf_model, "feature_names_in_", []))
    if not feature_columns:
        raise ValueError("Loaded Random Forest model does not expose feature_names_in_. Retrain model using main.py.")

    return lr_model, rf_model, scaler, df, feature_columns


def prepare_feature_matrix(df_raw: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Encode raw HR rows and align to model training feature columns."""
    encoded = encode_data(df_raw, verbose=False)
    X = encoded.drop(columns=["Attrition"], errors="ignore")

    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0

    extra_cols = [col for col in X.columns if col not in feature_columns]
    if extra_cols:
        X = X.drop(columns=extra_cols)

    return X[feature_columns]


def build_default_employee(df: pd.DataFrame) -> dict:
    """Build a baseline employee profile from dataset medians/modes."""
    profile = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            profile[col] = float(df[col].median())
        else:
            profile[col] = df[col].mode(dropna=True).iloc[0]
    profile["EmployeeID"] = -1
    profile["Attrition"] = "No"
    return profile


def predict_profile_risk(profile: dict, rf_model, feature_columns: list[str]) -> float:
    """Predict risk score for one profile dictionary."""
    input_df = pd.DataFrame([profile])
    X_input = prepare_feature_matrix(input_df, feature_columns)
    return float(rf_model.predict_proba(X_input)[0, 1])


def evaluate_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> tuple[dict, np.ndarray]:
    """Compute classification metrics at a chosen threshold."""
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    return metrics, cm


def get_feature_importance_df(rf_model, feature_columns: list[str]) -> pd.DataFrame:
    """Return sorted feature importance table."""
    importance_df = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Importance": rf_model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)
    return importance_df


def assign_intervention_plan(df_watch: pd.DataFrame, df_all: pd.DataFrame) -> pd.DataFrame:
    """Add simple rule-based risk drivers and action suggestions."""
    income_median = df_all["MonthlyIncome"].median()
    distance_q75 = df_all["DistanceFromHome"].quantile(0.75)

    out = df_watch.copy()
    risk_drivers = []
    actions = []
    priority_scores = []

    for _, row in out.iterrows():
        reasons = []
        priority = 0

        if row.get("YearsAtCompany", 99) <= 2:
            reasons.append("Early tenure")
            priority += 3
        if row.get("OverTime", "No") == "Yes":
            reasons.append("OverTime")
            priority += 3
        if row.get("JobSatisfaction", 4) <= 2:
            reasons.append("Low satisfaction")
            priority += 3
        if row.get("MonthlyIncome", income_median) < income_median:
            reasons.append("Below-median income")
            priority += 2
        if row.get("YearsSinceLastPromotion", 0) >= 3:
            reasons.append("No recent promotion")
            priority += 2
        if row.get("DistanceFromHome", 0) > distance_q75:
            reasons.append("Long commute")
            priority += 1

        if "Low satisfaction" in reasons:
            action = "Schedule manager check-in + career discussion"
        elif "OverTime" in reasons:
            action = "Reduce overtime load and rebalance shifts"
        elif "No recent promotion" in reasons:
            action = "Define growth plan and promotion milestones"
        elif "Below-median income" in reasons:
            action = "Compensation review"
        elif "Early tenure" in reasons:
            action = "Mentorship + onboarding reinforcement"
        else:
            action = "Monthly monitoring"

        risk_drivers.append(", ".join(reasons) if reasons else "General risk pattern")
        actions.append(action)
        priority_scores.append(priority)

    out["RiskDrivers"] = risk_drivers
    out["SuggestedAction"] = actions
    out["PriorityScore"] = priority_scores
    return out.sort_values(["PriorityScore", "AttritionRisk"], ascending=[False, False])


def risk_color(risk_score: float) -> str:
    if risk_score < 0.3:
        return "#2ecc71"
    if risk_score < 0.6:
        return "#f39c12"
    return "#e74c3c"


def main():
    st.title("HR Employee Attrition Analysis Dashboard")
    st.caption("Interactive analytics for attrition risk, modeling insights, and HR action planning")

    try:
        lr_model, rf_model, scaler, df, feature_columns = load_models_and_data()
    except FileNotFoundError:
        st.error("Model files not found. Run `python main.py` first.")
        return
    except Exception as exc:
        st.error(f"Unable to load dashboard resources: {exc}")
        return

    X_model = prepare_feature_matrix(df, feature_columns)
    y_score = rf_model.predict_proba(X_model)[:, 1]
    y_true = (df["Attrition"] == "Yes").astype(int).values

    df_risk = df.copy()
    df_risk["AttritionRisk"] = y_score
    df_risk["RiskCategory"] = pd.cut(
        df_risk["AttritionRisk"],
        bins=[0.0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )

    feature_importance_df = get_feature_importance_df(rf_model, feature_columns)

    page = st.sidebar.radio(
        "Select a section",
        [
            "Dashboard Overview",
            "EDA Insights",
            "Risk Analysis",
            "At-Risk Employees",
            "Risk Predictor",
            "Model Lab",
            "Executive Report",
        ],
    )

    if page == "Dashboard Overview":
        col1, col2, col3, col4 = st.columns(4)

        total_employees = len(df)
        attrition_count = int((df["Attrition"] == "Yes").sum())
        attrition_rate = attrition_count / total_employees * 100
        avg_risk = y_score.mean() * 100
        top_dept = df_risk.groupby("Department")["AttritionRisk"].mean().sort_values(ascending=False)

        col1.metric("Total Employees", f"{total_employees:,}")
        col2.metric("Employees Who Left", f"{attrition_count:,}", f"{attrition_rate:.1f}%")
        col3.metric("Avg Predicted Risk", f"{avg_risk:.1f}%")
        col4.metric("Highest Risk Dept", f"{top_dept.index[0]}", f"{top_dept.iloc[0]:.1%}")

        st.divider()
        c1, c2 = st.columns(2)

        with c1:
            fig, ax = plt.subplots(figsize=(7, 5))
            attrition_counts = df["Attrition"].value_counts()
            ax.pie(
                attrition_counts,
                labels=["Stayed", "Left"],
                autopct="%1.1f%%",
                colors=["#2ecc71", "#e74c3c"],
                startangle=90,
            )
            ax.set_title("Overall Attrition Rate")
            st.pyplot(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(7, 5))
            dept_attrition = pd.crosstab(df["Department"], df["Attrition"], normalize="index") * 100
            dept_attrition.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
            ax.set_title("Attrition Rate by Department")
            ax.set_ylabel("Percentage")
            ax.set_xlabel("Department")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
            ax.legend(["Stayed", "Left"])
            st.pyplot(fig)

        st.divider()
        c3, c4 = st.columns(2)

        with c3:
            st.subheader("Top 10 Risk Drivers (Model)")
            top10 = feature_importance_df.head(10).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(top10["Feature"], top10["Importance"], color="#3498db")
            ax.set_xlabel("Importance Score")
            ax.set_title("Random Forest Feature Importance")
            st.pyplot(fig)

        with c4:
            st.subheader("Tenure vs Predicted Risk")
            tenure_risk = df_risk.groupby("YearsAtCompany")["AttritionRisk"].mean()
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(tenure_risk.index, tenure_risk.values, marker="o", color="#e74c3c")
            ax.fill_between(tenure_risk.index, tenure_risk.values, alpha=0.2, color="#e74c3c")
            ax.set_xlabel("Years at Company")
            ax.set_ylabel("Avg Risk")
            ax.set_ylim(0, 1)
            ax.set_title("Tenure Cliff Signal")
            st.pyplot(fig)

    elif page == "EDA Insights":
        tabs = st.tabs(["Income", "Overtime", "Distance", "Tenure", "Satisfaction"])

        with tabs[0]:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(
                x="Attrition",
                y="MonthlyIncome",
                hue="Attrition",
                data=df,
                ax=ax,
                palette={"No": "#2ecc71", "Yes": "#e74c3c"},
                dodge=False,
            )
            if ax.legend_ is not None:
                ax.legend_.remove()
            ax.set_title("Monthly Income vs Attrition")
            st.pyplot(fig)

        with tabs[1]:
            fig, ax = plt.subplots(figsize=(8, 5))
            overtime_attrition = pd.crosstab(df["OverTime"], df["Attrition"], normalize="index") * 100
            overtime_attrition.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
            ax.set_title("Attrition Rate by OverTime")
            ax.set_ylabel("Percentage")
            ax.legend(["Stayed", "Left"])
            st.pyplot(fig)

        with tabs[2]:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(
                x="Attrition",
                y="DistanceFromHome",
                hue="Attrition",
                data=df,
                ax=ax,
                palette={"No": "#2ecc71", "Yes": "#e74c3c"},
                dodge=False,
            )
            if ax.legend_ is not None:
                ax.legend_.remove()
            ax.set_title("Distance from Home vs Attrition")
            st.pyplot(fig)

        with tabs[3]:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(
                x="Attrition",
                y="YearsAtCompany",
                hue="Attrition",
                data=df,
                ax=ax,
                palette={"No": "#2ecc71", "Yes": "#e74c3c"},
                dodge=False,
            )
            if ax.legend_ is not None:
                ax.legend_.remove()
            ax.set_title("Tenure vs Attrition")
            st.pyplot(fig)

        with tabs[4]:
            fig, ax = plt.subplots(figsize=(8, 5))
            satisfaction_attrition = pd.crosstab(df["JobSatisfaction"], df["Attrition"], normalize="index") * 100
            satisfaction_attrition.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
            ax.set_title("Attrition Rate by Job Satisfaction")
            ax.set_ylabel("Percentage")
            st.pyplot(fig)

    elif page == "Risk Analysis":
        threshold = st.slider("Decision Threshold", min_value=0.1, max_value=0.9, value=0.6, step=0.05)
        metrics, cm = evaluate_threshold(y_true, y_score, threshold)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        col2.metric("Precision", f"{metrics['precision']:.2%}")
        col3.metric("Recall", f"{metrics['recall']:.2%}")
        col4.metric("F1", f"{metrics['f1']:.2%}")

        st.divider()
        c1, c2 = st.columns(2)

        with c1:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(df_risk["AttritionRisk"], bins=20, color="#3498db", edgecolor="black", alpha=0.7)
            ax.axvline(x=threshold, color="red", linestyle="--", linewidth=2, label=f"Threshold = {threshold:.2f}")
            ax.set_xlabel("Attrition Risk Score")
            ax.set_ylabel("Employees")
            ax.set_title("Risk Score Distribution")
            ax.legend()
            st.pyplot(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title("Confusion Matrix at Selected Threshold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticklabels(["Stayed", "Left"])
            ax.set_yticklabels(["Stayed", "Left"])
            st.pyplot(fig)

        st.divider()
        st.subheader("Department Risk Ranking")
        dept_risk = df_risk.groupby("Department")["AttritionRisk"].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(dept_risk.index, dept_risk.values, color="#e67e22")
        ax.set_ylabel("Average Risk")
        ax.set_xlabel("Department")
        ax.set_ylim(0, 1)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}", ha="center", va="bottom")
        st.pyplot(fig)

    elif page == "At-Risk Employees":
        threshold = st.slider("Risk Threshold", min_value=0.0, max_value=1.0, value=0.6, step=0.05)

        departments = sorted(df_risk["Department"].unique())
        selected_departments = st.multiselect("Department Filter", departments, default=departments)

        watch_list = df_risk[(df_risk["AttritionRisk"] > threshold) & (df_risk["Department"].isin(selected_departments))]
        watch_list = watch_list.sort_values("AttritionRisk", ascending=False)
        watch_with_actions = assign_intervention_plan(watch_list, df_risk)

        st.subheader(f"{len(watch_with_actions)} employees above {threshold:.0%} risk")

        display_cols = [
            "EmployeeID",
            "Department",
            "JobRole",
            "YearsAtCompany",
            "OverTime",
            "JobSatisfaction",
            "MonthlyIncome",
            "AttritionRisk",
            "PriorityScore",
            "RiskDrivers",
            "SuggestedAction",
        ]
        available_cols = [col for col in display_cols if col in watch_with_actions.columns]

        st.dataframe(
            watch_with_actions[available_cols].style.format({"AttritionRisk": "{:.1%}", "MonthlyIncome": "${:,.0f}"}),
            use_container_width=True,
        )

        csv_data = watch_with_actions[available_cols].to_csv(index=False)
        st.download_button(
            label="Download Action Plan CSV",
            data=csv_data,
            file_name=f"attrition_action_plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

    elif page == "Risk Predictor":
        st.caption("Predict attrition risk and run simple what-if simulations")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=80, value=35)
            distance = st.number_input("Distance from Home", min_value=1, max_value=100, value=10)
            income = st.number_input("Monthly Income", min_value=1000, max_value=50000, value=5000)
            years = st.number_input("Years at Company", min_value=0, max_value=50, value=5)

        with col2:
            satisfaction = st.slider("Job Satisfaction", min_value=1, max_value=4, value=3)
            num_companies = st.number_input("Number of Previous Companies", min_value=0, max_value=20, value=2)
            years_since_promo = st.number_input("Years Since Last Promotion", min_value=0, max_value=30, value=2)
            performance = st.number_input("Performance Rating", min_value=1, max_value=5, value=3)

        with col3:
            department = st.selectbox("Department", sorted(df["Department"].unique()))
            job_role = st.selectbox("Job Role", sorted(df["JobRole"].unique()))
            education_field = st.selectbox("Education Field", sorted(df["EducationField"].unique()))
            overtime = st.selectbox("OverTime", ["No", "Yes"])
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])

        if st.button("Predict Risk Score", use_container_width=True):
            profile = build_default_employee(df)
            profile.update(
                {
                    "Age": age,
                    "DistanceFromHome": distance,
                    "MonthlyIncome": income,
                    "YearsAtCompany": years,
                    "JobSatisfaction": satisfaction,
                    "NumCompaniesWorked": num_companies,
                    "YearsSinceLastPromotion": years_since_promo,
                    "PerformanceRating": performance,
                    "Department": department,
                    "JobRole": job_role,
                    "EducationField": education_field,
                    "OverTime": overtime,
                    "MaritalStatus": marital_status,
                }
            )

            baseline_profile = build_default_employee(df)
            base_risk = predict_profile_risk(baseline_profile, rf_model, feature_columns)
            risk_score = predict_profile_risk(profile, rf_model, feature_columns)
            delta = risk_score - base_risk

            if risk_score < 0.3:
                st.success(f"LOW RISK: {risk_score:.1%}")
            elif risk_score < 0.6:
                st.warning(f"MEDIUM RISK: {risk_score:.1%}")
            else:
                st.error(f"HIGH RISK: {risk_score:.1%}")

            st.metric("Difference vs Baseline Employee", f"{delta:+.1%}")

            fig, ax = plt.subplots(figsize=(10, 2))
            ax.barh([0], [risk_score], color=risk_color(risk_score))
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel("Risk Score")
            ax.axvline(x=0.3, color="orange", linestyle="--", alpha=0.5)
            ax.axvline(x=0.6, color="red", linestyle="--", alpha=0.5)
            st.pyplot(fig)

            st.subheader("What-If Simulation")

            scenarios = []

            scenario_ot = profile.copy()
            scenario_ot["OverTime"] = "No"
            scenarios.append(("If OverTime becomes No", predict_profile_risk(scenario_ot, rf_model, feature_columns)))

            scenario_sat = profile.copy()
            scenario_sat["JobSatisfaction"] = min(4, int(profile["JobSatisfaction"]) + 1)
            scenarios.append(("If Job Satisfaction improves by 1", predict_profile_risk(scenario_sat, rf_model, feature_columns)))

            scenario_promo = profile.copy()
            scenario_promo["YearsSinceLastPromotion"] = 0
            scenarios.append(("If promoted this year", predict_profile_risk(scenario_promo, rf_model, feature_columns)))

            scenario_income = profile.copy()
            scenario_income["MonthlyIncome"] = int(profile["MonthlyIncome"] * 1.10)
            scenarios.append(("If income increases by 10%", predict_profile_risk(scenario_income, rf_model, feature_columns)))

            sim_df = pd.DataFrame(scenarios, columns=["Scenario", "PredictedRisk"])
            sim_df["RiskChange"] = sim_df["PredictedRisk"] - risk_score
            sim_df = sim_df.sort_values("PredictedRisk")

            st.dataframe(sim_df.style.format({"PredictedRisk": "{:.1%}", "RiskChange": "{:+.1%}"}), use_container_width=True)

            fig, ax = plt.subplots(figsize=(9, 4))
            ax.barh(sim_df["Scenario"], sim_df["PredictedRisk"], color="#5dade2")
            ax.axvline(x=risk_score, color="black", linestyle="--", label="Current profile")
            ax.set_xlim(0, 1)
            ax.set_xlabel("Predicted Risk")
            ax.set_title("What-If Scenario Comparison")
            ax.legend()
            st.pyplot(fig)

    elif page == "Model Lab":
        st.subheader("Model Performance and Explainability")

        col1, col2, col3 = st.columns(3)
        col1.metric("ROC-AUC (Full Dataset)", f"{roc_auc_score(y_true, y_score):.3f}")

        m_50, _ = evaluate_threshold(y_true, y_score, 0.5)
        m_60, _ = evaluate_threshold(y_true, y_score, 0.6)
        col2.metric("Precision @ 0.50", f"{m_50['precision']:.2%}")
        col3.metric("Recall @ 0.60", f"{m_60['recall']:.2%}")

        tabs = st.tabs(["Threshold Tuning", "Feature Importance", "Data Quality"])

        with tabs[0]:
            t = st.slider("Threshold (Model Lab)", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
            mt, cm = evaluate_threshold(y_true, y_score, t)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{mt['accuracy']:.2%}")
            c2.metric("Precision", f"{mt['precision']:.2%}")
            c3.metric("Recall", f"{mt['recall']:.2%}")
            c4.metric("F1", f"{mt['f1']:.2%}")

            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
            ax.set_title("Confusion Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticklabels(["Stayed", "Left"])
            ax.set_yticklabels(["Stayed", "Left"])
            st.pyplot(fig)

        with tabs[1]:
            topn = st.slider("Number of Features", min_value=5, max_value=20, value=10, step=1)
            top_feat = feature_importance_df.head(topn).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(top_feat["Feature"], top_feat["Importance"], color="#2e86c1")
            ax.set_xlabel("Importance")
            ax.set_title("Top Model Features")
            st.pyplot(fig)

            st.dataframe(feature_importance_df.head(topn), use_container_width=True)
            st.download_button(
                label="Download Feature Importance CSV",
                data=feature_importance_df.to_csv(index=False),
                file_name="feature_importance.csv",
                mime="text/csv",
            )

        with tabs[2]:
            missing = df.isnull().sum().sum()
            duplicates = int(df.duplicated().sum())
            rows, cols = df.shape
            d1, d2, d3 = st.columns(3)
            d1.metric("Rows", rows)
            d2.metric("Columns", cols)
            d3.metric("Missing Values", int(missing))
            st.write(f"Duplicate rows: {duplicates}")
            st.dataframe(df.describe(include="all"), use_container_width=True)

    elif page == "Executive Report":
        try:
            with open("reports/HR_Attrition_Executive_Report.txt", "r", encoding="utf-8") as f:
                report_text = f.read()

            st.text(report_text)

            st.download_button(
                label="Download Full Report (TXT)",
                data=report_text,
                file_name=f"HR_Attrition_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
            )

            watchlist_path = "reports/At_Risk_Employees_Watch_List.csv"
            if os.path.isfile(watchlist_path):
                watch_df = pd.read_csv(watchlist_path)
                st.subheader("Watch List Preview")
                st.dataframe(watch_df.head(20), use_container_width=True)

        except FileNotFoundError:
            st.error("Report not found. Run `python main.py` to generate it.")


if __name__ == "__main__":
    main()
