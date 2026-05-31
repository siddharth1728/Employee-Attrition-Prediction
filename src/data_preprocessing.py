"""
Stage 1: Data preprocessing and feature encoding.
"""

from __future__ import annotations

import pandas as pd

from src.utils import load_data, print_section


NOMINAL_COLUMNS = ["Department", "JobRole", "EducationField"]


def data_quality_check(df: pd.DataFrame, verbose: bool = True) -> None:
    """Check for missing values, duplicates, and target distribution."""
    if not verbose:
        return

    print_section("DATA QUALITY CHECK")
    print(f"Missing values:\n{df.isnull().sum()}")
    print(f"\nTotal missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    if "Attrition" in df.columns:
        print("\nAttrition distribution:")
        print(df["Attrition"].value_counts())
        print(f"\nAttrition rate: {(df['Attrition'] == 'Yes').sum() / len(df) * 100:.2f}%")


def encode_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Encode categorical variables for machine learning models."""
    df_encoded = df.copy()

    if verbose:
        print_section("CATEGORICAL ENCODING")

    if "Attrition" in df_encoded.columns:
        df_encoded["Attrition"] = (df_encoded["Attrition"] == "Yes").astype(int)

    if "OverTime" in df_encoded.columns:
        df_encoded["OverTime"] = (df_encoded["OverTime"] == "Yes").astype(int)

    if "MaritalStatus" in df_encoded.columns:
        marital_mapping = {"Single": 0, "Married": 1, "Divorced": 2}
        df_encoded["MaritalStatus"] = df_encoded["MaritalStatus"].map(marital_mapping)

    nominal_cols = [col for col in NOMINAL_COLUMNS if col in df_encoded.columns]
    if nominal_cols:
        df_encoded = pd.get_dummies(df_encoded, columns=nominal_cols, drop_first=True)

    if "EmployeeID" in df_encoded.columns:
        df_encoded = df_encoded.drop("EmployeeID", axis=1)

    if verbose:
        print("[OK] Encoding complete")
        print(f"Final encoded shape: {df_encoded.shape}")

    return df_encoded


def preprocess_pipeline(data_path: str, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the complete preprocessing pipeline."""
    if verbose:
        print("\n" + "=" * 60)
        print("STAGE 1: DATA PREPROCESSING & ENCODING")
        print("=" * 60)

    df = load_data(data_path)
    data_quality_check(df, verbose=verbose)

    if verbose:
        print_section("BASIC STATISTICS")
        print(df.describe(include="all"))

    df_encoded = encode_data(df, verbose=verbose)
    return df, df_encoded


if __name__ == "__main__":
    preprocess_pipeline("data/hr_data.csv")
