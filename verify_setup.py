"""
Setup verification script.
Checks required files, folders, and dependencies for PROJECT_2.
"""

from __future__ import annotations

import importlib
import os
import sys


def mark(ok: bool) -> str:
    return "[OK]" if ok else "[MISSING]"


def check_dependencies() -> bool:
    print("\n" + "=" * 60)
    print("CHECKING DEPENDENCIES")
    print("=" * 60)

    required_packages = {
        "pandas": "pandas",
        "numpy": "numpy",
        "sklearn": "scikit-learn",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
        "streamlit": "streamlit",
    }

    all_installed = True
    for module_name, package_name in required_packages.items():
        try:
            importlib.import_module(module_name)
            print(f"[OK] {package_name}")
        except ImportError:
            print(f"[MISSING] {package_name}")
            all_installed = False

    return all_installed


def check_file_structure() -> bool:
    print("\n" + "=" * 60)
    print("CHECKING FILE STRUCTURE")
    print("=" * 60)

    required_dirs = ["data", "src", "models", "reports"]

    all_exist = True
    for dir_name in required_dirs:
        exists = os.path.isdir(dir_name)
        print(f"{mark(exists)} {dir_name}/")
        if not exists:
            all_exist = False

    return all_exist


def check_data_files() -> bool:
    print("\n" + "=" * 60)
    print("CHECKING CORE FILES")
    print("=" * 60)

    required_files = {
        "data/hr_data.csv": "HR Dataset",
        "main.py": "Main Pipeline Script",
        "app.py": "Streamlit Dashboard",
        "config.py": "Configuration File",
        "requirements.txt": "Dependencies",
        "README.md": "Documentation",
    }

    all_exist = True
    for file_path, description in required_files.items():
        exists = os.path.isfile(file_path)
        print(f"{mark(exists)} {description} ({file_path})")
        if not exists:
            all_exist = False

    return all_exist


def check_source_files() -> bool:
    print("\n" + "=" * 60)
    print("CHECKING SOURCE MODULES")
    print("=" * 60)

    src_files = {
        "src/utils.py": "Utility Functions",
        "src/data_preprocessing.py": "Data Preprocessing Module",
        "src/exploratory_analysis.py": "EDA Module",
        "src/model_training.py": "Model Training Module",
        "src/model_evaluation.py": "Model Evaluation Module",
        "src/feature_importance.py": "Feature Importance Module",
        "src/generate_report.py": "Report Generation Module",
    }

    all_exist = True
    for file_path, description in src_files.items():
        exists = os.path.isfile(file_path)
        print(f"{mark(exists)} {description} ({file_path})")
        if not exists:
            all_exist = False

    return all_exist


def check_models() -> bool:
    print("\n" + "=" * 60)
    print("CHECKING TRAINED MODELS")
    print("=" * 60)

    model_files = {
        "models/logistic_regression_model.pkl": "Logistic Regression Model",
        "models/random_forest_model.pkl": "Random Forest Model",
        "models/scaler.pkl": "Feature Scaler",
    }

    any_exist = False
    for file_path, description in model_files.items():
        exists = os.path.isfile(file_path)
        if exists:
            print(f"[OK] {description}")
            any_exist = True
        else:
            print(f"[WARN] {description} not found yet (run main.py to generate)")

    return any_exist


def check_reports() -> bool:
    print("\n" + "=" * 60)
    print("CHECKING REPORT OUTPUTS")
    print("=" * 60)

    report_files = {
        "reports/HR_Attrition_Executive_Report.txt": "Executive Report",
        "reports/At_Risk_Employees_Watch_List.csv": "Watch List",
    }

    any_exist = False
    for file_path, description in report_files.items():
        exists = os.path.isfile(file_path)
        if exists:
            print(f"[OK] {description}")
            any_exist = True
        else:
            print(f"[WARN] {description} not found yet (run main.py to generate)")

    if os.path.isdir("reports"):
        viz_count = len([f for f in os.listdir("reports") if f.lower().endswith(".png")])
        print(f"[INFO] Visualization files found: {viz_count}")

    return any_exist


def main() -> int:
    print("\n" + "=" * 60)
    print("HR ATTRITION ANALYSIS - SETUP VERIFICATION")
    print("=" * 60)

    deps_ok = check_dependencies()
    files_ok = check_file_structure()
    data_ok = check_data_files()
    src_ok = check_source_files()
    models_ok = check_models()
    reports_ok = check_reports()

    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    all_critical_ok = deps_ok and files_ok and data_ok and src_ok

    if all_critical_ok:
        print("[OK] All critical files and dependencies are available.")
        print("Run order:")
        print("1. pip install -r requirements.txt")
        print("2. python main.py")
        print("3. streamlit run app.py")
    else:
        print("[MISSING] Some critical files or dependencies are missing.")
        print("Fix missing items and run verify_setup.py again.")
        return 1

    if not models_ok:
        print("[WARN] Models are not trained yet.")
    if not reports_ok:
        print("[WARN] Reports are not generated yet.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
