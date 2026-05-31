"""
Configuration and Constants for HR Attrition Analysis
"""

# ============================================================================
# PROJECT INFORMATION
# ============================================================================
PROJECT_NAME = "HR Employee Attrition Analysis"
PROJECT_VERSION = "1.0.0"
AUTHOR = "Data Analytics Team"
CREATED_DATE = "May 2026"

# ============================================================================
# DATA PATHS
# ============================================================================
DATA_PATH = "data/hr_data.csv"
MODELS_PATH = "models/"
REPORTS_PATH = "reports/"
VISUALIZATIONS_PATH = "reports/"

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
TRAIN_TEST_SPLIT = 0.2  # 80% train, 20% test
RANDOM_STATE = 42  # For reproducibility
LOGISTIC_REGRESSION_MAX_ITER = 1000

RANDOM_FOREST_CONFIG = {
    'n_estimators': 100,
    'random_state': 42,
    'n_jobs': -1,  # Use all CPU cores
    'max_depth': None,
    'min_samples_split': 5,
    'min_samples_leaf': 2
}

# ============================================================================
# FEATURE CONFIGURATION
# ============================================================================
CATEGORICAL_ORDINAL = ['Attrition', 'OverTime', 'MaritalStatus', 'JobSatisfaction']
CATEGORICAL_NOMINAL = ['Department', 'JobRole', 'EducationField']

# Encoding mappings
MARITAL_MAPPING = {'Single': 0, 'Married': 1, 'Divorced': 2}

# ============================================================================
# RISK THRESHOLDS
# ============================================================================
RISK_LOW = 0.3        # < 30% risk
RISK_MEDIUM = 0.6     # 30-60% risk
RISK_HIGH = 1.0       # > 60% risk

RISK_CATEGORIES = {
    'Low': (0, 0.3),
    'Medium': (0.3, 0.6),
    'High': (0.6, 1.0)
}

# ============================================================================
# REPORTING CONFIGURATION
# ============================================================================
REPORT_FILENAME = "HR_Attrition_Executive_Report.txt"
WATCH_LIST_FILENAME = "At_Risk_Employees_Watch_List.csv"

# Features to display in watch list
WATCH_LIST_COLUMNS = [
    'EmployeeID', 'Age', 'Department', 'JobRole', 
    'MonthlyIncome', 'YearsAtCompany', 'JobSatisfaction', 
    'OverTime', 'AttritionRisk'
]

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================
FIGURE_SIZE = (12, 6)
DPI = 300
STYLE = "whitegrid"

# Color scheme
COLORS = {
    'stayed': '#2ecc71',      # Green
    'left': '#e74c3c',        # Red
    'low_risk': '#2ecc71',    # Green
    'medium_risk': '#f39c12', # Orange
    'high_risk': '#e74c3c',   # Red
    'primary': '#3498db',     # Blue
    'secondary': '#95a5a6'    # Gray
}

# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================
TOP_FEATURES_DISPLAY = 15
TOP_DRIVERS_COUNT = 3
WATCH_LIST_DISPLAY_ROWS = 50

# ============================================================================
# MODEL PERFORMANCE TARGETS
# ============================================================================
TARGET_ACCURACY = 0.75
TARGET_RECALL = 0.75  # Important: catch most actual leavers
TARGET_PRECISION = 0.70

# ============================================================================
# BUSINESS METRICS
# ============================================================================
REPLACEMENT_COST_MULTIPLIER = 2.0  # 200% of annual salary
ANNUAL_SALARY_AVERAGE = 50000  # Average employee salary estimate

# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================
STREAMLIT_THEME = "light"
STREAMLIT_PORT = 8501

# ============================================================================
# LOGGING
# ============================================================================
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
