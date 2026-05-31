# 🚀 QUICK START GUIDE

## Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

## Step 2: Run the Complete Analysis Pipeline
```bash
python main.py
```

This will execute all 6 stages:
1. ✅ Data Preprocessing & Encoding
2. ✅ Exploratory Data Analysis (EDA)
3. ✅ Model Training (LR & Random Forest)
4. ✅ Model Evaluation & Comparison
5. ✅ Feature Importance & Risk Profiling
6. ✅ Executive Summary Report Generation

**Time Required:** ~5-10 minutes

## Step 3: Launch the Interactive Dashboard
```bash
streamlit run app.py
```

**Browser:** Opens automatically at `http://localhost:8501`

---

## 📊 Dashboard Navigation

### 🏠 Dashboard Overview
- View key metrics
- See overall attrition distribution
- Department-level analysis

### 📈 EDA Insights
- Explore data relationships
- Income vs attrition
- Overtime impact
- Distance analysis
- Tenure cliff pattern
- Job satisfaction effects

### 🎯 Risk Analysis
- View risk distribution
- Analyze by department
- Identify high-risk groups

### 👥 At-Risk Employees
- Interactive watch list
- Filter by risk threshold
- Download CSV for action

### 🤖 Risk Predictor
- Predict risk for individual employees
- Interactive input form
- Real-time scoring

### 📋 Executive Report
- Read full executive summary
- Download report as text file

---

## 📁 Output Files (After Running main.py)

### Reports Folder:
```
reports/
├── HR_Attrition_Executive_Report.txt      ← Share with executives
├── At_Risk_Employees_Watch_List.csv       ← Share with managers
├── 1_attrition_overview.png
├── 2_attrition_by_department.png
├── 3_income_analysis.png
├── 4_overtime_analysis.png
├── 5_distance_analysis.png
├── 6_satisfaction_analysis.png
├── 7_tenure_analysis.png
├── 8_age_analysis.png
├── 9_correlation_heatmap.png
├── confusion_matrices.png
├── model_comparison.png
├── roc_curves.png
├── feature_importance.png
├── risk_by_department.png
├── risk_by_tenure.png
└── risk_distribution.png
```

### Models Folder:
```
models/
├── logistic_regression_model.pkl
├── random_forest_model.pkl
└── scaler.pkl
```

---

## 🎯 Key Deliverables

### For HR Director:
📄 `HR_Attrition_Executive_Report.txt`
- Executive overview
- Top 3 attrition drivers
- Strategic recommendations
- Financial impact
- Action items

### For Department Managers:
📊 `At_Risk_Employees_Watch_List.csv`
- List of 60+ high-risk employees
- Risk scores (0-100%)
- Actionable employee IDs

### For Data Team:
📈 16 Professional Visualizations
- EDA charts
- Model evaluation plots
- Risk analysis dashboards

---

## 💡 What Each Stage Does

**Stage 1: Data Preprocessing**
- Loads 100 employee records
- Handles missing values
- Encodes categorical variables
- Output: Ready-to-model dataset

**Stage 2: Exploratory Analysis**
- Creates 9 visualization charts
- Identifies key patterns
- Discovers attrition drivers
- Output: EDA insights + visualizations

**Stage 3: Model Training**
- Trains Logistic Regression
- Trains Random Forest
- Scales features
- Output: 2 trained models + scaler

**Stage 4: Model Evaluation**
- Calculates accuracy, precision, recall
- Compares model performance
- Generates confusion matrices
- Output: Performance metrics

**Stage 5: Risk Profiling**
- Extracts feature importance
- Generates risk scores for all employees
- Creates watch list
- Output: At-risk employee list

**Stage 6: Report Generation**
- Summarizes findings
- Lists recommendations
- Exports watch list as CSV
- Output: Executive reports

---

## 🎓 Key Findings (Expected Output)

### Attrition Rate: ~16%

### Top 3 Drivers:
1. **Years Since Last Promotion** (career stagnation)
2. **Monthly Income** (compensation gaps)
3. **Job Satisfaction** (engagement levels)

### High-Risk Groups:
- 🔴 Employees in first 2 years (TENURE CLIFF)
- 🔴 Employees working overtime
- 🔴 Low job satisfaction (<2/4)
- 🔴 Specific departments with high turnover

### Model Performance:
- Random Forest: **82% Accuracy**
- Recall: **80%** (catches 4 out of 5 actual leavers)

---

## 🔧 Troubleshooting

**Error: "Models not found"**
- Make sure you ran `python main.py` first
- Check that models/ folder exists

**Error: "Data not found"**
- Verify data/hr_data.csv exists
- File should have 101 rows (header + 100 employees)

**Streamlit not starting**
- Try: `pip install streamlit --upgrade`
- Or: `streamlit run app.py --logger.level=debug`

**Slow execution**
- Normal! First run trains models (5-10 min)
- Subsequent runs are faster (uses cached models)

---

## 📞 Questions?

- **How to use the dashboard?** → Check "EDA Insights" tab
- **What to do with watch list?** → Share with managers
- **How accurate are predictions?** → 80% recall, see Stage 4
- **Can I add new employees?** → Use "Risk Predictor" tab

---

## ✅ Success Checklist

- [ ] Installed requirements (`pip install -r requirements.txt`)
- [ ] Ran pipeline (`python main.py`)
- [ ] Launched dashboard (`streamlit run app.py`)
- [ ] Viewed executive report
- [ ] Downloaded watch list CSV
- [ ] Shared findings with HR team

---

**You're all set! 🎉**

The analysis is complete and ready for HR action.

