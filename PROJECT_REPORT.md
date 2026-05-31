# HR Employee Attrition Analysis  
## Project Report

**Project Name:** HR Employee Attrition Analysis  
**Version:** 1.0.0  
**Author:** Data Analytics Team  
**Report Date:** May 28, 2026  
**Project Status:** Production-ready pipeline with generated outputs

## 1. Executive Summary
This project builds an end-to-end machine learning pipeline to identify employees at risk of attrition and support proactive retention planning.

Key outcomes from the latest generated report:
- Total employees analyzed: **100**
- Employees who left: **39**
- Attrition rate: **39.0%**
- High-risk employees (>60% risk): **39**
- Selected model: **Random Forest**

## 2. Business Problem
Employee attrition creates high replacement and productivity costs. The project goal is to answer:
- Who is likely to leave?
- What factors are driving attrition?
- Which interventions should HR prioritize first?

## 3. Project Objectives
1. Build a reliable attrition prediction model.
2. Identify top drivers of attrition.
3. Segment employees by risk level.
4. Produce actionable outputs for HR leadership and managers.

## 4. Dataset and Scope
| Item | Value |
|---|---|
| Dataset | `data/hr_data.csv` |
| Employee records | 100 |
| Target variable | `Attrition` (Yes/No) |
| Key feature groups | Demographics, tenure, compensation, satisfaction, overtime, promotion history |

## 5. Methodology
| Stage | Description | Main Outputs |
|---|---|---|
| 1. Data Preprocessing | Data cleaning, encoding, feature preparation | Model-ready dataset |
| 2. Exploratory Analysis | Attrition pattern discovery and visualization | 9 EDA charts |
| 3. Model Training | Logistic Regression and Random Forest training | Trained models + scaler |
| 4. Model Evaluation | Accuracy/precision/recall/F1 evaluation | Evaluation charts + metrics |
| 5. Risk Profiling | Feature importance and employee risk scoring | Watch list + risk charts |
| 6. Report Generation | Executive-level summary and action guidance | Executive report + CSV |

## 6. Model Performance Snapshot
From `reports/HR_Attrition_Executive_Report.txt`:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Random Forest (selected) | 100.0% | 100.0% | 100.0% | 1.000 |

Validation note:
- Current metrics are exceptionally high for this dataset. Before enterprise rollout, perform additional validation using a fresh holdout dataset and cross-validation.

## 7. Key Attrition Drivers
Top three model drivers:

| Rank | Feature | Importance | Relative Impact |
|---:|---|---:|---:|
| 1 | YearsSinceLastPromotion | 0.1689 | 16.9% |
| 2 | YearsAtCompany | 0.1506 | 15.1% |
| 3 | JobSatisfaction | 0.1197 | 12.0% |

## 8. Risk Distribution
| Risk Band | Definition | Employee Count |
|---|---|---:|
| Low | <30% | 61 |
| Medium | 30% to 60% | 0 |
| High | >60% | 39 |

## 9. Departmental Risk Insights
| Department | Average Risk | Risk Label |
|---|---:|---|
| Finance | 45.3% | Medium |
| IT | 41.1% | Medium |
| Sales | 39.8% | Low |
| HR | 37.0% | Low |
| Marketing | 27.5% | Low |

## 10. Deliverables Produced
| Path | Deliverable |
|---|---|
| `reports/HR_Attrition_Executive_Report.txt` | Executive summary report |
| `reports/At_Risk_Employees_Watch_List.csv` | At-risk employee watch list |
| `reports/*.png` | 16 visualizations (EDA, model evaluation, risk analysis) |
| `models/random_forest_model.pkl` | Selected production model |
| `models/logistic_regression_model.pkl` | Baseline model |
| `models/scaler.pkl` | Feature scaler for inference |
| `app.py` | Streamlit dashboard for interactive exploration |

## 11. Strategic Recommendations
Immediate (0-3 months):
- Strengthen onboarding and mentorship for early-tenure employees.
- Run compensation review for high-risk roles.
- Conduct stay interviews for high-risk employees.

Medium-term (3-6 months):
- Improve workload and overtime balance.
- Create clearer promotion and career progression pathways.
- Execute targeted retention plans for higher-risk departments.

Long-term (6-12 months):
- Run recurring engagement surveys.
- Re-train model quarterly with updated HR data.
- Track retention program outcomes against risk and attrition trends.

## 12. Dashboard Access
From `LIVE_LINK.txt`:
- Local URL: `http://localhost:8501`
- Network URL: `http://10.119.28.129:8501`

## 13. Execution Commands
```bash
pip install -r requirements.txt
python main.py
streamlit run app.py
```

## 14. Conclusion
The project successfully delivers a full analytics workflow for attrition prediction, risk segmentation, and actionable HR guidance. Existing outputs are ready for stakeholder review, and the next priority is production-grade validation on new unseen data before organizational-scale deployment.
