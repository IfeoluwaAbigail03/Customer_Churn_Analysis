# Customer Churn Predictor (Telecommunications)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Latest-red)
![Render](https://img.shields.io/badge/Deployed-Render-purple)
![Status](https://img.shields.io/badge/Status-Live-brightgreen)

## Live App
**[View the live app on Render](https://customer-churn-analysis-4t0h.onrender.com/)**

---

## Project Summary
An interactive churn prediction tool built on the IBM Telco Customer Churn
dataset (7,043 customers). Predicts which customers are likely to leave
and explains the **top 3 reasons** driving each customer's risk using SHAP.

> *"Which customers are most likely to churn next month — and why?"*

---

## Key Findings

| Insight | Detail |
|---|---|
| Highest churn group | Month-to-month contracts (highest risk) |
| Tenure effect | 0–1 year customers churn at 47.7% vs 6.6% for 5+ year customers |
| Service impact | Customers with 0 services churn at 43.8% |
| Best model | XGBoost — ROC-AUC 0.823, Churn Recall 75.4% |

---

## Models Compared

| Model | ROC-AUC | Churn Recall |
|---|---|---|
| Logistic Regression (baseline) | 0.8309 | 51.6% |
| Logistic Regression (tuned) | 0.8183 | 74.3% |
| Random Forest (tuned) | 0.7901 | 63.6% |
| **XGBoost (selected)** | **0.8230** | **75.4%** |

**XGBoost selected** for highest churn recall — correctly identifies
3 in 4 customers at risk of leaving.

---

## SHAP Explainability
Every prediction comes with a plain-English explanation:
- Top 3 reasons driving churn risk per customer
- Top 3 protective factors keeping the customer
- Feature impact chart showing direction and magnitude

---

## Business Recommendations
- Prioritise retention for month-to-month and new customers
- Encourage service bundling and longer contract plans
- Introduce early onboarding and targeted loyalty incentives
- Monitor high-spend, low-engagement customers closely

---

## Project Structure

Phase 1 → EDA + churn pattern analysis
Phase 2 → Feature engineering (tenure groups, service count, avg spend)
Phase 3 → Model comparison (LR, RF, SMOTE, XGBoost)
Phase 4 → SHAP explanations (global + per-customer)
Phase 5 → Streamlit dashboard + Render deployment

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| XGBoost | Primary prediction model |
| SHAP | Model explainability |
| Scikit-learn | Preprocessing + baseline models |
| Imbalanced-learn | SMOTE for class imbalance |
| Streamlit | Interactive dashboard |
| Render | Cloud deployment |

---

## Dataset
- **Source:** IBM Telco Customer Churn — Kaggle
- **Size:** 7,043 customers · 21 features
- **Target:** Churn (Yes/No) — 26.5% churn rate

---

##  Run Locally

```bash
git clone https://github.com/IfeoluwaAbigail03/Customer_Churn_Analysis.git
cd Customer_Churn_Analysis
pip install -r requirements.txt
streamlit run app.py
```

---

## 👩🏽Author
**Ifeoluwa Abigail Oyedemi**
- [LinkedIn](https://www.linkedin.com/in/ifeoluwa-oyedemi/)
- [GitHub](https://github.com/IfeoluwaAbigail03)
- oyedemiifeoluwa03@gmail.com