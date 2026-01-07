# Customer Churn Analysis (Telecommunications)

This project analyzed customer data to understand who is most likely to churn and why. The focus goes beyond building predictive models by uncovering meaningful customer behavior patterns and translating them into clear, practical recommendations that can help reduce churn and improve customer retention.

## Project Overview
- Exploratory analysis of customer behavior and churn patterns
- Feature engineering to understand service usage and customer value
- Churn prediction using Logistic Regression and Random Forest models
- Handling class imbalance with SMOTE
- Model evaluation using precision, recall, F1-score, ROC-AUC, and confusion matrices
- Business-focused interpretation of results

## Key Insights
- Month-to-month customers show the highest churn risk
- Short customer tenure strongly correlates with churn
- Customers using fewer services are more likely to leave
- Higher monthly charges increase churn probability
- Long-term contracts and bundled services improve retention

## Business Recommendations
- Prioritize retention efforts for new and month-to-month customers
- Encourage service bundling and longer contract plans
- Introduce early onboarding and targeted loyalty incentives
- Monitor high-spend, low-engagement customers closely

## Repository Contents
- `notebooks/` – Full churn analysis in Jupyter Notebook
- `report/` – Detailed PDF report and visualizations
- `data/` – Dataset used for analysis

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Imbalanced-learn