import streamlit as st
import numpy as np
import pandas as pd
import pickle
import json
import shap
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# ── Load model and features ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('xgb_churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('features.json', 'r') as f:
        features = json.load(f)
    return model, features

@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)

model, model_features = load_model()
explainer = load_explainer(model)

# ── Header ────────────────────────────────────────────────────────────────
st.title("📉 Customer Churn Predictor")
st.markdown("Enter customer details to predict churn probability and understand the **top 3 reasons** driving their risk.")
st.divider()

# ── Sidebar inputs ────────────────────────────────────────────────────────
st.sidebar.header("Customer Details")

senior_citizen    = st.sidebar.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
tenure            = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges   = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
total_charges     = st.sidebar.slider("Total Charges ($)", 0.0, 9000.0, float(tenure * monthly_charges))
num_services      = st.sidebar.slider("Number of Services Subscribed", 0, 8, 2)
is_month_to_month = st.sidebar.selectbox("Contract Type", [1, 0], format_func=lambda x: "Month-to-month" if x == 1 else "Long-term")
paperless_billing = st.sidebar.selectbox("Paperless Billing", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
has_dependents    = st.sidebar.selectbox("Has Dependents", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
avg_monthly_spend = total_charges / (tenure + 1)

# ── Build input dataframe ─────────────────────────────────────────────────
input_data = pd.DataFrame([[
    senior_citizen, tenure, monthly_charges, total_charges,
    num_services, is_month_to_month, paperless_billing,
    has_dependents, avg_monthly_spend
]], columns=model_features)

# ── Predict ───────────────────────────────────────────────────────────────
churn_prob  = model.predict_proba(input_data)[0][1]
churn_label = "High Risk 🔴" if churn_prob > 0.6 else "Medium Risk 🟡" if churn_prob > 0.35 else "Low Risk 🟢"

# ── KPI cards ─────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
col1.metric("Churn Probability", f"{churn_prob*100:.1f}%")
col2.metric("Risk Level", churn_label)
col3.metric("Tenure", f"{tenure} months")

st.divider()

# ── SHAP explanation ──────────────────────────────────────────────────────
shap_values = explainer.shap_values(input_data)

shap_df = pd.DataFrame({
    'Feature'   : model_features,
    'SHAP Value': shap_values[0],
    'Value'     : input_data.iloc[0].values
}).sort_values('SHAP Value', ascending=False)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🔍 Top 3 Reasons for Churn Risk")
    top3 = shap_df.head(3)
    for _, row in top3.iterrows():
        direction = "↑ increases" if row['SHAP Value'] > 0 else "↓ decreases"
        color     = "🔴" if row['SHAP Value'] > 0 else "🟢"
        st.markdown(f"{color} **{row['Feature']}** = {row['Value']:.2f} — *{direction} churn risk*")

    st.divider()
    st.subheader("✅ Top 3 Protective Factors")
    bottom3 = shap_df.tail(3).sort_values('SHAP Value')
    for _, row in bottom3.iterrows():
        direction = "↓ reduces" if row['SHAP Value'] < 0 else "↑ adds to"
        st.markdown(f"🟢 **{row['Feature']}** = {row['Value']:.2f} — *{direction} churn risk*")

with col_right:
    st.subheader("📊 Feature Impact Chart")
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ['#D85A30' if v > 0 else '#1D9E75' for v in shap_df['SHAP Value']]
    ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP Value (impact on churn risk)')
    ax.set_title("What is driving this customer's churn risk?")
    plt.tight_layout()
    st.pyplot(fig)

st.divider()

# ── Business recommendation ───────────────────────────────────────────────
st.subheader("💼 Retention Recommendation")
if churn_prob > 0.6:
    st.error(f"""
    **Action required — {churn_prob*100:.1f}% churn risk**

    This customer is high risk. Recommended actions:
    - 📞 Assign to proactive retention team immediately
    - 💰 Offer a loyalty discount or contract upgrade incentive
    - 🔒 Propose switching from month-to-month to annual contract
    - 🎁 Bundle additional services at reduced rate
    """)
elif churn_prob > 0.35:
    st.warning(f"""
    **Monitor closely — {churn_prob*100:.1f}% churn risk**

    This customer shows moderate risk. Recommended actions:
    - 📧 Send personalised engagement email
    - 🎯 Target with relevant product recommendations
    - 📊 Monitor usage patterns over next 30 days
    """)
else:
    st.success(f"""
    **Low risk — {churn_prob*100:.1f}% churn probability**

    This customer appears stable. Recommended actions:
    - ⭐ Consider for upselling additional services
    - 🏆 Enrol in loyalty rewards programme
    """)

st.caption("Built with Python · XGBoost · SHAP · Streamlit | Ifeoluwa Abigail Oyedemi")