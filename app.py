"""
app.py — Customer Churn Predictor
Designed for Customer Success managers — no ML knowledge required.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# ── Load model ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load('model/churn_model.joblib')
    with open('model/feature_names.json') as f:
        features = json.load(f)
    return model, features

@st.cache_data
def load_at_risk():
    return pd.read_csv('model/top_at_risk.csv')

model, feature_names = load_model()
explainer = shap.TreeExplainer(model)

# ── Header ─────────────────────────────────────────────────
st.title("📉 Customer Churn Predictor")
st.markdown(
    "**For Customer Success Managers** — See which accounts are at risk "
    "this week and understand exactly why, so you know what to say on the call."
)
st.divider()

# ── Tabs ───────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🚨 At-Risk Accounts",
    "🔍 Predict Single Account",
    "📊 Model Explainability"
])

# ── Tab 1: At-Risk Accounts ────────────────────────────────
with tab1:
    st.header("Top Accounts to Call This Week")
    st.markdown(
        "Sorted by churn probability. Focus on the red ones — "
        "these accounts need a call before the end of the week."
    )
    
    at_risk = load_at_risk()
    
    # Colour code by risk level
    def risk_label(prob):
        if prob >= 0.7:
            return "🔴 HIGH RISK"
        elif prob >= 0.4:
            return "🟡 MEDIUM RISK"
        else:
            return "🟢 LOW RISK"
    
    at_risk['Risk Level'] = at_risk['churn_probability'].apply(risk_label)
    at_risk['Churn Probability'] = at_risk['churn_probability'].apply(
        lambda x: f"{x:.1%}"
    )
    
    st.dataframe(
        at_risk[['Churn Probability', 'Risk Level']].head(20),
        use_container_width=True,
        height=500
    )
    
    st.download_button(
        "📥 Download Full At-Risk List",
        at_risk.to_csv(index=False),
        "at_risk_accounts.csv",
        "text/csv"
    )

# ── Tab 2: Single Account Prediction ──────────────────────
with tab2:
    st.header("Predict Churn Risk for a Single Account")
    st.markdown("Enter the account details below to get an instant risk assessment.")
    
    # Upload CSV option
    uploaded = st.file_uploader(
        "Upload account CSV (must have same columns as training data)",
        type=['csv']
    )
    
    if uploaded:
        input_df = pd.read_csv(uploaded)
        
        # Align columns
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        
        X_input = input_df[feature_names]
        
        proba = model.predict_proba(X_input)[:, 1]
        input_df['Churn Probability'] = proba
        input_df['Risk Level'] = pd.Series(proba).apply(risk_label)
        
        st.dataframe(
            input_df[['Churn Probability', 'Risk Level']],
            use_container_width=True
        )
        
        # SHAP explanation for top risk account
        top_idx = proba.argmax()
        st.subheader(f"Why is Account #{top_idx} at risk?")
        
        shap_vals = explainer.shap_values(X_input.iloc[[top_idx]])
        
        fig, ax = plt.subplots(figsize=(10, 5))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_vals[0],
                base_values=explainer.expected_value,
                data=X_input.iloc[top_idx].values,
                feature_names=feature_names
            ),
            show=False
        )
        st.pyplot(fig)
        plt.close()
        
        st.markdown("""
        **How to read this chart:**
        - 🔴 Red bars push the prediction TOWARD churn
        - 🔵 Blue bars push the prediction AWAY from churn
        - The longer the bar, the stronger the signal
        """)

# ── Tab 3: Model Explainability ────────────────────────────
with tab3:
    st.header("What Drives Churn in Our Customer Base?")
    st.markdown(
        "These are the factors our model found most predictive of churn — "
        "across all customers, not just one."
    )
    
    try:
        st.image('shap_summary.png', 
                 caption='SHAP Feature Importance — higher = stronger churn signal',
                 use_column_width=True)
    except:
        st.info("Run the notebook first to generate shap_summary.png")
    
    st.markdown("""
    ### How to use these insights
    
    If **login_frequency** is the top factor — your CS team should ask:
    *"I noticed you haven't been logging in as much — is the product 
    meeting your needs?"*
    
    If **support_tickets_unresolved** is high — your support team has 
    a direct lever to reduce churn by resolving open tickets faster.
    
    The model gives you the WHAT. Your team provides the WHY and the fix.
    """)