import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import plotly.express as px

# 1. Page Configuration
st.set_page_config(page_title="OmniCare AI | Hospital Management", layout="wide", page_icon="🏥")
st.title("🏥 OmniCare: Healthcare Resource & Appointment Optimizer")
st.markdown("---")

# 2. Synthetic Healthcare Dataset
@st.cache_data
def load_healthcare_data():
    np.random.seed(42)
    rows = 1500
    data = pd.DataFrame({
        'Age': np.random.randint(0, 100, rows),
        'Days_Wait': np.random.randint(0, 30, rows), # Days between booking and appt
        'SMS_Received': np.random.choice([0, 1], rows),
        'Scholarship': np.random.choice([0, 1], rows), # Gov assistance
        'Previous_No_Shows': np.random.randint(0, 5, rows)
    })
    # Business Logic: Higher wait and previous no-shows = higher current no-show risk
    data['No_Show'] = ((data['Days_Wait'] * 0.5) + (data['Previous_No_Shows'] * 0.8) - (data['SMS_Received'] * 2) > 5).astype(int)
    return data

df = load_healthcare_data()
X = df.drop('No_Show', axis=1)
y = df['No_Show']

# 3. XGBoost Model Training
model = xgb.XGBClassifier(n_estimators=100, max_depth=4)
model.fit(X, y)

# 4. Dashboard Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Patient & Appointment Details")
    u_age = st.number_input("Patient Age", 0, 100, 45)
    u_wait = st.slider("Days Waiting for Appointment", 0, 30, 7)
    u_sms = st.selectbox("SMS Reminder Sent?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    u_prev = st.slider("Previous Missed Appointments", 0, 10, 1)
    u_sch = st.checkbox("Government Health Scholarship")

    if st.button("Analyze Attendance Risk"):
        input_data = pd.DataFrame([[u_age, u_wait, u_sms, int(u_sch), u_prev]], columns=X.columns)
        prob = model.predict_proba(input_data)[0][1]
        
        st.write("---")
        if prob > 0.5:
            st.error(f"⚠️ **High No-Show Risk:** {prob:.2%}")
            st.warning("Action: Call patient to confirm or overbook this slot.")
        else:
            st.success(f"✅ **Low No-Show Risk:** {prob:.2%}")

with col2:
    st.subheader("🔍 Clinical Interpretability (SHAP)")
    # SHAP Explainer
    explainer = shap.TreeExplainer(model)
    input_df = pd.DataFrame([[u_age, u_wait, u_sms, int(u_sch), u_prev]], columns=X.columns)
    shap_values = explainer.shap_values(input_df)

    # Plot
    fig, ax = plt.subplots()
    shap.bar_plot(shap_values[0], feature_names=X.columns, show=False)
    plt.title("Risk Factor Contribution")
    st.pyplot(fig)

    # Visualizing Wait Time Impact
    st.write("**Wait Time vs No-Show Trend**")
    fig_line = px.histogram(df, x="Days_Wait", color="No_Show", barmode="group", nbins=10)
    st.plotly_chart(fig_line, use_container_width=True)

st.markdown("---")
st.caption("Developed for Cognizant Internship | Tech Stack: XGBoost, SHAP, Streamlit, Plotly")