# =========================================
# app.py — Final Streamlined Layout
# =========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------------
# 1️⃣ APP CONFIGURATION
# -----------------------------------------
st.set_page_config(
    page_title="Patient Readmission Risk Dashboard",
    page_icon="🏥",
    layout="wide"
)

# Streamlit style
st.markdown("""
    <style>
        .block-container {padding-top: 1.2rem; padding-bottom: 1rem;}
        h1, h2, h3 {color: #003366;}
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

st.title("🏥 Patient Readmission Risk Dashboard")
st.markdown("Switch between **Hospital View** and **Patient View** to explore key insights.")

# -----------------------------------------
# 2️⃣ LOAD AND CLEAN DATA
# -----------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("diabetic_data.csv")
    df.replace('?', np.nan, inplace=True)
    df['race'] = df['race'].fillna('Unknown')
    df['readmitted'] = df['readmitted'].replace({
        '<30': 'Readmitted <30 days',
        '>30': 'Readmitted >30 days',
        'NO': 'Not readmitted'
    })
    df['readmit_binary'] = df['readmitted'].apply(lambda x: 1 if x == 'Readmitted <30 days' else 0)
    return df

df = load_data()

# -----------------------------------------
# 3️⃣ KPI FUNCTIONS
# -----------------------------------------
def compute_hospital_kpis(df):
    return {
        "Total Patients": f"{len(df):,}",
        "Readmission Rate": f"{df['readmit_binary'].mean() * 100:.2f}%",
        "Avg Length of Stay": f"{df['time_in_hospital'].mean():.2f} days",
        "Avg Medications": f"{df['num_medications'].mean():.2f}",
        "Avg Lab Procedures": f"{df['num_lab_procedures'].mean():.2f}"
    }

def compute_patient_overall_kpis(df):
    age_group = df.groupby('age')['readmit_binary'].mean().reset_index()
    most_risk_age = age_group.loc[age_group['readmit_binary'].idxmax(), 'age']
    return {
        "Most Common Admission Type": int(df['admission_type_id'].mode()[0]),
        "Age Group Most at Risk": most_risk_age,
        "Avg Inpatient Visits": f"{df['number_inpatient'].astype(float).mean():.2f}",
        "Avg Time in Hospital": f"{df['time_in_hospital'].mean():.2f} days",
        "Readmission Rate (<30 days)": f"{df['readmit_binary'].mean() * 100:.2f}%"
    }

def compute_individual_kpis(patient_df):
    readmission_rate = patient_df['readmit_binary'].mean() * 100
    return {
        "Encounters": f"{len(patient_df)}",
        "Avg Length of Stay": f"{patient_df['time_in_hospital'].mean():.2f} days",
        "Avg Medications": f"{patient_df['num_medications'].mean():.2f}",
        "Avg Lab Procedures": f"{patient_df['num_lab_procedures'].mean():.2f}",
        "Readmission Risk (<30 days)": f"{readmission_rate:.2f}%"
    }

# -----------------------------------------
# 4️⃣ VIEW TOGGLE
# -----------------------------------------
view = st.radio(
    "Select View:",
    ["🏥 Hospital View", "❤️ Patient View"],
    horizontal=True
)

# -----------------------------------------
# 5️⃣ HOSPITAL VIEW
# -----------------------------------------
if view == "🏥 Hospital View":
    st.header("🏥 Hospital Performance Overview")

    hospital_kpis = compute_hospital_kpis(df)
    cols = st.columns(len(hospital_kpis))
    for i, (k, v) in enumerate(hospital_kpis.items()):
        cols[i].metric(label=k, value=v)

    st.divider()

    # --- Chart 1: Readmission Distribution ---
    st.subheader("Readmission Distribution")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.countplot(x='readmitted', data=df, palette='Blues', ax=ax)
    ax.set_xlabel(""); ax.set_ylabel("Count")
    st.pyplot(fig)

    # --- Chart 2: Readmission Rate by Age Group ---
    st.subheader("Readmission Rate by Age Group")
    age_rate = df.groupby('age')['readmit_binary'].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(x='age', y='readmit_binary', data=age_rate, palette='coolwarm', ax=ax)
    ax.set_ylabel("Rate"); ax.set_xlabel("Age Group")
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # --- Chart 3: Time in Hospital vs Readmission ---
    st.subheader("Time in Hospital vs Readmission")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(x='readmitted', y='time_in_hospital', data=df, palette='crest', ax=ax)
    ax.set_xlabel(""); ax.set_ylabel("Days")
    st.pyplot(fig)

    # --- Chart 4: Correlation Heatmap ---
    st.subheader("Correlation of Key Variables")
    numeric_cols = ['time_in_hospital','num_lab_procedures','num_medications',
                    'number_inpatient','number_outpatient','number_emergency','readmit_binary']
    corr = df[numeric_cols].astype(float).corr()
    fig, ax = plt.subplots(figsize=(8,5))
    sns.heatmap(corr, annot=True, cmap='YlOrRd', fmt=".2f", ax=ax)
    st.pyplot(fig)

# -----------------------------------------
# 6️⃣ PATIENT VIEW (Aggregated + Dynamic)
# -----------------------------------------
elif view == "❤️ Patient View":
    st.header("❤️ Patient Insights")

    overall_kpis = compute_patient_overall_kpis(df)
    cols = st.columns(len(overall_kpis))
    for i, (k, v) in enumerate(overall_kpis.items()):
        cols[i].metric(label=k, value=v)

    st.divider()

    st.markdown("### Individual Patient Mode")
    show_patient = st.toggle("🔍 View Specific Patient Details", value=False)

    if show_patient:
        patient_ids = df['patient_nbr'].dropna().unique()
        selected_id = st.selectbox("Select a Patient ID:", options=patient_ids)
        patient_df = df[df['patient_nbr'] == selected_id]

        # Individual KPIs
        ind_kpis = compute_individual_kpis(patient_df)
        k_cols = st.columns(len(ind_kpis))
        for i, (k, v) in enumerate(ind_kpis.items()):
            k_cols[i].metric(label=k, value=v)

        st.markdown("---")

        # --- Chart 1: Time in Hospital ---
        st.subheader("Time in Hospital over Encounters")
        fig, ax = plt.subplots(figsize=(8,5))
        sns.lineplot(x=range(len(patient_df)), y=patient_df['time_in_hospital'], marker='o', color='teal', ax=ax)
        ax.set_xlabel("Encounter #"); ax.set_ylabel("Days in Hospital")
        st.pyplot(fig)

        # --- Chart 2: Medications per Encounter ---
        st.subheader("Medications per Encounter")
        fig, ax = plt.subplots(figsize=(8,5))
        sns.barplot(x=range(len(patient_df)), y=patient_df['num_medications'].astype(float), palette='magma', ax=ax)
        ax.set_xlabel("Encounter #"); ax.set_ylabel("Medications")
        st.pyplot(fig)

    else:
        st.info("ℹ️ Use the toggle above to explore specific patient data.")

    st.subheader("Health Recommendations")
    st.success("""
    🩸 **Tips to Reduce Readmission Risk**
    - Follow prescribed medication schedule  
    - Schedule follow-up visits within 14 days post-discharge  
    - Maintain healthy diet and glucose levels  
    - Report early signs of infection or fatigue  
    - Engage in moderate daily physical activity  
    """)

# -----------------------------------------
# 7️⃣ FOOTER
# -----------------------------------------
st.markdown("---")
st.caption("Developed by Abhishek | Big Data & AI Project — Patient Readmission Risk Predictor")
