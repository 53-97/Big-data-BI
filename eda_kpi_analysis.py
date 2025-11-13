# eda_kpi_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1️⃣ Load and Clean Data
# -----------------------------
print("Loading dataset...")
df = pd.read_csv("diabetic_data.csv")

print("Initial shape:", df.shape)

# Replace '?' with NaN for consistency
df.replace('?', np.nan, inplace=True)

# Drop columns with excessive missing values or uninformative content
drop_cols = ['weight', 'payer_code', 'medical_specialty', 'encounter_id', 'patient_nbr']
df.drop(columns=drop_cols, inplace=True, errors='ignore')

# Basic cleaning
df['race'] = df['race'].fillna('Unknown')
df['readmitted'] = df['readmitted'].replace({'<30': 'Readmitted <30 days',
                                             '>30': 'Readmitted >30 days',
                                             'NO': 'Not readmitted'})

# Binary flag for <30-day readmission
df['readmit_binary'] = df['readmitted'].apply(lambda x: 1 if x == 'Readmitted <30 days' else 0)

print("\nCleaned dataset shape:", df.shape)
print("Columns:", list(df.columns))

# -----------------------------
# 2️⃣ EDA Highlights
# -----------------------------
print("\nPerforming EDA...")

# Plot: Readmission distribution
plt.figure(figsize=(6,4))
sns.countplot(x='readmitted', data=df, palette='viridis')
plt.title("Readmission Status Distribution")
plt.tight_layout()
plt.show()

# Plot: Readmission rate by age group
age_group = df.groupby('age')['readmit_binary'].mean().reset_index()
plt.figure(figsize=(8,4))
sns.barplot(x='age', y='readmit_binary', data=age_group, color='skyblue')
plt.title("Readmission Rate (<30 days) by Age Group")
plt.ylabel("Readmission Rate")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Plot: Time in hospital vs readmission
plt.figure(figsize=(6,4))
sns.boxplot(x='readmitted', y='time_in_hospital', data=df, palette='coolwarm')
plt.title("Time in Hospital vs Readmission")
plt.tight_layout()
plt.show()

# -----------------------------
# 3️⃣ Hospital-Focused KPIs
# -----------------------------
print("\n📊 Hospital-Focused KPIs")

total_patients = len(df)
readmitted_total = df['readmit_binary'].sum()
readmission_rate = readmitted_total / total_patients * 100
avg_stay = df['time_in_hospital'].astype(float).mean()
avg_medications = df['num_medications'].astype(float).mean()
avg_procedures = df['num_lab_procedures'].astype(float).mean()

hospital_kpis = {
    "Total Patients": total_patients,
    "Readmission Rate (%)": round(readmission_rate, 2),
    "Avg Length of Stay (days)": round(avg_stay, 2),
    "Avg Number of Medications": round(avg_medications, 2),
    "Avg Lab Procedures": round(avg_procedures, 2),
}

for k, v in hospital_kpis.items():
    print(f"{k}: {v}")

# -----------------------------
# 4️⃣ Patient-Focused KPIs
# -----------------------------
print("\n❤️ Patient-Focused KPIs")

# Top reasons for admission
top_admission_types = df['admission_type_id'].value_counts().head(5)
admit_most_common = top_admission_types.idxmax()

# Age group most at risk
most_risk_age = age_group.loc[age_group['readmit_binary'].idxmax(), 'age']

# Average number of inpatient visits per patient
avg_inpatient_visits = df['number_inpatient'].astype(float).mean()

patient_kpis = {
    "Most Common Admission Type": admit_most_common,
    "Age Group Most at Risk": most_risk_age,
    "Avg Inpatient Visits": round(avg_inpatient_visits, 2),
    "Avg Time in Hospital (days)": round(avg_stay, 2),
    "Readmission Rate (<30 days)": round(readmission_rate, 2)
}

for k, v in patient_kpis.items():
    print(f"{k}: {v}")

# -----------------------------
# 5️⃣ Correlation Overview
# -----------------------------
numeric_cols = ['time_in_hospital', 'num_lab_procedures', 'num_medications',
                'number_inpatient', 'number_outpatient', 'number_emergency', 'readmit_binary']
corr = df[numeric_cols].astype(float).corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix of Key Variables")
plt.tight_layout()
plt.show()

print("\n✅ EDA and KPI computation complete.")
