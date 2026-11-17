import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('/Users/janhvi/Desktop/PCOS Project/Code/PCOS_data.csv')

# Clean column names
df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

print(df.shape)
print(df.head())
print(df.columns)
print(df.describe())
print(df.info())

# Target check
print(df['PCOS (Y/N)'].unique())
print(df['PCOS (Y/N)'].isnull().sum())

# Drop irrelevant columns
df = df.drop(columns=[
    'Sl. No',
    'Patient File No.'
], errors='ignore')

print(df.info())
print(df.shape)

# Remove medical-only columns
medical_cols = [
    'I   beta-HCG(mIU/mL)',
    'II    beta-HCG(mIU/mL)',
    'FSH(mIU/mL)',
    'LH(mIU/mL)',
    'FSH/LH',
    'TSH (mIU/L)',
    'AMH(ng/mL)',
    'PRL(ng/mL)',
    'Vit D3 (ng/mL)',
    'PRG(ng/mL)',
    'RBS(mg/dl)',
    'Follicle No. (L)',
    'Follicle No. (R)',
    'Avg. F size (L) (mm)',
    'Avg. F size (R) (mm)',
    'Endometrium (mm)'
]

cols_to_drop = df.columns.intersection(medical_cols)
df = df.drop(columns=cols_to_drop)

print("Dropped columns:", list(cols_to_drop))
print("Remaining shape:", df.shape)

# Convert Yes/No columns
yes_no_cols = [
    'Pregnant(Y/N)',
    'Weight gain(Y/N)',
    'hair growth(Y/N)',
    'Skin darkening (Y/N)',
    'Hair loss(Y/N)',
    'Pimples(Y/N)',
    'Fast food (Y/N)',
    'Reg.Exercise(Y/N)'
]

for col in yes_no_cols:
    if col in df.columns:
        if df[col].dtype == 'object':
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.upper()
                .map({'Y': 1, 'N': 0})
            )

print("Missing in target:", df['PCOS (Y/N)'].isnull().sum())

# Handle missing values
num_cols = df.select_dtypes(include=['float64', 'int64']).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

# Drop rows where target missing
df = df.dropna(subset=['PCOS (Y/N)'])

# Split features and target
X = df.drop('PCOS (Y/N)', axis=1)
y = df['PCOS (Y/N)']

print("Missing values in X:", X.isnull().sum().sum())
print(y.value_counts())

# Train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model training
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Evaluation
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))
plt.barh(feature_importance['Feature'][:10],
         feature_importance['Coefficient'][:10])
plt.xlabel("Impact on PCOS")
plt.title("Top Factors Contributing to PCOS")
plt.gca().invert_yaxis()
plt.show()

# =========================
# 🔥 SHAP (FIXED SECTION)
# =========================

import shap

# Use FULL dataset (fix for index issue)
X_scaled = scaler.transform(X)

explainer = shap.LinearExplainer(model, X_scaled)
shap_values = explainer.shap_values(X_scaled)

# Choose ANY valid index safely
i = 67

print(f"\nExplaining patient index: {i}")

shap.force_plot(
    explainer.expected_value,
    shap_values[i],
    X.iloc[i],
    matplotlib=True
)

print("PCOS Probability:", round(model.predict_proba([X_scaled[i]])[0][1]*100, 2), "%")


def risk_level(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.6:
        return "Moderate Risk"
    else:
        return "High Risk"

print("Risk Level:", risk_level(model.predict_proba([X_scaled[i]])[0][1]))

def explain_patient(index):
    if index >= len(X):
        print("Index out of range!")
        return
    
    prob = model.predict_proba([X_scaled[index]])[0][1]

    print(f"\nPatient Index: {index}")
    print(f"PCOS Probability: {round(prob*100,2)}%")
    print("Risk Level:", risk_level(prob))

    shap.force_plot(
        explainer.expected_value,
        shap_values[index],
        X.iloc[index],
        matplotlib=True
    )
