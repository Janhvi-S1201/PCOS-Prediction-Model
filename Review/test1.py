import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('/Users/janhvi/Desktop/PCOS Project/Code/PCOS_data.csv')

df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

print(df.shape)
print(df.head())
print(df.info())

# Drop unnecessary columns
df = df.drop(columns=['Sl. No', 'Patient File No.'], errors='ignore')

# Remove lab test columns
medical_cols = [
    'I   beta-HCG(mIU/mL)', 'II    beta-HCG(mIU/mL)', 'FSH(mIU/mL)',
    'LH(mIU/mL)', 'FSH/LH', 'TSH (mIU/L)', 'AMH(ng/mL)',
    'PRL(ng/mL)', 'Vit D3 (ng/mL)', 'PRG(ng/mL)', 'RBS(mg/dl)',
    'Follicle No. (L)', 'Follicle No. (R)',
    'Avg. F size (L) (mm)', 'Avg. F size (R) (mm)',
    'Endometrium (mm)'
]

df = df.drop(columns=df.columns.intersection(medical_cols))

# Convert Y/N to 1/0
yes_no_cols = [
    'Pregnant(Y/N)', 'Weight gain(Y/N)', 'hair growth(Y/N)',
    'Skin darkening (Y/N)', 'Hair loss(Y/N)', 'Pimples(Y/N)',
    'Fast food (Y/N)', 'Reg.Exercise(Y/N)'
]

for col in yes_no_cols:
    if col in df.columns and df[col].dtype == 'object':
        df[col] = df[col].astype(str).str.strip().str.upper().map({'Y':1,'N':0})

# Fill missing values
num_cols = df.select_dtypes(include=['float64','int64']).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Features and target
X = df.drop('PCOS (Y/N)', axis=1)
y = df['PCOS (Y/N)']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

results = {}

for name, model in models.items():
    print(f"\n{name}")

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print("Accuracy:", acc)
    print("ROC-AUC:", roc)
    print(classification_report(y_test, y_pred))

    results[name] = {"accuracy": acc, "roc_auc": roc, "model": model}

# Plot comparison
import matplotlib.pyplot as plt

names = list(results.keys())
acc_scores = [results[m]["accuracy"] for m in names]
roc_scores = [results[m]["roc_auc"] for m in names]

plt.figure()
plt.plot(names, acc_scores, marker='o')
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

plt.figure()
plt.plot(names, roc_scores, marker='o')
plt.title("ROC-AUC Comparison")
plt.ylabel("ROC-AUC")
plt.show()


best_model_name = max(results, key=lambda x: results[x]["roc_auc"])
best_model = results[best_model_name]["model"]

print("\nBest Model:", best_model_name)

def risk_level(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.6:
        return "Moderate Risk"
    else:
        return "High Risk"

# SHAP
import shap
sample_index = 150

if best_model_name == "Logistic Regression":
    explainer = shap.LinearExplainer(best_model, X_train_scaled)
    shap_values = explainer.shap_values(X_test_scaled)
    data_point = X_test_scaled[sample_index]
else:
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)
    data_point = X_test.iloc[sample_index]

shap.force_plot(
    explainer.expected_value,
    shap_values[sample_index],
    data_point,
    matplotlib=True
)

# Prediction
if best_model_name == "Logistic Regression":
    prob = best_model.predict_proba([X_test_scaled[sample_index]])[0][1]
else:
    prob = best_model.predict_proba([X_test.iloc[sample_index]])[0][1]

print("\nPCOS Probability:", round(prob * 100, 2), "%")
print("Risk Level:", risk_level(prob))