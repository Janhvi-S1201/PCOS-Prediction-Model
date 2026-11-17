import pandas as pd
import numpy as nm

df = pd.read_csv('/Users/janhvi/Desktop/PCOS Project/Code/PCOS_data.csv')

df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

print(df.shape)
print(df.head())
print(df.columns)
print(df.describe())  
print(df.info())  

print(df['PCOS (Y/N)'].unique())
print(df['PCOS (Y/N)'].isnull().sum())

df = df.drop(columns=[
    'Sl. No',
    'Patient File No.'
], errors='ignore') 

print(df.info())  
print(df.shape)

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

print(df['PCOS (Y/N)'].unique())
print("Missing in target:", df['PCOS (Y/N)'].isnull().sum())

# Handling missing values

num_cols = df.select_dtypes(include=['float64', 'int64']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include=['object']).columns

for col in cat_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

X = df.drop('PCOS (Y/N)', axis=1)
y = df['PCOS (Y/N)']

print("Total missing values in X:", X.isnull().sum().sum())
print(X.isnull().sum().sort_values(ascending=False))

print(y.isnull().sum())
print(y.value_counts())

print(df[['Weight gain(Y/N)', 'hair growth(Y/N)', 'Skin darkening (Y/N)']].head(10))


#Train Test split

print("Missing values in target:", df['PCOS (Y/N)'].isnull().sum())
df = df.dropna(subset=['PCOS (Y/N)'])

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
#Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

#Model Evaluation
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

import shap

explainer = shap.LinearExplainer(model, X_train_scaled)
shap_values = explainer.shap_values(X_test_scaled)
i = 109 

shap.force_plot(
    explainer.expected_value,
    shap_values[i],
    X_test.iloc[i],
    matplotlib=True
)
print("PCOS Probability:", round(y_prob[i]*100, 2), "%")

def risk_level(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.6:
        return "Moderate Risk"
    else:
        return "High Risk"