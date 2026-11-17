import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
import matplotlib.pyplot as plt
from flask_cors import CORS
# Load dataset
df = pd.read_csv('/Users/janhvi/Desktop/PCOS Project/Code/PCOS_data.csv')

# Clean column names
df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

print(df.shape)
print(df.head())
print(df.columns)
print(df.describe())   # FIXED
print(df.info())       # FIXED

print(df['PCOS (Y/N)'].unique())
print(df['PCOS (Y/N)'].isnull().sum())

# Ensure PCOS column is numeric
df['PCOS (Y/N)'] = (
    df['PCOS (Y/N)']
    .astype(str)
    .str.strip()
)

df['PCOS (Y/N)'] = df['PCOS (Y/N)'].replace({
    'Y':1,'N':0,'1':1,'0':0
}).astype(float)

# Removing Irrelevant Columns
df = df.drop(columns=[
    'Sl. No',
    'Patient File No.'
], errors='ignore')   # safer

print(df.info())      # FIXED
print(df.shape)

# Selecting only the home available features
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

BLOOD_GROUP_MAP = {
    'A+': 11, 'A-': 12,
    'B+': 13, 'B-': 14,
    'O+': 15, 'O-': 16,
    'AB+': 17, 'AB-': 18
}
# Clean Yes/No columns BEFORE mapping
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
        # Only convert if column is object (contains Y/N)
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

# Encode Blood Group using dataset mapping
# Clean and encode Blood Group
if 'Blood Group' in df.columns:

    df['Blood Group'] = (
        df['Blood Group']
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df['Blood Group'] = df['Blood Group'].map(BLOOD_GROUP_MAP)

    # fill any unmatched values with most common group
    df['Blood Group'] = df['Blood Group'].fillna(BLOOD_GROUP_MAP['O+'])

# Handling missing values

# # categorical columns
# cat_cols = df.select_dtypes(include=['object']).columns

# for col in cat_cols:
#     if df[col].isnull().sum() > 0:
#         df[col] = df[col].fillna(df[col].mode()[0])

# CATEGORICAL_COLS = ['Blood Group']
# LabelEncoder = {}

# for col in CATEGORICAL_COLS:
#     if col in df.columns:
#         le = LabelEncoder()
#         df[col] = le.fit_transform(df[col].astype(str))
#         LabelEncoder[col] = le

# from sklearn.preprocessing import LabelEncoder

# label_encoders = {}

# cat_cols = df.select_dtypes(include=['object']).columns

# for col in cat_cols:
#     le = LabelEncoder()
#     df[col] = le.fit_transform(df[col].astype(str))
#     label_encoders[col] = le

# Handle missing values BEFORE creating X

# numeric columns
num_cols = df.select_dtypes(include=['float64','int64']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# categorical columns
cat_cols = df.select_dtypes(include=['object']).columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

df = df.dropna(subset=['PCOS (Y/N)'])

X = df.drop('PCOS (Y/N)', axis=1)
y = df['PCOS (Y/N)']

#Train Test split
print("Missing values in target:", df['PCOS (Y/N)'].isnull().sum())

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# numeric columns
num_cols = df.select_dtypes(include=['float64', 'int64']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# for col in cat_cols:
#     le = LabelEncoder()
#     df[col] = le.fit_transform(df[col].astype(str))

print("Total missing values in X:", X.isnull().sum().sum())
print(X.isnull().sum().sort_values(ascending=False))

print(y.isnull().sum())
print(y.value_counts())

print(df[['Weight gain(Y/N)', 'hair growth(Y/N)', 'Skin darkening (Y/N)']].head(10))

#Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)
model.fit(X_train_scaled, y_train)
# Store feature names for prediction API
FEATURE_NAMES = list(X.columns)

# Yes/No columns used in dataset
YN_COLS = [
    'Pregnant(Y/N)',
    'Weight gain(Y/N)',
    'hair growth(Y/N)',
    'Skin darkening (Y/N)',
    'Hair loss(Y/N)',
    'Pimples(Y/N)',
    'Fast food (Y/N)',
    'Reg.Exercise(Y/N)'
]

# Default values (median of dataset)
FEATURE_DEFAULTS = {}

for col in X.columns:
    if X[col].dtype in ['int64','float64']:
        FEATURE_DEFAULTS[col] = float(X[col].median())
    else:
        FEATURE_DEFAULTS[col] = X[col].mode()[0]

#Model Evaluation
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)


plt.figure(figsize=(10,6))
plt.barh(feature_importance['Feature'][:10],
         feature_importance['Importance'][:10])

plt.xlabel("Impact on PCOS")
plt.title("Top Factors Contributing to PCOS")
plt.gca().invert_yaxis()
#plt.show()

import shap

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_scaled)

i = 3  # index of patient

shap.plots.waterfall(
    shap.Explanation(
        values=shap_values[1][i],
        base_values=explainer.expected_value[1],
        data=X_test_scaled[i],
        feature_names=X.columns
    )
)
print("PCOS Probability:", round(y_prob[i]*100, 2), "%")

def risk_level(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.6:
        return "Moderate Risk"
    else:
        return "High Risk"

# ══════════════════════════════════════════════════════════════
# PREDICTION FUNCTION
# ══════════════════════════════════════════════════════════════
# def predict_for_user(user_input):

#     encoded = {}

#     for feat in FEATURE_NAMES:

#         val = user_input.get(feat, FEATURE_DEFAULTS[feat])

#         print("INPUT:", feat, val)

#         if feat in YN_COLS:
#             val = str(val).upper()
#             val = 1 if val in ['Y','YES','1'] else 0

#         # if feat in label_encoders:
#         #     le = label_encoders[feat]
#         #     val = str(val).strip()

#         #     if val in le.classes_:
#         #         val = le.transform([val])[0]
#         #     else:
#         #         val = le.transform([le.classes_[0]])[0]
#         #         if feat in label_encoders:
#         #             le = label_encoders[feat]
#         #             val = str(val).strip()

#         #             if val in le.classes_:
#         #                 val = le.transform([val])[0]
#         #             else:
#         #                 val = le.transform([le.classes_[0]])[0]
#         # handle Blood Group mapping
#         if feat == "Blood Group":
#             val = str(val).strip().upper()

#             if val in BLOOD_GROUP_MAP:
#                 val = BLOOD_GROUP_MAP[val]
#             else:
#                 val = BLOOD_GROUP_MAP['O+']  # safe default

#         encoded[feat] = float(val)

#     row = pd.DataFrame([[encoded[f] for f in FEATURE_NAMES]],
#                        columns=FEATURE_NAMES)

#     row_scaled = scaler.transform(row)

#     prob = model.predict_proba(row_scaled)[0,1]

#     shap_values = explainer.shap_values(row_scaled)[0]

#     shap_dict = {f: float(shap_values[i]) for i,f in enumerate(FEATURE_NAMES)}

#     return prob, shap_dict

def predict_for_user(user_input):

    encoded = {}

    for feat in FEATURE_NAMES:

        val = user_input.get(feat, FEATURE_DEFAULTS[feat])

        print("INPUT:", feat, val)

        # Yes/No conversion
        if feat in YN_COLS:
            val = str(val).upper()
            val = 1 if val in ['Y','YES','1'] else 0

        # Blood group mapping
        if feat == "Blood Group":
            val = str(val).strip().upper()

            if val in BLOOD_GROUP_MAP:
                val = BLOOD_GROUP_MAP[val]
            else:
                val = BLOOD_GROUP_MAP['O+']

        encoded[feat] = float(val)

    row = pd.DataFrame([[encoded[f] for f in FEATURE_NAMES]],
                       columns=FEATURE_NAMES)

    row_scaled = scaler.transform(row)

    prob = model.predict_proba(row_scaled)[0,1]

    shap_values = explainer.shap_values(row_scaled)[0]
    # take class 1 SHAP values
    vals = shap_values[1][0]

    shap_dict = {f: float(vals[i]) for i, f in enumerate(FEATURE_NAMES)}

    return prob, shap_dict

# ══════════════════════════════════════════════════════════════
# FLASK API
# ══════════════════════════════════════════════════════════════
app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return jsonify({
        "message": "PCOS AI API is running",
        "endpoints": {
            "predict": "/predict",
            "model_info": "/model_info"
        }
    })


@app.route('/predict', methods=['POST'])
def api_predict():

    data = request.get_json()

    prob, shap_vals = predict_for_user(data)

    return jsonify({
        "probability_pct": round(prob*100,2),
        "shap_contributions": shap_vals,
        "top_factor": max(shap_vals, key=lambda k: abs(shap_vals[k]))
    })


@app.route('/model_info', methods=['GET'])
def model_info():
    return jsonify({
        "status": "running",
        "model": "PCOS Logistic Regression",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob))
    })
# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("\nFlask API running → http://127.0.0.1:5000")

    app.run(debug=True, use_reloader=False)

# @app.route('/model_info', methods=['GET'])
# def model_info():
#     return jsonify({
#         "status": "running",
#         "message": "PCOS model API active"
#     })
# @app.route('/')
# def home():
#     return jsonify({
#         "message": "PCOS AI API is running",
#         "endpoints": {
#             "predict": "/predict",
#             "model_info": "/model_info"
#         }
#     })