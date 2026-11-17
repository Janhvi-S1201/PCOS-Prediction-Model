import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

import shap
from flask import Flask, request, jsonify
from flask_cors import CORS


# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
CSV_PATH = '/Users/janhvi/Desktop/PCOS Project/Code/PCOS_data.csv'


# Global objects used by API
model = None
scaler = None
explainer = None
FEATURE_NAMES = None
FEATURE_DEFAULTS = None
YN_COLS = None
CATEGORICAL_COLS = None
label_encoders = None


# ══════════════════════════════════════════════════════════════
# MODEL TRAINING FUNCTION
# ══════════════════════════════════════════════════════════════
def train_model():

    global model, scaler, explainer
    global FEATURE_DEFAULTS
    global FEATURE_NAMES, YN_COLS, CATEGORICAL_COLS, label_encoders

    print("\n" + "="*55)
    print("STEP 1 — Loading & Cleaning Data")
    print("="*55)

    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    df.drop(columns=['Sl. No', 'Patient File No.'], errors='ignore', inplace=True)

    LAB_COLS = [
    'I   beta-HCG(mIU/mL)', 'II    beta-HCG(mIU/mL)',
    'FSH(mIU/mL)', 'LH(mIU/mL)', 'FSH/LH',
    'TSH (mIU/L)', 'AMH(ng/mL)', 'PRL(ng/mL)',
    'Vit D3 (ng/mL)', 'PRG(ng/mL)', 'RBS(mg/dl)',
    'Follicle No. (L)', 'Follicle No. (R)',
    'Avg. F size (L) (mm)', 'Avg. F size (R) (mm)',
    'Endometrium (mm)'
    ]

    df.drop(columns=df.columns.intersection(LAB_COLS), inplace=True)

    YN_COLS = [
    'Pregnant(Y/N)', 'Weight gain(Y/N)', 'hair growth(Y/N)',
    'Skin darkening (Y/N)', 'Hair loss(Y/N)', 'Pimples(Y/N)',
    'Fast food (Y/N)', 'Reg.Exercise(Y/N)'
    ]

    for col in YN_COLS:
        if col in df.columns and df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.upper().map({'Y':1,'N':0})

    CATEGORICAL_COLS = ['Blood Group']
    label_encoders = {}

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

    for col in df.select_dtypes(include=['float64','int64']).columns:
        df[col] = df[col].fillna(df[col].median())

    df.dropna(subset=['PCOS (Y/N)'], inplace=True)

    X = df.drop('PCOS (Y/N)', axis=1)
    y = df['PCOS (Y/N)']

    FEATURE_NAMES = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X,y,test_size=0.2,stratify=y,random_state=42
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000,class_weight='balanced')
    model.fit(X_train_scaled,y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:,1]

    print("\nAccuracy:", accuracy_score(y_test,y_pred))
    print("ROC AUC:", roc_auc_score(y_test,y_prob))

    print(classification_report(y_test,y_pred))

    # Feature importance plot
    feat_df = pd.DataFrame({
        'Feature':FEATURE_NAMES,
        'Coefficient':model.coef_[0]
    }).sort_values('Coefficient')

    # plt.figure(figsize=(10,6))
    # plt.barh(feat_df['Feature'],feat_df['Coefficient'])
    # plt.title("Feature Importance")
    # plt.show()

    # Confusion Matrix
    cm = confusion_matrix(y_test,y_pred)

    # ConfusionMatrixDisplay(cm).plot()
    # plt.show()

    explainer = shap.LinearExplainer(model,X_train_scaled)

    shap_values_test = explainer.shap_values(X_test_scaled)

    FEATURE_DEFAULTS = X_train.median().to_dict()
    # shap.force_plot(
    #     explainer.expected_value,
    #     shap_values_test[3],
    #     X_test.iloc[3],
    #     matplotlib=True
    # )
    # plt.show()

    print("\nModel training complete.\n")


# ══════════════════════════════════════════════════════════════
# PREDICTION FUNCTION
# ══════════════════════════════════════════════════════════════
def predict_for_user(user_input):
    # FEATURE_DEFAULTS = None
    encoded = {}

    for feat in FEATURE_NAMES:

        val = user_input.get(feat, FEATURE_DEFAULTS[feat])

        if feat in YN_COLS:
            val = str(val).upper()
            val = 1 if val in ['Y','YES','1'] else 0

        elif feat in CATEGORICAL_COLS and feat in label_encoders:
            le = label_encoders[feat]
            val = str(val).strip()

            if val in le.classes_:
                val = le.transform([val])[0]
            else:
                val = le.transform([le.classes_[0]])[0]

        encoded[feat] = float(val)

    row = pd.DataFrame([[encoded[f] for f in FEATURE_NAMES]],columns=FEATURE_NAMES)

    row_scaled = scaler.transform(row)

    prob = model.predict_proba(row_scaled)[0,1]

    shap_values = explainer.shap_values(row_scaled)[0]

    shap_dict = {f: float(shap_values[i]) for i,f in enumerate(FEATURE_NAMES)}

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
        "accuracy": 0.8257,
        "roc_auc": 0.8824
    })


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":

    train_model()

    print("\nFlask API running → http://127.0.0.1:5000")

    app.run(debug=True, use_reloader=False)

@app.route('/model_info', methods=['GET'])
def model_info():
    return jsonify({
        "status": "running",
        "message": "PCOS model API active"
    })
@app.route('/')
def home():
    return jsonify({
        "message": "PCOS AI API is running",
        "endpoints": {
            "predict": "/predict",
            "model_info": "/model_info"
        }
    })