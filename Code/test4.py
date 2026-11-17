from __future__ import annotations

from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "PCOS_data.csv"

DROP_COLUMNS = ["Sl. No", "Patient File No."]
LAB_COLUMNS = [
    "I   beta-HCG(mIU/mL)",
    "II    beta-HCG(mIU/mL)",
    "FSH(mIU/mL)",
    "LH(mIU/mL)",
    "FSH/LH",
    "TSH (mIU/L)",
    "AMH(ng/mL)",
    "PRL(ng/mL)",
    "Vit D3 (ng/mL)",
    "PRG(ng/mL)",
    "RBS(mg/dl)",
    "Follicle No. (L)",
    "Follicle No. (R)",
    "Avg. F size (L) (mm)",
    "Avg. F size (R) (mm)",
    "Endometrium (mm)",
]
YES_NO_COLUMNS = [
    "Pregnant(Y/N)",
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
]
INPUT_ALIASES = {
    "No. of aborptions": "No. of abortions",
}
BLOOD_GROUP_MAP = {
    "A+": 11,
    "A-": 12,
    "B+": 13,
    "B-": 14,
    "O+": 15,
    "O-": 16,
    "AB+": 17,
    "AB-": 18,
}
DEFAULT_PORT = 5000
SCREENING_THRESHOLD = 0.35
LOW_RISK_MAX = 0.20
HIGH_RISK_MIN = 0.45

MODEL_STATE: dict[str, object] = {}


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    df = df.drop(columns=df.columns.intersection(LAB_COLUMNS))

    target = (
        pd.to_numeric(df["PCOS (Y/N)"], errors="coerce")
        .fillna(df["PCOS (Y/N)"].replace({"Y": 1, "N": 0}))
    )
    df["PCOS (Y/N)"] = pd.to_numeric(target, errors="coerce")
    df = df.dropna(subset=["PCOS (Y/N)"]).copy()

    for col in YES_NO_COLUMNS:
        if col in df.columns:
            df[col] = (
                df[col]
                .replace({"Y": 1, "N": 0, "YES": 1, "NO": 0, "y": 1, "n": 0})
            )

    feature_df = df.drop(columns=["PCOS (Y/N)"]).copy()
    for col in feature_df.columns:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    target_series = df["PCOS (Y/N)"].astype(int)
    return feature_df, target_series


def build_candidate_pipelines(feature_names: list[str]) -> dict[str, Pipeline]:
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_names,
            )
        ]
    )

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", preprocess),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            steps=[
                ("preprocess", preprocess),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "naive_bayes": Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("model", GaussianNB()),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", preprocess),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def evaluate_models(
    X: pd.DataFrame, y: pd.Series
) -> tuple[str, dict[str, dict[str, float]], dict[str, Pipeline]]:
    pipelines = build_candidate_pipelines(list(X.columns))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    leaderboard: dict[str, dict[str, float]] = {}

    for name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=["accuracy", "roc_auc", "f1", "recall"],
            n_jobs=1,
        )
        leaderboard[name] = {
            "accuracy": float(scores["test_accuracy"].mean()),
            "roc_auc": float(scores["test_roc_auc"].mean()),
            "f1": float(scores["test_f1"].mean()),
            "recall": float(scores["test_recall"].mean()),
        }

    best_name = max(
        leaderboard,
        key=lambda name: (
            leaderboard[name]["recall"],
            leaderboard[name]["f1"],
            leaderboard[name]["roc_auc"],
        ),
    )
    return best_name, leaderboard, pipelines


def train_model() -> dict[str, object]:
    X, y = load_dataset()
    best_name, leaderboard, pipelines = evaluate_models(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model_pipeline = pipelines[best_name]
    model_pipeline.fit(X_train, y_train)

    y_pred = model_pipeline.predict(X_test)
    y_prob = model_pipeline.predict_proba(X_test)[:, 1]

    feature_defaults = X_train.median(numeric_only=True).to_dict()
    feature_defaults["Blood Group"] = "O+"
    feature_defaults["No. of abortions"] = float(
        feature_defaults.get("No. of abortions", 0.0)
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "f1": float(f1_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    state = {
        "pipeline": model_pipeline,
        "feature_names": list(X.columns),
        "feature_defaults": feature_defaults,
        "leaderboard": leaderboard,
        "selected_model": best_name,
        "metrics": metrics,
    }
    MODEL_STATE.clear()
    MODEL_STATE.update(state)

    print("\nModel selection leaderboard")
    for name, score in sorted(
        leaderboard.items(),
        key=lambda item: (item[1]["recall"], item[1]["f1"], item[1]["roc_auc"]),
        reverse=True,
    ):
        print(
            f"{name:20s} "
            f"accuracy={score['accuracy']:.4f} "
            f"roc_auc={score['roc_auc']:.4f} "
            f"f1={score['f1']:.4f} "
            f"recall={score['recall']:.4f}"
        )

    print("\nSelected model:", best_name)
    print(
        "Holdout metrics:",
        {
            "accuracy": round(metrics["accuracy"], 4),
            "roc_auc": round(metrics["roc_auc"], 4),
            "f1": round(metrics["f1"], 4),
            "recall": round(metrics["recall"], 4),
        },
    )

    return state


def normalize_input(raw_input: dict[str, object]) -> dict[str, object]:
    normalized = dict(raw_input)
    for old_key, new_key in INPUT_ALIASES.items():
        if old_key in normalized and new_key not in normalized:
            normalized[new_key] = normalized.pop(old_key)
    return normalized


def coerce_feature_value(feature: str, value: object) -> float:
    if feature == "Blood Group":
        if isinstance(value, str):
            cleaned = value.strip().upper()
            if cleaned in BLOOD_GROUP_MAP:
                return float(BLOOD_GROUP_MAP[cleaned])
        try:
            numeric_value = int(float(value))
            if numeric_value in BLOOD_GROUP_MAP.values():
                return float(numeric_value)
        except (TypeError, ValueError):
            pass
        return float(BLOOD_GROUP_MAP["O+"])

    if feature in YES_NO_COLUMNS:
        if isinstance(value, str):
            cleaned = value.strip().upper()
            if cleaned in {"Y", "YES", "TRUE", "1"}:
                return 1.0
            if cleaned in {"N", "NO", "FALSE", "0"}:
                return 0.0
        try:
            return 1.0 if float(value) >= 0.5 else 0.0
        except (TypeError, ValueError):
            return 0.0

    try:
        return float(value)
    except (TypeError, ValueError):
        default_value = MODEL_STATE["feature_defaults"].get(feature, 0.0)
        if feature == "Blood Group":
            return float(BLOOD_GROUP_MAP["O+"])
        return float(default_value)


def validate_input_row(row: pd.DataFrame) -> None:
    cycle_length = float(row.iloc[0]["Cycle length(days)"])
    cycle_type = float(row.iloc[0]["Cycle(R/I)"])

    if cycle_length > 14:
        raise ValueError(
            "Use period bleeding duration for 'Cycle length(days)' "
            "(usually 1 to 14 days), not the full 28 to 45 day menstrual cycle."
        )

    if cycle_type not in {2.0, 4.0, 5.0}:
        raise ValueError(
            "'Cycle(R/I)' must use the dataset coding: 2 for regular, 4 for irregular."
        )


def build_input_frame(user_input: dict[str, object]) -> pd.DataFrame:
    cleaned_input = normalize_input(user_input)
    row = {}

    for feature in MODEL_STATE["feature_names"]:
        default_value = MODEL_STATE["feature_defaults"].get(feature, 0.0)
        raw_value = cleaned_input.get(feature, default_value)
        row[feature] = coerce_feature_value(feature, raw_value)

    input_frame = pd.DataFrame([row], columns=MODEL_STATE["feature_names"])
    validate_input_row(input_frame)
    return input_frame


def compute_feature_contributions(row: pd.DataFrame) -> dict[str, float]:
    pipeline: Pipeline = MODEL_STATE["pipeline"]
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    transformed_row = preprocess.transform(row)
    coefficients = model.coef_[0]
    contributions = transformed_row[0] * coefficients

    return {
        feature: float(contributions[idx])
        for idx, feature in enumerate(MODEL_STATE["feature_names"])
    }


def predict_for_user(user_input: dict[str, object]) -> tuple[float, dict[str, float]]:
    row = build_input_frame(user_input)
    pipeline: Pipeline = MODEL_STATE["pipeline"]

    probability = float(pipeline.predict_proba(row)[0, 1])
    contributions = compute_feature_contributions(row)

    return probability, contributions


def risk_bucket(probability: float) -> str:
    if probability < LOW_RISK_MAX:
        return "Low Risk"
    if probability < HIGH_RISK_MIN:
        return "Moderate Risk"
    return "High Risk"


app = Flask(__name__)
CORS(app)


@app.route("/")
def home():
    return jsonify(
        {
            "message": "PCOS prediction API is running",
            "endpoints": {
                "predict": "/predict",
                "model_info": "/model_info",
            },
            "selected_model": MODEL_STATE.get("selected_model"),
        }
    )


@app.route("/predict", methods=["POST"])
def api_predict():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    payload = request.get_json()
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON body must be an object"}), 400

    try:
        probability, contributions = predict_for_user(payload)
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    top_factor = max(contributions, key=lambda feature: abs(contributions[feature]))
    return jsonify(
        {
            "probability_pct": round(probability * 100, 2),
            "risk_score": round(probability, 4),
            "risk_level": risk_bucket(probability),
            "screening_positive": probability >= SCREENING_THRESHOLD,
            "screening_threshold": SCREENING_THRESHOLD,
            "shap_contributions": contributions,
            "top_factor": top_factor,
            "selected_model": MODEL_STATE["selected_model"],
        }
    )


@app.route("/model_info", methods=["GET"])
def model_info():
    metrics = MODEL_STATE["metrics"]
    return jsonify(
        {
            "status": "running",
            "selected_model": MODEL_STATE["selected_model"],
            "selection_metric": "highest cross-validated recall, then F1, then ROC-AUC",
            "screening_threshold": SCREENING_THRESHOLD,
            "risk_bands": {
                "low": [0.0, LOW_RISK_MAX],
                "moderate": [LOW_RISK_MAX, HIGH_RISK_MIN],
                "high": [HIGH_RISK_MIN, 1.0],
            },
            "accuracy": round(metrics["accuracy"], 4),
            "roc_auc": round(metrics["roc_auc"], 4),
            "f1": round(metrics["f1"], 4),
            "recall": round(metrics["recall"], 4),
            "confusion_matrix": metrics["confusion_matrix"],
            "features": MODEL_STATE["feature_names"],
            "leaderboard": MODEL_STATE["leaderboard"],
        }
    )


if __name__ == "__main__":
    train_model()
    print(f"\nFlask API running -> http://127.0.0.1:{DEFAULT_PORT}")
    app.run(debug=True, use_reloader=False, port=DEFAULT_PORT)
