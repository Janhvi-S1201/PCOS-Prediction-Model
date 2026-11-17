# PCOS Risk Analyzer

A web-based PCOS risk screening project that pairs a Flask prediction API with a responsive HTML interface. Users enter health and lifestyle measurements to receive a model-estimated probability, a risk category, and a feature contribution breakdown.

> **Medical disclaimer:** This project is for educational and preliminary screening purposes only. It is not a diagnostic tool and does not replace advice, diagnosis, or treatment from a qualified healthcare professional. A result should not be used to make medical decisions. Discuss health concerns with a clinician.
![Alt text](<Frontend.png>)
![Alt text](<SampleOutput.png>)

## Features

- Collects anthropometric, menstrual, reproductive, symptom, lifestyle, and vital-sign inputs.
- Calculates BMI and waist-to-hip ratio from measurements on request.
- Compares Logistic Regression, RBF SVM, Gaussian Naive Bayes, and Random Forest using stratified cross-validation.
- Selects a model by cross-validated recall, followed by F1 and ROC-AUC.
- Returns a predicted probability, risk band, screening threshold result, and feature contribution values.
- Displays a personalized contribution chart and model/API status in the browser.

## Project structure

```text
.
├── Code/
│   ├── PCOS_data.csv          # Training dataset required by the API
│   ├── model_info.json        # Model metadata and recorded evaluation snapshot
│   ├── pcos_analyzer.html     # Browser interface
│   └── test4.py               # Flask API and model training pipeline
└── Review/                     # Reports, exploratory scripts, and project references
```

The API loads `Code/PCOS_data.csv`, preprocesses the available features, evaluates candidate models, and fits the selected pipeline when `test4.py` starts. It does not load a saved model artifact. `model_info.json` is a metadata snapshot; the live API reports metrics from its current training run.

## Requirements

- Python 3.9 or newer
- pip
- A modern browser

Python packages used by the API:

- Flask
- Flask-CORS
- NumPy
- pandas
- scikit-learn

## Run locally

From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install Flask Flask-Cors numpy pandas scikit-learn
```

Start the API:

```bash
python Code/test4.py
```

The service trains the model at startup and listens at `http://127.0.0.1:5000`. Keep this process running. In another terminal, serve the frontend from the repository root:

```bash
python3 -m http.server 8000
```

Open [http://127.0.0.1:8000/Code/pcos_analyzer.html](http://127.0.0.1:8000/Code/pcos_analyzer.html). The page calls the API at `http://127.0.0.1:5000`.

## API

### `GET /`

Returns API status, endpoint names, and the selected model.

### `GET /model_info`

Returns the selected model, evaluation metrics, feature names, risk bands, screening threshold, and cross-validation leaderboard.

### `POST /predict`

Accepts a JSON object containing model features and returns the probability and feature contributions. Example:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "Age (yrs)": 26,
    "Weight (Kg)": 58,
    "Height(Cm)": 160,
    "BMI": 22.5,
    "Cycle(R/I)": 2,
    "Cycle length(days)": 5,
    "Blood Group": "O+"
  }'
```

The API fills omitted features with training-set median defaults. For meaningful results, provide accurate values for all applicable fields. `Cycle(R/I)` follows the dataset coding (`2` for regular and `4` for irregular); `Cycle length(days)` means period bleeding duration, not the full interval between periods.

## Model evaluation

The checked-in `Code/model_info.json` records the following holdout metrics for its model snapshot:

| Metric | Value |
|---|---:|
| Accuracy | 0.8257 |
| ROC-AUC | 0.8824 |
| F1 score | 0.7467 |
| Recall | 0.7778 |

These figures describe evaluation on the project dataset and are not evidence of clinical validity or performance on other populations. See `Review/PCOS_Project_Report_Detailed.md` for project methodology and additional context.

## Data and privacy

The API is configured for local use and does not include authentication, access controls, or production-grade privacy safeguards. Health details are sent from the browser to the local API during prediction. Do not expose this service publicly or submit identifiable or sensitive health information to an untrusted deployment. Confirm that you have the rights to use and redistribute the dataset before publishing it in a public repository.

## Limitations

- The model uses a single dataset; external validation is needed to assess generalization.
- Predictions depend on data quality and the available input features.
- Risk categories and the screening threshold are implementation choices, not clinical criteria.
- Feature contribution values explain the fitted model's output; they do not establish causation.
