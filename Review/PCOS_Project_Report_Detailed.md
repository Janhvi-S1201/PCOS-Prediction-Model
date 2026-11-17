# PCOS Risk Prediction Using Machine Learning and Flask

## Abstract
This project develops an end-to-end machine learning system to predict the likelihood of Polycystic Ovary Syndrome (PCOS) using accessible clinical and lifestyle parameters. The goal is to provide an affordable preliminary screening tool for early awareness before expensive confirmatory testing. The pipeline includes data cleaning, feature selection for home-usable inputs, model training, cross-validation, evaluation, and deployment through a Flask web application with real-time prediction. Multiple algorithms were compared, with model selection prioritizing recall to reduce missed positive cases. The final application returns probability and risk interpretation, supporting users and healthcare professionals with data-backed insights.

## 1. Introduction
PCOS is a common endocrine condition associated with menstrual irregularities, metabolic issues, infertility risk, and long-term complications. Early identification is often delayed due to limited symptom awareness and financial barriers to diagnostic testing. This project addresses that gap through a machine learning-based risk estimation system built for practical first-level screening.

## 2. Problem Statement
Many women do not undergo early PCOS assessment because:
- symptoms can be subtle or misunderstood,
- specialist access may be limited,
- initial lab/imaging tests can be costly.

Hence, a low-cost predictive system based on available health indicators is needed for preliminary risk assessment.

## 3. Objectives
1. Build a complete ML pipeline for PCOS prediction.
2. Use practical, non-invasive features suitable for home screening.
3. Compare multiple classifiers and select the best model.
4. Evaluate model performance with robust metrics.
5. Deploy the selected model using Flask for real-time use.

## 4. Dataset Description
- Dataset: `Code/PCOS_data.csv`
- Target variable: `PCOS (Y/N)` (0 = negative, 1 = positive)
- Class distribution: 364 negatives, 177 positives.
- Feature types: anthropometric, menstrual/reproductive, symptom/lifestyle, and vitals.

For deployment relevance, expensive lab-heavy fields were excluded so that predictions depend on easily available inputs.

## 5. Methodology
### 5.1 Preprocessing
- Removed irrelevant identifiers (`Sl. No`, `Patient File No.`).
- Cleaned column names and dropped unnamed columns.
- Converted binary Y/N features to numeric.
- Converted features to numeric with safe coercion.
- Applied median imputation and standardization in an sklearn pipeline.

### 5.2 Models Compared
- Logistic Regression (balanced class weights)
- SVM (RBF)
- Gaussian Naive Bayes
- Random Forest

### 5.3 Validation Strategy
- Stratified 5-fold cross-validation.
- Metrics: Accuracy, ROC-AUC, F1-score, Recall.
- Selection rule: highest Recall, then F1, then ROC-AUC (screening-focused).

## 6. Implementation
- Backend: `Code/test4.py`
- Frontend: `Code/pcos_analyzer.html`
- Metadata snapshot: `Code/model_info.json`

### API Endpoints
- `GET /model_info` for model and metric details.
- `POST /predict` for risk prediction from user inputs.

The frontend form collects user health parameters and sends JSON payloads to Flask. The response includes probability, risk level, and feature contribution scores.

## 7. Results
Cross-validation performance (mean):
- Logistic Regression: Accuracy 0.8225, ROC-AUC 0.8762, F1 0.7476, Recall 0.8025
- Naive Bayes: Accuracy 0.8152, ROC-AUC 0.8696, F1 0.7327, Recall 0.7746
- SVM (RBF): Accuracy 0.8244, ROC-AUC 0.8748, F1 0.7410, Recall 0.7630
- Random Forest: Accuracy 0.8189, ROC-AUC 0.8843, F1 0.7136, Recall 0.6900

Selected model: Logistic Regression.

Holdout metrics:
- Accuracy: 0.8257
- ROC-AUC: 0.8824
- F1-score: 0.7467
- Recall: 0.7778

These results indicate good discrimination with strong recall for a reduced-feature screening setup.

## 8. Key Engineering Fixes
During testing, two integration issues were identified and fixed:
1. Cycle regularity code mapping mismatch in UI.
2. Cycle length semantic mismatch (bleeding duration vs full menstrual cycle length).

These fixes significantly improved reliability of risk outputs for high-risk profiles.

## 9. Discussion
The project demonstrates that a practical feature subset can still provide meaningful PCOS risk prediction. The model is appropriate for preliminary screening, especially when paired with clear user messaging and threshold-aware interpretation. However, the system should not be considered a diagnostic substitute.

## 10. Limitations
- Single dataset limits external generalization.
- Reduced home-screening features may lower peak performance compared to full clinical panels.
- Prediction probabilities require clinical follow-up for confirmation.

## 11. Conclusion
This project successfully delivers a complete ML-to-web deployment pipeline for PCOS risk screening. It offers a low-cost, real-time, and accessible first-pass risk assessment tool that can improve early awareness and encourage timely medical consultation.

## 12. Future Work
1. External validation on independent datasets.
2. Advanced hyperparameter tuning and calibration.
3. Cloud deployment with authentication and secure records.
4. Enhanced explainability dashboards.
5. Integration with clinician-facing workflows.

## 13. References
1. `Review/pcos 2024 paper .pdf`
2. `Review/sensors-25-01166.pdf`
3. `Review/Pcos Project.pages`

## 14. Appendix: Run Instructions
```bash
cd "/Users/janhvi/Desktop/PCOS Project/Code"
python3 test4.py
```
Then open `Code/pcos_analyzer.html` in a browser.

## 15. Disclaimer
This project is for educational and preliminary screening purposes only. It does not replace professional medical diagnosis or treatment.

