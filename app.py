"""
app.py — Flask web application for Heart Disease Prediction.

Routes:
    /         → Prediction form (GET) + result (POST)
    /graphs   → ML classification graphs gallery
"""

import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

# ── App setup ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder="static", template_folder="templates")

# ── Load serialized artifacts ──────────────────────────────────────────────────
MODELS_DIR = os.path.join(BASE_DIR, "models")

xgb_model = joblib.load(os.path.join(MODELS_DIR, "xgb_model.pkl"))
lr_model = joblib.load(os.path.join(MODELS_DIR, "lr_model.pkl"))
rf_model = joblib.load(os.path.join(MODELS_DIR, "rf_model.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
selected_features = joblib.load(os.path.join(MODELS_DIR, "selected_features.pkl"))
results_summary = joblib.load(os.path.join(MODELS_DIR, "results_summary.pkl"))

ALL_MODELS = {
    "XGBoost": xgb_model,
    "Logistic Regression": lr_model,
    "Random Forest": rf_model,
}

# ── Feature metadata for the form ─────────────────────────────────────────────
FEATURE_INFO = {
    "age":      {"label": "Age", "unit": "years", "type": "number", "min": 1, "max": 120, "step": 1, "group": "demographics", "placeholder": "e.g. 55"},
    "sex":      {"label": "Sex", "type": "select", "options": [("1", "Male"), ("0", "Female")], "group": "demographics"},
    "cp":       {"label": "Chest Pain Type", "type": "select", "options": [("0", "Typical Angina"), ("1", "Atypical Angina"), ("2", "Non-anginal Pain"), ("3", "Asymptomatic")], "group": "demographics"},
    "trestbps": {"label": "Resting Blood Pressure", "unit": "mm Hg", "type": "number", "min": 50, "max": 250, "step": 1, "group": "cardiac", "placeholder": "e.g. 130"},
    "chol":     {"label": "Serum Cholesterol", "unit": "mg/dl", "type": "number", "min": 100, "max": 600, "step": 1, "group": "cardiac", "placeholder": "e.g. 240"},
    "fbs":      {"label": "Fasting Blood Sugar > 120 mg/dl", "type": "select", "options": [("0", "No"), ("1", "Yes")], "group": "cardiac"},
    "restecg":  {"label": "Resting ECG Results", "type": "select", "options": [("0", "Normal"), ("1", "ST-T Wave Abnormality"), ("2", "Left Ventricular Hypertrophy")], "group": "ecg"},
    "thalach":  {"label": "Max Heart Rate Achieved", "unit": "bpm", "type": "number", "min": 50, "max": 250, "step": 1, "group": "ecg", "placeholder": "e.g. 150"},
    "exang":    {"label": "Exercise Induced Angina", "type": "select", "options": [("0", "No"), ("1", "Yes")], "group": "ecg"},
    "oldpeak":  {"label": "ST Depression (Exercise)", "unit": "", "type": "number", "min": 0, "max": 10, "step": 0.1, "group": "ecg", "placeholder": "e.g. 1.5"},
    "slope":    {"label": "Peak Exercise ST Slope", "type": "select", "options": [("0", "Upsloping"), ("1", "Flat"), ("2", "Downsloping")], "group": "stress"},
    "ca":       {"label": "Major Vessels (Fluoroscopy)", "type": "select", "options": [("0", "0"), ("1", "1"), ("2", "2"), ("3", "3")], "group": "stress"},
    "thal":     {"label": "Thalassemia", "type": "select", "options": [("1", "Normal"), ("2", "Fixed Defect"), ("3", "Reversible Defect")], "group": "stress"},
}

GROUPS = {
    "demographics": {"title": "Patient Demographics", "icon": "👤"},
    "cardiac":      {"title": "Cardiac Indicators", "icon": "❤️"},
    "ecg":          {"title": "ECG & Heart Rate", "icon": "📈"},
    "stress":       {"title": "Stress Test Results", "icon": "🏃"},
}

# ── Plot metadata for the graphs page ─────────────────────────────────────────
PLOT_INFO = [
    {
        "filename": "eda_plots.png",
        "title": "Exploratory Data Analysis",
        "description": "Class balance, feature distributions (age, blood pressure, cholesterol, max heart rate) by disease status, and a full feature correlation heatmap.",
        "category": "Exploration"
    },
    {
        "filename": "categorical_plots.png",
        "title": "Categorical Features vs Heart Disease",
        "description": "Distribution of categorical variables (sex, chest pain type, fasting blood sugar, ECG results, exercise angina, slope, vessels, thalassemia) split by disease outcome.",
        "category": "Exploration"
    },
    {
        "filename": "model_evaluation.png",
        "title": "Model Evaluation Dashboard",
        "description": "Performance metrics comparison (Accuracy, F1, AUC-ROC), confusion matrices for each model, and ROC curves with AUC scores for Logistic Regression, Random Forest, and XGBoost.",
        "category": "Evaluation"
    },
    {
        "filename": "feature_importance.png",
        "title": "XGBoost Feature Importance",
        "description": "Horizontal bar chart showing the importance score of each feature as learned by the tuned XGBoost classifier. Higher scores indicate greater predictive power.",
        "category": "Model Insights"
    },
    {
        "filename": "cv_boxplot.png",
        "title": "Cross-Validation AUC Distribution",
        "description": "Box plot of 5-fold stratified cross-validation AUC-ROC scores for all three models, showing the stability and variance of each classifier's performance.",
        "category": "Validation"
    },
]


def engineer_features(raw: dict) -> dict:
    """Apply the same feature engineering used during training."""
    age = raw["age"]
    trestbps = raw["trestbps"]
    chol = raw["chol"]
    thalach = raw["thalach"]
    exang = raw["exang"]
    oldpeak = raw["oldpeak"]

    raw["age_group"] = int(pd.cut([age], bins=[0, 45, 55, 65, 100], labels=[0, 1, 2, 3])[0])
    raw["hr_reserve_ratio"] = thalach / (220 - age)
    raw["bp_chol_interaction"] = trestbps * chol / 10000
    raw["risk_score"] = (
        int(trestbps > 130) +
        int(chol > 240) +
        int(exang) +
        int(oldpeak > 1)
    )
    return raw


def get_risk_flags(raw: dict) -> list:
    """Return list of flagged risk factors."""
    flags = []
    if raw["trestbps"] > 130:
        flags.append({"text": "High resting blood pressure", "icon": "🔴"})
    if raw["chol"] > 240:
        flags.append({"text": "High cholesterol", "icon": "🔴"})
    if raw["exang"] == 1:
        flags.append({"text": "Exercise-induced angina", "icon": "🟠"})
    if raw["oldpeak"] > 1:
        flags.append({"text": "Significant ST depression", "icon": "🟠"})
    if raw["cp"] == 3:
        flags.append({"text": "Asymptomatic chest pain (high risk type)", "icon": "🔴"})
    if raw["age"] > 55:
        flags.append({"text": "Age > 55", "icon": "🟡"})
    return flags


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def predict_page():
    """Render the prediction form page."""
    return render_template("predict.html",
                           feature_info=FEATURE_INFO,
                           groups=GROUPS,
                           results_summary=results_summary)


@app.route("/predict", methods=["POST"])
def predict():
    """Accept form data, run prediction, return JSON result."""
    try:
        # Parse form data
        raw = {}
        for feat in FEATURE_INFO:
            val = request.form.get(feat)
            if val is None or val == "":
                return jsonify({"error": f"Missing value for {feat}"}), 400
            raw[feat] = float(val)

        # Feature engineering
        raw = engineer_features(raw)

        # Build DataFrame
        input_df = pd.DataFrame([raw])
        for col in selected_features:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[selected_features]

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict with all models
        predictions = {}
        for name, model in ALL_MODELS.items():
            pred = int(model.predict(input_scaled)[0])
            proba = float(model.predict_proba(input_scaled)[0][1]) * 100
            predictions[name] = {"prediction": pred, "probability": round(proba, 1)}

        # Primary result from XGBoost
        xgb_pred = predictions["XGBoost"]["prediction"]
        xgb_proba = predictions["XGBoost"]["probability"]

        # Risk flags
        flags = get_risk_flags(raw)

        return jsonify({
            "success": True,
            "prediction": xgb_pred,
            "probability": xgb_proba,
            "risk_level": "HIGH RISK" if xgb_pred == 1 else "LOW RISK",
            "risk_label": "Heart Disease Detected" if xgb_pred == 1 else "No Heart Disease Detected",
            "flags": flags,
            "all_models": predictions,
            "model_metrics": results_summary,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/graphs")
def graphs_page():
    """Render the graphs gallery page."""
    return render_template("graphs.html",
                           plots=PLOT_INFO,
                           results_summary=results_summary)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
