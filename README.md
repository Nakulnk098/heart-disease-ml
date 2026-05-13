# ❤️‍🔥 CardioScan AI — Heart Disease Prediction

A machine learning web application that predicts heart disease risk using **XGBoost**, **Random Forest**, and **Logistic Regression**. Built with Flask and a premium dark-themed UI.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.x-green?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-latest-red)

---

## Features

- **Prediction Page** — Enter 13 clinical parameters and get instant risk assessment
- **Multi-Model Comparison** — See predictions from all 3 models side by side
- **Risk Factor Analysis** — Auto-detects flagged risk indicators
- **Analytics Dashboard** — 5 classification graphs with filters and lightbox zoom
- **Modern UI** — Dark glassmorphism theme with micro-animations

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Flask (Python) |
| ML Models | XGBoost, Random Forest, Logistic Regression |
| Frontend | Vanilla HTML, CSS, JavaScript |
| Data Processing | Pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |

---

## Setup & Run

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/heart-disease-ml.git
cd heart-disease-ml
```

### 2. Create virtual environment

```bash
python -m venv venv
```

**Activate it:**
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train models & generate plots

```bash
python train_model.py
```

This creates:
- `models/` — Serialized ML models and scaler
- `static/plots/` — All 5 classification graphs

### 5. Start the web app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Project Structure

```
heart-disease-ml/
├── app.py                    # Flask web server
├── train_model.py            # Model training & serialization
├── heart_disease_ml_project.py  # Original ML pipeline (standalone)
├── heart.csv                 # Dataset (Cleveland Heart Disease)
├── requirements.txt          # Python dependencies
├── .gitignore
├── README.md
├── models/                   # Generated — serialized models
├── static/
│   ├── css/style.css         # Design system
│   ├── js/app.js             # Frontend logic
│   └── plots/                # Generated — classification graphs
└── templates/
    ├── base.html             # Shared layout
    ├── predict.html          # Prediction form page
    └── graphs.html           # Analytics gallery page
```

---

## Dataset

The [Cleveland Heart Disease dataset](https://archive.ics.uci.edu/ml/datasets/heart+disease) with 297 samples and 13 features:

| Feature | Description |
|---------|------------|
| age | Age in years |
| sex | 1 = male, 0 = female |
| cp | Chest pain type (0-3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results (0-2) |
| thalach | Max heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression from exercise |
| slope | Peak exercise ST slope |
| ca | Major vessels by fluoroscopy (0-3) |
| thal | Thalassemia (1-3) |

---

## License

This project is for educational purposes only. Not a substitute for professional medical diagnosis.
