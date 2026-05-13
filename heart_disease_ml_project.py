import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, ConfusionMatrixDisplay
)
from sklearn.feature_selection import RFE
from xgboost import XGBClassifier

# ── Plotting style ─────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "axes.titlesize": 13, "axes.labelsize": 11})


# =============================================================================
# PHASE 1 — DATA LOADING & EXPLORATION
# =============================================================================

print("\n" + "="*60)
print("PHASE 1: Data Exploration & Pre-processing")
print("="*60)

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("heart.csv")

# Kaggle version may name the target column 'condition' or 'target'
# Normalise to 'target'
if "condition" in df.columns:
    df.rename(columns={"condition": "target"}, inplace=True)

print(f"\nShape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn info:")
print(df.dtypes)

print("\nBasic statistics:")
print(df.describe())

# ── Missing / invalid values ───────────────────────────────────────────────────
# Some versions encode missing as '?'
df.replace("?", np.nan, inplace=True)

#ensure that all values are numeric else remove them
df = df.apply(pd.to_numeric, errors="coerce")

# drop the rows with missing values
missing = df.isnull().sum()
print(f"\nMissing values per column:\n{missing[missing > 0]}")

# Drop rows with any missing values (only ~6 rows in Cleveland dataset)
df.dropna(inplace=True)
print(f"\nShape after dropping nulls: {df.shape}")

# ── Target distribution ────────────────────────────────────────────────────────
print(f"\nTarget distribution:\n{df['target'].value_counts()}")

# ── Visualisation 1: Class balance + feature distributions ───────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Exploratory Data Analysis — Heart Disease Dataset", fontsize=15, fontweight="bold")

# Class balance
axes[0, 0].bar(["No Disease (0)", "Disease (1)"],
               df["target"].value_counts().sort_index(),
               color=["#4C78A8", "#E45756"])
axes[0, 0].set_title("Class Balance")
axes[0, 0].set_ylabel("Count")

# Key numerical features
num_features = ["age", "trestbps", "chol", "thalach"]
for i, feat in enumerate(num_features):
    ax = axes[0, i if i < 3 else 3] if i == 0 else axes[0, i]
    df[df["target"] == 0][feat].hist(ax=ax, alpha=0.6, color="#4C78A8", label="No Disease", bins=20)
    df[df["target"] == 1][feat].hist(ax=ax, alpha=0.6, color="#E45756", label="Disease", bins=20)
    ax.set_title(feat)
    ax.legend(fontsize=8)

# Correlation heatmap (bottom row spans all 4 axes)
for ax in axes[1]:
    ax.set_visible(False)
ax_heat = fig.add_subplot(2, 1, 2)
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax_heat, linewidths=0.5, annot_kws={"size": 8})
ax_heat.set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("eda_plots.png", bbox_inches="tight")
print("\n[Saved] eda_plots.png")
plt.close()

# ── Visualisation 2: Categorical features vs target ───────────────────────────
cat_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
n = len(cat_features)
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Categorical Features vs Heart Disease", fontsize=15, fontweight="bold")
for ax, feat in zip(axes.flatten(), cat_features):
    ct = df.groupby([feat, "target"]).size().unstack(fill_value=0)
    ct.plot(kind="bar", ax=ax, color=["#4C78A8", "#E45756"], edgecolor="none", width=0.7)
    ax.set_title(feat)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(["No Disease", "Disease"], fontsize=8)
plt.tight_layout()
plt.savefig("categorical_plots.png", bbox_inches="tight")
print("[Saved] categorical_plots.png")
plt.close()


# =============================================================================
# PHASE 2 — FEATURE ENGINEERING
# =============================================================================

print("\n" + "="*60)
print("PHASE 2: Feature Engineering")
print("="*60)

df_fe = df.copy()

# ── New feature 1: Age group ───────────────────────────────────────────────────
df_fe["age_group"] = pd.cut(df_fe["age"],
                             bins=[0, 45, 55, 65, 100],
                             labels=[0, 1, 2, 3]).astype(int)
print("\nAge group distribution:")
print(df_fe["age_group"].value_counts().sort_index())

# ── New feature 2: Thalach (max HR) relative to age-predicted max ─────────────
# Age-predicted max HR ≈ 220 - age (Tanaka formula)
df_fe["hr_reserve_ratio"] = df_fe["thalach"] / (220 - df_fe["age"])
print("\nHR reserve ratio — sample stats:")
print(df_fe["hr_reserve_ratio"].describe())

# ── New feature 3: BP × cholesterol interaction ────────────────────────────────
df_fe["bp_chol_interaction"] = df_fe["trestbps"] * df_fe["chol"] / 10000
print("\nBP × Chol interaction — sample stats:")
print(df_fe["bp_chol_interaction"].describe())

# ── New feature 4: Cardiovascular risk proxy ───────────────────────────────────
# High trestbps, high chol, exang, and oldpeak all contribute to risk
df_fe["risk_score"] = (
    (df_fe["trestbps"] > 130).astype(int) +
    (df_fe["chol"] > 240).astype(int) +
    df_fe["exang"] +
    (df_fe["oldpeak"] > 1).astype(int)
)
print("\nRisk score distribution:")
print(df_fe["risk_score"].value_counts().sort_index())

# ── Feature selection via correlation + RFE ────────────────────────────────────
X = df_fe.drop("target", axis=1)
y = df_fe["target"]

# Drop features highly correlated with each other (threshold 0.85)
# to drop values so that they dont affect the model training and prediction.
corr_matrix = X.corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
drop_cols = [col for col in upper_tri.columns if any(upper_tri[col] > 0.85)]
if drop_cols:
    print(f"\nDropping highly correlated features: {drop_cols}")
    X.drop(columns=drop_cols, inplace=True)

# Scale for LR-based RFE
scaler_rfe = StandardScaler()
X_scaled_rfe = scaler_rfe.fit_transform(X)


#Recursive Feature Elimination is a method for feature selection that is used to select the most important features from a dataset. basically it recursively removes features that are least important.
# it is used to reduce the dimensionality of the dataset and improve the model performance.
# we use it to select the 10 most important features from the dataset.
rfe_estimator = LogisticRegression(max_iter=1000, random_state=42)
rfe = RFE(estimator=rfe_estimator, n_features_to_select=10)
rfe.fit(X_scaled_rfe, y)

selected_features = X.columns[rfe.support_].tolist()
print(f"\nRFE selected {len(selected_features)} features: {selected_features}")

X = X[selected_features]
print(f"\nFinal feature set shape: {X.shape}")


# =============================================================================
# PHASE 3 — MODEL SELECTION & TRAINING
# =============================================================================

print("\n" + "="*60)
print("PHASE 3: Model Selection & Training")
print("="*60)

# ── Train / test split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ── Scale features ─────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Define models ──────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost":             XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0),
}

# ── Cross-validation comparison ────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}

print("\n5-Fold Cross-Validation (AUC-ROC):")
for name, model in models.items():
    # LR needs scaled data; tree-based models don't — but scaling doesn't hurt
    scores = cross_val_score(model, X_train_sc, y_train,
                              cv=cv, scoring="roc_auc")
    cv_results[name] = scores
    print(f"  {name:25s}  Mean AUC: {scores.mean():.4f}  ±  {scores.std():.4f}")

# ── Hyperparameter tuning for XGBoost ─────────────────────────────────────────
print("\nTuning XGBoost (GridSearchCV)...")
xgb_params = {
    "n_estimators":  [100, 200],
    "max_depth":     [3, 5],
    "learning_rate": [0.05, 0.1],
    "subsample":     [0.8, 1.0],
}
xgb_grid = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0),
    param_grid=xgb_params,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)
xgb_grid.fit(X_train_sc, y_train)
print(f"Best XGBoost params: {xgb_grid.best_params_}")
print(f"Best CV AUC:         {xgb_grid.best_score_:.4f}")

# Replace XGBoost with tuned version
models["XGBoost"] = xgb_grid.best_estimator_


# =============================================================================
# PHASE 4 — EVALUATION
# =============================================================================

print("\n" + "="*60)
print("PHASE 4: Model Evaluation")
print("="*60)

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]

    results[name] = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "F1 Score":  f1_score(y_test, y_pred),
        "AUC-ROC":   roc_auc_score(y_test, y_proba),
        "y_pred":    y_pred,
        "y_proba":   y_proba,
    }

# ── Results table ──────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results).T[["Accuracy", "F1 Score", "AUC-ROC"]]
print("\nModel Comparison:")
print(results_df.round(4).to_string())

# ── Visualisation: metrics bar chart + confusion matrices + ROC curves ─────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle("Model Evaluation — Heart Disease Prediction", fontsize=16, fontweight="bold")
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# --- Metrics comparison (top row, full width) ---
ax_metrics = fig.add_subplot(gs[0, :])
x = np.arange(len(results))
width = 0.25
colors = ["#4C78A8", "#54A24B", "#E45756"]
metrics = ["Accuracy", "F1 Score", "AUC-ROC"]
for i, metric in enumerate(metrics):
    vals = [results[m][metric] for m in results]
    bars = ax_metrics.bar(x + i * width, vals, width, label=metric, color=colors[i], alpha=0.85)
    for bar, val in zip(bars, vals):
        ax_metrics.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax_metrics.set_xticks(x + width)
ax_metrics.set_xticklabels(list(results.keys()))
ax_metrics.set_ylim(0.7, 1.05)
ax_metrics.set_title("Performance Metrics Comparison")
ax_metrics.set_ylabel("Score")
ax_metrics.legend()

# --- Confusion matrices (middle row) ---
for col, (name, res) in enumerate(results.items()):
    ax = fig.add_subplot(gs[1, col])
    cm = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix\n{name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

# --- ROC curves (bottom row, full width) ---
ax_roc = fig.add_subplot(gs[2, :])
roc_colors = ["#4C78A8", "#54A24B", "#E45756"]
for (name, res), color in zip(results.items(), roc_colors):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    auc = res["AUC-ROC"]
    ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, lw=2)
ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves — All Models")
ax_roc.legend(loc="lower right")

plt.savefig("model_evaluation.png", bbox_inches="tight")
print("\n[Saved] model_evaluation.png")
plt.close()

# ── Feature importance (XGBoost) ───────────────────────────────────────────────
xgb_model = models["XGBoost"]
fi = pd.Series(xgb_model.feature_importances_, index=selected_features).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
fi.plot(kind="barh", ax=ax, color="#E45756", edgecolor="none")
ax.set_title("XGBoost Feature Importance", fontsize=14, fontweight="bold")
ax.set_xlabel("Importance Score")
for i, (val, name) in enumerate(zip(fi.values, fi.index)):
    ax.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("feature_importance.png", bbox_inches="tight")
print("[Saved] feature_importance.png")
plt.close()

# ── Full classification report for best model ──────────────────────────────────
best_model_name = results_df["AUC-ROC"].idxmax()
print(f"\nBest model: {best_model_name}")
print(f"\nClassification Report — {best_model_name}:")
print(classification_report(y_test, results[best_model_name]["y_pred"],
                             target_names=["No Disease", "Disease"]))

# ── CV score boxplot ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot(cv_results.values(), labels=cv_results.keys(), patch_artist=True,
           boxprops=dict(facecolor="#AED6F1"), medianprops=dict(color="navy", lw=2))
ax.set_title("5-Fold CV AUC-ROC Distribution", fontsize=13, fontweight="bold")
ax.set_ylabel("AUC-ROC")
ax.set_ylim(0.7, 1.05)
plt.tight_layout()
plt.savefig("cv_boxplot.png", bbox_inches="tight")
print("[Saved] cv_boxplot.png")
plt.close()

print("\n" + "="*60)
print("DONE. Output files saved:")
print("  eda_plots.png")
print("  categorical_plots.png")
print("  model_evaluation.png")
print("  feature_importance.png")
print("  cv_boxplot.png")
print("="*60)


# =============================================================================
# BONUS — INTERACTIVE PATIENT PREDICTION
# =============================================================================

FEATURE_INFO = {
    "age":      {"prompt": "Age (years)",                              "type": float, "range": (1, 120)},
    "sex":      {"prompt": "Sex (1 = male, 0 = female)",               "type": int,   "range": (0, 1)},
    "cp":       {"prompt": "Chest pain type\n"
                           "  0 = Typical angina\n"
                           "  1 = Atypical angina\n"
                           "  2 = Non-anginal pain\n"
                           "  3 = Asymptomatic\n"
                           "  Enter (0-3)",                            "type": int,   "range": (0, 3)},
    "trestbps": {"prompt": "Resting blood pressure (mm Hg)",           "type": float, "range": (50, 250)},
    "chol":     {"prompt": "Serum cholesterol (mg/dl)",                "type": float, "range": (100, 600)},
    "fbs":      {"prompt": "Fasting blood sugar > 120 mg/dl (1=yes, 0=no)", "type": int, "range": (0, 1)},
    "restecg":  {"prompt": "Resting ECG results\n"
                           "  0 = Normal\n"
                           "  1 = ST-T wave abnormality\n"
                           "  2 = Left ventricular hypertrophy\n"
                           "  Enter (0-2)",                            "type": int,   "range": (0, 2)},
    "thalach":  {"prompt": "Maximum heart rate achieved (bpm)",        "type": float, "range": (50, 250)},
    "exang":    {"prompt": "Exercise induced angina (1=yes, 0=no)",    "type": int,   "range": (0, 1)},
    "oldpeak":  {"prompt": "ST depression induced by exercise",        "type": float, "range": (0, 10)},
    "slope":    {"prompt": "Slope of peak exercise ST segment\n"
                           "  0 = Upsloping\n"
                           "  1 = Flat\n"
                           "  2 = Downsloping\n"
                           "  Enter (0-2)",                            "type": int,   "range": (0, 2)},
    "ca":       {"prompt": "Number of major vessels coloured by fluoroscopy (0-3)", "type": int, "range": (0, 3)},
    "thal":     {"prompt": "Thalassemia\n"
                           "  1 = Normal\n"
                           "  2 = Fixed defect\n"
                           "  3 = Reversible defect\n"
                           "  Enter (1-3)",                            "type": int,   "range": (1, 3)},
}

def get_input(prompt, dtype, valid_range):
    """Prompt user for a value, validate type and range, retry on bad input."""
    lo, hi = valid_range
    while True:
        try:
            raw = input(f"  {prompt}: ").strip()
            val = dtype(raw)
            if not (lo <= val <= hi):
                print(f"    ✖  Please enter a value between {lo} and {hi}.")
                continue
            return val
        except ValueError:
            print(f"    ✖  Invalid input. Expected a {'whole number' if dtype == int else 'number'}.")

def engineer_features(row: dict) -> dict:
    """Apply the same feature engineering used during training."""
    age      = row["age"]
    trestbps = row["trestbps"]
    chol     = row["chol"]
    thalach  = row["thalach"]
    exang    = row["exang"]
    oldpeak  = row["oldpeak"]

    row["age_group"]          = int(pd.cut([age], bins=[0,45,55,65,100], labels=[0,1,2,3])[0])
    row["hr_reserve_ratio"]   = thalach / (220 - age)
    row["bp_chol_interaction"] = trestbps * chol / 10000
    row["risk_score"]         = (
        int(trestbps > 130) +
        int(chol > 240) +
        int(exang) +
        int(oldpeak > 1)
    )
    return row

def predict_patient():
    print("\n" + "="*60)
    print("  PATIENT HEART DISEASE RISK PREDICTOR")
    print("  Powered by XGBoost (best model)")
    print("="*60)
    print("\nEnter the patient's details below.\n")

    raw = {}
    for feat, info in FEATURE_INFO.items():
        raw[feat] = get_input(info["prompt"], info["type"], info["range"])
        print()

    # Feature engineering
    raw = engineer_features(raw)

    # Build DataFrame with only the features the model was trained on
    input_df = pd.DataFrame([raw])

    # Keep only selected features (same order as training)
    for col in selected_features:
        if col not in input_df.columns:
            input_df[col] = 0  # fallback for any dropped column
    input_df = input_df[selected_features]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    model       = models["XGBoost"]
    prediction  = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1] * 100

    # ── Result display ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    if prediction == 1:
        risk_label = "HIGH RISK — Heart Disease Detected"
        bar_color  = "🔴"
    else:
        risk_label = "LOW RISK — No Heart Disease Detected"
        bar_color  = "🟢"

    print(f"\n  {bar_color}  {risk_label}")
    print(f"\n  Probability of heart disease : {probability:.1f}%")
    print(f"  Confidence bar               : ", end="")

    filled = int(probability / 5)
    print("█" * filled + "░" * (20 - filled) + f"  {probability:.1f}%")

    print("\n  Risk factors flagged:")
    flags = []
    if raw["trestbps"] > 130:  flags.append("High resting blood pressure")
    if raw["chol"] > 240:      flags.append("High cholesterol")
    if raw["exang"] == 1:      flags.append("Exercise-induced angina")
    if raw["oldpeak"] > 1:     flags.append("Significant ST depression")
    if raw["cp"] == 3:         flags.append("Asymptomatic chest pain (high risk type)")
    if raw["age"] > 55:        flags.append("Age > 55")

    if flags:
        for f in flags:
            print(f"    ⚠  {f}")
    else:
        print("    ✔  No major risk factors flagged")

    print("\n  ⚕  DISCLAIMER: This is an ML model for educational purposes only.")
    print("     Not a substitute for professional medical diagnosis.")
    print("="*60)

# ── Run the predictor in a loop ────────────────────────────────────────────────
while True:
    predict_patient()
    again = input("\nPredict another patient? (y/n): ").strip().lower()
    if again != "y":
        print("\nExiting. Goodbye!")
        break