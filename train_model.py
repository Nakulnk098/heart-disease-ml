"""
train_model.py — Train the Heart Disease ML pipeline, serialize models,
                 and generate all plot images for the web frontend.

Run once before starting the Flask app:
    python train_model.py
"""

import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server-side rendering
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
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
plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 13, "axes.labelsize": 11})

# ── Directories ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "static", "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def main():
    # =========================================================================
    # PHASE 1 — DATA LOADING & EXPLORATION
    # =========================================================================
    print("\n" + "=" * 60)
    print("PHASE 1: Data Exploration & Pre-processing")
    print("=" * 60)

    df = pd.read_csv(os.path.join(BASE_DIR, "heart.csv"))

    if "condition" in df.columns:
        df.rename(columns={"condition": "target"}, inplace=True)

    print(f"\nShape: {df.shape}")

    # Missing / invalid values
    df.replace("?", np.nan, inplace=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.dropna(inplace=True)
    print(f"Shape after dropping nulls: {df.shape}")

    # ── Plot 1: EDA — class balance + feature distributions + heatmap ──────
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Exploratory Data Analysis — Heart Disease Dataset",
                 fontsize=15, fontweight="bold")

    axes[0, 0].bar(["No Disease (0)", "Disease (1)"],
                   df["target"].value_counts().sort_index(),
                   color=["#4C78A8", "#E45756"])
    axes[0, 0].set_title("Class Balance")
    axes[0, 0].set_ylabel("Count")

    num_features = ["age", "trestbps", "chol", "thalach"]
    for i, feat in enumerate(num_features):
        ax = axes[0, i if i < 3 else 3] if i == 0 else axes[0, i]
        df[df["target"] == 0][feat].hist(ax=ax, alpha=0.6, color="#4C78A8",
                                          label="No Disease", bins=20)
        df[df["target"] == 1][feat].hist(ax=ax, alpha=0.6, color="#E45756",
                                          label="Disease", bins=20)
        ax.set_title(feat)
        ax.legend(fontsize=8)

    for ax in axes[1]:
        ax.set_visible(False)
    ax_heat = fig.add_subplot(2, 1, 2)
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax_heat, linewidths=0.5, annot_kws={"size": 8})
    ax_heat.set_title("Feature Correlation Heatmap")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "eda_plots.png"), bbox_inches="tight")
    print("[Saved] eda_plots.png")
    plt.close()

    # ── Plot 2: Categorical features vs target ─────────────────────────────
    cat_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Categorical Features vs Heart Disease",
                 fontsize=15, fontweight="bold")
    for ax, feat in zip(axes.flatten(), cat_features):
        ct = df.groupby([feat, "target"]).size().unstack(fill_value=0)
        ct.plot(kind="bar", ax=ax, color=["#4C78A8", "#E45756"],
                edgecolor="none", width=0.7)
        ax.set_title(feat)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(["No Disease", "Disease"], fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "categorical_plots.png"), bbox_inches="tight")
    print("[Saved] categorical_plots.png")
    plt.close()

    # =========================================================================
    # PHASE 2 — FEATURE ENGINEERING
    # =========================================================================
    print("\n" + "=" * 60)
    print("PHASE 2: Feature Engineering")
    print("=" * 60)

    df_fe = df.copy()
    df_fe["age_group"] = pd.cut(df_fe["age"],
                                 bins=[0, 45, 55, 65, 100],
                                 labels=[0, 1, 2, 3]).astype(int)
    df_fe["hr_reserve_ratio"] = df_fe["thalach"] / (220 - df_fe["age"])
    df_fe["bp_chol_interaction"] = df_fe["trestbps"] * df_fe["chol"] / 10000
    df_fe["risk_score"] = (
        (df_fe["trestbps"] > 130).astype(int) +
        (df_fe["chol"] > 240).astype(int) +
        df_fe["exang"] +
        (df_fe["oldpeak"] > 1).astype(int)
    )

    X = df_fe.drop("target", axis=1)
    y = df_fe["target"]

    # Drop highly correlated features (>0.85)
    corr_matrix = X.corr().abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    drop_cols = [col for col in upper_tri.columns if any(upper_tri[col] > 0.85)]
    if drop_cols:
        print(f"Dropping highly correlated features: {drop_cols}")
        X.drop(columns=drop_cols, inplace=True)

    # RFE
    scaler_rfe = StandardScaler()
    X_scaled_rfe = scaler_rfe.fit_transform(X)
    rfe_estimator = LogisticRegression(max_iter=1000, random_state=42)
    rfe = RFE(estimator=rfe_estimator, n_features_to_select=10)
    rfe.fit(X_scaled_rfe, y)

    selected_features = X.columns[rfe.support_].tolist()
    print(f"RFE selected {len(selected_features)} features: {selected_features}")

    X = X[selected_features]

    # =========================================================================
    # PHASE 3 — MODEL TRAINING
    # =========================================================================
    print("\n" + "=" * 60)
    print("PHASE 3: Model Selection & Training")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    print("\n5-Fold Cross-Validation (AUC-ROC):")
    for name, model in models.items():
        scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring="roc_auc")
        cv_results[name] = scores
        print(f"  {name:25s}  Mean AUC: {scores.mean():.4f}  ± {scores.std():.4f}")

    # Hyperparameter tuning for XGBoost
    print("\nTuning XGBoost (GridSearchCV)...")
    xgb_params = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
    }
    xgb_grid = GridSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0),
        param_grid=xgb_params,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    xgb_grid.fit(X_train_sc, y_train)
    print(f"Best XGBoost params: {xgb_grid.best_params_}")
    print(f"Best CV AUC:         {xgb_grid.best_score_:.4f}")
    models["XGBoost"] = xgb_grid.best_estimator_

    # =========================================================================
    # PHASE 4 — EVALUATION
    # =========================================================================
    print("\n" + "=" * 60)
    print("PHASE 4: Model Evaluation")
    print("=" * 60)

    results = {}
    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        y_proba = model.predict_proba(X_test_sc)[:, 1]
        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
            "AUC-ROC": roc_auc_score(y_test, y_proba),
            "y_pred": y_pred,
            "y_proba": y_proba,
        }

    results_df = pd.DataFrame(results).T[["Accuracy", "F1 Score", "AUC-ROC"]]
    print("\nModel Comparison:")
    print(results_df.round(4).to_string())

    # ── Plot 3: Model evaluation (metrics + confusion matrices + ROC) ──────
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("Model Evaluation — Heart Disease Prediction",
                 fontsize=16, fontweight="bold")
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    ax_metrics = fig.add_subplot(gs[0, :])
    x = np.arange(len(results))
    width = 0.25
    colors = ["#4C78A8", "#54A24B", "#E45756"]
    metrics = ["Accuracy", "F1 Score", "AUC-ROC"]
    for i, metric in enumerate(metrics):
        vals = [results[m][metric] for m in results]
        bars = ax_metrics.bar(x + i * width, vals, width, label=metric,
                               color=colors[i], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax_metrics.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.005,
                            f"{val:.3f}", ha="center", va="bottom",
                            fontsize=9, fontweight="bold")
    ax_metrics.set_xticks(x + width)
    ax_metrics.set_xticklabels(list(results.keys()))
    ax_metrics.set_ylim(0.7, 1.05)
    ax_metrics.set_title("Performance Metrics Comparison")
    ax_metrics.set_ylabel("Score")
    ax_metrics.legend()

    for col, (name, res) in enumerate(results.items()):
        ax = fig.add_subplot(gs[1, col])
        cm = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Confusion Matrix\n{name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    ax_roc = fig.add_subplot(gs[2, :])
    roc_colors = ["#4C78A8", "#54A24B", "#E45756"]
    for (name, res), color in zip(results.items(), roc_colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        auc = res["AUC-ROC"]
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})",
                    color=color, lw=2)
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves — All Models")
    ax_roc.legend(loc="lower right")

    plt.savefig(os.path.join(PLOTS_DIR, "model_evaluation.png"), bbox_inches="tight")
    print("[Saved] model_evaluation.png")
    plt.close()

    # ── Plot 4: Feature importance (XGBoost) ───────────────────────────────
    xgb_model = models["XGBoost"]
    fi = pd.Series(xgb_model.feature_importances_,
                   index=selected_features).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    fi.plot(kind="barh", ax=ax, color="#E45756", edgecolor="none")
    ax.set_title("XGBoost Feature Importance", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    for i, (val, name) in enumerate(zip(fi.values, fi.index)):
        ax.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), bbox_inches="tight")
    print("[Saved] feature_importance.png")
    plt.close()

    # ── Plot 5: CV score boxplot ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(cv_results.values(), labels=cv_results.keys(), patch_artist=True,
               boxprops=dict(facecolor="#AED6F1"),
               medianprops=dict(color="navy", lw=2))
    ax.set_title("5-Fold CV AUC-ROC Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("AUC-ROC")
    ax.set_ylim(0.7, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "cv_boxplot.png"), bbox_inches="tight")
    print("[Saved] cv_boxplot.png")
    plt.close()

    # =========================================================================
    # SERIALIZE MODELS
    # =========================================================================
    print("\n" + "=" * 60)
    print("Serializing models & artifacts...")
    print("=" * 60)

    joblib.dump(models["XGBoost"], os.path.join(MODELS_DIR, "xgb_model.pkl"))
    joblib.dump(models["Logistic Regression"], os.path.join(MODELS_DIR, "lr_model.pkl"))
    joblib.dump(models["Random Forest"], os.path.join(MODELS_DIR, "rf_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(selected_features, os.path.join(MODELS_DIR, "selected_features.pkl"))

    # Save model comparison results for display
    results_display = {}
    for name in results:
        results_display[name] = {
            "Accuracy": round(results[name]["Accuracy"], 4),
            "F1 Score": round(results[name]["F1 Score"], 4),
            "AUC-ROC": round(results[name]["AUC-ROC"], 4),
        }
    joblib.dump(results_display, os.path.join(MODELS_DIR, "results_summary.pkl"))

    print("\n[OK] All models, scaler, and plots saved successfully!")
    print(f"   Models dir: {MODELS_DIR}")
    print(f"   Plots dir:  {PLOTS_DIR}")


if __name__ == "__main__":
    main()
