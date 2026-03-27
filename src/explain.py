"""
explain.py
----------
SHAP-based model explanation for the BEAT-CS pipeline.

Provides:
  - Global feature importance (beeswarm + bar plots) for LR, XGBoost, EBM
  - Per-patient waterfall explanation with top-N contributing features
  - Precision–Recall and ROC curve comparison across models
  - Confusion matrix visualisation

Usage:
    from src.explain import shap_global, shap_patient, plot_curves, plot_confusion_matrices
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


# ---------------------------------------------------------------------------
# SHAP — global importance
# ---------------------------------------------------------------------------

def shap_global(
    model_fn,           # callable: model.predict_proba(X)[:,1] or lambda
    X_train: np.ndarray,
    X_test:  np.ndarray,
    feature_names: list,
    model_name: str,
    background_size: int = 200,
    random_state: int = 42,
) -> np.ndarray:
    """
    Compute SHAP values and plot global importance (beeswarm + bar) for one model.

    Parameters
    ----------
    model_fn       : callable returning positive-class probabilities
    X_train        : preprocessed training array (for SHAP background)
    X_test         : preprocessed test array to explain
    feature_names  : list of feature name strings
    model_name     : string label for plot titles
    background_size: number of training samples to use as SHAP background

    Returns
    -------
    shap_values : np.ndarray of shape (n_test, n_features)
    """
    bg_idx = np.random.RandomState(random_state).choice(
        X_train.shape[0], size=min(background_size, X_train.shape[0]), replace=False
    )
    background = X_train[bg_idx]

    explainer   = shap.Explainer(model_fn, background)
    shap_result = explainer(X_test)
    values      = getattr(shap_result, "values", shap_result)

    # Beeswarm summary
    plt.figure()
    shap.summary_plot(values, X_test, feature_names=feature_names, show=False)
    plt.title(f"{model_name} — SHAP summary (beeswarm)")
    plt.tight_layout()
    plt.show()

    # Bar (mean |SHAP|)
    plt.figure()
    shap.summary_plot(values, X_test, feature_names=feature_names,
                      plot_type="bar", show=False)
    plt.title(f"{model_name} — mean |SHAP|")
    plt.tight_layout()
    plt.show()

    return values


# ---------------------------------------------------------------------------
# SHAP — individual patient explanation
# ---------------------------------------------------------------------------

def shap_patient(
    shap_values: np.ndarray,
    X_test: np.ndarray,
    feature_names: list,
    patient_idx: int,
    predict_fn,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Display a waterfall plot and top-N feature table for a single patient.

    Parameters
    ----------
    shap_values  : global SHAP value array from shap_global()
    X_test       : preprocessed test array
    feature_names: feature name strings
    patient_idx  : index in X_test to explain
    predict_fn   : callable returning positive-class probability for a 1-row array
    top_n        : number of top features to print

    Returns
    -------
    DataFrame of top-N features sorted by |SHAP value| descending
    """
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[patient_idx],
            base_values=shap_values[patient_idx].mean(),
            data=X_test[patient_idx],
            feature_names=feature_names,
        ),
        max_display=10,
        show=True,
    )

    risk = predict_fn(X_test[patient_idx].reshape(1, -1))[0, 1]
    print(f"Predicted CS risk for patient [{patient_idx}]: {risk:.3f}")

    df_top = (
        pd.DataFrame({
            "Feature":    feature_names,
            "SHAP_Value": shap_values[patient_idx],
        })
        .assign(abs_shap=lambda d: d["SHAP_Value"].abs())
        .sort_values("abs_shap", ascending=False)
        .drop(columns="abs_shap")
        .head(top_n)
        .reset_index(drop=True)
    )
    print(df_top.to_string(index=False))
    return df_top


# ---------------------------------------------------------------------------
# PR / ROC curves
# ---------------------------------------------------------------------------

def plot_curves(
    y_true,
    probas: dict,          # {"LR": array, "XGBoost": array, "EBM": array}
) -> None:
    """Plot Precision–Recall and ROC curves for multiple models side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for label, p in probas.items():
        pr, rc, _ = precision_recall_curve(y_true, p)
        axes[0].plot(rc, pr, label=label)

    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision–Recall")
    axes[0].legend()
    axes[0].grid(True)

    for label, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        axes[1].plot(fpr, tpr, label=label)

    axes[1].plot([0, 1], [0, 1], "--", linewidth=1, color="grey")
    axes[1].set_xlabel("FPR")
    axes[1].set_ylabel("TPR")
    axes[1].set_title("ROC")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Confusion matrices
# ---------------------------------------------------------------------------

def plot_confusion_matrices(
    y_true,
    preds: dict,           # {"LR": binary_pred, "XGBoost": ..., "EBM": ...}
    threshold: float = 0.5,
) -> None:
    """Plot confusion matrices for all models at the given threshold."""
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))

    for ax, (name, pred) in zip(axes, preds.items()):
        cm = confusion_matrix(y_true, pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name} @{threshold}")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0", "True 1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.tight_layout()
    plt.show()
