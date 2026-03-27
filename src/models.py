"""
models.py
---------
Model training and evaluation for the BEAT-CS pipeline.

Three models are compared:
  - Logistic Regression (interpretable baseline)
  - XGBoost (strong non-linear discriminator)
  - Explainable Boosting Machine (EBM, near-XGB performance with LR-like transparency)

Evaluation uses subject-grouped train/test splits to prevent leakage from
repeat admissions. Primary metric is AUPRC, which is more informative than
ROC-AUC under severe class imbalance (~3% positive rate).

Usage:
    from src.models import run_experiment, evaluate
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from interpret.glassbox import ExplainableBoostingClassifier


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------

def _numeric_preprocessor(feature_cols: list) -> ColumnTransformer:
    """Median imputation + standard scaling for all numeric features."""
    return ColumnTransformer(
        [("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ]), feature_cols)],
        remainder="drop",
    )


def build_lr_pipeline(feature_cols: list, random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("prep", _numeric_preprocessor(feature_cols)),
        ("clf",  LogisticRegression(max_iter=2000, class_weight="balanced",
                                    random_state=random_state)),
    ])


def build_xgb_pipeline(
    feature_cols: list,
    random_state: int = 42,
    scale_pos_weight: float = 6.6,
    n_estimators: int = 200,
    max_depth: int = 3,
    learning_rate: float = 0.01,
    subsample: float = 0.8,
    colsample_bytree: float = 0.9,
) -> Pipeline:
    """
    XGBoost pipeline.

    scale_pos_weight=6.6 reflects the ~3% positive rate in this cohort,
    following empirical guidance for imbalanced binary classification
    (Chia, 2025: optimal augmentation ratio ~6.6:1).
    """
    return Pipeline([
        ("prep", ColumnTransformer(
            [("num", SimpleImputer(strategy="median"), feature_cols)],
            remainder="drop",
        )),
        ("clf", XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=random_state,
        )),
    ])


def build_ebm(random_state: int = 42) -> ExplainableBoostingClassifier:
    """
    Explainable Boosting Machine.

    EBM (GA²M) achieves near-XGBoost discriminative performance while
    providing human-readable per-feature shape functions — comparable
    interpretability to logistic regression.
    """
    return ExplainableBoostingClassifier(random_state=random_state)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(name: str, y_true, y_proba, threshold: float = 0.5) -> dict:
    """Return a dict of evaluation metrics for one model."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "model":   name,
        "roc_auc": roc_auc_score(y_true, y_proba),
        "auprc":   average_precision_score(y_true, y_proba),
        "f1":      f1_score(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Experiment runner (multiple seeds)
# ---------------------------------------------------------------------------

RANDOM_SEEDS = [3, 42, 2025, 9999, 90089]


def run_experiment(
    X: pd.DataFrame,
    y: pd.Series,
    subject_ids: pd.Series,
    seeds: list = RANDOM_SEEDS,
    test_size: float = 0.2,
) -> pd.DataFrame:
    """
    Train and evaluate all three models across multiple random seeds.

    Uses GroupShuffleSplit on subject_id to prevent patient-level leakage
    between train and test sets (important for repeat ICU admissions).

    Parameters
    ----------
    X           : feature matrix
    y           : binary outcome (shock_6to12h)
    subject_ids : subject_id Series aligned with X/y (for grouped split)
    seeds       : list of random seeds for reproducibility assessment
    test_size   : fraction of subjects held out for testing

    Returns
    -------
    DataFrame of results with columns [model, seed, roc_auc, auprc, f1]
    """
    feature_cols = X.columns.tolist()
    results = []

    for rs in seeds:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=rs)
        train_idx, test_idx = next(gss.split(X, groups=subject_ids))

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Logistic Regression
        pipe_lr = build_lr_pipeline(feature_cols, random_state=rs)
        pipe_lr.fit(X_train, y_train)
        proba_lr = pipe_lr.predict_proba(X_test)[:, 1]
        results.append({**evaluate("LR", y_test, proba_lr), "seed": rs})

        # XGBoost
        pipe_xgb = build_xgb_pipeline(feature_cols, random_state=rs)
        pipe_xgb.fit(X_train, y_train)
        proba_xgb = pipe_xgb.predict_proba(X_test)[:, 1]
        results.append({**evaluate("XGBoost", y_test, proba_xgb), "seed": rs})

        # EBM (fitted directly on raw X; EBM handles missing values internally)
        ebm = build_ebm(random_state=rs)
        ebm.fit(X_train, y_train)
        proba_ebm = ebm.predict_proba(X_test)[:, 1]
        results.append({**evaluate("EBM", y_test, proba_ebm), "seed": rs})

        print(f"[seed={rs}] LR AUPRC={proba_lr:.3f}  XGB AUPRC={proba_xgb:.3f}  EBM AUPRC={proba_ebm:.3f}")

    df_results = pd.DataFrame(results)

    print("\n=== Summary (mean ± std across seeds) ===")
    summary = (
        df_results.groupby("model")[["roc_auc", "auprc", "f1"]]
        .agg(["mean", "std"])
    )
    print(summary.to_string())

    return df_results
