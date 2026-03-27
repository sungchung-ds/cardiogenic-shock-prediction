"""
features.py
-----------
Feature engineering for the BEAT-CS cardiogenic shock prediction pipeline.

All features are extracted from the 0–6h window after ICU admission (t0),
ensuring no temporal leakage into the 6–12h label window.

Feature groups:
  - Vital signs (HR, SBP, DBP, MAP, RR, SpO₂, Temperature)
    → mean / min / max / last per 6h window
  - Shock Index (HR / SBP): derived hemodynamic instability marker
  - Urine output: sum / min-hourly / last-hourly over 6h
  - Lactate:     max / last over 6h
  - Glucose:     max / last over 6h
  - Creatinine:  max / last over 6h

Usage:
    from src.features import build_feature_matrix
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Vital signs
# ---------------------------------------------------------------------------

VITAL_COLS = ["heart_rate", "sbp", "dbp", "map", "rr", "spo2", "temperature"]


def _agg_vitals(group: pd.DataFrame, cols: list) -> pd.Series:
    """
    Aggregate one patient's 0–6h vital sign measurements into a feature vector.

    For each vital sign: mean, min, max, last value over the window.
    Additionally computes Shock Index (SI = HR / SBP) in the same three stats.
    Shock Index is a validated bedside marker of early hemodynamic compromise.
    """
    out = {}

    for c in cols:
        if c not in group.columns:
            continue
        x = pd.to_numeric(group[c], errors="coerce")
        out[f"{c}_mean6h"] = np.nanmean(x)
        out[f"{c}_min6h"]  = np.nanmin(x)
        out[f"{c}_max6h"]  = np.nanmax(x)
        out[f"{c}_last6h"] = x.iloc[-1] if len(x) else np.nan

    # Shock Index (HR / SBP) — higher values indicate circulatory failure risk
    if {"heart_rate", "sbp"}.issubset(group.columns):
        si = (
            pd.to_numeric(group["heart_rate"], errors="coerce") /
            pd.to_numeric(group["sbp"],        errors="coerce")
        ).replace([np.inf, -np.inf], np.nan)

        out["si_mean6h"] = np.nanmean(si)
        out["si_max6h"]  = np.nanmax(si)
        out["si_last6h"] = si.iloc[-1] if len(si) else np.nan

    return pd.Series(out)


def extract_vitals_features(
    df_vitals: pd.DataFrame,
    df_cohort: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract vital sign features for the 0–6h window.

    Parameters
    ----------
    df_vitals : wide-format vitals DataFrame with [stay_id, charttime, <vital cols>]
    df_cohort : cohort DataFrame with [stay_id, t0, feat_end]
    """
    v = df_vitals.merge(
        df_cohort[["stay_id", "t0", "feat_end"]], on="stay_id", how="inner"
    )
    v6 = v[(v["charttime"] >= v["t0"]) & (v["charttime"] < v["feat_end"])].copy()

    present_cols = [c for c in VITAL_COLS if c in v6.columns]

    return (
        v6.groupby("stay_id")
        .apply(lambda g: _agg_vitals(g, present_cols))
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Urine output
# ---------------------------------------------------------------------------

def extract_urine_features(
    uo_hourly: pd.DataFrame,
    df_cohort: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate urine output over the 0–6h window.

    Returns total output (mL), minimum hourly rate, and last hourly rate.
    Low urine output is a marker of renal hypoperfusion in early shock.
    """
    u = uo_hourly.merge(
        df_cohort[["stay_id", "t0", "feat_end"]], on="stay_id", how="inner"
    )
    u6 = u[(u["charttime"] >= u["t0"]) & (u["charttime"] < u["feat_end"])]

    return (
        u6.groupby("stay_id")["urine_ml_hour"]
        .agg(
            urine_sum6h="sum",
            urine_min_hour6h="min",
            urine_last_hour6h="last",
        )
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Lab values (lactate, glucose, creatinine)
# ---------------------------------------------------------------------------

def _extract_lab_features(
    df_lab: pd.DataFrame,
    df_cohort: pd.DataFrame,
    value_col: str,
    join_key: str = "hadm_id",
) -> pd.DataFrame:
    """
    Generic helper: extract max and last value of a lab within the 0–6h window.

    Parameters
    ----------
    df_lab    : long-format lab DataFrame with [join_key, charttime, value_col]
    df_cohort : cohort DataFrame with [hadm_id, stay_id, t0, feat_end]
    value_col : name of the lab value column
    join_key  : 'hadm_id' (hosp labs) or 'stay_id' (ICU-derived)
    """
    merge_cols = [join_key, "t0", "feat_end"]
    if join_key == "hadm_id":
        merge_cols += ["stay_id"]

    l = df_lab.merge(
        df_cohort[list(set(merge_cols))], on=join_key, how="inner"
    )
    l6 = l[(l["charttime"] >= l["t0"]) & (l["charttime"] < l["feat_end"])]

    agg = (
        l6.groupby(join_key)[value_col]
        .agg(**{
            f"{value_col}_max6h":  "max",
            f"{value_col}_last6h": "last",
        })
        .reset_index()
    )

    if join_key == "hadm_id":
        agg = agg.merge(
            df_cohort[["hadm_id", "stay_id"]], on="hadm_id", how="right"
        )

    return agg[["stay_id", f"{value_col}_max6h", f"{value_col}_last6h"]]


def extract_lactate_features(df_lac, df_cohort):
    return _extract_lab_features(df_lac, df_cohort, "lactate")


def extract_glucose_features(df_glu, df_cohort):
    return _extract_lab_features(df_glu, df_cohort, "glucose")


def extract_creatinine_features(df_creat, df_cohort):
    return _extract_lab_features(df_creat, df_cohort, "creatinine")


# ---------------------------------------------------------------------------
# Combined feature matrix
# ---------------------------------------------------------------------------

def build_feature_matrix(
    df_cohort: pd.DataFrame,
    df_vitals: pd.DataFrame,
    uo_hourly: pd.DataFrame,
    df_lac: pd.DataFrame,
    df_glu: pd.DataFrame,
    df_creat: pd.DataFrame,
    df_label: pd.DataFrame,
    missing_threshold: float = 0.8,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Merge all feature groups with the cohort and outcome label.

    Parameters
    ----------
    df_cohort         : AMI cohort with [subject_id, hadm_id, stay_id, t0, ...]
    df_vitals         : wide vitals (from BigQuery chartevents)
    uo_hourly         : hourly urine output
    df_lac/glu/creat  : lab value DataFrames (long format)
    df_label          : shock label DataFrame with [stay_id, shock_6to12h]
    missing_threshold : drop features with > this fraction of missing values

    Returns
    -------
    X : feature DataFrame (ready for sklearn)
    y : binary outcome Series (shock_6to12h)
    """
    X_vitals = extract_vitals_features(df_vitals, df_cohort)
    X_urine  = extract_urine_features(uo_hourly, df_cohort)
    X_lac    = extract_lactate_features(df_lac,   df_cohort)
    X_glu    = extract_glucose_features(df_glu,   df_cohort)
    X_creat  = extract_creatinine_features(df_creat, df_cohort)

    model_df = (
        df_cohort[["subject_id", "hadm_id", "stay_id", "t0", "admission_age", "gender", "weight_kg"]]
        .merge(X_vitals, on="stay_id", how="left")
        .merge(X_urine,  on="stay_id", how="left")
        .merge(X_lac,    on="stay_id", how="left")
        .merge(X_glu,    on="stay_id", how="left")
        .merge(X_creat,  on="stay_id", how="left")
        .merge(df_label, on="stay_id", how="left")
        .fillna({"shock_6to12h": 0})
    )

    y = model_df["shock_6to12h"].astype(int)
    X = model_df.drop(columns=["subject_id", "hadm_id", "stay_id", "t0", "shock_6to12h"])

    # Encode gender
    if "gender" in X.columns:
        X["gender"] = X["gender"].map({"M": 1, "F": 0})

    # Drop high-missingness features
    X = X.loc[:, X.isna().mean() < missing_threshold]

    return X, y, model_df["subject_id"]  # return subject_id for grouped split
