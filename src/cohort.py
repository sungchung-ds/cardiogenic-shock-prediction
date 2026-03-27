"""
cohort.py
---------
Extracts the AMI patient cohort from MIMIC-IV via BigQuery.

Two arms:
  1. ICD-based: ICD-9 410* / ICD-10 I21*, I22*
  2. Clinical (suspected AMI): Troponin-T trajectory meeting the Fourth
     Universal Definition of MI (Thygesen et al., 2018), cross-referenced
     with NLP evidence from notes and ECG reports (see nlp.py).

Usage:
    from src.cohort import extract_icd_cohort, extract_suspected_cohort, build_ami_cohort
"""

import numpy as np
import pandas as pd
from pandas_gbq import read_gbq


# ---------------------------------------------------------------------------
# BigQuery helpers
# ---------------------------------------------------------------------------

def run_query(query: str, project_id: str) -> pd.DataFrame:
    return pd.io.gbq.read_gbq(query, project_id=project_id, dialect="standard")


def chunks(lst: list, n: int):
    """Yield successive n-sized chunks from lst (for large IN UNNEST queries)."""
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


# ---------------------------------------------------------------------------
# Arm 1: ICD-based AMI cohort
# ---------------------------------------------------------------------------

ICD_QUERY = """
WITH ami_adm AS (
  SELECT hadm_id
  FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
  WHERE (icd_version = 9  AND icd_code LIKE '410%%')
     OR (icd_version = 10 AND (UPPER(icd_code) LIKE 'I21%%'
                               OR UPPER(icd_code) LIKE 'I22%%'))
  GROUP BY hadm_id
),
first_icu AS (
  SELECT subject_id, hadm_id, stay_id, intime, outtime,
         ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY intime) AS rn
  FROM `physionet-data.mimiciv_3_1_icu.icustays`
)
SELECT
  adm.subject_id, a.hadm_id, f.stay_id,
  f.intime  AS t0,
  f.outtime,
  id.admission_age,
  id.gender
FROM ami_adm a
JOIN first_icu f
  ON a.hadm_id = f.hadm_id AND f.rn = 1
JOIN `physionet-data.mimiciv_3_1_derived.icustay_detail` id
  ON id.stay_id = f.stay_id
JOIN `physionet-data.mimiciv_3_1_hosp.admissions` adm
  ON adm.hadm_id = f.hadm_id
WHERE id.admission_age >= 18
"""


def extract_icd_cohort(project_id: str) -> pd.DataFrame:
    """Return adult AMI patients identified by ICD-9/10 codes (first ICU stay)."""
    df = run_query(ICD_QUERY, project_id)
    df["t0"]       = pd.to_datetime(df["t0"])
    df["outtime"]  = pd.to_datetime(df["outtime"])
    df["feat_end"] = df["t0"] + pd.Timedelta(hours=6)
    df["label_end"]= df["t0"] + pd.Timedelta(hours=12)
    return df


# ---------------------------------------------------------------------------
# Arm 2: Suspected AMI cohort (Troponin-T trajectory)
# ---------------------------------------------------------------------------

def _build_troponin_query(excluded_hadm_ids: list) -> str:
    return f"""
WITH suspect_ami_t AS (
  SELECT hadm_id, charttime, troponin_t
  FROM `physionet-data.mimiciv_3_1_derived.cardiac_marker`
  WHERE hadm_id NOT IN UNNEST({excluded_hadm_ids})
    AND troponin_t IS NOT NULL
),
first_icu AS (
  SELECT subject_id, hadm_id, stay_id, intime, outtime,
         ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY intime) AS rn
  FROM `physionet-data.mimiciv_3_1_icu.icustays`
)
SELECT
  adm.subject_id, t.hadm_id, f.stay_id,
  f.intime AS t0, t.charttime, t.troponin_t,
  f.outtime, id.admission_age, id.gender
FROM suspect_ami_t t
JOIN first_icu f
  ON t.hadm_id = f.hadm_id AND f.rn = 1
JOIN `physionet-data.mimiciv_3_1_derived.icustay_detail` id
  ON id.stay_id = f.stay_id
JOIN `physionet-data.mimiciv_3_1_hosp.admissions` adm
  ON adm.hadm_id = f.hadm_id
WHERE id.admission_age >= 18
"""


def _has_rise_fall(troponin_values) -> bool:
    """
    Check for significant rise/fall in Troponin-T trajectory.
    Criteria: absolute change >= 0.02 ng/mL OR relative change >= 20%.
    """
    arr = np.array(troponin_values, dtype=float)
    if len(arr) < 2:
        return False
    abs_change = np.nanmax(arr) - np.nanmin(arr)
    rel_change  = np.nanmax(arr) / max(np.nanmin(arr), 1e-9)
    return (abs_change >= 0.02) or (rel_change >= 1.2)


def extract_suspected_cohort(
    project_id: str,
    excluded_hadm_ids: list,
    trop_threshold: float = 0.1,
    window_hours: tuple = (-12, 48),
) -> pd.DataFrame:
    """
    Return suspected-AMI patients not already in the ICD cohort.

    Applies the Fourth Universal Definition of MI myocardial injury rule:
      - At least one Troponin-T > trop_threshold ng/mL within the time window
      - Evidence of rise/fall in the Troponin-T trajectory

    Clinical evidence (notes / ECG) is applied downstream in nlp.py.

    Parameters
    ----------
    project_id        : GCP project with MIMIC-IV BigQuery access
    excluded_hadm_ids : hadm_ids already captured in the ICD cohort
    trop_threshold    : Troponin-T peak threshold (default 0.1 ng/mL)
    window_hours      : (before_t0_h, after_t0_h) for the troponin window
    """
    query = _build_troponin_query(excluded_hadm_ids)
    df = run_query(query, project_id)

    df["t0"]       = pd.to_datetime(df["t0"])
    df["charttime"]= pd.to_datetime(df["charttime"])
    df["outtime"]  = pd.to_datetime(df["outtime"])
    df["feat_end"] = df["t0"] + pd.Timedelta(hours=6)
    df["label_end"]= df["t0"] + pd.Timedelta(hours=12)

    # Apply time window around ICU admission
    lo, hi = window_hours
    mask = (
        (df["charttime"] >= df["t0"] + pd.Timedelta(hours=lo)) &
        (df["charttime"] <= df["t0"] + pd.Timedelta(hours=hi))
    )
    df = df.loc[mask]

    # Myocardial injury criteria: peak > threshold AND rise/fall pattern
    trop_summary = (
        df.groupby("hadm_id")["troponin_t"]
        .agg(
            any_pos=lambda x: (np.array(x, float) > trop_threshold).any(),
            rise_fall=_has_rise_fall,
        )
        .reset_index()
    )
    trop_summary["trop_ok"] = trop_summary["any_pos"] & trop_summary["rise_fall"]
    ok_ids = trop_summary.loc[trop_summary["trop_ok"], "hadm_id"]

    df = df[df["hadm_id"].isin(ok_ids)].copy()
    df = df.drop(columns=["charttime", "troponin_t"])
    df = df.drop_duplicates().reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Combined cohort
# ---------------------------------------------------------------------------

def build_ami_cohort(project_id: str) -> pd.DataFrame:
    """
    Build the full AMI cohort (ICD arm + suspected arm).
    Returns a single DataFrame with consistent columns.
    """
    df_icd     = extract_icd_cohort(project_id)
    df_suspect = extract_suspected_cohort(
        project_id,
        excluded_hadm_ids=df_icd["hadm_id"].unique().tolist(),
    )
    # Note: df_suspect is further filtered by NLP evidence (notes + ECG)
    # before being concatenated. See nlp.py → apply to df_suspect, then:
    #   df_ami = pd.concat([df_icd, df_suspect_filtered], ignore_index=True)
    return df_icd, df_suspect
