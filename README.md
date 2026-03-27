# BEAT-CS: Biomarker and EHR Analysis for Early Targeting of Cardiogenic Shock

Early prediction of cardiogenic shock (CS) in ICU patients with acute myocardial infarction (AMI), using routinely collected clinical data from MIMIC-IV. Models predict CS onset **6–12 hours before** it becomes clinically apparent.

> **MSc Data Science — COMP90089 Machine Learning for Health (University of Melbourne)**  
> Team project. My contributions: cohort extraction (suspected AMI), ECG NLP pipeline, feature engineering, hyperparameter tuning, validation, and visualisation.

---

## Clinical Context

CS complicates 5–10% of AMI cases and is the leading cause of in-hospital AMI death (mortality ~40–50%). Most cases develop early, yet prediction at the *onset* stage — rather than post-hoc mortality risk — remains underexplored. This project addresses that gap by building a 6–12h early warning system using only data available in the first 6 hours of ICU admission.

---

## Pipeline Overview

```
MIMIC-IV (BigQuery)
    │
    ├─ Cohort 1: ICD-9/10 AMI codes (410*, I21*, I22*)
    └─ Cohort 2: Suspected AMI — Troponin-T trajectory + NLP evidence
                  ├─ Clinical notes (sentence-level regex, negation-aware)
                  └─ ECG machine reports (ischemia pattern matching)
         │
         ▼
Feature extraction (0–6h window)
    ├─ Vital signs: HR, SBP, DBP, MAP, RR, SpO₂, Temp (mean/min/max/last)
    ├─ Shock Index (HR / SBP) — derived hemodynamic instability marker
    ├─ Urine output (sum, min-hourly, last-hourly)
    ├─ Lactate, Glucose, Creatinine (max, last)
    └─ Demographics: age, gender, weight
         │
         ▼
Label: CS onset at 6–12h
    ├─ Vasopressor initiation (norepinephrine-equivalent dose > 0)
    └─ Persistent hypotension (MAP < 65 mmHg, ≥2 readings) + hypoperfusion (lactate > 2 or oliguria)
         │
         ▼
Models: Logistic Regression · XGBoost · EBM
         │
         ▼
Evaluation: AUPRC (primary) · ROC-AUC · F1
SHAP: global importance + individual patient explanation
```

---

## Key Design Decisions

**Dual cohort definition.** ICD codes alone miss a clinically significant subset of AMI patients. The suspected-AMI arm adds Troponin-T trajectory (rise/fall pattern with peak > 0.1 ng/mL) cross-referenced with structured NLP evidence from notes and ECG reports, following the Fourth Universal Definition of MI (Thygesen et al., 2018).

**NLP inside BigQuery.** Rather than shipping note text out to a separate NLP service, the entire sentence-level pipeline — keyword matching, negation filtering (`no/without/not suggestive of`), and temporality filtering (`old/prior/resolved`) — runs as BigQuery SQL using `REGEXP_CONTAINS`. This avoids data egress and keeps the pipeline reproducible on any GCP project with MIMIC access.

**Shock Index as a derived feature.** HR / SBP is a well-validated bedside marker of early hemodynamic compromise. Including it as an explicit feature (alongside raw HR and SBP) lets tree-based models use the ratio directly rather than needing to discover it from interactions.

**Label design to prevent leakage.** Patients already on vasopressors in the 0–6h feature window are excluded from the training set. The shock label requires *both* a hemodynamic event (vasopressor start or sustained MAP < 65) *and* a hypoperfusion signal (lactate > 2 mmol/L or urine < 20 mL/h), reducing false positives from transient hypotension.

**Subject-grouped train/test split.** `GroupShuffleSplit` on `subject_id` ensures no patient appears in both train and test, preventing information leakage from repeat admissions.

**Class imbalance (~3% positive rate).** SMOTEENN was tested but showed limited gain for tree models. XGBoost uses `scale_pos_weight=6.6` (majority:minority ratio) as recommended by empirical benchmarks on imbalanced clinical data. AUPRC is used as the primary metric over ROC-AUC, as it is more informative under severe class imbalance.

---

## Results

| Model | ROC-AUC | AUPRC | F1 @ 0.5 |
|-------|---------|-------|----------|
| Logistic Regression | 0.676 ± 0.035 | 0.064 ± 0.015 | 0.104 ± 0.006 |
| **XGBoost** | **0.883 ± 0.011** | **0.415 ± 0.055** | **0.439 ± 0.066** |
| EBM | 0.876 ± 0.018 | 0.414 ± 0.074 | 0.317 ± 0.078 |

*Mean ± std across 5 random seeds. Primary metric: AUPRC.*

**Top predictors (consistent across models):** lactate (last, 6h) · urine output (last hour, 6h) · SBP min (6h) · glucose max (6h)

These align with the known physiology of early cardiogenic shock: metabolic acidosis, renal hypoperfusion, and hemodynamic compromise all manifest in the first 6 hours before overt clinical deterioration.

---

## Repository Structure

```
beat-cs/
├── notebooks/
│   └── beat_cs_full.ipynb       # Full exploratory pipeline (Colab)
├── src/
│   ├── cohort.py                # Cohort extraction (ICD + clinical phenotype)
│   ├── nlp.py                   # NLP pipeline (notes + ECG, BigQuery SQL)
│   ├── features.py              # Feature engineering (0–6h aggregation)
│   ├── labels.py                # Shock label construction
│   ├── models.py                # LR / XGBoost / EBM training + evaluation
│   └── explain.py               # SHAP analysis + visualisation
├── sql/
│   └── queries.py               # Standalone BigQuery SQL templates
└── README.md
```

---

## Data Access

This project uses [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/), a de-identified critical care database. Access requires:
1. A verified PhysioNet account with credentialing
2. Completion of CITI training (human subjects research)
3. A Google Cloud project with BigQuery access to the PhysioNet dataset

The dataset is not included in this repository. Replace `PROJECT_ID` in `src/cohort.py` with your GCP project ID.

---

## Stack

Python · BigQuery (pandas-gbq) · scikit-learn · XGBoost · InterpretML (EBM) · SHAP · matplotlib / seaborn

---

## Reference

Böhm et al. (2025). Machine learning-based scoring system to predict cardiogenic shock in acute coronary syndrome. *European Heart Journal – Digital Health*, 6(2), 240–251.
