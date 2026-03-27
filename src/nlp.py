"""
nlp.py
------
NLP-based clinical evidence extraction for the suspected-AMI cohort.

Runs entirely inside BigQuery using REGEXP_CONTAINS:
  - Sentence-level splitting of discharge and radiology notes
  - Ischemia keyword matching
  - Negation filtering  (no / without / not suggestive of / ...)
  - Temporality filtering (excludes old / prior / chronic / resolved mentions)

ECG machine report filtering uses a separate regex targeting
ST-T / T-wave ischemic change patterns.

Usage:
    from src.nlp import extract_notes_evidence, extract_ecg_evidence
"""

import pandas as pd
from textwrap import dedent


# ---------------------------------------------------------------------------
# Notes NLP — configuration
# ---------------------------------------------------------------------------

NOTE_TABLES = [
    "physionet-data.mimiciv_note.radiology",
    "physionet-data.mimiciv_note.discharge",
]

# Core ischemia / myocardial injury terms
KEY_TERMS = [
    r"angina",
    r"(chest|jaw|neck|shoulder)\s+pain",
    r"dyspnea",
    r"diaphoresis",
    r"nausea",
    r"syncope",
    r"fatigue",
    r"q waves?",
    r"st[- ]?elevat(?:ion|ed)",
    r"st[- ]?depress(?:ion|ed)",
    r"t[- ]?wave(?:s)? inversion",
    r"wall motion abnormalit(?:y|ies)",
    r"hypokine(?:sis|tic)",
    r"akinesi(?:s|a|tic)",
    r"ischemi(?:a|c)",
]

# Acuity modifiers we want to be *present* (prefers new/acute mentions)
NEW_TERMS  = [r"\bnew\b", r"\brecent\b", r"\bacute\b"]

# Negation patterns to *exclude*
NEG_TERMS  = [
    r"\bno\b", r"\bwithout\b", r"\bden(?:y|ies)\b",
    r"\bnegative for\b", r"\babsence of\b",
    r"\bnot suggestive of\b", r"\bno evidence of\b",
]

# Old/chronic references to *exclude*
OLD_TERMS  = [r"\bold\b", r"\bprior\b", r"\bprevious\b", r"\bresolved\b", r"\bchronic\b"]

# Character proximity window for near-match regex (≈5–8 tokens)
PROX_WINDOW = 40


# ---------------------------------------------------------------------------
# Regex construction helpers
# ---------------------------------------------------------------------------

def _or(*patterns) -> str:
    return "(?:" + "|".join(patterns) + ")"


def _build_proximity_regex(anchors: list, targets: list, window: int) -> str:
    """
    Build a regex matching any anchor within `window` chars of any target
    (bidirectional).
    """
    pairs = (
        [f"{a}.{{0,{window}}}{t}" for a in anchors for t in targets] +
        [f"{t}.{{0,{window}}}{a}" for a in anchors for t in targets]
    )
    return _or(*pairs)


def _compile_notes_regexes():
    key  = _or(*KEY_TERMS)
    new  = _build_proximity_regex(NEW_TERMS, KEY_TERMS, PROX_WINDOW)
    neg  = _build_proximity_regex(NEG_TERMS, KEY_TERMS, PROX_WINDOW)
    old  = _build_proximity_regex(OLD_TERMS, KEY_TERMS, PROX_WINDOW)
    return key, new, neg, old


# ---------------------------------------------------------------------------
# Notes NLP — BigQuery SQL
# ---------------------------------------------------------------------------

def build_notes_sql(
    note_tables: list = NOTE_TABLES,
) -> str:
    """
    Generate a BigQuery SQL query that:
      1. Unions radiology + discharge notes
      2. Splits each note into sentences (period / newline heuristic)
      3. Keeps sentences containing a key ischemia term that is:
         - modified by a "new/acute" acuity word (within PROX_WINDOW chars)
         - NOT immediately preceded/followed by a negation
         - NOT associated with old/prior/chronic temporality
      4. Returns one row per hadm_id (earliest matching sentence)
    """
    key_rgx, new_near_rgx, neg_near_rgx, old_near_rgx = _compile_notes_regexes()

    unions = "\n      UNION ALL\n      ".join([
        f"""SELECT hadm_id, subject_id,
                   TIMESTAMP(charttime) AS charttime,
                   LOWER(REGEXP_REPLACE(text, r'\\s+', ' ')) AS text
            FROM `{t}`"""
        for t in note_tables
    ])

    sql = f"""
    WITH notes AS (
      SELECT {unions.split('SELECT ', 1)[1]}
    ),
    sent AS (
      SELECT hadm_id, subject_id, charttime,
             TRIM(s)        AS sentence,
             LOWER(TRIM(s)) AS s_lower
      FROM notes,
           UNNEST(SPLIT(
             REGEXP_REPLACE(text, r'[\\n\\r]+', '. '),
             r'(?i)\\.(?!\\d)|\\?|!'
           )) AS s
      WHERE hadm_id IS NOT NULL
    ),
    hits AS (
      SELECT hadm_id, subject_id, charttime, sentence
      FROM sent
      WHERE REGEXP_CONTAINS(s_lower, r'{key_rgx}')
        AND REGEXP_CONTAINS(s_lower, r'{new_near_rgx}')
        AND NOT REGEXP_CONTAINS(s_lower, r'{neg_near_rgx}')
        AND NOT REGEXP_CONTAINS(s_lower, r'{old_near_rgx}')
    ),
    earliest AS (
      SELECT AS VALUE ARRAY_AGG(h ORDER BY charttime ASC LIMIT 1)[OFFSET(0)]
      FROM hits h
      GROUP BY hadm_id
    )
    SELECT hadm_id, subject_id,
           charttime AS evidence_time,
           sentence  AS evidence_sentence
    FROM earliest
    """
    return dedent(sql)


def extract_notes_evidence(run_query_fn) -> pd.DataFrame:
    """
    Run the notes NLP query and return one row per hadm_id with the earliest
    ischemia-positive sentence.

    Parameters
    ----------
    run_query_fn : callable(query: str) -> pd.DataFrame
        Wrapper around pandas-gbq / BigQuery execution.
    """
    sql = build_notes_sql()
    return run_query_fn(sql)


# ---------------------------------------------------------------------------
# ECG report filtering
# ---------------------------------------------------------------------------

# Regex targeting machine_measurements report fields for ischemic ST-T changes
ECG_ISCHEMIA_REGEX = (
    r"(st[- ]?t|t[- ]?wave)\s+changes\s+may\s+be\s+due\s+to\s+[\w\s/]+ischemia"
)

ECG_QUERY_TEMPLATE = """
SELECT *
FROM `physionet-data.mimiciv_ecg.machine_measurements`
WHERE subject_id IN UNNEST({subject_ids})
"""


def extract_ecg_evidence(
    subject_ids: list,
    run_query_fn,
    t0_map: pd.DataFrame,
    window_hours: tuple = (-12, 48),
) -> pd.DataFrame:
    """
    Query ECG machine reports for a list of subject_ids, combine all
    report_* columns into a single text field, apply a time window relative
    to ICU admission (t0), and return rows with ischemia-pattern matches.

    Parameters
    ----------
    subject_ids   : list of subject_ids to query
    run_query_fn  : callable(query: str) -> pd.DataFrame
    t0_map        : DataFrame with columns [subject_id, t0] for time filtering
    window_hours  : (hours_before_t0, hours_after_t0) for the ECG window
    """
    query = ECG_QUERY_TEMPLATE.format(subject_ids=subject_ids)
    df_ecg = run_query_fn(query)

    # Combine all report_* columns into a single text field
    df_ecg["report_combined"] = (
        df_ecg.filter(like="report_")
        .apply(
            lambda row: " | ".join(
                v.strip()
                for v in row
                if pd.notna(v) and str(v).strip() not in ("", "None")
            ),
            axis=1,
        )
    )

    # Apply time window
    df_ecg["ecg_time"] = pd.to_datetime(df_ecg["ecg_time"])
    t0_map = t0_map.copy()
    t0_map["t0"] = pd.to_datetime(t0_map["t0"])

    df = df_ecg.merge(t0_map[["subject_id", "t0"]], on="subject_id", how="left")
    lo, hi = window_hours
    df = df[
        (df["ecg_time"] >= df["t0"] + pd.Timedelta(hours=lo)) &
        (df["ecg_time"] <= df["t0"] + pd.Timedelta(hours=hi))
    ]

    # Filter to ischemia-positive ECG reports
    df_positive = df[
        df["report_combined"].str.contains(
            ECG_ISCHEMIA_REGEX, case=False, na=False, regex=True
        )
    ]

    return df_positive
