"""DATA PREPARATION | shared by the dashboard (app.py) and the training script (train_models.py)

Keeping every loading / cleaning rule in ONE place guarantees that the data the models
were trained on is exactly the data the dashboard shows.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
VOICE_FILE = DATA_DIR / "parkinsons_cleaned1.csv"
PPMI_FILE = DATA_DIR / "parkinsons_ppmi_cleaned2.csv"
ENROLL_FILE = DATA_DIR / "parkinsons_cleaned__3_.csv"

CLEANING_LOG = {"voice": [], "ppmi": [], "enroll": []}

# ---- shared labels --------------------------------------------------------
COHORT_LABELS = {1: "Parkinson's Disease", 2: "Healthy Control", 3: "SWEDD", 4: "Prodromal"}
COHORT_ORDER = ["Parkinson's Disease", "Prodromal", "SWEDD", "Healthy Control"]
MIN_GROUP_N = 20  # a group-year with fewer rows than this is not drawn in trend lines


# ---- 2A. Voice telemonitoring --------------------------------------------
VOICE_FEATURES = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE",
]
TARGET_LABELS = {"motor_UPDRS": "Motor UPDRS", "total_UPDRS": "Total UPDRS"}
AGE_BANDS = ["Under 50", "50-59", "60-69", "70+"]


def load_voice_data():
    log = CLEANING_LOG["voice"]
    df = pd.read_csv(VOICE_FILE).rename(columns={"subject#": "subject"})

    log.append(
        f"{len(df):,} recordings from {df['subject'].nunique()} patients; "
        f"{int(df.isna().sum().sum())} missing values and {int(df.duplicated().sum())} duplicate rows."
    )
    df["sex_label"] = df["sex"].map({0: "Male", 1: "Female"})
    log.append("sex is coded 0/1 and shown as Male/Female (UCI documentation: 0 = male, 1 = female).")

    df["age_band"] = pd.cut(df["age"], bins=[0, 49, 59, 69, 120], labels=AGE_BANDS).astype(str)

    n_neg = int((df["test_time"] < 0).sum())
    log.append(
        f"{n_neg} recordings have a slightly negative test_time (taken just before day 0). "
        "They are kept everywhere except the 'mean UPDRS over time' chart."
    )
    log.append(
        "Voice features are strongly right-skewed, so correlations use Spearman rank "
        "(robust to outliers) and the scatter plot has a log-scale option."
    )
    return df


# ---- 2B. PPMI clinical visits ---------------------------------------------
# The raw file has 200+ columns, most of them biomarkers / genetics that are mostly
# empty. Only columns that are reasonably complete AND easy to interpret are kept.
PPMI_COLUMNS = [
    "PATNO", "COHORT", "subgroup", "EVENT_ID", "YEAR", "age_at_visit", "SEX",
    "EDUCYRS", "BMI", "LEDD", "moca", "upsit", "MIA_STRIATUM_BILAT",
    "updrs1_score", "updrs2_score", "updrs3_score", "updrs_totscore", "hy",
    "gds", "stai", "scopa", "ess", "rem",
]
# column -> label shown in dropdowns / charts
PPMI_MEASURES = {
    "updrs3_score": "MDS-UPDRS III (motor exam)",
    "updrs_totscore": "MDS-UPDRS total",
    "updrs1_score": "MDS-UPDRS I (non-motor)",
    "updrs2_score": "MDS-UPDRS II (motor daily living)",
    "moca": "MoCA (cognition, higher = better)",
    "upsit": "UPSIT (smell, higher = better)",
    "MIA_STRIATUM_BILAT": "DaTscan striatum binding (higher = better)",
    "gds": "GDS (depression)",
    "stai": "STAI (anxiety)",
    "scopa": "SCOPA-AUT (autonomic symptoms)",
    "ess": "ESS (daytime sleepiness)",
    "rem": "RBDSQ (REM sleep behaviour)",
    "BMI": "BMI",
    "LEDD": "LEDD (levodopa-equivalent dose, mg/day)",
}
# short names for the correlation heat-map axes
PPMI_SHORT = {
    "age_at_visit": "Age", "updrs3_score": "UPDRS III", "updrs_totscore": "UPDRS total",
    "moca": "MoCA", "upsit": "UPSIT", "MIA_STRIATUM_BILAT": "DaTscan",
    "gds": "GDS", "stai": "STAI", "scopa": "SCOPA-AUT", "ess": "ESS",
    "rem": "RBDSQ", "BMI": "BMI",
}
BMI_VALID_RANGE = (12, 60)
MAX_YEARS_SHOWN = 10  # follow-up beyond year 10 has very few participants


def load_ppmi_data():
    log = CLEANING_LOG["ppmi"]
    raw = pd.read_csv(PPMI_FILE)

    n_sparse = int((raw.isna().mean() > 0.5).sum())
    df = raw[PPMI_COLUMNS].copy()
    log.append(
        f"Raw file: {raw.shape[0]:,} visits x {raw.shape[1]} columns "
        f"({raw['PATNO'].nunique():,} participants). {n_sparse} columns are more than 50% empty "
        "(CSF / plasma biomarkers, most genetics, many questionnaires) and were NOT used."
    )
    log.append(f"Kept {len(PPMI_COLUMNS)} columns that are mostly complete and clinically interpretable.")

    df["cohort"] = df["COHORT"].map(COHORT_LABELS)
    df["sex_label"] = df["SEX"].map({0: "Female", 1: "Male"})
    log.append("COHORT 1/2/3/4 -> Parkinson's / Healthy Control / SWEDD / Prodromal; SEX 0/1 assumed Female/Male.")

    low, high = BMI_VALID_RANGE
    bad_bmi = (df["BMI"] < low) | (df["BMI"] > high)
    df.loc[bad_bmi, "BMI"] = np.nan
    log.append(
        f"{int(bad_bmi.sum())} BMI values outside {low}-{high} (e.g. 56,200) are data-entry errors "
        "and were set to missing."
    )

    df["hy_label"] = df["hy"].map({0: "Stage 0", 1: "Stage 1", 2: "Stage 2", 3: "Stage 3"})
    miss3 = df["updrs3_score"].isna().mean()
    log.append(
        f"Missing values are NOT filled in: MDS-UPDRS III is missing in {miss3:.0%} of visits, "
        "DaTscan in about half of visits and UPSIT in about 60%. Charts use the available values only "
        f"(trend lines need at least {MIN_GROUP_N} rows per point)."
    )
    return df


# ---- 2C. Cohort & enrollment ----------------------------------------------
ENRL_FLAGS = {
    "ENRLSRDC": "SRDC", "ENRLHPSM": "Hyposmia", "ENRLRBD": "RBD", "ENRLLRRK2": "LRRK2",
    "ENRLGBA": "GBA", "ENRLNORM": "Healthy (NORM)", "ENRLSNCA": "SNCA", "ENRLPRKN": "PRKN",
    "ENRLOTHGV": "Other genetic variant", "ENRLPINK1": "PINK1",
}
STUDY_FLAGS = {
    "GAITSTDY": "GAIT", "PISTDY": "PI", "AV133STDY": "AV-133", "TAUSTDY": "TAU",
    "DPPROSTDY": "DPPRO", "GAITLEAPSTDY": "GAIT-LEAP",
}


def load_enroll_data():
    log = CLEANING_LOG["enroll"]
    raw = pd.read_csv(ENROLL_FILE)

    # One row per visit record -> one row per participant.
    visits = raw.groupby("PATNO").size().rename("visit_records")
    pat = raw.drop_duplicates(subset="PATNO").set_index("PATNO").join(visits).reset_index()
    log.append(
        f"Raw file: {len(raw):,} visit records. Collapsed to {len(pat):,} participants "
        "(cohort, status, enrollment age and flags do not change between a participant's rows)."
    )

    pat["cohort"] = pat["COHORT_DEFINITION"]
    pat["enroll_year"] = pd.to_datetime(pat["ENROLL_DATE"], errors="coerce").dt.year
    pat["online"] = pat["PPMI_ONLINE_ENROLL"].eq("YES")
    n_nodate = int(pat["enroll_year"].isna().sum())
    log.append(
        f"{n_nodate:,} participants have no enrollment date (screen failures, declined, never enrolled). "
        "They are counted everywhere except the 'enrollments per year' chart."
    )
    n_age = int((raw["AGE_AT_VISIT"] > 100).sum())
    log.append(
        f"Enrollment age (ENROLL_AGE, no missing values) is used instead of AGE_AT_VISIT, "
        f"which has {int(raw['AGE_AT_VISIT'].isna().sum())} missing and {n_age} impossible value(s)."
    )
    constant = [c for c in raw.columns if raw[c].nunique() <= 1]
    log.append(f"{len(constant)} constant columns (always the same value) were ignored: {', '.join(constant)}.")
    return pat
