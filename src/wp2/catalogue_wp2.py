from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "emergency_visit_within_12m"

FEATURES = [
    "age",
    "recorded_sex",
    "routine_visits_365d",
    "emergency_visits_365d",
    "systolic_bp",
    "diastolic_bp"
]

df = pd.read_csv(BASE_DIR / "cohort.csv")

development = df[df["split"] == "development"].copy()
held_out = df[df["split"] == "held_out"].copy()

prediction_dates = pd.to_datetime(
    df["prediction_day"], errors="coerce"
)

end_dates = pd.to_datetime(
    df["window_end_exclusive"], errors="coerce"
)


# ==========================================
# Article 77 - Dataset description
# ==========================================

entry = {
    "title": "Emergency encounter risk prediction cohort",
    "identifier": "HY489-2026-27-Track4-TeamB",
    "origin": "Synthea synthetic patient generator",
    "real_persons": False,
    "collection_method": "Simulation",
    "format": "CSV",
    "patients": int(df["patient_id"].nunique()),
    "rows": len(df),
    "columns": len(df.columns),
    "predictors": FEATURES,
    "prediction_date_min": str(prediction_dates.min().date()),
    "prediction_date_max": str(prediction_dates.max().date()),
    "follow_up_end_max": str(end_dates.max().date()),
    "age_min": int(df["age"].min()),
    "age_max": int(df["age"].max()),
    "age_median": float(df["age"].median()),
    "sex_distribution": df["recorded_sex"].value_counts().to_dict(),
    "town_distribution": df["town"].value_counts().to_dict(),
    "positive_cases": int(df[TARGET].sum()),
    "negative_cases": int((df[TARGET] == 0).sum()),
    "positive_rate_percent": float(df[TARGET].mean() * 100),
    "development_patients": len(development),
    "development_positive_cases": int(development[TARGET].sum()),
    "held_out_patients": len(held_out),
    "held_out_positive_cases": int(held_out[TARGET].sum()),
    "historical_window_days": 365,
    "outcome_window_months": 12,
    "missing_predictor_values": int(
        df[FEATURES].isna().sum().sum()
    ),
    "duplicate_patients": int(
        df["patient_id"].duplicated().sum()
    )
}

with open(
    OUTPUT_DIR / "article77_description.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(entry, f, indent=4)

print("=== ARTICLE 77 DATASET DESCRIPTION ===")
print(json.dumps(entry, indent=4))


# ==========================================
# Article 78 - Quality checks
# ==========================================

checks = []


def add_check(dimension, name, mask):

    mask = pd.Series(mask)

    passed = int(mask.fillna(False).sum())
    checked = len(mask)

    rate = (
        100 * passed / checked
        if checked else np.nan
    )

    checks.append({
        "dimension": dimension,
        "check": name,
        "passed": passed,
        "checked": checked,
        "rate_percent": rate
    })


def grade(score):

    if pd.isna(score):
        return "N/A"
    if score >= 95:
        return "A"
    if score >= 85:
        return "B"
    if score >= 70:
        return "C"
    if score >= 50:
        return "D"

    return "E"


# 1. Completeness

for feature in FEATURES:

    if feature == "recorded_sex":
        valid = (
            df[feature].notna()
            & df[feature].fillna("").str.strip().ne("")
        )
    else:
        valid = np.isfinite(df[feature])

    add_check(
        "completeness",
        f"{feature} available",
        valid
    )


# 2. Correctness

add_check(
    "correctness",
    "Patient identifiers unique",
    ~df["patient_id"].duplicated()
)

add_check(
    "correctness",
    "Recorded sex in declared domain",
    df["recorded_sex"].isin(["F", "M", "Unknown"])
)

add_check(
    "correctness",
    "Binary outcome valid",
    df[TARGET].isin([0, 1])
)

add_check(
    "correctness",
    "Dataset partition valid",
    df["split"].isin(["development", "held_out"])
)

add_check(
    "correctness",
    "Prediction date valid",
    prediction_dates.notna()
)

add_check(
    "correctness",
    "Follow-up end date valid",
    end_dates.notna()
)


# 3. Concordance

add_check(
    "concordance",
    "Patient belongs to only one partition",
    df.groupby("patient_id")["split"].nunique() == 1
)

expected_end_dates = prediction_dates + pd.DateOffset(
    years=1
)

add_check(
    "concordance",
    "Follow-up window matches outcome definition",
    end_dates == expected_end_dates
)


# 4. Plausibility

add_check(
    "plausibility",
    "Age between 0 and 115",
    df["age"].between(0, 115)
)

add_check(
    "plausibility",
    "Routine visits non-negative",
    df["routine_visits_365d"] >= 0
)

add_check(
    "plausibility",
    "Emergency visits non-negative",
    df["emergency_visits_365d"] >= 0
)

add_check(
    "plausibility",
    "Systolic BP within physiological range",
    df["systolic_bp"].between(50, 300)
)

add_check(
    "plausibility",
    "Diastolic BP within physiological range",
    df["diastolic_bp"].between(20, 200)
)

# The two BP values may come from different encounters.
# Their comparison is therefore not a same-reading check.


# 5. Currency

# Individual measurement timestamps are not retained
# in cohort.csv. Currency cannot be measured directly.

checks.append({
    "dimension": "currency",
    "check": "Age of latest measurement at prediction",
    "passed": np.nan,
    "checked": 0,
    "rate_percent": np.nan
})


# Save individual checks

checks_df = pd.DataFrame(checks)

checks_df["grade"] = checks_df[
    "rate_percent"
].apply(grade)

checks_df.to_csv(
    OUTPUT_DIR / "article78_quality_checks.csv",
    index=False
)


# Aggregate by dimension

quality_results = []

for dimension, data in checks_df.groupby(
    "dimension", sort=False
):

    rates = data["rate_percent"].dropna()

    worst = rates.min() if len(rates) else np.nan
    mean = rates.mean() if len(rates) else np.nan

    quality_results.append({
        "dimension": dimension,
        "worst_score_percent": worst,
        "worst_grade": grade(worst),
        "mean_score_percent": mean,
        "mean_grade": grade(mean)
    })


quality_df = pd.DataFrame(quality_results)

quality_df.to_csv(
    OUTPUT_DIR / "article78_quality_label.csv",
    index=False
)

print("\n=== ARTICLE 78 QUALITY CHECKS ===")

print(
    checks_df.round(2).to_string(index=False)
)

print("\n=== ARTICLE 78 QUALITY LABEL ===")

print(
    quality_df.round(2).to_string(index=False)
)

measured_scores = quality_df[
    "worst_score_percent"
].dropna()

print(
    "\nMeasured dimensions worst score:",
    round(measured_scores.min(), 2)
)

print(
    "Measured dimensions grade:",
    grade(measured_scores.min())
)

print(
    "Full overall label: N/A "
    "(currency not directly measurable)"
)


# ==========================================
# Subgroup coverage and representativeness
# ==========================================

df["age_band"] = pd.cut(
    df["age"],
    bins=[0, 18, 40, 65, np.inf],
    labels=["0-17", "18-39", "40-64", "65+"],
    right=False
)

coverage = []

for split in ["development", "held_out"]:

    subset = df[df["split"] == split]

    for variable in [
        "age_band", "recorded_sex", "town"
    ]:

        for group, data in subset.groupby(
            variable, observed=True
        ):

            positive_cases = int(data[TARGET].sum())

            coverage.append({
                "split": split,
                "subgroup": variable,
                "group": str(group),
                "patients": len(data),
                "positive_cases": positive_cases,
                "negative_cases": len(data) - positive_cases,
                "event_rate_percent": data[TARGET].mean() * 100,
                "thin_subgroup": positive_cases < 5
            })


coverage_df = pd.DataFrame(coverage)

coverage_df.to_csv(
    OUTPUT_DIR / "article78_subgroup_coverage.csv",
    index=False
)

print("\n=== SUBGROUP COVERAGE ===")

print(
    coverage_df.round(2).to_string(index=False)
)

print("\nCatalogue generation completed successfully.")