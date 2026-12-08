from pathlib import Path

import numpy as np
import pandas as pd
import joblib


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

FEATURES = [
    "age",
    "routine_visits_365d",
    "emergency_visits_365d",
    "systolic_bp",
    "diastolic_bp",
    "recorded_sex"
]

REQUIRED_FEATURES = [
    "age",
    "routine_visits_365d",
    "emergency_visits_365d"
]

MODEL_NAMES = [
    "logistic_regression",
    "random_forest"
]


df = pd.read_csv(BASE_DIR / "cohort.csv")

sample = df[df["split"] == "development"][
    FEATURES
].iloc[[0]].copy()


def safe_predict(model, data):

    required = data[REQUIRED_FEATURES].to_numpy(
        dtype=float
    )

    if not np.isfinite(required).all():
        raise ValueError("Missing required predictor.")

    if (required < 0).any():
        raise ValueError("Invalid required predictor.")

    return model.predict_proba(data)[:, 1]


print("=== MISSING VALUES TEST ===")


for name in MODEL_NAMES:

    model = joblib.load(
        OUTPUT_DIR / f"{name}.joblib"
    )

    print(f"\n=== {name} ===")

    # Test 1: Complete patient
    probability = safe_predict(model, sample)

    assert np.isfinite(probability).all()

    print("Complete patient: PASS")

    # Test 2: Missing systolic blood pressure
    test = sample.copy()
    test["systolic_bp"] = np.nan

    probability = safe_predict(model, test)

    assert np.isfinite(probability).all()

    print("Missing systolic BP: PASS")

    # Test 3: Missing diastolic blood pressure
    test = sample.copy()
    test["diastolic_bp"] = np.nan

    probability = safe_predict(model, test)

    assert np.isfinite(probability).all()

    print("Missing diastolic BP: PASS")

    # Test 4: Missing recorded sex
    test = sample.copy()
    test["recorded_sex"] = np.nan

    probability = safe_predict(model, test)

    assert np.isfinite(probability).all()

    print("Missing recorded sex: PASS")

    # Test 5: All mandatory predictors
    for feature in REQUIRED_FEATURES:

        test = sample.copy()
        test[feature] = np.nan

        try:
            safe_predict(model, test)

        except ValueError:
            print(f"Missing {feature}: PASS (rejected)")

        else:
            raise AssertionError(
                f"Missing {feature} was not rejected."
            )

    # Test 6: Multiple missing optional predictors
    test = sample.copy()

    test["systolic_bp"] = np.nan
    test["diastolic_bp"] = np.nan
    test["recorded_sex"] = np.nan

    probability = safe_predict(model, test)

    assert np.isfinite(probability).all()

    print("Multiple missing optional predictors: PASS")


print("\nAll missing values tests passed.")