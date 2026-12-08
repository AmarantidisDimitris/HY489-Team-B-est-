from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.impute import SimpleImputer

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 489

TARGET = "emergency_visit_within_12m"

NUMERIC_FEATURES = [
    "age",
    "routine_visits_365d",
    "emergency_visits_365d",
    "systolic_bp",
    "diastolic_bp"
]

CATEGORICAL_FEATURES = [
    "recorded_sex"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_FEATURES = [
    "age",
    "routine_visits_365d",
    "emergency_visits_365d"
]

BP_FEATURES = [
    "systolic_bp",
    "diastolic_bp"
]


# Load dataset
df = pd.read_csv(BASE_DIR / "cohort.csv")

development = df[df["split"] == "development"].copy()
held_out = df[df["split"] == "held_out"].copy()


# Verify patient-level split
assert df["patient_id"].is_unique

assert set(development["patient_id"]).isdisjoint(
    set(held_out["patient_id"])
)

assert len(development) + len(held_out) == len(df)

if not np.isfinite(
    development[REQUIRED_FEATURES].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Missing or invalid required predictors."
    )


# Development data only
X_dev = development[FEATURES]
y_dev = development[TARGET]


def create_preprocessor():

    bp_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            categories=[["F", "M", "Unknown"]],
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer(
        transformers=[
            (
                "required_numeric",
                StandardScaler(),
                REQUIRED_FEATURES
            ),
            (
                "blood_pressure",
                bp_pipeline,
                BP_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )

# Logistic Regression
logistic_model = Pipeline([
    ("preprocessing", create_preprocessor()),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=SEED
    ))
])


# Random Forest
random_forest_model = Pipeline([
    ("preprocessing", create_preprocessor()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        random_state=SEED,
        n_jobs=-1
    ))
])


models = {
    "logistic_regression": logistic_model,
    "random_forest": random_forest_model
}


# Stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)


# Store out-of-fold development predictions
predictions = development[
    ["patient_id", TARGET]
].copy()


print("=== MODEL TRAINING ===")
print("Development patients:", len(development))
print("Held-out patients:", len(held_out))
print("Development positive cases:", y_dev.sum())
print("Features:", FEATURES)


for name, model in models.items():

    print(f"\nTraining {name}...")

    probabilities = cross_val_predict(
        model,
        X_dev,
        y_dev,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    predictions[name] = probabilities

    model.fit(X_dev, y_dev)

    model_path = OUTPUT_DIR / f"{name}.joblib"
    joblib.dump(model, model_path)

    print("Saved model:", model_path.name)


predictions.to_csv(
    OUTPUT_DIR / "development_predictions.csv",
    index=False
)

print("\nDevelopment predictions saved.")
print("Training completed successfully.")
print("Held-out data were not used for training.")