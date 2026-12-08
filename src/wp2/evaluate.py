from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

SEED = 489
N_BOOTSTRAP = 2000

TARGET = "emergency_visit_within_12m"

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

held_out = df[df["split"] == "held_out"].copy()

# Check mandatory predictors before scoring
required_values = held_out[REQUIRED_FEATURES].to_numpy(
    dtype=float
)

if not np.isfinite(required_values).all():
    raise ValueError(
        "Cannot score patients with missing or invalid "
        "required predictors."
    )

if (required_values < 0).any():
    raise ValueError(
        "Negative age or visit counts are invalid."
    )

X_test = held_out[FEATURES]
y_test = held_out[TARGET].to_numpy()


def bootstrap_auc(y_true, probabilities):

    rng = np.random.default_rng(SEED)

    scores = []
    n = len(y_true)

    for _ in range(N_BOOTSTRAP):

        indices = rng.integers(0, n, size=n)

        y_sample = y_true[indices]
        p_sample = probabilities[indices]

        if len(np.unique(y_sample)) < 2:
            continue

        scores.append(
            roc_auc_score(y_sample, p_sample)
        )

    lower, upper = np.percentile(
        scores, [2.5, 97.5]
    )

    return lower, upper


def calibration_error(y_true, probabilities, n_bins=5):

    bins = np.linspace(0, 1, n_bins + 1)

    error = 0.0

    for i in range(n_bins):

        if i == n_bins - 1:
            mask = (
                (probabilities >= bins[i]) &
                (probabilities <= bins[i + 1])
            )
        else:
            mask = (
                (probabilities >= bins[i]) &
                (probabilities < bins[i + 1])
            )

        if np.any(mask):

            observed = y_true[mask].mean()
            predicted = probabilities[mask].mean()

            weight = mask.sum() / len(y_true)

            error += weight * abs(
                observed - predicted
            )

    return error


results = []

predictions = held_out[
    ["patient_id", "age", "recorded_sex", "town", TARGET]
].copy()


roc_fig, roc_ax = plt.subplots(figsize=(7, 6))

cal_fig, cal_ax = plt.subplots(figsize=(7, 6))


print("=== HELD-OUT EVALUATION ===")
print("Patients:", len(held_out))
print("Positive cases:", y_test.sum())


for name in MODEL_NAMES:

    model = joblib.load(
        OUTPUT_DIR / f"{name}.joblib"
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions[name] = probabilities

    auc = roc_auc_score(y_test, probabilities)

    lower, upper = bootstrap_auc(
        y_test, probabilities
    )

    brier = brier_score_loss(
        y_test, probabilities
    )

    ece = calibration_error(
        y_test, probabilities
    )

    results.append({
        "model": name,
        "roc_auc": auc,
        "auc_ci_lower": lower,
        "auc_ci_upper": upper,
        "brier_score": brier,
        "calibration_error": ece
    })

    print(f"\n=== {name} ===")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"95% CI: [{lower:.4f}, {upper:.4f}]")
    print(f"Brier score: {brier:.4f}")
    print(f"Calibration error: {ece:.4f}")

    fpr, tpr, _ = roc_curve(
        y_test, probabilities
    )

    roc_ax.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.3f})"
    )

    observed, predicted = calibration_curve(
        y_test,
        probabilities,
        n_bins=5,
        strategy="quantile"
    )

    cal_ax.plot(
        predicted,
        observed,
        marker="o",
        label=name
    )


roc_ax.plot([0, 1], [0, 1], "--", color="gray")

roc_ax.set_xlabel("False Positive Rate")
roc_ax.set_ylabel("True Positive Rate")
roc_ax.set_title("ROC Curve - Held-out Patients")
roc_ax.legend()
roc_ax.grid(alpha=0.3)

roc_fig.tight_layout()

roc_fig.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=150
)


cal_ax.plot([0, 1], [0, 1], "--", color="gray")

cal_ax.set_xlabel("Mean Predicted Probability")
cal_ax.set_ylabel("Observed Event Rate")
cal_ax.set_title("Calibration - Held-out Patients")
cal_ax.legend()
cal_ax.grid(alpha=0.3)

cal_ax.set_xlim(0, 0.15)
cal_ax.set_ylim(0, 0.15)
cal_ax.set_aspect("equal", adjustable="box")

cal_fig.tight_layout()

cal_fig.savefig(
    OUTPUT_DIR / "calibration_plot.png",
    dpi=150
)


pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "evaluation_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT_DIR / "held_out_predictions.csv",
    index=False
)

plt.close("all")

print("\nEvaluation completed successfully.")


WEEKLY_CAPACITY = 1

development = df[df["split"] == "development"].copy()

dev_predictions = pd.read_csv(
    OUTPUT_DIR / "development_predictions.csv"
)

development = development.merge(
    dev_predictions.drop(columns=[TARGET]),
    on="patient_id",
    validate="one_to_one"
)

development["week"] = pd.to_datetime(
    development["prediction_day"]
).dt.to_period("W-SUN")

predictions["week"] = pd.to_datetime(
    held_out["prediction_day"]
).dt.to_period("W-SUN").to_numpy()


def select_referrals(data, model_name, threshold):

    eligible = data[
        data[model_name] >= threshold
    ].copy()

    eligible = eligible.sort_values(
        [model_name, "patient_id"],
        ascending=[False, True]
    )

    selected = eligible.groupby("week").head(
        WEEKLY_CAPACITY
    )

    return data["patient_id"].isin(
        selected["patient_id"]
    )


threshold_results = []

print("\n=== CAPACITY-BASED THRESHOLD ===")
print("Weekly capacity:", WEEKLY_CAPACITY)


for name in MODEL_NAMES:

    candidates = np.unique(
        np.append(development[name].to_numpy(), 0.0)
    )

    best_threshold = 0.0
    best_score = (-1, -float("inf"), -1.0)

    for threshold in candidates:

        referred = select_referrals(
            development, name, threshold
        )

        caught = int(
            development.loc[referred, TARGET].sum()
        )

        total = int(referred.sum())

        # Maximise detected cases, then minimise referrals
        score = (caught, -total, threshold)

        if score > best_score:
            best_score = score
            best_threshold = threshold

    # Apply the fixed threshold to held-out patients
    referred = select_referrals(
        predictions, name, best_threshold
    )

    predictions[f"{name}_referred"] = referred.astype(int)

    tp = int(predictions.loc[referred, TARGET].sum())
    fp = int(referred.sum()) - tp
    fn = int(y_test.sum()) - tp
    tn = len(y_test) - tp - fp - fn

    recall = tp / (tp + fn) if tp + fn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan

    active_weeks = predictions["week"].nunique()

    weekly_counts = predictions.loc[
        referred
    ].groupby("week").size()

    max_weekly = (
        int(weekly_counts.max())
        if len(weekly_counts) else 0
    )

    assert max_weekly <= WEEKLY_CAPACITY

    threshold_results.append({
        "model": name,
        "threshold": best_threshold,
        "weekly_capacity": WEEKLY_CAPACITY,
        "development_cases_caught": best_score[0],
        "development_referrals": -best_score[1],
        "held_out_referrals": int(referred.sum()),
        "active_weeks": active_weeks,
        "mean_referrals_per_active_week":
            referred.sum() / active_weeks,
        "max_weekly_referrals": max_weekly,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "recall": recall,
        "precision": precision
    })

    print(f"\n=== {name} ===")
    print(f"Threshold: {best_threshold:.6f}")
    print("Patients referred:", int(referred.sum()))
    print("Cases detected:", tp, "/", int(y_test.sum()))
    print(f"Recall: {recall:.2%}")
    print(f"Precision: {precision:.2%}")
    print("Maximum weekly referrals:", max_weekly)


pd.DataFrame(threshold_results).to_csv(
    OUTPUT_DIR / "threshold_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT_DIR / "held_out_predictions.csv",
    index=False
)

print("\nThreshold evaluation completed successfully.")

predictions["town"] = (
    predictions["town"]
    .replace(r"^\s*$", np.nan, regex=True)
    .fillna("Unknown")
)

predictions["recorded_sex"] = (
    predictions["recorded_sex"]
    .replace(r"^\s*$", np.nan, regex=True)
    .fillna("Unknown")
)


predictions["age_band"] = pd.cut(
    predictions["age"],
    bins=[0, 18, 40, 65, np.inf],
    labels=["0-17", "18-39", "40-64", "65+"],
    right=False
)

SUBGROUPS = [
    "age_band",
    "recorded_sex",
    "town"
]

subgroup_results = []

print("\n=== SUBGROUP ANALYSIS ===")


for name in MODEL_NAMES:

    for subgroup in SUBGROUPS:

        for group, data in predictions.groupby(
            subgroup,
            observed=True
        ):

            y_true = data[TARGET].to_numpy()
            probabilities = data[name].to_numpy()

            referred = data[
                f"{name}_referred"
            ].to_numpy()

            n = len(data)
            positives = int(y_true.sum())
            negatives = n - positives

            tp = int(
                ((y_true == 1) & (referred == 1)).sum()
            )

            fp = int(
                ((y_true == 0) & (referred == 1)).sum()
            )

            fn = positives - tp
            tn = negatives - fp

            # AUC is undefined if only one class exists
            if positives > 0 and negatives > 0:
                auc = roc_auc_score(
                    y_true, probabilities
                )
            else:
                auc = np.nan

            recall = (
                tp / positives
                if positives > 0 else np.nan
            )

            precision = (
                tp / (tp + fp)
                if tp + fp > 0 else np.nan
            )

            specificity = (
                tn / negatives
                if negatives > 0 else np.nan
            )

            brier = brier_score_loss(
                y_true, probabilities
            )

            ece = calibration_error(
                y_true, probabilities
            )

            observed_rate = y_true.mean()
            predicted_risk = probabilities.mean()

            limitations = []

            if positives == 0:
                limitations.append("No positive cases")

            elif positives < 5:
                limitations.append("Very few positive cases")

            if negatives == 0:
                limitations.append("No negative cases")

            if fn > 0:
                limitations.append("Missed positive cases")

            if not np.isnan(auc) and auc < 0.5:
                limitations.append("AUC below 0.5")

            if not limitations:
                limitations.append("None flagged")

            subgroup_results.append({
                "model": name,
                "subgroup": subgroup,
                "group": str(group),
                "patients": n,
                "positive_cases": positives,
                "negative_cases": negatives,
                "observed_event_rate": observed_rate,
                "mean_predicted_risk": predicted_risk,
                "roc_auc": auc,
                "brier_score": brier,
                "calibration_error": ece,
                "referrals": int(referred.sum()),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "true_negatives": tn,
                "recall": recall,
                "precision": precision,
                "specificity": specificity,
                "limitations": "; ".join(limitations)
            })


subgroup_df = pd.DataFrame(subgroup_results)

subgroup_df.to_csv(
    OUTPUT_DIR / "subgroup_metrics.csv",
    index=False
)

print(
    subgroup_df[
        [
            "model",
            "subgroup",
            "group",
            "patients",
            "positive_cases",
            "roc_auc",
            "recall",
            "precision",
            "limitations"
        ]
    ].round(4).to_string(index=False)
)

print("\nSubgroup analysis completed successfully.")

# ==========================================
# Development out-of-fold performance
# ==========================================

development_results = []

for name in MODEL_NAMES:

    auc = roc_auc_score(
        development[TARGET],
        development[name]
    )

    development_results.append({
        "model": name,
        "oof_roc_auc": auc
    })

pd.DataFrame(development_results).to_csv(
    OUTPUT_DIR / "development_metrics.csv",
    index=False
)

print("\n=== DEVELOPMENT PERFORMANCE ===")

print(
    pd.DataFrame(development_results)
    .round(4)
    .to_string(index=False)
)