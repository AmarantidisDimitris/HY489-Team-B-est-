import argparse
import csv
import math
import random
from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

FIRST_VISIT_DAY = date(2000, 1, 1)
HISTORY_DAYS = 365
SEED = 489
ROUTINE_CLASSES = {"ambulatory", "outpatient", "wellness"}
BP_CODES = {"8480-6": "systolic_bp", "8462-4": "diastolic_bp"}
OUTCOME = "emergency_visit_within_12m"
PREDICTORS = (
    "age", "recorded_sex", "routine_visits_365d", "emergency_visits_365d",
    "systolic_bp", "diastolic_bp",
)
OUTPUT_FIELDS = (
    "patient_id", "prediction_day", "window_end_exclusive",
    *PREDICTORS, "town", OUTCOME, "split",
)


def read_csv(data_dir, name):
    with (data_dir / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def day(value):
    return date.fromisoformat(value[:10])


def age_on(birthday, reference):
    birthday_passed = (reference.month, reference.day) >= (birthday.month, birthday.day)
    return reference.year - birthday.year - int(not birthday_passed)


def follow_up_end(prediction_day):
    year = prediction_day.year + 1
    last_day = monthrange(year, prediction_day.month)[1]
    return prediction_day.replace(year=year, day=min(prediction_day.day, last_day))


def load_encounters(data_dir):
    by_patient = defaultdict(list)
    by_id = {}
    for row in read_csv(data_dir, "encounters.csv"):
        start = day(row["START"])
        stop = day(row["STOP"])
        patient_id = row["PATIENT"]
        if stop < start or row["Id"] in by_id:
            raise ValueError(f"Invalid dates or duplicate encounter ID: {row['Id']}")
        by_patient[patient_id].append((start, stop, row["ENCOUNTERCLASS"].lower()))
        by_id[row["Id"]] = patient_id, stop
    return by_patient, by_id


def load_bp(data_dir, encounters_by_id):
    by_patient = defaultdict(list)
    for row in read_csv(data_dir, "observations.csv"):
        feature = BP_CODES.get(row["CODE"])
        encounter = encounters_by_id.get(row["ENCOUNTER"])
        patient_id = row["PATIENT"]
        if feature is None or encounter is None or encounter[0] != patient_id:
            continue
        if row["UNITS"] != "mm[Hg]" or not row["VALUE"].strip():
            continue
        measurement = float(row["VALUE"])
        if not math.isfinite(measurement):
            continue
        observed_at = datetime.fromisoformat(row["DATE"].replace("Z", "+00:00"))
        # Use the source calendar date. Wait until both the measurement and its
        # linked encounter are in the history available to the model.
        available_day = max(observed_at.date(), encounter[1])
        by_patient[patient_id].append(
            (available_day, observed_at.date(), row["DATE"], row["ENCOUNTER"], feature, measurement)
        )
    return by_patient


def build_cohort(data_dir):
    visits_by_patient, visits_by_id = load_encounters(data_dir)
    bp_by_patient = load_bp(data_dir, visits_by_id)
    # Treat the partially observed last encounter day as outside follow-up.
    data_end_exclusive = max(start for visits in visits_by_patient.values() for start, _, _ in visits)
    history = timedelta(days=HISTORY_DAYS)
    one_day = timedelta(days=1)
    cohort = []
    seen_ids = set()

    for patient in read_csv(data_dir, "patients.csv"):
        patient_id = patient["Id"]
        if patient_id in seen_ids:
            raise ValueError(f"Duplicate patient ID: {patient_id}")
        seen_ids.add(patient_id)
        if not patient["BIRTHDATE"]:
            continue
        birthday = day(patient["BIRTHDATE"])
        death_day = day(patient["DEATHDATE"]) if patient["DEATHDATE"] else date.max
        visits = visits_by_patient[patient_id]
        first_eligible_day = max(birthday, FIRST_VISIT_DAY)
        first_stop = min(
            (stop for _, stop, _ in visits if stop >= first_eligible_day),
            default=None,
        )
        if first_stop is None:
            continue

        prediction_day = first_stop + one_day
        window_end = follow_up_end(prediction_day)
        if prediction_day >= death_day or window_end > data_end_exclusive:
            continue
        history_start = prediction_day - history
        history_classes = [
            kind for _, stop, kind in visits if history_start <= stop < prediction_day
        ]
        latest_bp = {}
        available_bp = [
            record for record in bp_by_patient[patient_id]
            if history_start <= record[1] and record[0] < prediction_day
        ]
        # Sort by measurement date/time, with the encounter ID as tie-breaker.
        for _, _, _, _, feature, value in sorted(available_bp, key=lambda row: row[1:]):
            latest_bp[feature] = value

        outcome = any(
            prediction_day <= start < window_end and start <= death_day and kind == "emergency"
            for start, _, kind in visits
        )
        cohort.append({
            "patient_id": patient_id,
            "prediction_day": prediction_day,
            "window_end_exclusive": window_end,
            "age": age_on(birthday, prediction_day),
            "recorded_sex": patient["GENDER"].strip(),
            "routine_visits_365d": sum(kind in ROUTINE_CLASSES for kind in history_classes),
            "emergency_visits_365d": history_classes.count("emergency"),
            "systolic_bp": latest_bp.get("systolic_bp"),
            "diastolic_bp": latest_bp.get("diastolic_bp"),
            "town": patient["CITY"].strip(),
            OUTCOME: int(outcome),
        })
    return sorted(cohort, key=lambda row: row["patient_id"])


def assign_split(cohort):
    rng = random.Random(SEED)
    for label in (0, 1):
        group = [row for row in cohort if row[OUTCOME] == label]
        rng.shuffle(group)
        held_out_count = round(len(group) * 0.2)
        for index, row in enumerate(group):
            row["split"] = "held_out" if index < held_out_count else "development"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("labs/lab01/data"))
    parser.add_argument("--output", type=Path, default=Path("cohort.csv"))
    args = parser.parse_args()
    cohort = build_cohort(args.data_dir)
    if not cohort:
        parser.error("No eligible patients found in the supplied cohort.")
    assign_split(cohort)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(cohort)
    for name, rows in (
        ("total", cohort),
        ("development", [row for row in cohort if row["split"] == "development"]),
        ("held_out", [row for row in cohort if row["split"] == "held_out"]),
    ):
        positives = sum(row[OUTCOME] for row in rows)
        print(f"{name}: {len(rows)} patients, {positives} positive, {len(rows) - positives} negative")
    for field in (*PREDICTORS, "town"):
        missing = sum(row[field] is None or row[field] == "" for row in cohort)
        print(f"{field}: {missing} missing")


if __name__ == "__main__":
    main()
