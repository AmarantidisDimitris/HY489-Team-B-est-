"""Generate reproducible WP1 tables and checks from the frozen synthetic cohort."""
import argparse
import csv
import io
import math
import shutil
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset import PREDICTORS, OUTPUT_FIELDS, OUTCOME, SEED, build_cohort, assign_split
from check_leakage import run as leakage_test

NUMERIC = set(PREDICTORS) - {'recorded_sex'}


def write_csv(path, fields, records):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(records)


def missing(row, field):
    value = row[field].strip()
    return not value or (field in NUMERIC and not math.isfinite(float(value)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument('--cohort', type=Path, default=root / 'cohort.csv')
    parser.add_argument('--output-dir', type=Path, default=root / 'outputs')
    parser.add_argument('--data-dir', type=Path, help='Original Lab 1 data, for byte-for-byte regeneration check')
    args = parser.parse_args()
    with args.cohort.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields != list(OUTPUT_FIELDS):
            raise ValueError('Unexpected cohort schema')
        rows = list(reader)
    if not rows or any(r['split'] not in {'development', 'held_out'} or r[OUTCOME] not in {'0', '1'} for r in rows):
        raise ValueError('Empty cohort or invalid split/outcome values')
    ids = {r['patient_id'] for r in rows}
    if len(ids) != len(rows) or '' in ids:
        raise ValueError('Missing or duplicate patient IDs')
    dev = [r for r in rows if r['split'] == 'development']
    test = [r for r in rows if r['split'] == 'held_out']
    if not dev or not test:
        raise ValueError('Missing development or held-out partition')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, group in [('development', dev), ('held_out', test), ('total', rows)]:
        positive = sum(int(r[OUTCOME]) for r in group)
        summary.append([name, len(group), positive, len(group)-positive, round(100*positive/len(group), 2)])
    write_csv(out / 'wp1_cohort_summary.csv', ['split', 'patients', 'positive', 'negative', 'positive_pct'], summary)
    write_csv(out / 'wp1_missingness.csv', ['feature', 'missing_all', 'missing_pct', 'development_missing', 'held_out_missing'], [
        [f, sum(missing(r, f) for r in rows), round(100*sum(missing(r, f) for r in rows)/len(rows), 2),
         sum(missing(r, f) for r in dev), sum(missing(r, f) for r in test)] for f in (*PREDICTORS, 'town')])
    total_values = len(rows)*len(PREDICTORS)
    missing_values = sum(missing(r, f) for r in rows for f in PREDICTORS)
    write_csv(out / 'wp1_quality_checks.csv', ['metric', 'value'], [
        ('rows', len(rows)), ('columns', len(fields)), ('unique_patient_ids', len(ids)),
        ('duplicate_patient_rows', len(rows)-len(ids)), ('predictors', len(PREDICTORS)),
        ('predictor_values', total_values), ('present_predictor_values', total_values-missing_values),
        ('missing_predictor_values', missing_values), ('split_seed_in_dataset_code', SEED),
        ('development_held_out_id_overlap', len({r['patient_id'] for r in dev} & {r['patient_id'] for r in test})),
        ('zero_routine_visits', sum(not missing(r, 'routine_visits_365d') and float(r['routine_visits_365d']) == 0 for r in rows)),
        ('zero_emergency_visits', sum(not missing(r, 'emergency_visits_365d') and float(r['emergency_visits_365d']) == 0 for r in rows)),
    ])
    disclosure = []
    for town in sorted({r['town'] for r in test}):
        group = [r for r in test if r['town'] == town]
        pos = sum(int(r[OUTCOME]) for r in group)
        disclosure.append([town, len(group), pos, len(group)-pos, 5,
                           'suppress' if 0 < pos < 5 else 'review_zero' if pos == 0 else 'review',
                           'withhold town outcome counts and rates'])
    write_csv(out / 'wp1_disclosure_check.csv', ['town', 'patients', 'positive', 'negative', 'proposed_threshold', 'initial_positive_cell_check', 'proposed_real_data_release'], disclosure)
    # These are design documentation, not measured results.
    write_csv(out / 'wp1_feature_table.csv', ['feature', 'source', 'computation', 'availability_relative_to_T'], [
        ('age', 'patients.csv: BIRTHDATE', 'Age in completed years', 'At T'),
        ('recorded_sex', 'patients.csv: GENDER', 'Recorded category, whitespace stripped', 'Assumed known at T (static table)'),
        ('routine_visits_365d', 'encounters.csv: PATIENT, STOP, ENCOUNTERCLASS', 'Completed ambulatory/outpatient/wellness encounters in [T-365 days, T)', 'Before T'),
        ('emergency_visits_365d', 'encounters.csv: PATIENT, STOP, ENCOUNTERCLASS', 'Completed emergency encounters in [T-365 days, T)', 'Before T'),
        ('systolic_bp', 'observations.csv: PATIENT, ENCOUNTER, CODE, DATE, VALUE, UNITS; encounters.csv: Id, PATIENT, STOP', 'Latest eligible 8480-6 in mm[Hg] in [T-365 days, T)', 'Measurement and linked encounter completion before T'),
        ('diastolic_bp', 'observations.csv: PATIENT, ENCOUNTER, CODE, DATE, VALUE, UNITS; encounters.csv: Id, PATIENT, STOP', 'Latest eligible 8462-4 in mm[Hg] in [T-365 days, T)', 'Measurement and linked encounter completion before T'),
    ])
    write_csv(out / 'wp1_missingness_policy.csv', ['field', 'proposed_handling'], [
        ('age', 'No score until verified'), ('recorded_sex', 'Explicit Unknown category'),
        ('routine_visits_365d', 'Zero only when successful query finds no qualifying records; otherwise no score until verified'),
        ('emergency_visits_365d', 'Same rule as routine visits'),
        ('systolic_bp', 'Development-only median, fitted within training folds for CV'),
        ('diastolic_bp', 'Development-only median, fitted within training folds for CV'),
        ('town', 'Unknown for subgroup reporting; not a predictor'),
    ])
    write_csv(out / 'wp1_leakage_audit.csv', ['risk_or_excluded_information', 'control'], [
        ('Future encounters', 'Only completed encounters in [T-365 days, T) used in counts'),
        ('Future or unavailable BP measurements', 'Measurement in history window and linked encounter completed before T'),
        (OUTCOME, 'Label only'), ('patient_id', 'Identification and uniqueness checks only'),
        ('prediction_day, window_end_exclusive, split', 'Metadata only'), ('town', 'Subgroup only'),
        ('DEATHDATE', 'Eligibility and outcome only'), ('Diagnoses and medications', 'Not selected'),
        ('Patient overlap', 'One row per patient and no overlap across partitions'),
        ('Preprocessing and model selection', 'Development only; confirmation in WP2 pending'),
    ])
    log = io.StringIO()
    with redirect_stdout(log):
        leakage_test()
    (out / 'wp1_leakage_test.txt').write_text(log.getvalue(), encoding='utf-8')
    # Preserve the frozen input rather than rewriting the team's copy.
    snapshot = out / 'wp1_cohort.csv'
    if args.cohort.resolve() != snapshot.resolve():
        shutil.copyfile(args.cohort, snapshot)
    reproduction = 'NOT RUN: original Lab 1 files not supplied to this invocation.\n'
    if args.data_dir is not None:
        with TemporaryDirectory() as tmp:
            rebuilt = build_cohort(args.data_dir)
            assign_split(rebuilt)
            target = Path(tmp) / 'cohort_check.csv'
            with target.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
                writer.writeheader()
                writer.writerows(rebuilt)
            identical = target.read_bytes() == args.cohort.read_bytes()
            reproduction = ('PASS: regenerated cohort is byte-for-byte identical to the frozen cohort.\n' if identical
                            else 'FAIL: regenerated cohort differs from the frozen cohort.\n')
        (out / 'wp1_reproduction_check.txt').write_text(reproduction, encoding='utf-8')
        if not identical:
            raise SystemExit(reproduction.strip())
    else:
        (out / 'wp1_reproduction_check.txt').write_text(reproduction, encoding='utf-8')
    print(log.getvalue(), end='')
    print(reproduction, end='')
    for row in summary:
        print(f'{row[0]}: {row[1]} patients, {row[2]} positive, {row[3]} negative')
    print(f'Generated WP1 outputs in {out}')


if __name__ == '__main__':
    main()
