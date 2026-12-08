"""Synthetic boundary tests for dataset.py; run next to dataset.py."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset import build_cohort, PREDICTORS


def write_csv(directory, name, fields, rows):
    with (directory / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def run():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_csv(root, 'patients.csv', ['Id', 'BIRTHDATE', 'DEATHDATE', 'GENDER', 'CITY'], [
            ['p1', '1980-01-01', '', 'F', 'Town'],
        ])
        write_csv(root, 'encounters.csv', ['Id', 'PATIENT', 'START', 'STOP', 'ENCOUNTERCLASS'], [
            ['index', 'p1', '2020-05-10', '2020-05-10', 'wellness'],
            ['future', 'p1', '2020-05-11', '2020-05-11', 'emergency'],
            ['open', 'p1', '2020-05-10', '2020-05-12', 'outpatient'],
            ['end', 'p1', '2021-05-11', '2021-05-11', 'emergency'],
        ])
        obs_fields = ['PATIENT', 'ENCOUNTER', 'CODE', 'DATE', 'VALUE', 'UNITS']
        write_csv(root, 'observations.csv', obs_fields, [
            ['p1', 'index', '8480-6', '2020-05-10T09:00:00Z', '120', 'mm[Hg]'],
            ['p1', 'index', '8462-4', '2020-05-10T09:00:00Z', '80', 'mm[Hg]'],
            ['p1', 'future', '8480-6', '2020-05-11T09:00:00Z', '190', 'mm[Hg]'],
            ['p1', 'open', '8462-4', '2020-05-10T10:00:00Z', '110', 'mm[Hg]'],
        ])
        row, = build_cohort(root)
        assert row['prediction_day'].isoformat() == '2020-05-11'
        assert row['routine_visits_365d'] == 1, row
        assert row['emergency_visits_365d'] == 0, row
        assert row['systolic_bp'] == 120, row
        assert row['diastolic_bp'] == 80, row
        assert row['emergency_visit_within_12m'] == 1, row
        print('PASS: future visits and measurements excluded; unfinished encounter excluded; event on T included in label.')
        # Remove the qualifying emergency; keep an event exactly at the exclusive end.
        write_csv(root, 'encounters.csv', ['Id', 'PATIENT', 'START', 'STOP', 'ENCOUNTERCLASS'], [
            ['index', 'p1', '2020-05-10', '2020-05-10', 'wellness'],
            ['open', 'p1', '2020-05-10', '2020-05-12', 'outpatient'],
            ['end', 'p1', '2021-05-11', '2021-05-11', 'emergency'],
        ])
        after, = build_cohort(root)
        assert after['emergency_visit_within_12m'] == 0, after
        assert all(row[p] == after[p] for p in PREDICTORS)
        print('PASS: event at exclusive end excluded; changing future outcome does not change predictors.')


if __name__ == '__main__':
    run()
