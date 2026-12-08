# HY-489 – Project 4: A Clinical Risk Model and its Technical File

Team B – Track 4

## Prediction question

Among all eligible patients, who will have an emergency encounter in the next twelve months? A primary care nurse would use the risk score to prioritise patient reviews within the available clinic capacity. This is a coursework simulation using only synthetic data, not a clinically validated tool.

## Requirements and inputs

- Python 3 (WP1 uses only the standard library).
- A clone of the [HY-489 course repository](https://github.com/kon0925/hy489).
- The synthetic Lab 1 files `patients.csv`, `encounters.csv` and `observations.csv` in `labs/lab01/data/` of the course repository. No real patient records are required.
- The frozen `cohort.csv` supplied with this project; do not overwrite it or change the split.

## WP1 – Reproduce the dataset and results

For the current local layout, place this project in `team_project/` inside the course repository. Run the following commands from the course repository root (Windows CMD):

```cmd
python team_project\dataset.py --data-dir labs\lab01\data --output team_project\cohort_check.csv
fc /b team_project\cohort.csv team_project\cohort_check.csv
python team_project\check_leakage.py
python team_project\generate_wp1_outputs.py --data-dir labs\lab01\data
```

The first two commands independently regenerate and compare the cohort. The temporary `cohort_check.csv` can be removed after comparison. The last command also runs the leakage tests and checks byte-for-byte reproduction against the frozen cohort, so it is sufficient on its own to generate and verify all WP1 outputs.

For a separate project repository, run from its root and replace `PATH_TO_COURSE` below with the path to the course clone (these commands assume the current flat code layout):

```cmd
python generate_wp1_outputs.py --data-dir "PATH_TO_COURSE\labs\lab01\data"
```

Expected results: 1,157 unique patients, 37 positive outcomes, 926 development patients (30 positive), 231 held-out patients (7 positive), no missing predictor values, both leakage tests passing and an identical regenerated cohort. The split uses seed 489. The small number of positive outcomes limits performance estimates.

## WP1 generated outputs

All files are produced in `outputs/` by `generate_wp1_outputs.py`:

| File | Description |
| --- | --- |
| `wp1_cohort.csv` | Copy of the frozen synthetic cohort |
| `wp1_cohort_summary.csv` | Population, split, and outcome counts |
| `wp1_quality_checks.csv` | Uniqueness, completeness, overlap and visit-count checks |
| `wp1_missingness.csv` | Missingness by feature and partition |
| `wp1_feature_table.csv` | Feature definitions and availability |
| `wp1_missingness_policy.csv` | Proposed missing-data policy |
| `wp1_leakage_audit.csv` | Leakage controls and excluded fields |
| `wp1_leakage_test.txt` | Synthetic boundary-test results |
| `wp1_disclosure_check.csv` | Synthetic held-out subgroup disclosure check |
| `wp1_reproduction_check.txt` | Byte-for-byte reproduction result |

## WP2 and WP3 – To be completed by the team

Add the actual model-training, evaluation, monitoring and technical-file commands, required dependencies and generated output filenames when those work packages are merged. Update the paths if code is moved into `src/` or notebooks. Do not treat this WP1-only README as the final full-team reproduction guide.

## Final submission check

From the course repository root, for the current layout:

```cmd
python project\check_project.py team_project
```

The final group repository must contain the original submitted `PLAN.md`, the completed template-based `REPORT.md`, this README extended with WP2/WP3, the signed `CONTRIBUTIONS.md`, `slides.pdf`, code, generated `outputs/` and git history. The checker verifies structure and dates, not scientific correctness. The group must preserve the original plan and its real commit history.
