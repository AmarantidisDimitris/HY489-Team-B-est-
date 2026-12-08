# HY-489 – Project 4: A Clinical Risk Model and its Technical File

Team B – Track 4

## Prediction question

Among all eligible patients, who will have an emergency encounter in the next twelve months? A primary care nurse would use the risk score to prioritise patient reviews within the available clinic capacity. This is a coursework simulation using only synthetic data, not a clinically validated tool.

## Requirements and inputs

- Python 3 (WP1 uses only the standard library).
- A clone of the [HY-489 course repository](https://github.com/kon0925/hy489).
- The synthetic Lab 1 files `patients.csv`, `encounters.csv` and `observations.csv` in `labs/lab01/data/` of the course repository. No real patient records are required.
- The frozen `data/cohort.csv` supplied with this project; do not overwrite it or change the split.

## Repository layout

```text
README.md, REPORT.md, PLAN.md, CONTRIBUTIONS.md  # shared documents
requirements.txt  # WP2 dependencies (from Member B; add at repository root)
src/wp1/       # dataset construction and verification (Member A)
src/wp2/       # training and evaluation (Member B)
src/wp3/       # deployment and monitoring (Member C, planned)
data/cohort.csv  # frozen synthetic patient-level dataset, shared input
outputs/wp1/   # generated WP1 results
outputs/wp2/   # generated WP2 results
outputs/wp3/   # generated WP3 results (planned)
slides.pdf     # final shared presentation (planned)
```

Members B and C should use `data/cohort.csv` as the canonical input, preserving the existing split. Keep each work package's code and outputs in its own directory, and document its actual commands. The root documents remain shared. The remaining WP3 directories may contain `.gitkeep` until code and results are added.

## WP1 – Reproduce the dataset and results

For the current local layout, place this project in `team_project/` inside the course repository. Run the following commands from the course repository root (Windows CMD):

```cmd
python team_project\src\wp1\dataset.py --data-dir labs\lab01\data --output team_project\data\cohort_check.csv
fc /b team_project\data\cohort.csv team_project\data\cohort_check.csv
python team_project\src\wp1\check_leakage.py
python team_project\src\wp1\generate_wp1_outputs.py --data-dir labs\lab01\data
```

The first two commands independently regenerate and compare the cohort. The temporary `data/cohort_check.csv` can be removed after comparison. The last command also runs the leakage tests and checks byte-for-byte reproduction against the frozen cohort, so it is sufficient on its own to generate and verify all WP1 outputs.

For a separate project repository, run from its root and replace `PATH_TO_COURSE` below with the path to the course clone:

```cmd
python src\wp1\generate_wp1_outputs.py --data-dir "PATH_TO_COURSE\labs\lab01\data"
```

Expected results: 1,157 unique patients, 37 positive outcomes, 926 development patients (30 positive), 231 held-out patients (7 positive), no missing predictor values, both leakage tests passing and an identical regenerated cohort. The split uses seed 489. The small number of positive outcomes limits performance estimates.

## WP1 generated outputs

All files are produced in `outputs/wp1/` by `src/wp1/generate_wp1_outputs.py`:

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

## WP2 – Model development and evaluation

### Environment and dependencies

- Python 3.14.3 (Member B’s reported environment; dependency compatibility with other versions has not been verified).
- Dependencies listed in `requirements.txt`

From the `team_project` directory, create and activate a virtual environment using PowerShell:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Reproduce WP2 results

Run from the `team_project` directory after checking and, if necessary, updating the scripts’ internal paths to use `data/cohort.csv`, `outputs/wp2/` and the course Lab 1 data location. The commands below reflect the new folder layout; execution in that layout has not yet been verified. Do not overwrite the frozen cohort.

```powershell
python src/wp2/check_dataset.py
python src/wp2/train.py
python src/wp2/evaluate.py
python src/wp2/check_missing.py
python src/wp2/catalogue_wp2.py
```

The frozen `data/cohort.csv` and its original patient-level split are preserved.

### WP2 scripts

| File | Description |
| --- | --- |
| `src/wp2/check_dataset.py` | Dataset and partition verification |
| `src/wp2/train.py` | Logistic regression and random forest training |
| `src/wp2/evaluate.py` | Discrimination, calibration, threshold selection and subgroup evaluation |
| `src/wp2/check_missing.py` | Missing-input handling tests |
| `src/wp2/catalogue_wp2.py` | Article 77 description and Article 78 quality assessment |

### WP2 generated outputs

The WP2 files belong in `outputs/wp2/`. The filenames below are as reported by Member B.

| File | Description |
| --- | --- |
| `logistic_regression.joblib` | Trained logistic regression pipeline |
| `random_forest.joblib` | Trained random forest pipeline |
| `development_predictions.csv` | Out-of-fold development predictions |
| `development_metrics.csv` | Development model performance |
| `held_out_predictions.csv` | Held-out model predictions |
| `evaluation_metrics.csv` | Discrimination and calibration metrics |
| `threshold_metrics.csv` | Capacity-based thresholds and referral results |
| `subgroup_metrics.csv` | Performance by age, sex and town |
| `roc_curve.png` | ROC curves |
| `calibration_plot.png` | Calibration curves |
| `article77_description.json` | Machine-readable dataset description |
| `article78_quality_checks.csv` | Individual data quality checks |
| `article78_quality_label.csv` | Data quality dimension scores |
| `article78_subgroup_coverage.csv` | Subgroup coverage and positive case counts |

### Expected results

- Logistic regression held-out ROC-AUC: 0.7290.
- Random forest held-out ROC-AUC: 0.7127.
- Missing-input tests: 16/16 passed.
- Four measured data quality dimensions: grade A.
- Overall data quality grade: N/A because currency cannot be directly assessed from the derived cohort.

### Recommended model for WP3

Logistic regression is recommended based on development-set performance and model simplicity.

- Model: `outputs/wp2/logistic_regression.joblib`
- Threshold: `0.0054894469762610445`
- Assumed capacity: one patient review per calendar week
- Random seed: 489

The trained pipeline includes preprocessing for the six predictors: age, recorded sex, routine visits, emergency visits, systolic blood pressure and diastolic blood pressure.

Missing or invalid mandatory predictors must be rejected before calling the model. Missing blood pressure values are handled through median imputation, while missing recorded sex is assigned to the Unknown category. Town is used only for subgroup evaluation.

The weekly ranking used in WP2 is retrospective and does not establish prospective deployment performance.

### R2 – Regulatory documentation

Sections 8.1–8.3 of `REPORT.md` contain the Article 77 dataset description, Article 78 data quality and utility label and Article 53 hypothetical permit paragraph, following the Week 11 teaching methodology.

## WP3 – Deployment simulation and monitoring

<!-- Member C: add simulation commands, dependencies, expected results and generated outputs. -->

## Final submission check

From the course repository root, for the current layout:

```cmd
python project\check_project.py team_project
```

The final group repository must contain the original submitted `PLAN.md`, the completed template-based `REPORT.md`, this README extended with WP2/WP3, the signed `CONTRIBUTIONS.md`, `slides.pdf`, code, generated `outputs/` and git history. The checker verifies structure and dates, not scientific correctness. The group must preserve the original plan and its real commit history.
