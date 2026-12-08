# HY-489 – Project 4: A Clinical Risk Model and its Technical File

**Track:** 4 · **Group:** Team B (names and AM numbers to be added) · **Date:** to be confirmed

<!-- Working group report: WP1, WP2, R1, R2 and R4 incorporated; WP3, R3 and final verification remain pending. -->

## 0. Summary

We aim to predict whether a patient will have an emergency encounter in the next twelve months, to help a primary care nurse prioritise reviews within the clinic's weekly capacity. Using synthetic Lab 1 data, we constructed a patient-level dataset with six predictors, a fixed patient split and checks for missingness and temporal leakage.

The cohort contains 1,157 patients and 37 positive outcomes. Two models, logistic regression and random forest, were trained and evaluated using discrimination, calibration, capacity-based thresholds and subgroup analysis.

Logistic regression was selected as the recommended model for the deployment simulation based on its development-set performance and simpler structure. It achieved a held-out ROC-AUC of 0.7290, compared with 0.7127 for random forest. Under the assumed capacity of one patient review per calendar week, logistic regression detected all seven held-out positive cases, although its precision was only 3.89%.

Both models showed poor discrimination among patients aged 65+ and patients in Chania. The limited number of positive outcomes, wide confidence intervals and high number of false positives prevent reliable conclusions about clinical effectiveness and subgroup fairness.

The current model remains a research prototype based on synthetic data and requires further validation before any real clinical application.

<!-- Member C: add the main deployment and monitoring findings to the summary. -->

# Part I: the technical work

## 1. The question

Among all eligible patients, who will have an emergency encounter in the next twelve months? A primary care nurse would use the risk score to prioritise reviews within the clinic's weekly capacity. The question is unchanged from the plan.

The eligible population includes patients of any age with a documented date of birth and at least one encounter completed on or after 1 January 2000 and their date of birth. The prediction is made at the beginning of the day following the patient's first eligible completed encounter, regardless of encounter type, provided that the patient is alive and the dataset covers the following twelve months. The outcome is defined as at least one encounter coded as emergency starting on or after the prediction date and before the corresponding calendar date of the following year. For predictions made on 29 February, the exclusive end date is 28 February of the following year. Encounters are counted up to and including the recorded date of death. Patients with no qualifying emergency encounter, including those who die without one, are assigned a negative outcome.

## 2. The data

The cohort is constructed from the synthetic Lab 1 files `patients.csv`, `encounters.csv` and `observations.csv`. The files `conditions.csv` and `medications.csv` are not used; names, national identifiers and addresses are excluded from the generated cohort.

**Feature table.** The accompanying design table is generated in `outputs/wp1/wp1_feature_table.csv`.

Let T be the patient's prediction day. The historical window includes the 365 calendar days before T, from T minus 365 days (inclusive) to T (exclusive). The model uses only the six predictors listed below.

| Feature | Source | Computation | Availability relative to T |
| --- | --- | --- | --- |
| `age` | `patients.csv` (`BIRTHDATE`) | Age in completed years on T, accounting for whether the birthday has passed. | At T, calculated from the recorded birth date. |
| `recorded_sex` | `patients.csv` (`GENDER`) | Recorded category, with surrounding whitespace removed. | Assumed known at T; the source does not provide a history of changes. |
| `routine_visits_365d` | `encounters.csv` (`PATIENT`, `STOP`, `ENCOUNTERCLASS`) | Count of encounters classified as `ambulatory`, `outpatient` or `wellness` whose completion date falls within the historical window. | Before T, once the encounters have been completed. |
| `emergency_visits_365d` | `encounters.csv` (`PATIENT`, `STOP`, `ENCOUNTERCLASS`) | Count of encounters classified as `emergency` whose completion date falls within the historical window. | Before T, once the encounters have been completed. |
| `systolic_bp` | `observations.csv` (`PATIENT`, `ENCOUNTER`, `CODE`, `DATE`, `VALUE`, `UNITS`) and `encounters.csv` (`Id`, `PATIENT`, `STOP`) | Most recent eligible systolic blood pressure observation (code `8480-6`), measured within the historical window in mmHg. | Before T; both the measurement date and linked encounter completion date must precede T. |
| `diastolic_bp` | `observations.csv` (same fields as above) and `encounters.csv` (same fields as above) | Most recent eligible diastolic blood pressure observation (code `8462-4`), measured within the historical window in mmHg. | Before T; both the measurement date and linked encounter completion date must precede T. |

For blood pressure observations, the linked encounter must belong to the same patient, the recorded unit must be `mm[Hg]`, and the numeric value must be finite. The availability date is the later of the measurement date and encounter completion date. The most recent eligible observation is selected independently for each blood pressure feature; the two values need not originate from the same encounter. These checks do not establish clinical plausibility or actual recording timestamps beyond the source fields.

The `town` field is obtained from `patients.csv` (`CITY`) and is retained for subgroup evaluation only. Its availability at T is assumed because the source is a static patient table. The other non-predictor columns (`patient_id`, `prediction_day`, `window_end_exclusive`, `emergency_visit_within_12m` and `split`) are retained for identification, timing, outcome definition and partitioning, not as model inputs.

## 3. Method

The dataset was generated using `src/wp1/dataset.py` from three Lab 1 files: `patients.csv`, `encounters.csv` and `observations.csv`. The script applies the eligibility criteria in Section 1 and creates one row per patient at their prediction date, containing six predictors, the binary outcome and metadata for identification, follow-up, subgroup analysis and dataset partitioning.

The patient-level split is stratified by outcome using seed 489 and is fixed before modelling.

**Leakage audit.** See `outputs/wp1/wp1_leakage_audit.csv` for the audit table and `outputs/wp1/wp1_leakage_test.txt` for the executed boundary tests.

The feature extraction code was reviewed against the prediction day T. Only the six predictors in Section 2 are intended as model inputs. The outcome is computed separately using future emergency encounters; those encounters are not used to calculate historical visit counts or blood pressure features.

| Leakage risk or excluded information | Control or reason for exclusion |
| --- | --- |
| Encounters completed on or after T | Excluded from historical visit counts. Only completion dates in [T - 365 days, T) are accepted. |
| Future blood pressure observations or observations linked to encounters not completed before T | Excluded. Both the measurement date and linked encounter completion date must precede T; the measurement must also fall within the historical window. |
| `emergency_visit_within_12m` | Used only as the outcome label, never as a predictor. |
| `patient_id` | Identifier retained for patient-level checks, not a predictor. |
| `prediction_day`, `window_end_exclusive`, `split` | Timing, follow-up and partition metadata retained for their respective purposes, not predictors. |
| `town` | Retained for subgroup analysis only, as specified in the plan. |
| `DEATHDATE` | Used only for eligibility and outcome definition, not as a predictor. |
| Other diagnoses and medications | Not selected for this model; not assumed to be inherently leaky. |
| Patient overlap | One row per patient and one fixed partition. The supplied cohort contains 1,157 rows and 1,157 unique patient IDs. |
| Preprocessing and model selection | All fitted preprocessing, model selection and threshold tuning must use development data only, with preprocessing fitted within training folds when cross-validation is used. Held-out data are reserved for final evaluation. This must be confirmed in WP2. |

A synthetic boundary test (`src/wp1/check_leakage.py`) was run against `src/wp1/dataset.py`. Both test scenarios passed: encounters and measurements on the prediction day and measurements linked to unfinished encounters were excluded from predictors; an emergency encounter starting on T was included in the outcome; an encounter starting exactly at the exclusive follow-up end was excluded. Removing the qualifying future emergency changed the label from 1 to 0 without changing any of the six predictors. These targeted tests complement the byte-for-byte reproduction check in Section 4, but are not an exhaustive audit of the source records.

**Missing value handling.** The proposed policy is also recorded in `outputs/wp1/wp1_missingness_policy.csv`.

The following handling policy is proposed for future inputs and must be implemented consistently in WP2 preprocessing and WP3 simulation where applicable:

| Feature | Handling of missing values |
| --- | --- |
| `age` | If the birth date is missing or age cannot be validly calculated at prediction, the patient is not eligible for a score; request verification. |
| `recorded_sex` | Map missing values to an explicit `Unknown` category; configure the categorical encoder to support it. |
| `routine_visits_365d` | Use zero only if the historical query succeeds and finds no qualifying recorded encounters. If the count is unavailable because of a data retrieval failure, do not produce a score until the data are verified. |
| `emergency_visits_365d` | Apply the same rule as for routine visits. |
| `systolic_bp` | Impute a missing value with the median systolic pressure fitted on development data only. |
| `diastolic_bp` | Impute a missing value with the median diastolic pressure fitted on development data only. |
| `town` | Use `Unknown` for subgroup reporting; this variable is not a predictor. |

Imputation and categorical preprocessing must be fitted using development data only (within each training fold during cross-validation), then applied unchanged to held-out patients. Imputed blood pressure values are model inputs, not clinical measurements, and must not be presented as observed values. Missingness rates should also be monitored during simulated deployment. The handling policy is a proposed design for the synthetic-data project; it has not been validated on patients with missing predictors, because none are present in this cohort. No changes were made to `src/wp1/dataset.py`, `data/cohort.csv` or the frozen patient split.

### Model training and evaluation (WP2)

The fixed patient-level split established in WP1 was retained without modification. The development set contained 926 patients, including 30 positive cases, while the held-out set contained 231 patients, including seven positive cases. Patient uniqueness and the absence of overlap between the two partitions were verified before modelling.

Two models were implemented using scikit-learn:

- **Logistic regression:** the baseline model, with L2 regularisation and a maximum of 1,000 iterations.
- **Random forest:** a more flexible model with 200 trees and a minimum of five samples per leaf.

Both models used only the six predictors defined in Section 2. Town was excluded from training and retained exclusively for subgroup evaluation.

Numerical predictors were standardised, and recorded sex was one-hot encoded using the categories F, M and Unknown. Missing blood pressure values were handled through median imputation. Missing mandatory predictors, including age and historical visit counts, were rejected by validation checks before scoring. Missing town values were assigned to an Unknown subgroup for evaluation.

Preprocessing was included within each model pipeline to prevent information leakage. Five-fold stratified cross-validation with random seed 489 was performed exclusively on the development set to generate out-of-fold predictions. Preprocessing transformations were fitted independently within each training fold. Both final models were subsequently fitted on the complete development set.

Discrimination was assessed using ROC-AUC and percentile-based 95% bootstrap confidence intervals, with 2,000 resampling attempts at patient level. Resamples containing only one outcome class were excluded. Calibration was assessed using the Brier score, expected calibration error (ECE) with five equal-width probability bins, and a calibration plot using five quantile-based bins.

For capacity-based evaluation, a maximum of one patient review per calendar week was assumed. This capacity was selected for the synthetic simulation rather than obtained from an actual clinic. Candidate probability thresholds were evaluated using development-set out-of-fold predictions only. Within each week, eligible patients were ranked by predicted risk, and no more than one patient was selected. Threshold selection maximised the number of detected positive cases, with ties resolved by minimising referrals and then selecting the higher threshold.

The resulting fixed thresholds were applied to the held-out patients. Recall, precision, referral counts and confusion matrix components were recorded. This represents retrospective weekly prioritisation rather than prospective deployment.

Subgroup performance was evaluated across age bands (0–17, 18–39, 40–64 and 65+), recorded sex and town. ROC-AUC, calibration error, Brier score, recall, precision and specificity were calculated where defined. Groups with fewer than five positive cases were flagged as having limited statistical reliability.

The missing-value handling policy was tested using artificially modified patient records without changing the original cohort. Both models produced finite probabilities when optional predictors were missing and rejected missing mandatory predictors through an external validation function. All 16 test cases passed. These tests establish technical behaviour only and do not demonstrate predictive validity under missing-data conditions. The mandatory-input validation must also be applied during WP3 deployment.

The implementation is provided in `src/wp2/train.py` and `src/wp2/evaluate.py`, with additional verification scripts `src/wp2/check_dataset.py` and `src/wp2/check_missing.py`.


<!-- Member C: add simulation and monitoring method. -->


## 4. Results

The generated files `outputs/wp1/wp1_cohort_summary.csv`, `outputs/wp1/wp1_quality_checks.csv` and `outputs/wp1/wp1_cohort.csv` document the cohort statistics and frozen synthetic cohort. The resulting `data/cohort.csv` contains 1,157 rows and 12 columns, with 1,157 unique patient IDs and no duplicate patients.

| Dataset | Patients | Positive outcomes | Negative outcomes |
| --- | ---: | ---: | ---: |
| Development | 926 | 30 | 896 |
| Held-out | 231 | 7 | 224 |
| Total | 1,157 | 37 | 1,120 |

To check reproducibility, the dataset was regenerated from the original Lab 1 files and compared byte for byte with the existing `data/cohort.csv`. The comparison reported no differences, confirming that the existing dataset was reproduced without changing the agreed cohort or split.

From the root of the local course repository, the verification commands were:

```cmd
python team_project\src\wp1\dataset.py --data-dir labs\lab01\data --output team_project\data\cohort_check.csv
fc /b team_project\data\cohort.csv team_project\data\cohort_check.csv
```

**Missingness.** The generated table is `outputs/wp1/wp1_missingness.csv`.

Missingness was assessed in the generated patient-level `data/cohort.csv`, overall and separately for the fixed development and held-out partitions. Empty or whitespace-only values were counted as missing; numeric fields were also checked for non-finite values.

| Feature | Missing (all, n=1,157) | Missing (%) | Development missing (n=926) | Held-out missing (n=231) |
| --- | ---: | ---: | ---: | ---: |
| `age` | 0 | 0.0% | 0 | 0 |
| `recorded_sex` | 0 | 0.0% | 0 | 0 |
| `routine_visits_365d` | 0 | 0.0% | 0 | 0 |
| `emergency_visits_365d` | 0 | 0.0% | 0 | 0 |
| `systolic_bp` | 0 | 0.0% | 0 | 0 |
| `diastolic_bp` | 0 | 0.0% | 0 | 0 |
| `town` (subgroup only) | 0 | 0.0% | 0 | 0 |

All six predictors are complete (6,942 of 6,942 values present). No imputation or removal of rows due to missing predictors was needed for this cohort. Zero is a valid value for age in completed years and for visit counts, not a missing value. There are 282 patients with zero recorded routine visits and 1,040 with zero recorded emergency visits during the historical window. Completeness of the generated cohort does not establish completeness of the original source records. For example, patients without a documented birth date are excluded during cohort construction. A zero visit count means no qualifying encounter was recorded, not necessarily that no encounter occurred.

The WP1 tables and checks can be regenerated with the following command from the course repository root, using the existing team project layout:

```cmd
python team_project\src\wp1\generate_wp1_outputs.py --data-dir labs\lab01\data
```

This also records a fresh byte-for-byte regeneration check in `outputs/wp1/wp1_reproduction_check.txt`. The script preserves the original frozen cohort and writes only WP1-specific output files. Feature descriptions, the leakage audit table and the missingness policy are design documentation; the counts and boundary test results are computed by the script.

### Model evaluation results (WP2)

**Development-set performance.**

Five-fold stratified cross-validation was used to obtain out-of-fold predictions for the 926 development patients.

| Model | OOF ROC-AUC | Detected cases | Recall | Referrals |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.6692 | 24/30 | 80.00% | 541 |
| Random forest | 0.5444 | 21/30 | 70.00% | 561 |

Logistic regression achieved better development-set discrimination and detected more positive cases with fewer referrals. Based on these development results and its simpler structure, logistic regression is recommended as the main model for the deployment simulation in WP3.

The development ROC-AUC results are provided in `outputs/wp2/development_metrics.csv`.

**Held-out discrimination and calibration.**

Both models were evaluated on the fixed held-out set of 231 patients, including seven positive cases.

| Model | ROC-AUC | 95% bootstrap CI | Brier score | Calibration error |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.7290 | [0.4460, 0.9367] | 0.0287 | 0.0004 |
| Random forest | 0.7127 | [0.4151, 0.9239] | 0.0284 | 0.0025 |

Logistic regression achieved slightly better discrimination and a lower expected calibration error, whereas random forest achieved a marginally lower Brier score. Both confidence intervals were wide and included 0.5, reflecting substantial uncertainty. These results do not establish that either model is statistically superior.

The low calibration errors should be interpreted cautiously because the outcome is rare and the predicted probabilities are concentrated within a narrow range. A low aggregate calibration error does not guarantee reliable individual risk predictions.

![Figure 1. ROC curves on held-out patients](outputs/wp2/roc_curve.png)

Figure 1. ROC curves comparing logistic regression and random forest. The dashed diagonal represents random discrimination.

![Figure 2. Calibration curves on held-out patients](outputs/wp2/calibration_plot.png)

Figure 2. Calibration curves comparing mean predicted probabilities with observed event rates. The axes are restricted to the range 0–0.15 for readability. The dashed diagonal represents perfect calibration.

The numerical results are provided in `outputs/wp2/evaluation_metrics.csv`.

**Capacity-based decision threshold.**

The thresholds were selected exclusively from development-set out-of-fold predictions and subsequently applied to the held-out patients. The assumed clinic capacity was one patient review per calendar week.

| Metric | Logistic regression | Random forest |
| --- | ---: | ---: |
| Decision threshold | 0.005489 | 0.002561 |
| Held-out patients | 231 | 231 |
| Referrals | 180 | 186 |
| True positives | 7 | 6 |
| False positives | 173 | 180 |
| False negatives | 0 | 1 |
| True negatives | 51 | 44 |
| Recall | 100.00% | 85.71% |
| Precision | 3.89% | 3.23% |
| Active weeks | 190 | 190 |
| Mean referrals per active week | 0.9474 | 0.9789 |
| Maximum referrals per week | 1 | 1 |

Both models respected the assumed weekly capacity. Logistic regression detected all seven positive cases, whereas random forest missed one. Logistic regression also generated fewer false positives and required fewer referrals.

However, both models had very low precision. Most referred patients did not experience the defined outcome. Logistic regression referred 180 of the 231 held-out patients, indicating limited selectivity despite its high recall. The apparent 100% recall is based on only seven positive cases and should not be interpreted as evidence that the model will detect every future case.

The complete threshold evaluation results, including the full-precision thresholds, are provided in `outputs/wp2/threshold_metrics.csv`.

**Subgroup evaluation.**

Subgroup analysis was conducted across age band, recorded sex and town using the held-out patients.

| Age band | Patients | Positive cases | Logistic AUC | RF AUC | Logistic recall | RF recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–17 | 86 | 4 | 0.7866 | 0.7561 | 100% | 100% |
| 18–39 | 61 | 1 | 0.9833 | 0.9833 | 100% | 100% |
| 40–64 | 60 | 1 | 0.9492 | 0.7797 | 100% | 100% |
| 65+ | 24 | 1 | 0.3913 | 0.0000 | 100% | 0% |

| Recorded sex | Patients | Positive cases | Logistic AUC | RF AUC | Logistic recall | RF recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F | 115 | 3 | 0.9167 | 0.8899 | 100% | 100% |
| M | 116 | 4 | 0.6116 | 0.6016 | 100% | 75% |

| Town | Patients | Positive cases | Logistic AUC | RF AUC | Logistic recall | RF recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agios Nikolaos | 36 | 0 | N/A | N/A | N/A | N/A |
| Chania | 52 | 2 | 0.4200 | 0.4250 | 100% | 50% |
| Heraklion | 40 | 0 | N/A | N/A | N/A | N/A |
| Ierapetra | 25 | 1 | 0.8750 | 0.7917 | 100% | 100% |
| Rethymno | 42 | 2 | 0.8125 | 0.7625 | 100% | 100% |
| Sitia | 36 | 2 | 0.9559 | 0.8971 | 100% | 100% |

Both models showed poor discrimination in the 65+ age group and in Chania, with ROC-AUC values below 0.5. Random forest missed one positive patient belonging to the 65+, male and Chania subgroups. These three observations therefore represent the same missed case rather than three independent failures.

Both models showed higher discrimination among female patients than male patients. However, the small number of positive outcomes prevents reliable conclusions about systematic differences or fairness.

ROC-AUC and recall were undefined for Agios Nikolaos and Heraklion because neither subgroup contained positive cases. All remaining subgroups contained fewer than five positive cases, making their estimates highly uncertain.

The complete subgroup results, including calibration error, Brier score, precision, specificity and confusion matrix counts, are provided in `outputs/wp2/subgroup_metrics.csv`.

**Missing-value verification.**

Both models passed all eight artificial missing-value test cases, giving 16 successful tests in total. Missing blood pressure and recorded sex values were handled by the preprocessing pipelines, while missing mandatory predictors were rejected through the external validation function. No changes were made to the original cohort.

**Reproducible outputs.**

WP2 generated the following files:

- `outputs/wp2/development_metrics.csv`
- `outputs/wp2/development_predictions.csv`
- `outputs/wp2/held_out_predictions.csv`
- `outputs/wp2/evaluation_metrics.csv`
- `outputs/wp2/threshold_metrics.csv`
- `outputs/wp2/subgroup_metrics.csv`
- `outputs/wp2/roc_curve.png`
- `outputs/wp2/calibration_plot.png`
- `outputs/wp2/logistic_regression.joblib`
- `outputs/wp2/random_forest.joblib`

The intended reproduction commands from the team project directory are listed below. The scripts’ internal paths and execution in the reorganised repository must be verified before final submission:

```bash
python src/wp2/check_dataset.py
python src/wp2/train.py
python src/wp2/evaluate.py
python src/wp2/check_missing.py
```

<!-- Member C: add deployment and monitoring results. -->

## 5. What did not work

Only 37 patients (3.2%) have a positive outcome, below the suggested target of 100 cases. This class imbalance and the small number of positive outcomes, especially in the held-out set, limit the reliability of performance and subgroup estimates.

The static `GENDER` and `CITY` fields have no historical version information, so their availability at T is assumed. Completion and measurement dates are proxies for data availability; actual recording delays are not observable. The cohort uses retrospective extract coverage and recorded death dates to establish eligibility and outcomes. These future follow-up facts are not predictors, but the resulting cohort and outcome definition may differ from a prospective deployment population; in particular, death before an emergency is treated as a negative outcome. Finally, the random patient split prevents patient overlap but is not a temporal validation of future deployment performance. No changes were made to the original dataset or feature definitions during this audit.

### Model limitations and failures (WP2)

**Uncertainty in model performance.** Although logistic regression achieved a held-out ROC-AUC of 0.7290 and random forest achieved 0.7127, both 95% bootstrap confidence intervals were wide and included 0.5. Therefore, the available evidence is insufficient to establish reliable discrimination or statistically significant superiority of either model.

**Low precision and excessive referrals.** Both models respected the assumed weekly capacity, but generated a large number of false positives. Logistic regression referred 180 patients, of whom only seven experienced the outcome, while random forest referred 186 patients, of whom only six experienced the outcome. The resulting precision was 3.89% and 3.23%, respectively. This limits the practical usefulness of both models, despite their high recall.

**Subgroup failures.** Both models achieved ROC-AUC values below 0.5 for patients aged 65+ and patients in Chania. Random forest missed one positive case belonging to the 65+, male and Chania subgroups. Both models also showed lower discrimination among male patients than female patients.

**Unreliable subgroup estimates.** No positive cases were present in Heraklion or Agios Nikolaos in the held-out set, making ROC-AUC and recall impossible to calculate for these towns. All other subgroups contained fewer than five positive cases. Consequently, the observed differences cannot establish systematic bias or fairness.

**Calibration limitations.** Although the overall calibration errors were low, the rarity of the outcome and the concentration of predicted probabilities within a narrow range limit the informativeness of this metric. Reliable calibration cannot be established from only seven positive held-out cases.

**Operational assumptions.** The capacity of one patient review per calendar week was assumed rather than obtained from an actual clinic. Furthermore, the weekly ranking was retrospective and does not establish prospective deployment performance.

**Missing-data limitations.** All 16 artificial missing-value tests passed successfully. However, these tests verified only the technical behaviour of the preprocessing and validation mechanisms, not model accuracy when predictors are missing. The Unknown sex category was not represented in the original training cohort.

These limitations support further validation on a larger cohort with more positive outcomes before considering any real clinical application.

<!-- Member C: add the planted monitoring failure and deployment limitations from WP3. -->

## 6. If the data were real

The synthetic cohort cannot establish that the model is clinically useful or safe. Real deployment would require checking the completeness and availability of historical records, verifying measurements and demographic information at the prediction moment, validating the model on independent patients and time periods, and assessing calibration and subgroup performance with enough events. The effect of death before an emergency encounter and missing follow-up would also need clinical review. Any missing-input policy would need validation before use. The governance requirements for real data are described in Section 7.

### Model validation and clinical safeguards (WP2)

Before using the model with real patient data, several additional steps would be necessary:

- **External validation:** Evaluate the model on a larger, independent patient population with a sufficient number of positive outcomes.
- **Temporal validation:** Train the model on earlier patient records and evaluate it on later records to better represent prospective deployment.
- **Calibration assessment:** Verify whether predicted probabilities correspond to actual clinical risks and recalibrate the model if necessary.
- **Subgroup validation:** Investigate performance differences across age, sex and town, with particular attention to patients aged 65+ and patients in Chania.
- **Clinical capacity:** Establish the actual weekly review capacity of the clinic and select an appropriate decision threshold using validation data.
- **Missing-data validation:** Assess predictive performance when clinical measurements or demographic information are missing, rather than verifying only that the software produces a prediction.
- **Human oversight:** Ensure that the nurse reviews the model's recommendations and retains responsibility for patient prioritisation. The model should support clinical decisions rather than replace them.
- **Clinical utility:** Assess whether model-based prioritisation improves patient outcomes and resource allocation compared with existing clinical practice, particularly given the high number of false positive referrals.

The current synthetic-data results are insufficient to establish clinical safety, effectiveness or generalisability. The model should therefore remain a research prototype and should not be used for real clinical decisions without further validation.

<!-- Member C: add deployment-specific safeguards and monitoring requirements. -->

# Part II: the data and regulatory package

## 7. Governance

The coursework uses only synthetic Lab 1 data. The following arrangements describe what would be required for real patient data, not actual institutional approvals or controls implemented in this exercise.

### 7.1 The controller

For secondary use (model development and evaluation), the proposed controller is the University of Crete, which would determine the research purpose, hold the extract in an approved environment and answer to the regulator. Dimitris Amarantidis (Member A) is the proposed principal investigator (PI). For primary use (patient care), the controller would be the Primary Care Provider of Crete, a hypothetical public healthcare body responsible for clinical records, risk scores and clinical decisions. The nurse would use the scores to prioritise patient reviews.

### 7.2 The basis

The synthetic records do not represent identifiable people, so no GDPR lawful basis for patient personal data is required (Recital 26). For real secondary-use data, the proposed basis is GDPR Articles 6(1)(e) and 9(2)(j) (public-interest scientific research), Article 89(1), and Greek Law 4624/2019, Articles 5 and 30, subject to necessity and the balancing of research and individual interests. Article 89 safeguards include data minimisation, pseudonymisation with a separate linkage key, restricted access, encryption, reviewed logs, checked outputs and limited retention; anonymous data are preferred where sufficient. For primary use, assuming a legally established public care task, the proposed basis is Articles 6(1)(e), 9(2)(h) and 9(3) (healthcare and professional secrecy), and Greek Law 4624/2019, Articles 5, 22(1)(b) and 22(3). Identifiable records would remain in the clinical system, and the nurse would retain oversight. Article 89 concerns research, not routine care. The controllers would confirm these bases and assess privacy risks with their data protection officers before real-data processing.

### 7.3 The access route

No real patient-data access application, ethics approval or agreement was needed for the synthetic cohort. For secondary use, the PI would apply to the data holder's Data Access Committee (DAC), stating the question, public benefit, legal basis, ethics approval or exemption, population, dates, justified fields, researchers, environment, outputs, retention and conflicts of interest. After a feasibility check, the DAC, including clinical, statistical, privacy, custodian and public representatives, would assess the Five Safes (people, projects, settings, data, outputs). Proposed conditions are trained and authorised researchers, a signed agreement, a trusted research environment (TRE), pseudonymised data, no unauthorised linkage, transfer or record-level export, reviewed logs, independent output checks and deletion at closure. The secretary would record the dated decision, evidence, reasons, conditions, responsible people and any appeal or amendment in the access register. For primary use, the provider's clinical governance body would review validation, subgroup limitations, safety, the DPIA and human oversight before approving deployment. Access would be role-based and limited to authorised care staff, with reviewed logs and a documented authorisation. The synthetic results alone would not justify clinical deployment.

### 7.4 The data

We use three Lab 1 files: `patients.csv`, `encounters.csv` and `observations.csv`. The six predictors are age and recorded sex (demographic risk), routine and emergency visits in the previous 365 days (healthcare utilisation), and systolic and diastolic blood pressure (physiological information). Their predictive value is evaluated in WP2. Patient ID is retained for linkage and uniqueness; prediction and follow-up dates define the time windows; town supports subgroup analysis; the outcome is the training label; and split preserves the fixed partition. Birth and death dates are used only during cohort construction. Future encounters are used for outcome or coverage checks, not as predictors. Names, national IDs, addresses, unnecessary observations, diagnoses and medications are excluded from the research extract; `conditions.csv` and `medications.csv` are unused. No actual request was refused. For real research, the custodian would provide only necessary fields, replace IDs with project-specific pseudonyms and restrict exact dates to necessary processing. For primary use, the scoring component would receive the six predictors, while clinical staff would use the clinical ID to match the score to the patient. The outcome and split are not scoring inputs; later outcomes may support authorised monitoring. Clinical records would remain with the provider.

### 7.5 The outputs

For real secondary-use data, only independently checked aggregate counts, metrics, tables, plots and monitoring summaries would leave the TRE, not patient-level records, IDs, individual scores or unchecked model artefacts. The generated `outputs/wp1/wp1_disclosure_check.csv` records our test of a proposed minimum cell count of five on the synthetic held-out set: four of six town-specific positive-outcome cells contain 1–4 cases (Chania, Ierapetra, Rethymno and Sitia); the other two contain zero. For real data, we would withhold town-specific outcome counts, rates and complementary negative counts and release only the pooled totals (231 patients, 7 positive, 224 negative), subject to review. Where detailed tables are needed, complementary suppression prevents direct recovery by subtraction; zeros, totals, denominators, percentages, intervals and plots also need checking. A cumulative release register would record the date, version, population, filters, denominators, statistics, suppression decisions, checker and approval status to assess differencing risks. Our current synthetic inventory contains PLAN.md (1,157 patients; development 926/30 positive; held-out 231/7 positive), the WP1 feature and missingness summaries, and this disclosure check. The WP2 synthetic inventory now also includes the evaluation tables, individual synthetic predictions, figures, model artefacts and catalogue outputs listed in Sections 4 and 8. WP2 disclosure review, WP3 monitoring and slides remain pending. Patient-level predictions and model artefacts would require separate checks before any release involving real data. Detailed synthetic tables can remain in the coursework. For primary use, individual scores stay within the clinical system and are available only to authorised care staff; any external release requires separate authorisation and review. Five is a proposed threshold, not a guarantee of anonymity.

### 7.6 The end

For the synthetic exercise, we retain the code, cohort and results for reproducibility and remove unnecessary temporary files; no patient-data destruction certificate is needed. For real secondary-use data, access would expire on the agreed project end date, with extensions requiring written approval. The extract, derived patient-level data, individual predictions and temporary copies would be securely deleted or returned, and backups isolated until their agreed expiry. The PI would confirm that no unauthorised copies remain, the TRE administrator would verify deletion and revoke access, and the University of Crete would record closure and retention exceptions. Original clinical records and linkage keys remain with the data holder under its retention policy. Code, approved aggregate results, the report and governance registers may be retained; trained models require a separate disclosure and governance review. For primary use, retiring the model means disabling the scoring service, revoking unnecessary access and deleting redundant caches, not deleting medical records. Clinically relevant decisions, scores, monitoring and audit records follow the provider's retention obligations. Its clinical and information governance leads would confirm and document decommissioning.

## 8. Dataset description and quality label

### 8.1 Article 77 description

The following dataset description follows Article 77 of Regulation (EU) 2025/327 on the European Health Data Space (EHDS) and the catalogue structure presented in Week 11, slide 6.1 (p. 45). Numerical characteristics were computed from the frozen cohort using `src/wp2/catalogue_wp2.py`.

**Identification**

| Field | Description |
| --- | --- |
| Title | Emergency encounter risk prediction cohort |
| Identifier | HY489-2026-27-Track4-TeamB |
| Publisher of source data | Computer Science Department, University of Crete |
| Derived dataset | Team B, HY-489 Track 4 |
| Licence | Teaching use inside the course only |
| Format | CSV |

**Source**

| Field | Description |
| --- | --- |
| Origin | Synthea synthetic patient generator |
| Real persons | None |
| Collection method | Simulation, not clinical practice |
| Legal basis for original data collection | Not applicable to synthetic data |
| Source dataset | HY-489 Lab 1 teaching cohort |
| Source files used | `patients.csv`, `encounters.csv`, `observations.csv` |
| Processing | Patient-level feature extraction using `src/wp1/dataset.py` |

The original Lab 1 cohort contains 1,174 synthetic patients and 69,611 records across five CSV files. Its recorded clinical date coverage extends from 9 December 1931 to 25 September 2026. The derived project cohort uses three of these files and includes 1,157 eligible patients.

**Scope and main characteristics**

| Field | Value |
| --- | --- |
| Unique patients | 1,157 |
| Rows | 1,157 |
| Columns | 12 |
| Prediction date coverage | 4 January 2000 to 14 May 2025 |
| Latest exclusive follow-up end date | 14 May 2026 |
| Historical feature window | 365 days before prediction |
| Outcome window | Twelve months following prediction |
| Age at prediction | 0–90 years |
| Median age at prediction | 31 years |
| Recorded sex | 605 female, 552 male |
| Positive outcomes | 37 (3.20%) |
| Negative outcomes | 1,120 (96.80%) |
| Development set | 926 patients, 30 positive outcomes |
| Held-out set | 231 patients, 7 positive outcomes |
| Missing predictor values | 0 |
| Duplicate patients | 0 |

**Spatial coverage**

| Town | Patients |
| --- | ---: |
| Chania | 208 |
| Heraklion | 197 |
| Rethymno | 194 |
| Sitia | 193 |
| Agios Nikolaos | 190 |
| Ierapetra | 175 |
| Total | 1,157 |

**Nature of the data**

The derived cohort contains structured synthetic health data corresponding to the electronic health record category in Article 51(1)(a). It includes demographic information, historical healthcare utilisation and blood pressure measurements. The original source catalogue also identifies Article 51(1)(e), although claims and cost variables are not used in the derived model.

The six predictors are age, recorded sex, routine visits, emergency visits, systolic blood pressure and diastolic blood pressure. The binary outcome indicates whether a patient experiences an emergency encounter within the following twelve months.

Blood pressure observations are selected using LOINC codes `8480-6` and `8462-4`, with the UCUM unit `mm[Hg]`. The original observation file does not explicitly declare the coding system.

Direct identifiers, including names, addresses and national identification numbers, are excluded from the derived cohort. Synthetic patient identifiers are retained for linkage, uniqueness checks and partition verification.

**Conditions for availability**

The dataset is frozen for the current coursework and is available through the course repository and the team project. No actual EHDS data permit, secure processing environment, Article 71 opt-out mechanism or Article 62 fee is required for this synthetic educational exercise.

For an equivalent real health dataset, access would be subject to the applicable secondary-use authorisation procedure, data minimisation and secure processing requirements.

**Intended secondary use and limitations**

The dataset is intended for developing and evaluating a clinical risk prediction model that supports the prioritisation of patient reviews. Its main limitations are the low number of positive outcomes, thin subgroups, synthetic origin and absence of external or temporal validation.

The machine-readable description and computed cohort characteristics are provided in `outputs/wp2/article77_description.json` and the intended regeneration command, after verifying the reorganised script paths, is:

`python src/wp2/catalogue_wp2.py`

This is an illustrative Article 77 catalogue description for educational purposes, not an official EHDS catalogue registration.

### 8.2 Article 78 quality and utility label

The data quality and utility label follows Article 78 of Regulation (EU) 2025/327 and the methodology presented in Week 11, slides 6.2 and 6.3 (pp. 46–47).

Technical quality was assessed across five dimensions: completeness, correctness, concordance, plausibility and currency. Each dimension was scored using its worst individual check, with the mean score also reported.

The grading scale used in the Week 11 teaching material was retained:

| Grade | Score |
| --- | --- |
| A | 95–100% |
| B | 85–<95% |
| C | 70–<85% |
| D | 50–<70% |
| E | 0–<50% |

**Original Lab 1 data quality**

The original teaching dataset was evaluated using the Week 11 `catalogue.py` script without modification.

| Dimension | Worst score | Grade | Mean score | Mean grade |
| --- | ---: | --- | ---: | --- |
| Completeness | 65.42% | D | 94.65% | B |
| Correctness | 100.00% | A | 100.00% | A |
| Concordance | 25.22% | E | 75.44% | C |
| Plausibility | 99.96% | A | 100.00% | A |
| Currency | 21.25% | E | 54.50% | D |
| Overall label | 21.25% | E | 62.37% | D |

The original dataset received an overall grade of E because of its low currency score. Concordance was also poor, while completeness was limited by the absence of recorded prescriptions for some patients.

These results describe the original five-file teaching cohort rather than the derived training dataset. Some checks concern conditions and medications, which were not used in our model.

**Derived project cohort quality**

The `src/wp2/catalogue_wp2.py` script was developed to assess the quality of the 1,157-patient cohort using project-specific checks and the same grading methodology.

| Dimension | Checks performed | Worst score | Grade | Mean score |
| --- | --- | ---: | --- | ---: |
| Completeness | Availability of all six predictors | 100.00% | A | 100.00% |
| Correctness | Unique patient IDs, valid outcome, sex, partition and date values | 100.00% | A | 100.00% |
| Concordance | Consistent patient partition and follow-up window | 100.00% | A | 100.00% |
| Plausibility | Age, visit counts and physiological blood pressure ranges | 100.00% | A | 100.00% |
| Currency | Age of the latest measurement at prediction | N/A | N/A | N/A |

All 19 measurable checks passed. The worst score across the four measurable dimensions was 100%, corresponding to grade A for those dimensions.

However, a complete overall grade cannot be assigned because individual measurement timestamps are not retained in `data/cohort.csv`. Although WP1 restricts historical features to the 365-day window before prediction, the exact recency of each blood pressure measurement cannot be calculated from the derived file alone.

Systolic and diastolic blood pressure values were checked independently against the physiological ranges used in the Week 11 script. They were not compared as a paired measurement because the two values may originate from different encounters.

The original and derived datasets were assessed using different checks. Therefore, the higher scores in the derived cohort do not establish that all original data quality problems have been corrected. Passing structural and plausibility checks also does not establish clinical accuracy.

**Overall label: N/A. Grade A for the four measured dimensions only.**

**Coverage and subgroup utility**

The outcome is rare, with only 37 positive cases among 1,157 patients. The distribution of positive cases across development and held-out subgroups is shown below.

| Subgroup | Development patients | Development positives | Held-out patients | Held-out positives |
| --- | ---: | ---: | ---: | ---: |
| Age 0–17 | 360 | 22 | 86 | 4 |
| Age 18–39 | 194 | 4 | 61 | 1 |
| Age 40–64 | 266 | 2 | 60 | 1 |
| Age 65+ | 106 | 2 | 24 | 1 |
| Female | 490 | 17 | 115 | 3 |
| Male | 436 | 13 | 116 | 4 |
| Agios Nikolaos | 154 | 8 | 36 | 0 |
| Chania | 156 | 2 | 52 | 2 |
| Heraklion | 157 | 5 | 40 | 0 |
| Ierapetra | 150 | 4 | 25 | 1 |
| Rethymno | 152 | 5 | 42 | 2 |
| Sitia | 157 | 6 | 36 | 2 |

For this assessment, subgroups with fewer than five positive outcomes were flagged as thin. This is a project-specific warning criterion rather than a statutory threshold.

Five of the twelve development subgroups and all twelve held-out subgroups were classified as thin. In particular:

- The development age groups 18–39, 40–64 and 65+ have insufficient positive cases.
- Chania and Ierapetra have fewer than five positive development cases.
- Heraklion and Agios Nikolaos contain no positive held-out cases.
- Every held-out subgroup has fewer than five positive cases.

These limitations reduce the reliability of subgroup performance estimates and prevent robust conclusions about fairness or representativeness.

The population is synthetic, and no external population denominator was available to establish representativeness of the real population of Crete.

**Article 78(3) element groups**

| Element group | Available evidence | Limitations |
| --- | --- | --- |
| (a) Data documentation | Dataset description, feature definitions, source files, processing code and leakage audit | No independently maintained clinical data dictionary or institutional support documentation |
| (b) Technical quality | Completeness, uniqueness, validity, consistency and plausibility checks | Currency cannot be fully assessed from the derived file; clinical accuracy is not independently verified |
| (c) Quality management processes | Reproducible extraction, leakage audit, missingness checks and subgroup evaluation | No institutional quality management system or external audit was assessed |
| (d) Coverage and representativeness | Temporal coverage, population size, age, sex, town and outcome distributions | Synthetic population and insufficient subgroup events; no external population denominator |
| (e) Access, provision and timeliness | Availability through the course repository | No real health data access body, permit processing record or measured provision time |
| (f) Data modifications and enrichment | Linkage of three synthetic source files and reproducible feature extraction using `src/wp1/dataset.py` | No external dataset enrichment or independently verified source modification history |

**Fitness for the intended purpose**

The derived cohort is suitable for demonstrating patient-level model development, evaluation, threshold selection and subgroup analysis in an educational setting. Its structural quality supports reproducible experimentation.

However, the limited number of positive outcomes, thin subgroups, synthetic origin and incomplete assessment of currency make the dataset unsuitable as the sole evidence for real clinical deployment.

The numerical results and supporting checks are available in:

- `outputs/wp2/article78_quality_checks.csv`
- `outputs/wp2/article78_quality_label.csv`
- `outputs/wp2/article78_subgroup_coverage.csv`

These files can be regenerated using `python src/wp2/catalogue_wp2.py` after verifying the reorganised script paths.

### 8.3 The permit paragraph

The current project uses exclusively synthetic health data generated by Synthea for educational purposes. Therefore, no actual EHDS data permit is required.

If equivalent real patient data were used, the proposed secondary-use purpose would fall under Article 53(1)(f) of Regulation (EU) 2025/327, covering the development, training, testing and evaluation of algorithms intended to contribute to health and care. The project would aim to improve patient prioritisation and the allocation of limited primary care resources by predicting emergency encounters within twelve months.

The University of Crete, as the proposed research controller, would submit a health data access application under Article 67 to the competent health data access body and obtain a data permit under Article 68. The application would specify the research purpose, expected benefits, requested variables, eligible population, observation period, authorised researchers, processing duration and appropriate safeguards. Only the data necessary for model development and evaluation would be requested, in accordance with Article 66.

Anonymised data would be preferred where sufficient. If patient-level longitudinal linkage required pseudonymised data, this requirement would need to be justified. Processing would take place within a secure processing environment under Article 73, with restricted access, audit logging, disclosure controls and no unauthorised export of patient-level records. The applicable secondary-use opt-out provisions under Article 71 would be respected.

Under Article 54, the data and resulting predictions must not be used for discriminatory or detrimental decisions, insurance pricing, employment decisions, advertising or other prohibited purposes.

The permit would authorise model development and evaluation only within its specified scope. It would not constitute authorisation for clinical deployment or replace the applicable requirements of the Medical Device Regulation and the AI Act.

The EHDS secondary-use framework generally applies from 26 March 2029, as specified in Article 105. This paragraph describes a hypothetical future application for real health data rather than an actual permit obtained for the current coursework.

## 9. Regulatory classification

### 9.1 Classification

<!-- Member C to complete, including the change envelope required by Track 4. -->

### 9.2 Intended purpose

<!-- Member C to complete. -->

### 9.3 Annex IV elements

<!-- Member C to complete. -->

## 10. A real data access policy

We selected SAIL Databank (Secure Anonymised Information Linkage), a health and administrative data resource at Swansea University in Wales. We reviewed its published [data access process][SAIL1], [information governance arrangements][SAIL2], [Gateway access requirements][SAIL3] and [Output Review Policy, SAIL-POL-024 v1.5][SAIL4]. The following assessment uses the ranking in Week 10, slide 7.1 (p. 56), rather than treating every control as equally effective.

| Control | Week 10 ranking | Assessment of SAIL |
| --- | --- | --- |
| Not collecting unnecessary columns | Total | Access can be limited to approved variables and datasets. This reduces exposure, but limiting access to existing data is not the same as never collecting unnecessary data in the first place. |
| Trusted research environment | High | The SAIL Gateway provides controlled remote access. The standard anonymised research workflow keeps person-level data inside the environment. |
| Cumulative output register | High | The output policy requires documented release requests and recognises risks from combining results. The reviewed public documents do not establish that all previous releases are systematically compared in a complete cumulative register. |
| Rules-based output checking | Medium | The policy generally restricts counts below five, including counts recoverable by subtraction, and requires two reviewers to agree before release. Exceptions require justification. |
| Data access committee | Medium | The independent Information Governance Review Panel (IGRP) assesses proposals for appropriateness and public benefit, with public representatives among its members. |
| Audit logging with review | Low to medium | SAIL reports monitoring access and describes project audits and tracking corrective actions [SAIL5]. The frequency and coverage of access-log reviews, response times and verification of deletion are not established by the reviewed documents. |
| Audit logging without review | None | A log alone does not prevent misuse. Monitoring claims are not sufficient evidence that all suspicious activity receives timely investigation. |
| Training and attestation | Low | Researchers must provide evidence of training and sign a data access agreement before receiving an approved Gateway account. These measures support, but cannot replace, technical controls. |

**What is documented and what is only asserted.** The application procedure, controlled Gateway, reviewer requirements and disclosure rules are concrete documented controls. SAIL also claims that its procedures ensure anonymity and that access is closely monitored. These statements do not independently demonstrate that every release is safe or that every log is reviewed. In particular, documented output requests do not by themselves prove systematic cumulative checking across projects. This is a review of public policies, not an audit of SAIL's internal operations.

**Continuous attention and relevance to our project.** Staff must review access alerts, assess new and previous outputs together, manage permissions, investigate breaches and verify closure. The independent panel must also assess new requests and amendments. For our emergency-risk model, the strongest transferable measures are minimising the research extract, using a secure environment and checking cumulative releases. We would combine SAIL's small-cell approach with our proposed release register and independent review, especially because the town-level outcome counts in Section 7.5 are small. The UK policy is an example of operational governance, not a substitute for the Greek legal basis in Section 7.2. No SAIL data were accessed for this project.

[SAIL1]: https://saildatabank.com/data/apply-to-work-with-the-data/ "SAIL Databank – Apply to work with the data"
[SAIL2]: https://saildatabank.com/governance/approvals-public-engagement/information-governance/ "SAIL Databank – Information Governance"
[SAIL3]: https://saildatabank.com/sail_user_application/ "SAIL Databank – Apply for SAIL Gateway User Access"
[SAIL4]: https://saildatabank.com/wp-content/uploads/2023/11/SAIL-SAIL-POL-024-Output-Policy-v1.5.pdf "SAIL Output Review Policy, v1.5, pp. 3–6"
[SAIL5]: https://saildatabank.com/services/sail-teams-services/ "SAIL Databank – SAIL Teams Services"

SAIL sources consulted on 8 December 2026.

## References

[GDPR](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32016R0679); [Greek Law 4624/2019 (HDPA translation)](https://www.dpa.gr/sites/default/files/2020-08/LAW%204624_2019_EN_TRANSLATED%20BY%20THE%20HDPA.PDF); [HDPA health data guidance](https://www.dpa.gr/el/enimerwtiko/thematikes_enotites/eidikeskatigories/dedomenaugeias/epexergasia_dedomenwn_ugeias).

Week 10, slides 2.1, 3.1, 3.3, 4.2, 4.4 and 7.2 (pp. 9, 22, 24, 34, 36 and 57), application requirements (p. 26) and ranking of controls (p. 56). `request.py`, `disclosure.py` and `accesslog.py` illustrate the access, output and audit controls.

Week 11 – The European Health Data Space, slides 1.2, 4.1–4.3, 5.1–5.2 and 6.1–6.3 (pp. 3, 29–31, 33–34 and 45–47). The course script `catalogue.py` and the project-specific `src/wp2/catalogue_wp2.py` support the dataset description and quality assessment.

[Regulation (EU) 2025/327 – European Health Data Space (EHDS), Articles 53, 77 and 78](https://eur-lex.europa.eu/eli/reg/2025/327/oj/eng).
