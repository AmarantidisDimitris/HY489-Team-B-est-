# HY-489 – Project 4: A Clinical Risk Model and its Technical File

**Track:** 4 · **Group:** Team B (names and AM numbers to be added) · **Date:** to be confirmed

<!-- Working group report: Member A content complete; other members must integrate their results before submission. -->

## 0. Summary

We aim to predict whether a patient will have an emergency encounter in the next twelve months, to help a primary care nurse prioritise reviews within the clinic's weekly capacity. Using synthetic Lab 1 data, we constructed a patient-level dataset with six predictors, a fixed patient split and checks for missingness and temporal leakage. The cohort has 1,157 patients and only 37 positive outcomes, including seven in the held-out set, which limits the reliability of evaluation. Model comparison and deployment monitoring results remain to be added by the team before submission.

# Part I: the technical work

## 1. The question

Among all eligible patients, who will have an emergency encounter in the next twelve months? A primary care nurse would use the risk score to prioritise reviews within the clinic's weekly capacity. The question is unchanged from the plan.

The eligible population includes patients of any age with a documented date of birth and at least one encounter completed on or after 1 January 2000 and their date of birth. The prediction is made at the beginning of the day following the patient's first eligible completed encounter, regardless of encounter type, provided that the patient is alive and the dataset covers the following twelve months. The outcome is defined as at least one encounter coded as emergency starting on or after the prediction date and before the corresponding calendar date of the following year. For predictions made on 29 February, the exclusive end date is 28 February of the following year. Encounters are counted up to and including the recorded date of death. Patients with no qualifying emergency encounter, including those who die without one, are assigned a negative outcome.

## 2. The data

The cohort is constructed from the synthetic Lab 1 files `patients.csv`, `encounters.csv` and `observations.csv`. The files `conditions.csv` and `medications.csv` are not used; names, national identifiers and addresses are excluded from the generated cohort.

**Feature table.** The accompanying design table is generated in `outputs/wp1_feature_table.csv`.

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

The dataset was generated using `dataset.py` from three Lab 1 files: `patients.csv`, `encounters.csv` and `observations.csv`. The script applies the eligibility criteria in Section 1 and creates one row per patient at their prediction date, containing six predictors, the binary outcome and metadata for identification, follow-up, subgroup analysis and dataset partitioning.

The patient-level split is stratified by outcome using seed 489 and is fixed before modelling.

**Leakage audit.** See `outputs/wp1_leakage_audit.csv` for the audit table and `outputs/wp1_leakage_test.txt` for the executed boundary tests.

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

A synthetic boundary test (`check_leakage.py`) was run against `dataset.py`. Both test scenarios passed: encounters and measurements on the prediction day and measurements linked to unfinished encounters were excluded from predictors; an emergency encounter starting on T was included in the outcome; an encounter starting exactly at the exclusive follow-up end was excluded. Removing the qualifying future emergency changed the label from 1 to 0 without changing any of the six predictors. These targeted tests complement the byte-for-byte reproduction check in Section 4, but are not an exhaustive audit of the source records.

**Missing value handling.** The proposed policy is also recorded in `outputs/wp1_missingness_policy.csv`.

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

Imputation and categorical preprocessing must be fitted using development data only (within each training fold during cross-validation), then applied unchanged to held-out patients. Imputed blood pressure values are model inputs, not clinical measurements, and must not be presented as observed values. Missingness rates should also be monitored during simulated deployment. The handling policy is a proposed design for the synthetic-data project; it has not been validated on patients with missing predictors, because none are present in this cohort. No changes were made to `dataset.py`, `cohort.csv` or the frozen patient split.

<!-- Member B: add model training and evaluation method. Member C: add simulation and monitoring method. -->

## 4. Results

The generated files `outputs/wp1_cohort_summary.csv`, `outputs/wp1_quality_checks.csv` and `outputs/wp1_cohort.csv` document the cohort statistics and frozen synthetic cohort. The resulting `cohort.csv` contains 1,157 rows and 12 columns, with 1,157 unique patient IDs and no duplicate patients.

| Dataset | Patients | Positive outcomes | Negative outcomes |
| --- | ---: | ---: | ---: |
| Development | 926 | 30 | 896 |
| Held-out | 231 | 7 | 224 |
| Total | 1,157 | 37 | 1,120 |

To check reproducibility, the dataset was regenerated from the original Lab 1 files and compared byte for byte with the existing `cohort.csv`. The comparison reported no differences, confirming that the existing dataset was reproduced without changing the agreed cohort or split.

From the root of the local course repository, the verification commands were:

```cmd
python team_project\dataset.py --data-dir labs\lab01\data --output team_project\cohort_check.csv
fc /b team_project\cohort.csv team_project\cohort_check.csv
```

**Missingness.** The generated table is `outputs/wp1_missingness.csv`.

Missingness was assessed in the generated patient-level `cohort.csv`, overall and separately for the fixed development and held-out partitions. Empty or whitespace-only values were counted as missing; numeric fields were also checked for non-finite values.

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
python team_project\generate_wp1_outputs.py --data-dir labs\lab01\data
```

This also records a fresh byte-for-byte regeneration check in `outputs/wp1_reproduction_check.txt`. The script preserves the original frozen cohort and writes only WP1-specific output files. Feature descriptions, the leakage audit table and the missingness policy are design documentation; the counts and boundary test results are computed by the script.

<!-- Member B/C: add evaluation and monitoring results with references to generated output files. -->

## 5. What did not work

Only 37 patients (3.2%) have a positive outcome, below the suggested target of 100 cases. This class imbalance and the small number of positive outcomes, especially in the held-out set, limit the reliability of performance and subgroup estimates.

The static `GENDER` and `CITY` fields have no historical version information, so their availability at T is assumed. Completion and measurement dates are proxies for data availability; actual recording delays are not observable. The cohort uses retrospective extract coverage and recorded death dates to establish eligibility and outcomes. These future follow-up facts are not predictors, but the resulting cohort and outcome definition may differ from a prospective deployment population; in particular, death before an emergency is treated as a negative outcome. Finally, the random patient split prevents patient overlap but is not a temporal validation of future deployment performance. No changes were made to the original dataset or feature definitions during this audit.

<!-- Add model failures, unreliable subgroup results and the planted monitoring failure from WP2/WP3. -->

## 6. If the data were real

The synthetic cohort cannot establish that the model is clinically useful or safe. Real deployment would require checking the completeness and availability of historical records, verifying measurements and demographic information at the prediction moment, validating the model on independent patients and time periods, and assessing calibration and subgroup performance with enough events. The effect of death before an emergency encounter and missing follow-up would also need clinical review. Any missing-input policy would need validation before use. The governance requirements for real data are described in Section 7.

<!-- Members B/C: add model- and deployment-specific limitations and necessary safeguards. -->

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

For real secondary-use data, only independently checked aggregate counts, metrics, tables, plots and monitoring summaries would leave the TRE, not patient-level records, IDs, individual scores or unchecked model artefacts. The generated `outputs/wp1_disclosure_check.csv` records our test of a proposed minimum cell count of five on the synthetic held-out set: four of six town-specific positive-outcome cells contain 1–4 cases (Chania, Ierapetra, Rethymno and Sitia); the other two contain zero. For real data, we would withhold town-specific outcome counts, rates and complementary negative counts and release only the pooled totals (231 patients, 7 positive, 224 negative), subject to review. Where detailed tables are needed, complementary suppression prevents direct recovery by subtraction; zeros, totals, denominators, percentages, intervals and plots also need checking. A cumulative release register would record the date, version, population, filters, denominators, statistics, suppression decisions, checker and approval status to assess differencing risks. Our current synthetic inventory contains PLAN.md (1,157 patients; development 926/30 positive; held-out 231/7 positive), the WP1 feature and missingness summaries, and this disclosure check. WP2 evaluation, WP3 monitoring and slides are pending review. Detailed synthetic tables can remain in the coursework. For primary use, individual scores stay within the clinical system and are available only to authorised care staff; any external release requires separate authorisation and review. Five is a proposed threshold, not a guarantee of anonymity.

### 7.6 The end

For the synthetic exercise, we retain the code, cohort and results for reproducibility and remove unnecessary temporary files; no patient-data destruction certificate is needed. For real secondary-use data, access would expire on the agreed project end date, with extensions requiring written approval. The extract, derived patient-level data, individual predictions and temporary copies would be securely deleted or returned, and backups isolated until their agreed expiry. The PI would confirm that no unauthorised copies remain, the TRE administrator would verify deletion and revoke access, and the University of Crete would record closure and retention exceptions. Original clinical records and linkage keys remain with the data holder under its retention policy. Code, approved aggregate results, the report and governance registers may be retained; trained models require a separate disclosure and governance review. For primary use, retiring the model means disabling the scoring service, revoking unnecessary access and deleting redundant caches, not deleting medical records. Clinically relevant decisions, scores, monitoring and audit records follow the provider's retention obligations. Its clinical and information governance leads would confirm and document decommissioning.

## 8. Dataset description and quality label

### 8.1 Article 77 description

<!-- Member B to complete. -->

### 8.2 Article 78 quality and utility label

<!-- Member B to complete. -->

### 8.3 The permit paragraph

<!-- Member B to complete. -->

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
