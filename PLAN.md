# HY-489 Project 4-Team B: one page plan

## Prediction Question:

**Among all patients, who will have an emergency encounter in the next twelve months?**

A primary care nurse would employ the risk score to prioritize the patients to be reviewed within the available weekly capacity of the clinic.

## Population, prediction moment and outcome:

The eligible population includes patients of any age with a documented date of birth and at least one encounter completed on or after 1 January 2000 and their date of birth. The prediction is made at the beginning of the day following the patient's first eligible completed encounter, regardless of encounter type, provided that the patient is alive and the dataset covers the following twelve months. The outcome is defined as at least one encounter coded as emergency starting on or after the prediction date and before the corresponding calendar date of the following year. For predictions made on 29 February, the exclusive end date is 28 February of the following year. Encounters are counted up to and including the recorded date of death. Patients with no qualifying emergency encounter, including those who die without one, are assigned a negative outcome.

From the source data which had 1,174 patients, 1,157 satisfied project criteria. 37 (3.2%) had a qualifying emergency encounter while 1,120 had none. The number of cases is less than the suggested 100 by the brief.

## Features, split and evaluation:

Use the patient’s age, the recorded sex, number of completed routine and emergency visits, as well as the most recent systolic and diastolic blood pressures. Both visit counts and measures are based on the last year and must be available prior to predicting. Maintain the town for sub-grouping purposes. All six predictors are present within the cohort.

Randomly freeze an 80/20 stratification of the patients using seed 489. The development set contains 926 patients (30 cases) while the test set is comprised of 231 (7 cases). Fit the preprocessing step, logistic regression, and a more flexible model using the development data. Determine the referral threshold based on the clinic’s capacity per week, and evaluate discrimination and calibration with respect to the held-out test data.
