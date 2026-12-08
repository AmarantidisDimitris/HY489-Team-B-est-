import pandas as pd

df = pd.read_csv("cohort.csv")

print("=== DATASET DIMENSIONS ===")
print(df.shape)

print("\n=== COLUMNS ===")
print(df.columns.tolist())

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isna().sum())

print("\n=== UNIQUE PATIENTS ===")
print(df["patient_id"].nunique())

print("\n=== DUPLICATE PATIENTS ===")
print(df["patient_id"].duplicated().sum())

print("\n=== TARGET DISTRIBUTION ===")
print(df["emergency_visit_within_12m"].value_counts())

print("\n=== DATASET SPLIT ===")
print(df["split"].value_counts())

print("\n=== TARGET PER SPLIT ===")
print(pd.crosstab(
    df["split"],
    df["emergency_visit_within_12m"]
))

print("\n=== PATIENT OVERLAP ===")
patient_splits = df.groupby("patient_id")["split"].nunique()
print((patient_splits > 1).sum())

print("\n=== SEX DISTRIBUTION ===")
print(df["recorded_sex"].value_counts())

print("\n=== AGE STATISTICS ===")
print(df["age"].describe())

print("\n=== TOWN DISTRIBUTION ===")
print(df["town"].value_counts())