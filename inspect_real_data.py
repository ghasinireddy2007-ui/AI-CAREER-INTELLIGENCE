
import pandas as pd

file_path = "data/job_postings_2026_sample.csv"

df = pd.read_csv(file_path)

print("DATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS:")
print(df.head().to_string())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nNON-MISSING VALUES:")
print(df.notnull().sum())

print("\nSAMPLE JOB TITLES:")
print(df.iloc[:, 0].head(10).tolist())