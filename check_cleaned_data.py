
import pandas as pd

df = pd.read_csv("data/real_jobs_cleaned.csv")

print("CLEANED DATASET SHAPE:")
print(df.shape)

print("\nCOUNTRY DISTRIBUTION:")
print(df["country"].value_counts())

print("\nTOP 10 JOB TITLES:")
print(df["title"].value_counts().head(10))

print("\nSALARY STATISTICS (USD):")
print(df["salary"].describe())

print("\nSKILLS SAMPLE:")
print(df["skills"].head(10).tolist())
