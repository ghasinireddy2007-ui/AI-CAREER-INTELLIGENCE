
import pandas as pd

# Load original dataset
df = pd.read_csv("data/job_postings_2026_sample.csv")

# Keep the columns needed for our dashboard
clean_df = df[
    ["title", "company", "city", "country", "skills", "salary_annual_usd"]
].copy()

# Rename columns to match our dashboard structure
clean_df.rename(columns={
    "city": "location",
    "salary_annual_usd": "salary"
}, inplace=True)

# Remove records without job title or company
clean_df.dropna(subset=["title", "company"], inplace=True)

# Convert salary to numeric
clean_df["salary"] = pd.to_numeric(
    clean_df["salary"], errors="coerce"
)

# Fill missing skills
clean_df["skills"] = clean_df["skills"].fillna("Not specified")

# Fill missing locations
clean_df["location"] = clean_df["location"].fillna("Unknown")

# Save cleaned data separately
clean_df.to_csv("data/real_jobs_cleaned.csv", index=False)

print("REAL DATA CLEANING COMPLETED!")
print("Total records:", len(clean_df))
print("\nCleaned columns:")
print(clean_df.columns.tolist())

print("\nSalary records available:", clean_df["salary"].notna().sum())
print("\nSample cleaned records:")
print(clean_df.head())
