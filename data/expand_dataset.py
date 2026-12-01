
import pandas as pd
import random
import os
import shutil

random.seed(42)

# Original dataset location
file_path = "data/jobs.csv"
backup_path = "data/jobs_original_backup.csv"

# Preserve original dataset
if not os.path.exists(backup_path):
    shutil.copy2(file_path, backup_path)

# Read original jobs
original_df = pd.read_csv(file_path)

roles = {
    "Data Scientist": {
        "skills": ["Python;SQL;Machine Learning;Pandas",
                   "Python;Statistics;NumPy;Deep Learning",
                   "Python;SQL;Scikit-learn;Data Analysis"],
        "salary": (35000, 75000)
    },
    "AI Engineer": {
        "skills": ["Python;Machine Learning;TensorFlow;Deep Learning",
                   "Python;PyTorch;NLP;NumPy",
                   "Python;LLMs;Machine Learning;SQL"],
        "salary": (40000, 85000)
    },
    "Machine Learning Engineer": {
        "skills": ["Python;Scikit-learn;Machine Learning;SQL",
                   "Python;TensorFlow;Deep Learning;NumPy",
                   "Python;PyTorch;NLP;Pandas"],
        "salary": (40000, 80000)
    },
    "Data Analyst": {
        "skills": ["SQL;Excel;Power BI;Python",
                   "Python;Pandas;Data Visualization;SQL",
                   "Excel;Tableau;SQL;Statistics"],
        "salary": (25000, 55000)
    },
    "Python Developer": {
        "skills": ["Python;Django;SQL;Git",
                   "Python;Flask;REST API;Git",
                   "Python;OOP;SQL;Docker"],
        "salary": (25000, 60000)
    },
    "Software Engineer": {
        "skills": ["Java;DSA;SQL;Git",
                   "Python;DSA;OOP;Git",
                   "Java;Spring Boot;SQL;Docker"],
        "salary": (30000, 70000)
    },
    "Data Engineer": {
        "skills": ["Python;SQL;ETL;AWS",
                   "Python;Spark;SQL;Docker",
                   "SQL;Airflow;AWS;Data Pipelines"],
        "salary": (35000, 75000)
    }
}

companies = [
    "Microsoft", "Google", "Amazon", "TCS",
    "Infosys", "Wipro", "Accenture",
    "Deloitte", "IBM", "Tech Mahindra",
    "Zoho", "Flipkart", "Cognizant"
]

locations = [
    "Hyderabad", "Bengaluru", "Chennai",
    "Pune", "Mumbai", "Delhi", "Noida"
]

new_jobs = []

for i in range(95):
    title = random.choice(list(roles.keys()))
    role_data = roles[title]

    salary = random.randrange(
        role_data["salary"][0],
        role_data["salary"][1] + 1,
        1000
    )

    new_jobs.append({
        "title": title,
        "company": random.choice(companies),
        "location": random.choice(locations),
        "salary": salary,
        "skills": random.choice(role_data["skills"])
    })

new_df = pd.DataFrame(new_jobs)

# Combine original and generated records
combined_df = pd.concat(
    [original_df, new_df],
    ignore_index=True
)

# Save expanded dataset
combined_df.to_csv(file_path, index=False)

print("Dataset expanded successfully!")
print("Original records:", len(original_df))
print("New records added:", len(new_df))
print("Total records:", len(combined_df))
print("Original backup:", backup_path)
