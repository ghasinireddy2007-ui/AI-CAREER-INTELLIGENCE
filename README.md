# 🚀 AI Career Intelligence Dashboard

An interactive data-driven career intelligence platform built using Python, Streamlit and Machine Learning to explore job-market trends, analyze skill gaps and recommend relevant job opportunities.

## 🚀 Live Demo

**[Click here to explore the AI Career Intelligence Dashboard](https://ai-career-intelligence-ohhsymdfggmbtl3ipc7ccf.streamlit.app/)**

## 📌 Project Overview

AI Career Intelligence Dashboard helps users explore job-market data, understand frequently mentioned skills, compare their skills against job roles and discover relevant job opportunities.

The application combines data analytics, machine-learning models and interactive visualizations into a single dashboard.

## ✨ Features

- **Job Market Dashboard:** Explore job postings, companies, locations and salaries.
- **Career Skill Gap Analyzer:** Compare existing skills against target-role skill lists.
- **Job Recommendation Engine:** Recommend jobs using TF-IDF and cosine similarity.
- **Smart Job Matching:** Rank jobs according to skill overlap.
- **Personalized Career Roadmap:** Explore learning suggestions for selected roles.
- **Salary Prediction:** Predict salary values using a Random Forest model trained on sample data.
- **Machine Learning Model Comparison:** Compare Linear Regression, Decision Tree and Random Forest.
- **Real-World Job Market Analysis:** Explore a larger job dataset.
- **AI/ML Career Intelligence:** Explore AI/ML job postings and frequently mentioned skills.
- **AI/ML Skill Gap Analysis:** Compare skills with keyword-based market demand.

## 🛠️ Tech Stack

- Python
- Streamlit
- Pandas
- Plotly
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Random Forest
- Linear Regression
- Decision Tree

## 📂 Project Structure

AI-CAREER-INTELLIGENCE/

├── app.py

├── data/

│   ├── jobs.csv

│   └── real_jobs_cleaned.csv

├── notebooks/

└── README.md

## ▶️ How to Run

1. Clone the repository.

2. Install the dependencies:

   pip install streamlit pandas plotly scikit-learn

3. Run the application:

   streamlit run app.py

4. Open the local URL provided by Streamlit.

## 🤖 Machine Learning

The project includes:

- TF-IDF vectorization
- Cosine similarity-based job recommendations
- Random Forest salary prediction
- Linear Regression
- Decision Tree Regression
- Skill overlap-based matching

## 📊 Data Analysis

The dashboard uses job-posting datasets to explore job titles, companies, locations, salaries and skills.

Skill-demand results are based on keyword mentions in the available dataset and should not be interpreted as verified hiring requirements.

Salary prediction results are experimental and depend on the training dataset.

## 📂 Dataset & Methodology

### Dataset
The project uses job-posting data containing information such as:
- Job titles and company names
- Locations and countries
- Required skills
- Experience requirements
- Available salary records

### Data Preprocessing
- Loaded and processed datasets using Pandas.
- Handled missing values in important columns.
- Cleaned and standardized selected fields.
- Converted salary values into numeric format where available.
- Prepared job descriptions and skill information for analysis.

### Machine Learning Techniques
- **TF-IDF:** Converts textual job information into numerical features.
- **Cosine Similarity:** Measures similarity between user skills and job postings.
- **Random Forest Regressor:** Used for experimental salary prediction.
- **Model Evaluation:** MAE and R² are used to evaluate salary prediction performance.

### Important Limitations
- Salary predictions are experimental and depend on the available training data.
- Job recommendations are based on skill similarity, not hiring probability.
- Skill demand counts are keyword-based and may not represent every skill requirement.
- Missing salary information limits salary analysis.

  ### Dataset Source & Attribution

**Dataset:** Job Postings 2026: India and United States  
**Publisher:** Fliar BI  
**Source:** https://fliarbi.com/datasets/job-postings-2026/  
**Dataset size:** 100,009 records (free sample)  
**Coverage:** January–June 2026  
**Countries:** India and United States  
**Licence:** CC BY-NC 4.0

The dataset contains job titles, company names, locations, skills, experience requirements, and salary information.

This project uses the free sample for educational and portfolio purposes. The dataset was cleaned and processed before analysis.

**Attribution:** Dataset provided by Fliar BI under the Creative Commons Attribution-NonCommercial 4.0 International licence.


## 🎯 Objective

The objective of this project is to combine data analytics and machine learning to build an interactive tool that helps users explore career opportunities and identify skills they may want to develop.

## 👩‍💻 Developer

Built as a hands-on AI/ML and data analytics project using Python, machine learning and Streamlit.

## 📸 Project Screenshots

### Dashboard
![Dashboard](assets/dashboard.png)

### Job Market Analysis
![Job Market Analysis](assets/market_analysis.png)

### Skill Gap Analyzer
![Skill Gap Analyzer](assets/skill_gap.png)

### Job Recommendations
![Job Recommendations](assets/recommendations.png)

### AI/ML Intelligence
![AI/ML Intelligence](assets/ai_ml_intelligence.png)

## 🚀 Live Demo

[Open AI Career Intelligence Dashboard](https://ai-career-intelligence-ohhsymdfggmbtl3ipc7ccf.streamlit.app/)
