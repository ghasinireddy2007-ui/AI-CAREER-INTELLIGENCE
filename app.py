
import streamlit as st
import pandas as pd
import plotly.express as px
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Career Intelligence",
    page_icon="🚀",
    layout="wide"
)


# --------------------------------------------------
# 2. DATA LOADING
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"


@st.cache_data
def load_jobs():
    file_path = DATA_DIR / "jobs.csv"

    data = pd.read_csv(file_path)

    required_columns = [
        "title", "company", "location", "skills", "salary"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Missing column: {column}")

    data = data[required_columns].copy()

    for column in ["title", "company", "location", "skills"]:
        data[column] = data[column].fillna("")

    data["salary"] = pd.to_numeric(
        data["salary"], errors="coerce"
    )

    data = data.dropna(subset=["salary"])

    return data


@st.cache_data
def load_real_jobs():
    file_path = DATA_DIR / "real_jobs_cleaned.csv"

    if not file_path.exists():
        return pd.DataFrame()

    data = pd.read_csv(file_path)

    required_columns = [
        "title", "company", "location", "country", "skills", "salary"
    ]

    for column in required_columns:
        if column not in data.columns:
            data[column] = ""

    for column in required_columns:
        data[column] = data[column].fillna("")

    data["salary"] = pd.to_numeric(
        data["salary"], errors="coerce"
    )

    return data


try:
    df = load_jobs()
    real_df = load_real_jobs()
    
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def split_skills(value):
    if pd.isna(value):
        return []

    return [
        skill.strip().lower()
        for skill in str(value).replace(",", ";").split(";")
        if skill.strip()
    ]


def get_skill_counts(data):
    all_skills = []

    for skills in data["skills"]:
        all_skills.extend(split_skills(skills))

    return Counter(all_skills)


def filter_ai_ml_jobs(data):
    if data.empty:
        return data.copy()

    keywords = [
        "ai", "artificial intelligence", "machine learning",
        "ml", "deep learning", "data scientist",
        "data science", "nlp"
    ]

    text = (
        data["title"].astype(str) + " " +
        data["skills"].astype(str)
    ).str.lower()

    pattern = "|".join(keywords)

    return data[text.str.contains(pattern, regex=True)].copy()


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🚀 Career Intelligence")
st.sidebar.write("Your AI/ML Career Companion")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Dashboard",
        "📊 Job Market Analysis",
        "🎯 Skill Gap Analyzer",
        "💼 Job Recommendations",
        "🤖 AI/ML Intelligence"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Built with Python, ML and Streamlit")


# --------------------------------------------------
# 5. CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stMetric"] {
    background-color: #172033;
    padding: 18px;
    border-radius: 12px;
}

h1, h2, h3 {
    color: #14B8A6;
}

.stButton button {
    background-color: #14B8A6;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if page == "🏠 Dashboard":

    st.title("🚀 AI Career Intelligence Dashboard")

    st.write(
        "Explore job opportunities, salaries, companies "
        "and skills required in the job market."
    )

    st.divider()

    # DAY 1: DATA OVERVIEW

    st.header("📌 Job Market Overview")

    company_options = sorted(
        df["company"].unique().tolist()
    )

    location_options = sorted(
        df["location"].unique().tolist()
    )

    selected_companies = st.sidebar.multiselect(
        "Filter by Company",
        company_options,
        default=company_options
    )

    selected_locations = st.sidebar.multiselect(
        "Filter by Location",
        location_options,
        default=location_options
    )

    filtered_df = df[
        (df["company"].isin(selected_companies)) &
        (df["location"].isin(selected_locations))
    ].copy()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Jobs", len(filtered_df))

    col2.metric(
        "Companies",
        filtered_df["company"].nunique()
    )

    col3.metric(
        "Average Salary",
        f"{filtered_df['salary'].mean():,.0f}"
        if not filtered_df.empty else "N/A"
    )

    st.divider()

    # DAY 2: JOB ANALYSIS

    st.header("📊 Job Market Analysis")

    if not filtered_df.empty:

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Jobs by Company")

            company_counts = (
                filtered_df["company"]
                .value_counts()
                .reset_index()
            )

            company_counts.columns = ["Company", "Jobs"]

            fig = px.bar(
                company_counts,
                x="Company",
                y="Jobs",
                color="Jobs",
                title="Job Opportunities by Company"
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Jobs by Location")

            location_counts = (
                filtered_df["location"]
                .value_counts()
                .reset_index()
            )

            location_counts.columns = ["Location", "Jobs"]

            fig = px.pie(
                location_counts,
                names="Location",
                values="Jobs",
                title="Job Distribution by Location"
            )

            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No jobs match the selected filters.")

    st.divider()

    # DAY 3: SALARY AND SKILLS

    st.header("💰 Salary and Skills Analysis")

    if not filtered_df.empty:

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Salary Distribution")

            fig = px.histogram(
                filtered_df,
                x="salary",
                nbins=20,
                title="Salary Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Average Salary by Company")

            company_salary = (
                filtered_df.groupby("company")["salary"]
                .mean()
                .reset_index()
                .sort_values("salary", ascending=False)
            )

            fig = px.bar(
                company_salary,
                x="company",
                y="salary",
                title="Average Salary by Company"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Most Demanded Skills")

        skill_counts = get_skill_counts(filtered_df)

        if skill_counts:

            skills_df = pd.DataFrame(
                skill_counts.most_common(10),
                columns=["Skill", "Count"]
            )

            fig = px.bar(
                skills_df,
                x="Skill",
                y="Count",
                color="Count",
                title="Top 10 Skills"
            )

            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # DAY 7: PERSONALIZED CAREER ROADMAP

    st.header("🗺️ Personalized Career Roadmap")

    selected_role = st.selectbox(
        "Choose your target job role",
        sorted(df["title"].unique())
    )

    role_data = df[
        df["title"] == selected_role
    ]

    role_skill_counts = get_skill_counts(role_data)

    learning_guides = {
        "python": "Learn Python fundamentals, functions and projects.",
        "sql": "Learn SQL queries, joins and database management.",
        "machine learning": "Study supervised and unsupervised learning.",
        "ml": "Study supervised and unsupervised learning.",
        "deep learning": "Learn neural networks and deep learning.",
        "numpy": "Practice numerical computing using NumPy.",
        "pandas": "Learn data cleaning and analysis using Pandas.",
        "git": "Learn Git and GitHub version control.",
        "tensorflow": "Build neural networks using TensorFlow.",
        "pytorch": "Practice deep learning using PyTorch."
    }

    if role_skill_counts:

        st.write(f"### Skills useful for {selected_role}")

        for skill, count in role_skill_counts.most_common(8):

            st.write(f"**{skill.title()}**")

            st.write(
                learning_guides.get(
                    skill,
                    f"Study {skill} and build a practical project."
                )
            )

            st.caption(f"Dataset mentions: {count}")

    else:
        st.info("No skill information available for this role.")

    st.divider()

    # DAY 8: SALARY PREDICTION

    st.header("🤖 Salary Prediction Model")

    st.caption(
        "Experimental model trained on the project's sample dataset. "
        "Its predictions are not verified market salary estimates."
    )

    model_data = df[
        ["title", "location", "skills", "salary"]
    ].dropna().copy()

    if len(model_data) >= 20:

        X = model_data[["title", "location", "skills"]]
        y = model_data["salary"]

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "title_location",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["title", "location"]
                ),
                (
                    "skills",
                    TfidfVectorizer(),
                    "skills"
                )
            ]
        )

        salary_model = Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ))
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )

        salary_model.fit(X_train, y_train)

        predictions = salary_model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        col1, col2 = st.columns(2)

        col1.metric("Mean Absolute Error", f"{mae:,.2f}")
        col2.metric("R² Score", f"{r2:.3f}")

        st.subheader("Predict a Salary")

        predict_title = st.selectbox(
            "Select Job Role",
            sorted(df["title"].unique()),
            key="salary_role"
        )

        predict_location = st.selectbox(
            "Select Location",
            sorted(df["location"].unique()),
            key="salary_location"
        )

        predict_skills = st.text_input(
            "Enter Skills (separate with semicolons)",
            "Python;SQL;Machine Learning"
        )

        if st.button("Predict Salary"):

            input_data = pd.DataFrame([{
                "title": predict_title,
                "location": predict_location,
                "skills": predict_skills
            }])

            predicted_salary = salary_model.predict(input_data)[0]

            st.success(
                f"Estimated Monthly Salary (INR): ₹"
                f"{predicted_salary:,.2f}"
            )

    else:
        st.warning(
            "Need at least 20 valid job records to train the model."
        )

    st.divider()

    # DAY 9: MODEL COMPARISON

    st.header("📈 Machine Learning Model Comparison")

    if len(model_data) >= 20:

        X = model_data[["title", "location", "skills"]]
        y = model_data["salary"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        }

        results = []

        for model_name, model in models.items():

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)

            model_predictions = pipeline.predict(X_test)

            results.append({
                "Model": model_name,
                "MAE": mean_absolute_error(
                    y_test, model_predictions
                ),
                "R2 Score": r2_score(
                    y_test, model_predictions
                )
            })

        results_df = pd.DataFrame(results)

        st.dataframe(
            results_df,
            use_container_width=True
        )

        fig = px.bar(
            results_df,
            x="Model",
            y="MAE",
            color="Model",
            title="Model Comparison - Mean Absolute Error"
        )

        st.plotly_chart(fig, use_container_width=True)

        fig = px.bar(
            results_df,
            x="Model",
            y="R2 Score",
            color="Model",
            title="Model Comparison - R² Score"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Not enough data for model comparison.")

    st.caption("AI Career Intelligence Dashboard | Days 1–9")

# ==================================================
# PAGE 2: JOB MARKET ANALYSIS
# ==================================================

elif page == "📊 Job Market Analysis":

    st.title("📊 Real-World Job Market Analysis")

    if real_df.empty:
        st.warning(
            "real_jobs_cleaned.csv was not found inside the data folder."
        )

    else:

        st.write(
            "Explore job roles, locations, companies and salary "
            "information from the additional job dataset."
        )

        st.divider()

        countries = sorted(
            real_df["country"].astype(str).unique().tolist()
        )

        selected_country = st.selectbox(
            "Select Country",
            ["All"] + countries
        )

        if selected_country == "All":
            market_df = real_df.copy()
        else:
            market_df = real_df[
                real_df["country"].astype(str) == selected_country
            ].copy()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Job Postings", len(market_df))

        col2.metric(
            "Companies",
            market_df["company"].nunique()
        )
        valid_salary = market_df["salary"].dropna()

        col3.metric(
            "Average Recorded Salary",
            f"{valid_salary.mean():,.0f}"
            if not valid_salary.empty else "N/A"
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Top Job Roles")

            top_roles = (
                market_df["title"]
                .value_counts()
                .head(10)
                .reset_index()
            )

            top_roles.columns = ["Job Role", "Postings"]

            fig = px.bar(
                top_roles,
                x="Postings",
                y="Job Role",
                orientation="h",
                title="Top 10 Job Roles"
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            st.subheader("Jobs by Country")

            country_counts = (
                real_df["country"]
                .value_counts()
                .reset_index()
            )

            country_counts.columns = ["Country", "Jobs"]

            fig = px.pie(
                country_counts,
                names="Country",
                values="Jobs",
                title="Country Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recorded Salary Distribution")

        if not valid_salary.empty:

            fig = px.histogram(
                valid_salary,
                nbins=30,
                title="Salary Values in Dataset"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No salary records available.")

        st.subheader("Job Dataset Preview")

        st.dataframe(
            market_df.head(100),
            use_container_width=True
        )

    st.caption("Job Market Analysis | Day 10")


# ==================================================
# PAGE 3: SKILL GAP ANALYZER
# ==================================================

elif page == "🎯 Skill Gap Analyzer":

    st.title("🎯 Career Skill Gap Analyzer")

    st.write(
        "Compare your existing skills with the skills "
        "associated with your target job role."
    )

    st.divider()

    # DAY 4: BASIC SKILL GAP ANALYZER

    st.header("📌 Career Skill Gap Analyzer")

    role_skills = {

        "AI Engineer": [
            "python", "machine learning", "deep learning",
            "tensorflow", "pytorch", "sql"
        ],

        "Data Scientist": [
            "python", "sql", "pandas",
            "numpy", "machine learning", "statistics"
        ],

        "Machine Learning Engineer": [
            "python", "machine learning", "deep learning",
            "numpy", "pandas", "tensorflow"
        ],

        "Data Analyst": [
            "python", "sql", "excel",
            "pandas", "statistics", "power bi"
        ],

        "Software Developer": [
            "python", "java", "git",
            "sql", "data structures"
        ]
    }

    selected_role = st.selectbox(
        "Choose your target career",
        list(role_skills.keys()),
        key="basic_gap_role"
    )

    user_skills = st.text_input(
        "Enter your current skills separated by commas",
        placeholder="Python, SQL, NumPy",
        key="basic_user_skills"
    )

    if st.button("Analyze My Skills", key="basic_gap_button"):

        current_skills = [
            skill.strip().lower()
            for skill in user_skills.split(",")
            if skill.strip()
        ]

        required_skills = role_skills[selected_role]

        matched_skills = [
            skill for skill in required_skills
            if skill in current_skills
        ]

        missing_skills = [
            skill for skill in required_skills
            if skill not in current_skills
        ]

        match_percentage = (
            len(matched_skills) / len(required_skills)
        ) * 100

        st.subheader("Your Skill Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric("Matched Skills", len(matched_skills))
        col2.metric("Missing Skills", len(missing_skills))
        col3.metric("Skill Match", f"{match_percentage:.1f}%")

        st.success(
            "Matched Skills: " +
            (", ".join(matched_skills) if matched_skills else "None")
        )

        st.warning(
            "Skills to Learn: " +
            (", ".join(missing_skills) if missing_skills else "None")
        )

        if missing_skills:

            st.subheader("Suggested Learning Order")

            for index, skill in enumerate(missing_skills, start=1):
                st.write(f"{index}. Learn {skill.title()}")

        else:
            st.balloons()
            st.success("You have all the listed skills for this role!")

    st.divider()

    # DAY 12: REAL-WORLD AI/ML SKILL GAP ANALYZER

    st.header("🤖 Real-World AI/ML Skill Gap Analyzer")

    st.write(
        "Analyze skills mentioned in AI/ML job postings "
        "and compare them with your current skills."
    )

    if real_df.empty:

        st.warning("Real job dataset is not available.")

    else:

        ai_jobs = filter_ai_ml_jobs(real_df)

        st.metric("AI/ML Job Postings Found", len(ai_jobs))

        if not ai_jobs.empty:

            demand_counts = get_skill_counts(ai_jobs)

            top_skills = demand_counts.most_common(15)

            if top_skills:

                skills_demand_df = pd.DataFrame(
                    top_skills,
                    columns=["Skill", "Mentions"]
                )

                fig = px.bar(
                    skills_demand_df,
                    x="Skill",
                    y="Mentions",
                    color="Mentions",
                    title="Most Frequently Mentioned AI/ML Skills"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            user_ai_skills = st.text_input(
                "Enter your AI/ML skills separated by commas",
                placeholder="Python, NumPy, SQL",
                key="real_ai_skills"
            )

            if st.button(
                "Check My AI/ML Skill Gap",
                key="real_gap_button"
            ):

                current_skills = {
                    skill.strip().lower()
                    for skill in user_ai_skills.split(",")
                    if skill.strip()
                }

                required_skills = [
                    skill for skill, count in top_skills
                ]

                matched = [
                    skill for skill in required_skills
                    if skill in current_skills
                ]

                missing = [
                    skill for skill in required_skills
                    if skill not in current_skills
                ]

                percentage = (
                    len(matched) / len(required_skills) * 100
                    if required_skills else 0
                )

                col1, col2, col3 = st.columns(3)

                col1.metric("Matched", len(matched))
                col2.metric("Missing", len(missing))
                col3.metric("Match Score", f"{percentage:.1f}%")

                st.success(
                    "Your matched skills: " +
                    (", ".join(matched) if matched else "None")
                )

                st.warning(
                    "Skills to improve: " +
                    (", ".join(missing) if missing else "None")
                )

                st.caption(
                    "This comparison uses keyword mentions in the dataset. "
                    "It is not a verified measure of employer requirements."
                )

        else:
            st.info("No AI/ML-related postings were identified.")

    st.caption("Skill Gap Analyzer | Days 4 and 12")


# ==================================================
# PAGE 4: JOB RECOMMENDATIONS
# ==================================================

elif page == "💼 Job Recommendations":

    st.title("💼 Personalized Job Recommendation Engine")

    st.write(
        "Find job opportunities that overlap with your skills."
    )

    st.divider()

    # DAY 5: TF-IDF JOB RECOMMENDATION

    st.header("🧠 Content-Based Job Recommendations")

    if real_df.empty:

        st.warning("Real job dataset is not available.")

    else:

        recommendation_data = real_df[
            ["title", "company", "location", "skills"]
        ].copy()

        recommendation_data["description"] = (
            recommendation_data["title"].astype(str) + " " +
            recommendation_data["skills"].astype(str)
        )

        recommendation_data = recommendation_data[
            recommendation_data["description"].str.strip() != ""
        ]

        user_profile = st.text_area(
            "Describe your skills and interests",
            placeholder=(
                "I know Python, SQL, NumPy and Machine Learning "
                "and I am interested in AI roles."
            ),
            key="tfidf_profile"
        )

        if st.button(
            "Recommend Jobs",
            key="tfidf_recommend_button"
        ):

            if not user_profile.strip():

                st.warning("Please enter your skills and interests.")

            elif recommendation_data.empty:

                st.warning("No job descriptions are available.")

            else:

                try:

                    vectorizer = TfidfVectorizer(
                        stop_words="english",
                        max_features=10000
                    )

                    job_vectors = vectorizer.fit_transform(
                        recommendation_data["description"]
                    )

                    user_vector = vectorizer.transform(
                        [user_profile]
                    )

                    similarity_scores = cosine_similarity(
                        user_vector,
                        job_vectors
                    ).flatten()

                    recommendation_data["Similarity Score"] = (
                        similarity_scores * 100
                    )

                    top_recommendations = (
                        recommendation_data
                        .sort_values(
                            "Similarity Score",
                            ascending=False
                        )
                        .head(10)
                    )

                    st.subheader("Your Top 10 Recommended Jobs")

                    st.dataframe(
                        top_recommendations[
                            [
                                "title", "company", "location",
                                "skills", "Similarity Score"
                            ]
                        ],
                        use_container_width=True
                    )

                    fig = px.bar(
                        top_recommendations,
                        x="title",
                        y="Similarity Score",
                        color="Similarity Score",
                        title="Job Similarity Scores"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.caption(
                        "Similarity score measures text similarity. "
                        "It is not a probability of getting hired."
                    )

                except ValueError as error:
                    st.error(f"Unable to generate recommendations: {error}")

    st.divider()

    # DAY 6: SMART JOB MATCHING

    st.header("🎯 Smart Job Matching")

    user_matching_skills = st.text_input(
        "Enter your skills separated by commas",
        placeholder="Python, SQL, Machine Learning",
        key="matching_skills"
    )

    if st.button("Find Matching Jobs", key="matching_button"):

        current_skills = {
            skill.strip().lower()
            for skill in user_matching_skills.split(",")
            if skill.strip()
        }

        if not current_skills:

            st.warning("Please enter at least one skill.")

        else:

            matching_results = []

            for _, job in df.iterrows():

                required = set(split_skills(job["skills"]))

                matched = current_skills.intersection(required)

                score = (
                    len(matched) / len(required) * 100
                    if required else 0
                )

                matching_results.append({
                    "Job": job["title"],
                    "Company": job["company"],
                    "Location": job["location"],
                    "Matched Skills": ", ".join(sorted(matched)),
                    "Match Score": round(score, 2)
                })

            matching_df = pd.DataFrame(matching_results)

            matching_df = matching_df.sort_values(
                "Match Score",
                ascending=False
            )

            st.subheader("Best Matching Jobs")

            st.dataframe(
                matching_df.head(10),
                use_container_width=True
            )

    st.divider()

    # DAY 13: REAL-WORLD AI/ML JOB RECOMMENDATIONS

    st.header("🤖 AI/ML Job Recommendation Engine")

    if real_df.empty:

        st.warning("Real job dataset is not available.")

    else:

        ai_recommendation_jobs = filter_ai_ml_jobs(real_df)

        st.metric(
            "AI/ML Opportunities",
            len(ai_recommendation_jobs)
        )

        user_profile_skills = st.text_input(
            "Enter your skills",
            placeholder="Python, SQL, NumPy, Pandas",
            key="ai_recommendation_skills"
        )

        if st.button(
            "Find AI/ML Jobs For Me",
            key="ai_recommendation_button"
        ):

            current_skills = {
                skill.strip().lower()
                for skill in user_profile_skills.split(",")
                if skill.strip()
            }

            if not current_skills:

                st.warning("Please enter your skills.")

            elif ai_recommendation_jobs.empty:

                st.info("No AI/ML job postings are available.")

            else:

                results = []

                for _, job in ai_recommendation_jobs.iterrows():

                    required_skills = set(
                        split_skills(job["skills"])
                    )

                    matched_skills = (
                        current_skills.intersection(required_skills)
                    )

                    missing_skills = (
                        required_skills.difference(current_skills)
                    )

                    score = (
                        len(matched_skills) /
                        len(required_skills) * 100
                        if required_skills else 0
                    )

                    results.append({
                        "Job Role": job["title"],
                        "Company": job["company"],
                        "Location": job["location"],
                        "Match Score": round(score, 2),
                        "Matched Skills": ", ".join(
                            sorted(matched_skills)
                        ),
                        "Missing Skills": ", ".join(
                            sorted(missing_skills)
                        )
                    })

                results_df = pd.DataFrame(results)

                results_df = results_df.sort_values(
                    "Match Score",
                    ascending=False
                )

                st.subheader("Your Top 10 AI/ML Jobs")

                st.dataframe(
                    results_df.head(10),
                    use_container_width=True
                )

                fig = px.bar(
                    results_df.head(10),
                    x="Job Role",
                    y="Match Score",
                    color="Match Score",
                    title="Your AI/ML Job Match Scores"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Match score is based on exact skill overlap. "
                    "It is not a hiring probability."
                )

    st.caption("Job Recommendations | Days 5, 6 and 13")


# ==================================================
# PAGE 5: AI/ML INTELLIGENCE
# ==================================================

elif page == "🤖 AI/ML Intelligence":

    st.title("🤖 AI/ML Career Intelligence")

    st.write(
        "Explore AI and Machine Learning opportunities "
        "and understand the skills appearing in job postings."
    )

    st.divider()

    if real_df.empty:

        st.warning(
            "real_jobs_cleaned.csv was not found inside the data folder."
        )

    else:

        ai_market = filter_ai_ml_jobs(real_df)

        # DAY 11: AI/ML MARKET OVERVIEW

        st.header("📊 AI/ML Market Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "AI/ML Job Postings",
            len(ai_market)
        )

        col2.metric(
            "Companies",
            ai_market["company"].nunique()
        )

        col3.metric(
            "Countries",
            ai_market["country"].nunique()
        )

        st.divider()

        if not ai_market.empty:

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Top AI/ML Job Roles")

                role_counts = (
                    ai_market["title"]
                    .value_counts()
                    .head(10)
                    .reset_index()
                )

                role_counts.columns = ["Role", "Postings"]

                fig = px.bar(
                    role_counts,
                    x="Postings",
                    y="Role",
                    orientation="h",
                    title="Top AI/ML Roles"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:

                st.subheader("AI/ML Jobs by Country")

                country_counts = (
                    ai_market["country"]
                    .value_counts()
                    .reset_index()
                )

                country_counts.columns = ["Country", "Postings"]

                fig = px.pie(
                    country_counts,
                    names="Country",
                    values="Postings",
                    title="AI/ML Jobs by Country"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.divider()

            st.header("🔥 Most Mentioned AI/ML Skills")

            ai_skill_counts = get_skill_counts(ai_market)

            if ai_skill_counts:

                top_ai_skills = pd.DataFrame(
                    ai_skill_counts.most_common(15),
                    columns=["Skill", "Mentions"]
                )

                fig = px.bar(
                    top_ai_skills,
                    x="Skill",
                    y="Mentions",
                    color="Mentions",
                    title="Top 15 AI/ML Skills"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.divider()

            st.header("💰 AI/ML Salary Information")

            valid_salaries = ai_market["salary"].dropna()

            if not valid_salaries.empty:

                col1, col2 = st.columns(2)

                col1.metric(
                    "Average Recorded Salary",
                    f"{valid_salaries.mean():,.0f}"
                )

                col2.metric(
                    "Salary Records",
                    len(valid_salaries)
                )

                fig = px.histogram(
                    valid_salaries,
                    nbins=25,
                    title="AI/ML Salary Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info("No salary information is available.")

            st.divider()

            st.header("📋 AI/ML Job Postings")

            st.dataframe(
                ai_market[
                    ["title", "company", "location", "country", "skills", "salary"]
                ].head(100),
                use_container_width=True
            )

            st.caption(
                "AI/ML roles and skill demand are identified using keyword "
                "filters and text mentions in the dataset. They are not "
                "verified classifications or employer requirements."
            )

        else:

            st.info("No AI/ML-related job postings were identified.")

    st.caption("AI/ML Career Intelligence | Day 11")


# ==================================================
# END OF PROJECT
# ==================================================

st.sidebar.divider()
st.sidebar.success("Project modules loaded")

