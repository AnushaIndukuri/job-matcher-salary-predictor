DATA_PATH = "Data/"
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from collections import Counter
import time

# Create output/model folders if they do not already exist
os.makedirs("Outputs", exist_ok=True)
os.makedirs("Models", exist_ok=True)

print("JOB MATCHER & SALARY PREDICTOR")
print("=" * 40)

# Load LinkedIn dataset
jobs = pd.read_csv(os.path.join(DATA_PATH, "job_postings.csv"))

# ==========================================
# COMPANY NAME INTEGRATION
# ==========================================

# All CSV files are in the outer Data folder:
# archive (6)/Data/companies.csv
companies = pd.read_csv(os.path.join(DATA_PATH, "companies.csv"))

print("\\nCompany Dataset Columns:")
print(companies.columns.tolist())

# Check required columns before merging
required_company_columns = {"company_id", "name"}
if not required_company_columns.issubset(companies.columns):
    raise ValueError(
        "companies.csv must contain 'company_id' and 'name' columns. "
        f"Found: {companies.columns.tolist()}"
    )

if "company_id" not in jobs.columns:
    raise ValueError("job_postings.csv does not contain a company_id column.")

# Build a clean lookup table from company_id to company name
company_details = companies[["company_id", "name"]].copy()
company_details["company_id"] = pd.to_numeric(
    company_details["company_id"], errors="coerce"
)
company_details["name"] = company_details["name"].astype("string").str.strip()
company_details = company_details.dropna(subset=["company_id"])
company_details = company_details.drop_duplicates(subset=["company_id"])

company_details.rename(
    columns={"name": "_company_name_lookup"},
    inplace=True
)

jobs["company_id"] = pd.to_numeric(
    jobs["company_id"], errors="coerce"
)

# Avoid creating company_name_x / company_name_y if a name column exists
jobs = jobs.merge(
    company_details,
    on="company_id",
    how="left",
    validate="many_to_one"
)

if "company_name" in jobs.columns:
    jobs["company_name"] = jobs["company_name"].fillna(
        jobs["_company_name_lookup"]
    )
else:
    jobs["company_name"] = jobs["_company_name_lookup"]

jobs["company_name"] = (
    jobs["company_name"]
    .astype("string")
    .str.strip()
    .replace("", pd.NA)
    .fillna("Company Not Disclosed")
)

jobs.drop(columns=["_company_name_lookup"], inplace=True)

print("\\nCompany names integrated successfully!")
print(jobs[["title", "company_name"]].head(10))
print(
    "Company Not Disclosed count:",
    (jobs["company_name"] == "Company Not Disclosed").sum()
)

print("\nDataset loaded successfully!")

print("\nDataset Shape:")
print(jobs.shape)

print("\nFirst 5 Job Records:")
print(jobs.head())

print("\nColumn Names:")
print(jobs.columns.tolist())

print("\nMissing Values:")
print(jobs.isnull().sum())

print("\nSTEP 1 COMPLETED!")


# ==========================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns

print("\n========== EDA STARTED ==========")

# 1. Dataset information
print("\nDataset Information:")
jobs.info()

# 2. Statistical summary
print("\nStatistical Summary:")
print(jobs.describe())

# 3. Check duplicate records
print("\nDuplicate Records:")
print(jobs.duplicated().sum())

# 4. Check missing values
print("\nMissing Values:")
print(jobs.isnull().sum())

# 5. Check salary columns
salary_columns = [
    col for col in jobs.columns
    if "salary" in col.lower() or "pay_period" in col.lower()
]

print("\nSalary Related Columns:")
print(salary_columns)

# 6. Salary distribution
if "med_salary" in jobs.columns:

    salary_data = jobs["med_salary"].dropna()

    plt.figure(figsize=(10, 5))
    sns.histplot(salary_data, kde=True, bins=30)

    plt.title("Salary Distribution")
    plt.xlabel("Salary")
    plt.ylabel("Number of Jobs")

    plt.tight_layout()
    plt.savefig("Outputs/salary_distribution.png")
    plt.show()

# 7. Experience level analysis
if "formatted_experience_level" in jobs.columns:

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=jobs,
        y="formatted_experience_level",
        order=jobs["formatted_experience_level"].value_counts().index
    )

    plt.title("Jobs by Experience Level")
    plt.xlabel("Number of Jobs")
    plt.ylabel("Experience Level")

    plt.tight_layout()
    plt.savefig("Outputs/experience_levels.png")
    plt.show()

print("\n========== EDA COMPLETED ==========")


# ==========================================
# STEP 3: NLP - SKILL EXTRACTION
# ==========================================

import re
from collections import Counter

print("\n========== NLP SKILL EXTRACTION ==========")

# Load job skills dataset
job_skills = pd.read_csv(os.path.join(DATA_PATH, "job_skills.csv"))

print("\nJob Skills Dataset:")
print(job_skills.head())

# Define skills for keyword extraction
skill_keywords = [
    "Python", "Java", "JavaScript", "SQL",
    "Machine Learning", "Deep Learning",
    "Artificial Intelligence", "Data Science",
    "Data Analysis", "Power BI", "Tableau",
    "Excel", "Pandas", "NumPy", "TensorFlow",
    "PyTorch", "NLP", "HTML", "CSS",
    "React", "Node.js", "AWS", "Azure",
    "Docker", "Kubernetes", "Git",
    "Communication", "Project Management",
    "Leadership", "Statistics", "Data Visualization",
    "Flask", "Django", "MongoDB", "MySQL",
    "PostgreSQL", "REST API", "Agile", "Linux"
]

# Function to extract skills from text
def extract_skills(description):

    if pd.isna(description):
        return []

    description = str(description).lower()

    extracted = []

    for skill in skill_keywords:

        pattern = r'(?<!\w)' + re.escape(skill.lower()) + r'(?!\w)'

        if re.search(pattern, description):
            extracted.append(skill)

    return extracted


# Apply skill extraction to job descriptions
jobs["extracted_skills"] = jobs["description"].apply(extract_skills)

# Count frequently occurring skills
all_skills = []

for skills in jobs["extracted_skills"]:
    all_skills.extend(skills)

skill_counts = Counter(all_skills)

print("\nTop 20 Extracted Skills:")

for skill, count in skill_counts.most_common(20):
    print(skill, ":", count)


# Join actual LinkedIn job skills using job_id
job_skills_grouped = (
    job_skills.groupby("job_id")["skill_abr"]
    .apply(lambda x: ", ".join(x.dropna().astype(str).unique()))
    .reset_index()
)

jobs = jobs.merge(
    job_skills_grouped,
    on="job_id",
    how="left"
)

# Save extracted skills
os.makedirs("Outputs", exist_ok=True)

jobs.to_csv(
    "Outputs/jobs_with_extracted_skills.csv",
    index=False
)

# Visualize top skills
top_skills = skill_counts.most_common(15)

if top_skills:

    skill_names = [x[0] for x in top_skills]
    skill_values = [x[1] for x in top_skills]

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=skill_values,
        y=skill_names
    )

    plt.title("Top 15 Skills in LinkedIn Job Postings")
    plt.xlabel("Number of Job Postings")
    plt.ylabel("Skills")

    plt.tight_layout()

    plt.savefig("Outputs/top_skills.png")
    plt.show()

print("\nExtracted skills saved successfully!")
print("\n========== STEP 3 COMPLETED ==========")


# ==========================================
# STEP 4: SALARY PREDICTION
# LINEAR REGRESSION
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

print("\n========== STEP 4: SALARY PREDICTION ==========")

# Create salary column using available salary information
if "med_salary" in jobs.columns:
    jobs["target_salary"] = pd.to_numeric(
        jobs["med_salary"], errors="coerce"
    )
else:
    jobs["target_salary"] = np.nan

# Use minimum and maximum salary when median salary is unavailable
if "min_salary" in jobs.columns and "max_salary" in jobs.columns:
    min_sal = pd.to_numeric(jobs["min_salary"], errors="coerce")
    max_sal = pd.to_numeric(jobs["max_salary"], errors="coerce")

    jobs["target_salary"] = jobs["target_salary"].fillna(
        (min_sal + max_sal) / 2
    )

# Keep records with valid salary
salary_data = jobs.dropna(subset=["target_salary"]).copy()

# Remove invalid salary values
salary_data = salary_data[
    (salary_data["target_salary"] > 0) &
    (salary_data["target_salary"] < 2000000)
]

print("\nSalary Records:", len(salary_data))

# Select input features
salary_data["title"] = salary_data["title"].fillna("Unknown")
salary_data["location"] = salary_data["location"].fillna("Unknown")

X = salary_data[["title", "location"]]
y = salary_data["target_salary"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "title",
            TfidfVectorizer(max_features=500),
            "title"
        ),
        (
            "location",
            OneHotEncoder(handle_unknown="ignore"),
            ["location"]
        )
    ]
)

# Build Linear Regression model
salary_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Train model
salary_model.fit(X_train, y_train)

# Predict salaries
y_pred = salary_model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# Save trained model
os.makedirs("Models", exist_ok=True)

joblib.dump(
    salary_model,
    "Models/salary_model.pkl"
)

print("\nSalary model saved successfully!")

# Actual vs predicted graph
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Salary")

plt.tight_layout()
plt.savefig("Outputs/salary_prediction.png")
plt.show()

print("\n========== STEP 4 COMPLETED ==========")


# ==========================================
# STEP 5: JOB SENIORITY CLASSIFICATION
# ==========================================

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

print("\n========== STEP 5: CLASSIFICATION ==========")

# Create seniority labels from job experience level
def classify_seniority(level):

    if pd.isna(level):
        return None

    level = str(level).lower()

    if any(word in level for word in ["entry", "intern", "junior"]):
        return "Entry-level"

    elif any(word in level for word in ["senior", "director", "executive"]):
        return "Senior"

    else:
        return None


jobs["seniority"] = jobs["formatted_experience_level"].apply(
    classify_seniority
)

# Keep only classified records
classification_data = jobs.dropna(subset=["seniority"]).copy()

print("\nSeniority Distribution:")
print(classification_data["seniority"].value_counts())

# Prepare input features
classification_data["title"] = classification_data["title"].fillna("")
classification_data["description"] = classification_data["description"].fillna("")
classification_data["location"] = classification_data["location"].fillna("Unknown")

X = classification_data[["title", "description", "location"]]
y = classification_data["seniority"]

# Check sufficient data
if y.nunique() < 2 or y.value_counts().min() < 2:
    print("Not enough records in both classes.")
else:

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Text and location preprocessing
    preprocessor = ColumnTransformer([
        (
            "description",
            TfidfVectorizer(max_features=1000, ngram_range=(1, 2)),
            "description"
        ),
        (
            "title",
            TfidfVectorizer(max_features=300),
            "title"
        ),
        (
            "location",
            OneHotEncoder(handle_unknown="ignore"),
            ["location"]
        )
    ])

    # Three classification algorithms
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42
        )
    }

    results = {}
    best_accuracy = -1
    best_model = None
    best_name = None

    for name, algorithm in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", algorithm)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results[name] = accuracy

        print("\n", name)
        print("Accuracy:", round(accuracy * 100, 2), "%")

        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = pipeline
            best_name = name

    # Save best model
    if best_model is not None:

        os.makedirs("Models", exist_ok=True)

        joblib.dump(
            best_model,
            "Models/seniority_model.pkl"
        )

        print("\nBest Algorithm:", best_name)
        print("Best Accuracy:", round(best_accuracy * 100, 2), "%")
        print("Classification model saved successfully!")

    # Compare algorithms visually
    plt.figure(figsize=(9, 5))

    sns.barplot(
        x=list(results.keys()),
        y=[v * 100 for v in results.values()]
    )

    plt.title("Classification Algorithm Comparison")
    plt.ylabel("Accuracy (%)")
    plt.xlabel("Algorithm")
    plt.xticks(rotation=15)

    plt.tight_layout()
    plt.savefig("Outputs/classification_comparison.png")
    plt.show()

print("\n========== STEP 5 COMPLETED ==========")

# ==========================================
# STEP 6: RESUME AND JOB MATCHING
# TF-IDF + COSINE SIMILARITY
# ==========================================

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("\n========== STEP 6: JOB MATCHING ==========")

# Prepare job descriptions
jobs["title"] = jobs["title"].fillna("")
jobs["description"] = jobs["description"].fillna("")
jobs["location"] = jobs["location"].fillna("Unknown")

# Combine title and description
jobs["job_text"] = (
    jobs["title"] + " " + jobs["description"]
)

# Function to match resume with jobs
def match_resume(resume_text, top_n=5):

    # Convert job descriptions into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2)
    )

    job_vectors = vectorizer.fit_transform(
        jobs["job_text"]
    )

    # Convert resume into TF-IDF vector
    resume_vector = vectorizer.transform(
        [resume_text]
    )

    # Calculate similarity
    similarity_scores = cosine_similarity(
        resume_vector,
        job_vectors
    ).flatten()

    # Get top matching jobs
    top_indices = similarity_scores.argsort()[::-1][:top_n]

    results = jobs.iloc[top_indices].copy()

    results["match_percentage"] = (
        similarity_scores[top_indices] * 100
    ).round(2)

    return results


# Enter candidate resume
resume_text = input(
    "\nPaste your resume text here:\n"
)

# Generate top five matches
matching_jobs = match_resume(resume_text)

print("\n========== TOP 5 MATCHING JOBS ==========")

for index, (_, row) in enumerate(
    matching_jobs.iterrows(), start=1
):

    print("\nJob Rank:", index)
    print("Job Title:", row["title"])
    print("Company:", row["company_name"])
    print("Location:", row["location"])
    print("Match Percentage:", row["match_percentage"], "%")

# Save results
matching_jobs.to_csv(
    "Outputs/final_job_matches.csv",
    index=False
)

print("\nJob matching results saved successfully!")

print("\n========== STEP 6 COMPLETED ==========")

# ==========================================
# STEP 7: GEMINI AI JOB EXPLANATION
# ==========================================

from google import genai

print("\n========== STEP 7: GEMINI AI ==========")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Gemini API key not found.")
    print("Please configure GEMINI_API_KEY in PowerShell.")

else:
    client = genai.Client(api_key=api_key)
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    def generate_job_explanation(resume, job):

        job_title = job["title"]
        company = job["company_name"]
        description = str(job["description"])[:4000]

        prompt = f"""
You are an intelligent AI career assistant.

Analyze the candidate's resume against this job.

CANDIDATE RESUME:
{resume}

JOB TITLE:
{job_title}

COMPANY:
{company}

JOB DESCRIPTION:
{description}

Provide the following:

1. Why this job matches the candidate.
2. Matching technical skills.
3. Missing technical skills.
4. Skills the candidate should learn.
5. Suggestions to improve the resume.

Give a detailed but simple professional explanation.
Do not invent candidate qualifications.
"""

      
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt
        )

        return response.text


    print("\nGenerating AI explanations for Top 5 jobs...")
    
successful_explanations = 0

for index, (_, job) in enumerate(
    matching_jobs.iterrows(), start=1
):

    print("\n" + "=" * 50)
    print("JOB RANK:", index)
    print("JOB TITLE:", job["title"])
    print("COMPANY:", job["company_name"])
    print("MATCH:", job["match_percentage"], "%")

    for attempt in range(3):
        try:
            explanation = generate_job_explanation(
                resume_text,
                job
            )

            print("\nGEMINI AI EXPLANATION:")
            print(explanation)

            successful_explanations += 1
            break

        except Exception as error:
            print("\nGemini API Error:", error)

            if attempt < 2:
                wait_time = 30 * (attempt + 1)
                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                print("Could not generate this explanation.")

    time.sleep(10)

print("\nSuccessful explanations:",
      successful_explanations, "out of", len(matching_jobs))

if successful_explanations == len(matching_jobs):
    print("\nALL 5 GEMINI EXPLANATIONS GENERATED!")
else:
    print("\nSome explanations could not be generated.")

print("\n========== STEP 7 FINISHED ==========")
