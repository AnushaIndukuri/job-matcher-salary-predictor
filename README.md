
# Job Matcher & Salary Predictor

An AI-powered job recommendation and salary prediction system using LinkedIn job postings, Machine Learning, NLP and Google Gemini.

## Project Overview

This project helps candidates identify suitable job opportunities by analyzing their resume and matching it with job descriptions.

## Features

1. Exploratory Data Analysis (EDA)
2. NLP-based skill extraction
3. Salary prediction using Linear Regression
4. Job seniority classification
5. Resume and job matching using TF-IDF and Cosine Similarity
6. Top 5 job recommendations
7. Gemini AI-powered job explanations
8. Missing skill identification and career recommendations

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Linear Regression
- Logistic Regression
- Random Forest
- Gradient Boosting
- Google Gemini API

## Project Structure

```text
Job-Matcher-Salary-Predictor/
│
├── Data/
├── Models/
├── Outputs/
├── main.py
├── check_models.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the required CSV datasets inside the Data folder.

## Gemini API Configuration

Set your Gemini API key as an environment variable.

PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

## Run the Project

```bash
python main.py
```

Enter your resume when prompted.

## Output

The system generates:

- Top 5 matching jobs
- Company names and locations
- Resume-job match percentages
- Predicted salary
- Predicted job seniority
- Gemini AI explanations
- Matching and missing skills

## Author

Developed as a Machine Learning, NLP and Generative AI project.
