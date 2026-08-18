# 🔎 AI Root Cause Analysis Agent

An interactive business analytics application that accepts a CSV dataset, automatically profiles the data, discovers business problems, performs root-cause analysis, creates visualizations, classifies business metrics as calculated / ML-predictable / not predictable, and provides an AI Analyst chatbot for questions about the uploaded dataset.

## 🚀 What the Project Does

The application is designed to work with different business CSV datasets rather than only one fixed dataset.

### Main pipeline

```text
CSV Upload
    ↓
Automatic Data Profiling
    ↓
Column / Business Metric Detection
    ↓
Executive KPI Calculation
    ↓
Root Cause Analysis
    ↓
Visualization
    ↓
Formula Detection
    ↓
ML Predictability Analysis
    ↓
Feature Driver Analysis
    ↓
AI Analyst Chatbot
    ↓
Exportable Report
```

## ✨ Features

### 1. CSV Upload

Users can upload a CSV directly through the Streamlit dashboard.

The system attempts to automatically understand columns such as:

- Revenue / Sales
- Profit
- Quantity
- Discount
- Selling Price
- Cost Price
- Customer ID
- Product ID
- Date
- Category / Status / Payment fields

The analyzer uses flexible column aliases so it is not tied to one exact column naming convention.

### 2. Automatic Data Profiling

The application detects:

- Number of rows
- Number of columns
- Numeric columns
- Categorical columns
- Date / datetime columns
- Missing values
- Duplicate rows
- Unique values
- Basic data quality information

### 3. Executive Overview

The dashboard provides business KPIs when the corresponding information exists in the uploaded dataset:

- Revenue
- Profit
- Profit Margin
- Records
- Average Discount
- Negative Profit Rows

If a metric cannot be reliably calculated because the required column is missing, the dashboard should not invent a value.

### 4. Root Cause Analysis

The analyzer searches for data-driven business problems.

Examples include:

- Negative profitability
- Discounting associated with lower profitability
- Significant numerical outliers
- Low-margin products
- Concentration / exposure problems
- Other relationships supported by the uploaded data

Each detected root cause includes:

- Root cause
- Evidence
- Severity
- Impact when available

### 5. Visual Analytics

The dashboard provides interactive Plotly visualizations:

- Numeric distributions
- Box plots / outlier analysis
- Category analysis
- Correlation matrix
- Numeric relationship / scatter plots
- Time-series analysis

Charts are generated from the actual uploaded dataframe.

### 6. Smart Prediction Engine

The prediction engine is designed to distinguish between three types of business metrics:

#### CALCULATED

A metric is classified as calculated when a reliable mathematical formula can be validated against the dataset.

For example:

```text
Revenue = Quantity × Selling Price × (1 - Discount)
```

and:

```text
Profit = Revenue - (Quantity × Cost Price)
```

The engine validates the formula against the actual rows instead of blindly assuming that the formula is correct.

#### ML-PREDICTABLE

A metric is classified as ML-PREDICTABLE when an ML model can explain enough of its variation using independent, leakage-protected features.

The engine reports:

- R²
- MAE
- RMSE
- Model quality
- Features used
- Top feature drivers

#### NOT PREDICTABLE

A metric is classified as NOT PREDICTABLE when the available independent variables do not provide enough predictive power.

This is important because the system should not claim that every business metric can be predicted accurately.

### 7. Leakage Protection

The prediction engine avoids using the target itself as a feature.

It also protects identifier columns such as:

- Customer_ID
- Order_ID
- Product_ID

Derived metrics that would directly reveal the target are also excluded where appropriate.

This reduces the risk of misleadingly high model performance.

### 8. AI Analyst Chatbot

The dashboard contains an AI Analyst interface.

Example questions:

```text
What is the total revenue?

What are the biggest root causes?

What is causing the profit problem?

How are discounts affecting the business?

Which metrics can be predicted?

What should management do first?
```

The chatbot receives the current analysis context so answers are based on the uploaded dataset and generated analysis.

> Note: the current project environment did not have the `openai` Python package installed when the project was being configured. Therefore, do not describe the current implementation as using the OpenAI API unless an OpenAI/LLM integration is actually enabled in `chatbot.py`.

## 🧠 Machine Learning

The project uses `scikit-learn` for the prediction engine.

The current prediction approach uses preprocessing for:

- Numeric features
- Categorical features

and evaluates regression models using:

- R²
- MAE
- RMSE

The project focuses on deciding **whether a target is actually predictable**, rather than forcing an ML prediction for every column.

## 📊 Visualization

The project uses:

- `Plotly`
- `Plotly Express`
- `Plotly Graph Objects`

The dashboard uses a dark analytics interface designed for better readability.

## 🛠️ Technology Stack

### Programming Language

- Python 3

### Dashboard

- Streamlit

### Data Analysis

- pandas
- NumPy

### Machine Learning

- scikit-learn

### Visualization

- Plotly
- Matplotlib / Seaborn are available in the environment for analysis notebooks

### Development / Analysis

- Jupyter Notebook
- JupyterLab

### Data / Model Utilities

- joblib
- scipy
- openpyxl

## 📁 Project Structure

```text
AI-Root-Cause-Analysis-Agent/
│
├── app/
│   ├── app.py
│   ├── analyzer.py
│   ├── chatbot.py
│   └── predictor.py
│
├── src/
│   ├── data_profiler.py
│   ├── root_cause_engine.py
│   └── reporting.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_Data_Generation.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_customer_analysis.ipynb
│   ├── 05_product_analysis.ipynb
│   └── 06_root_cause_experiments.ipynb
│
├── models/
│
├── outputs/
│   └── reports/
│
├── tests/
│
├── .venv/
│
└── README.md
```

## ▶️ Installation

Create and activate the virtual environment:

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

If `requirements.txt` has not been created yet:

```powershell
python -m pip freeze > requirements.txt
```

## ▶️ Run the Dashboard

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Then open:

```text
http://localhost:8501
```

## 🧪 Test the Analyzer

Example:

```powershell
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'app'); from analyzer import analyze_csv; r=analyze_csv(r'data\raw\orders.csv'); print(r['kpis']); print(r['root_causes'].to_string(index=False))"
```

## 🤖 Test the Prediction Engine

```powershell
.\.venv\Scripts\python.exe app\predictor.py data\raw\orders.csv
```

## 📄 Existing Reporting Pipeline

The original analysis pipeline contains:

```text
src/data_profiler.py
        ↓
src/root_cause_engine.py
        ↓
src/reporting.py
```

The newer interactive application is built around:

```text
app/analyzer.py
app/predictor.py
app/chatbot.py
app/app.py
```

This separates the reusable analysis logic from the Streamlit user interface.

## 📦 Recommended GitHub Files

Commit:

```text
app/
src/
notebooks/
tests/
README.md
requirements.txt
.gitignore
```

Do NOT normally commit:

```text
.venv/
__pycache__/
*.pyc
outputs/_uploaded_analysis.csv
large raw datasets
secrets / API keys
.env
```

If the raw datasets are large or contain sensitive information, keep them outside GitHub or use Git LFS / an appropriate data repository.

## 🔐 Environment Variables

If an LLM provider is connected later, store credentials in `.env` rather than hard-coding them.

Example:

```text
OPENAI_API_KEY=your_key_here
```

Never commit API keys to GitHub.

## 🔮 Future Improvements

Planned improvements can include:

- Real LLM-powered business reasoning
- Natural-language SQL/data querying
- Forecasting
- Scenario simulation
- What-if profit analysis
- Price / discount optimization
- Product-level recommendations
- Automated PDF reports
- More robust time-series forecasting
- Model persistence
- Authentication
- Cloud deployment
- GitHub Actions CI/CD
- Automated tests

## ⚠️ Important ML Limitation

High R² does not automatically mean a model is useful for future decision-making.

The prediction engine therefore attempts to:

1. Detect formulas first.
2. Remove target leakage.
3. Exclude identifier columns.
4. Train only when independent features are available.
5. Evaluate model quality.
6. Mark weak targets as `NOT PREDICTABLE`.

Predictions should be validated with business/domain knowledge before being used for real decisions.

## 👨‍💻 Author

AI Root Cause Analysis Agent — business analytics, root-cause discovery, visualization, prediction analysis, and AI-assisted investigation.
