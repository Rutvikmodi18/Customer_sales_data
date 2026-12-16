# Data Profiler: Customer Sales Analysis

An end-to-end beginner data science project covering data loading from multiple sources, tensors with NumPy, data cleaning, exploratory data analysis (univariate, bivariate, multivariate), automated profiling, and framing a machine learning problem from raw data.

## Table of Contents
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Notebook Overview](#notebook-overview)
- [Setup and How to Run](#setup-and-how-to-run)
- [Key Observations](#key-observations)
- [Assumptions](#assumptions)
- [Limitations and Future Work](#limitations-and-future-work)
- [Author](#author)

## Objectives
- Load data from multiple sources (CSV, JSON, SQL, API)
- Understand the role of tensors in machine learning
- Perform data cleaning and preprocessing
- Carry out EDA (univariate, bivariate, multivariate) with labeled visualizations
- Generate an automated profiling report
- Frame a machine learning problem from raw data

## Dataset
**File:** `data/customer_sales_data.csv`
**Size:** 150 rows, 9 columns (before preprocessing)

| Column | Type | Description |
|---|---|---|
| Customer_ID | string | Unique customer identifier (dropped during preprocessing) |
| Gender | categorical | 2 categories |
| Age | integer | Customer age (18 to 64) |
| Region | categorical | 4 regions |
| Product_Category | categorical | 5 categories |
| Units_Purchased | integer | Number of units bought |
| Price_Per_Unit | float | Price per unit (20 to 500) |
| Purchase_Date | date | Date of purchase (converted to datetime) |
| Total_Amount | float | Total purchase value |

**Added columns (synthetic):** `Income` and `Churn` are generated with `numpy.random` (seed 42) for practice. They are **not** real customer data. See [Assumptions](#assumptions).

## Project Structure
```
data-profiler-project/
├── README.md
├── Data_Profiler.ipynb      # Main notebook (Parts A to D)
├── eda_report.html          # Sweetviz automated profiling report
├── data/
│   └── customer_sales_data.csv
└── .gitignore
```

## Notebook Overview

| Part | Content |
|---|---|
| **A: Theory** | What is data analysis, steps to plan a data science project, ML problem framing (customer churn), and tensors explained with NumPy |
| **B: Data Loading** | CSV with pandas, JSON parsing, SQL (MySQL via SQLAlchemy), REST API with requests |
| **C: Cleaning** | Overview (`head`, `info`, `describe`), missing values, duplicates, datatype correction, dropping ID column, adding Income and Churn |
| **D: EDA and Profiling** | Histograms with KDE, boxplots, bar plots, KDE by churn, correlation heatmap, pair plot, Sweetviz report |

## Setup and How to Run

**1. Clone the repository**
```bash
git clone https://github.com/ravindra-data/data-profiler-project.git
cd data-profiler-project
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn sweetviz requests sqlalchemy pymysql python-dotenv jupyter
```

**3. (Optional) Configure MySQL for the SQL section**
Create a `.env` file in the project root (it is git-ignored, so credentials are never committed):
```
DB_USER=root
DB_PASSWORD=your_password_here
DB_HOST=localhost
DB_PORT=3306
DB_NAME=customer_shopping_behavior
```
The SQL section needs a local MySQL server running. All other sections run without it.

**4. Run the notebook**
```bash
jupyter notebook Data_Profiler.ipynb
```
Then choose **Kernel > Restart & Run All**. Running the last cell regenerates `eda_report.html`.

> **Python version note:** `ydata-profiling` supports Python 3.10 to 3.13 only. This project uses **Sweetviz**, which worked on the author's setup.

## Key Observations

From the Sweetviz profiling report (`eda_report.html`):

- **Data quality:** 150 rows, no missing values and no duplicate rows.
- **Age:** ranges from 18 to 64 with a mean and median of about 42, and is roughly symmetric (skew close to 0).
- **Price_Per_Unit:** ranges from 20 to 500 with a mean of about 285, and is spread fairly evenly across the range.
- **Total_Amount:** ranges from about 27 to 4,912 with a mean of about 1,495 and a median of about 1,069. The mean is above the median and the skew is positive (about 0.93), so a few large purchases pull the average up.
- **Categorical features:** Gender has 2 categories, Region 4 and Product_Category 5.

> Add 2 to 3 lines here from your own charts (heatmap, boxplots, pair plot) after writing the interpretations in the notebook.

## Assumptions
- `Income` (random integer, 20,000 to 150,000) and `Churn` (Yes with probability 0.25, No with 0.75) are **synthetic**. Any relationship between them and other columns is random and should not be interpreted as a real finding.
- Missing values in `Age` would be filled with the mean. The provided dataset has none, so no values changed.
- `Customer_ID` is dropped because it is an identifier with no predictive value.
- `Purchase_Date` is converted with `errors="coerce"`, so invalid dates would become `NaT`.
- Each customer appears once, so true churn (a repeat-purchase behavior) cannot be derived from this dataset alone.

## Limitations and Future Work
- Small dataset (150 rows), so statistical conclusions are limited.
- Add a merge/join step combining multiple sources.
- Add outlier handling, encoding and scaling.
- Add categorical count plots and a purchase-date trend.
- Replace synthetic churn with a recency-based definition and train a baseline classifier.

## Author
**Ravindra Kumar**
GitHub: [ravindra-data](https://github.com/ravindra-data)
