# 🎯 Lead Scoring Edtech Sales Case Study
**Logistic Regression · Feature Engineering · GLM · RFE · VIF · scikit-learn · statsmodels**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-GLM-green)](https://www.statsmodels.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)](https://jupyter.org/)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen)]()
[![Version](https://img.shields.io/badge/Version-2.0-E8833A)](version-2/)

---

## 📑 Table of Contents

1. [Version 2: leak-free, cross-validated, explainable](#version-2)
2. [Project Overview](#project-overview) *(Version 1)*
3. [Problem Statement](#problem-statement)
4. [Technical Approach](#technical-approach)
   - [Data Cleaning & Preprocessing](#data-cleaning)
   - [Exploratory Data Analysis (EDA)](#eda)
   - [Feature Engineering & Data Preparation](#feature-engineering)
   - [Model Building — Iterative Logistic Regression (GLM)](#model-building)
   - [Final Model — Logistic Equation](#final-model)
   - [Model Evaluation](#model-evaluation)
5. [Key Insights & Business Recommendations](#insights)
   - [Top Predictors of Conversion](#positive-predictors)
   - [Top Predictors of Non-Conversion](#negative-predictors)
   - [Scenario-Based Sales Strategy](#sales-strategy)
6. [Tech Stack](#tech-stack)
7. [Getting Started](#getting-started)
   - [Prerequisites](#prerequisites)
   - [Run the Notebook](#run-notebook)
8. [Results Summary](#results-summary)
9. [Author](#author)
10. [License](#license)

---

<a id="version-2"></a>
## 🆕 Version 2: leak-free, cross-validated, explainable

Revisiting this project, I found that the v1 model's 0.97 AUC was inflated by **target leakage**: its strongest features were `Tags` that the sales team types in *after* calling a lead. Version 2 rebuilds the model using only what is known when a lead arrives.

| | Version 1 | Version 2 |
|---|---|---|
| Features | Included sales-entered `Tags` | Only what is known when the lead arrives |
| Preprocessing | Done before the train/test split | Inside a scikit-learn `Pipeline`, fit on training folds only |
| Validation | One split, training-set headline | 5-fold stratified CV plus an untouched test set |
| Models | Logistic regression | Logistic regression vs XGBoost |
| Explainability | Global coefficients | SHAP reasons for every lead |
| Test AUC | 0.976 (leaky) | **0.868** (honest), 5-fold CV 0.881 |

**Business result:** calling the top 20% of scored leads converts at about **86%**, versus a 38.5% baseline; the top 30% converts at about 79%.

**Files in [`version-2/`](version-2/):**
- [`Lead_Scoring_v2.ipynb`](version-2/Lead_Scoring_v2.ipynb): the full v2 notebook (cleaning, Pipeline, CV, XGBoost, lift, calibration, SHAP)
- [`Presentation V2 Lead Scoring.pdf`](<version-2/Presentation V2 Lead Scoring.pdf>): 14-slide deck on what I found and how I fixed it
- [`requirements.txt`](version-2/requirements.txt): library versions for the v2 notebook
- [`figures/`](version-2/figures/): SHAP and calibration charts

To run it: `pip install -r version-2/requirements.txt`, put `Leads.csv` (the X Education dataset) next to the notebook, and run all cells.

The original Version 1 work below is kept as it was, for comparison.

---

<a id="project-overview"></a>
## 📌 Project Overview

X Education, an online course platform, generates thousands of leads but struggled with a **~30% lead conversion rate** — far below its target of **80%**. The business challenge: the sales team was spending equal time on all leads, most of which would never convert.

This project builds an end-to-end **machine learning lead scoring system** using Logistic Regression to assign each lead a score between 0–100, reflecting its probability of conversion. High-scoring leads ("Hot Leads") are prioritized for immediate follow-up, enabling the sales team to work smarter and dramatically improve conversion outcomes.

**The result:** A final model achieving **92.89% accuracy**, **AUC-ROC of 0.97**, **91.8% precision**, and **89.3% recall** on a dataset of ~9,000 leads — well exceeding the CEO's 80% conversion target.

---

<a id="problem-statement"></a>
## 🧠 Problem Statement

| Metric | Value |
|---|---|
| Leads generated | ~9,000 |
| Baseline conversion rate | ~30% |
| CEO target conversion rate | 80% |
| Model accuracy achieved | **92.89%** |
| AUC-ROC | **0.97** |

Without a prioritization mechanism, the sales team contacted all leads indiscriminately — wasting resources on unlikely converters and missing high-probability prospects. The goal: **build a model that ranks leads by conversion likelihood and assign actionable lead scores (0–100).**

---

<a id="technical-approach"></a>
## 🔬 Technical Approach

<a id="data-cleaning"></a>
### 1. Data Cleaning & Preprocessing

The raw dataset contained 37 columns and ~9,000 records with significant missing data and noise:

- **Dropped columns with >40% missing values**: `Asymmetrique Activity/Profile Index/Score`, `Lead Quality`, `Lead Profile`, `How did you hear about X Education` — these columns were either sales-team-assigned after calls (no predictive value) or too sparse.
- **Imputed remaining nulls**: `Total Visits` and `Page Views Per Visit` → median; `Last Activity` → mode; `What is your current occupation` → new "Other" category.
- **Feature engineering on `Specialization`**: 37% missing values handled by introducing an "Others" category, preserving ~2,400 records that would otherwise be dropped.
- **Removed unique-identifier columns**: `Prospect ID` and `Lead Number` (no predictive signal).
- **Standardized categorical inconsistencies**: e.g., "google" → "Google" in Lead Source.

After cleaning: **30 columns retained**, no records dropped for missingness below 40% threshold.

<a id="eda"></a>
### 2. Exploratory Data Analysis (EDA)

**Univariate Analysis:**
- Target variable `Converted`: 38.5% positive class (imbalanced but workable).
- After univariate filtering, 26 low-signal columns removed (near-zero variance, no correlation with target).
- Final feature set for modeling: **12 columns**.

**Bivariate Analysis:**
- `Total Time Spent on Website` showed the strongest correlation with conversion (r = 0.36).
- `TotalVisits` and `Page Views Per Visit` are highly collinear (r = 0.77) — addressed during feature selection.
- Pair plots confirmed: as visit depth and website engagement increase, conversion probability increases.

**Correlation Heatmap Key Findings:**
- `Page Views Per Visit` negatively correlated with `Converted` (-0.005) — minimal direct signal.
- `Total Time Spent on Website` retained as the primary behavioral engagement feature.

<a id="feature-engineering"></a>
### 3. Feature Engineering & Data Preparation

- **Dummy encoding**: Converted all categorical variables into binary dummy variables → dataset expanded to **81 columns**.
- **Feature scaling**: Applied `StandardScaler` to numerical features (`TotalVisits`, `Total Time Spent on Website`, `Page Views Per Visit`) to normalize scale disparities before GLM fitting.
- **Train/Test split**: 70% training / 30% test, stratified.

<a id="model-building"></a>
### 4. Model Building — Iterative Logistic Regression (GLM)

Used `statsmodels.GLM` with `Binomial` family (logit link) for interpretable coefficient analysis. Feature selection was performed iteratively across **9 model versions** using two complementary techniques:

| Technique | Purpose |
|---|---|
| **RFE** (Recursive Feature Elimination) | Initial pass — selected top 20 features from 81 using sklearn `LogisticRegression` as estimator |
| **VIF** (Variance Inflation Factor) | Multicollinearity detection — dropped features with VIF > 5 iteratively |
| **p-value pruning** | Statistical significance testing — dropped features with high p-values across Models 1–8 |

**Eliminated across iterations**: `Tags_wrong number given`, `Tags_Not doing further education`, `Lead Source_Facebook`, `Tags_invalid number`, `Last Notable Activity_Had a Phone Conversation`, `Last Notable Activity_Email Link Clicked`, `Tags_switched off`, `Last Notable Activity_Olark Chat Conversation`.

**Final Model (Model 9):** 12 variables + 1 constant. All p-values = 0. All VIF values within acceptable range.

<a id="final-model"></a>
### 5. Final Model — Logistic Equation

```
Lead Score ∝
  10.9851 × Tags_Lost to EINS
+ 9.2047  × Tags_Closed by Horizon
+ 5.3743  × Tags_Will revert after reading the email
+ 2.6362  × Tags_Busy
+ 1.9729  × Last Activity_SMS Sent
+ 1.6948  × Lead Origin_Lead Add Form
+ 1.2544  × Occupation_Working Professional
+ 0.9371  × Total Time Spent on Website
- 1.1699  × Tags_Ringing
- 1.3787  × Last Notable Activity_Modified
- 1.8118  × Last Activity_Email Bounced
- 3.7292  × Occupation_Other
```

Lead scores (0–100) were computed from predicted probabilities: `Lead Score = round(probability × 100)`.

<a id="model-evaluation"></a>
### 6. Model Evaluation

#### Training Set Performance

| Metric | Value |
|---|---|
| Accuracy | **92.89%** |
| Sensitivity (Recall) | **89.33%** |
| Specificity | **95.07%** |
| Precision (PPV) | **91.8%** |
| Negative Predictive Value | **93.5%** |
| False Positive Rate | **4.9%** |
| AUC-ROC | **0.97** |

**Optimal cutoff probability**: 0.38 (selected from sensitivity-specificity tradeoff curve)

#### Confusion Matrix (Training)

|  | Predicted: Not Converted | Predicted: Converted |
|---|---|---|
| **Actual: Not Converted** | 3,805 (TN) | 197 (FP) |
| **Actual: Converted** | 263 (FN) | 2,203 (TP) |

#### Test Set Performance

| Metric | Value |
|---|---|
| Accuracy | **91.85%** |
| Sensitivity | **96.07%** |
| Specificity | **89.08%** |

The slight drop from train → test confirms the model generalizes well without significant overfitting.

---

<a id="insights"></a>
## 📊 Key Insights & Business Recommendations

<a id="positive-predictors"></a>
### Top Predictors of Conversion (Positive Coefficients)

1. **Tags: Lost to EINS** (coeff: 10.98) — Leads previously lost to a competitor who re-engage show the highest conversion signal.
2. **Tags: Closed by Horizon** (coeff: 9.20) — Leads with this tag are highly actionable.
3. **Tags: Will revert after reading the email** (coeff: 5.37) — Self-reported intent to follow up is a strong signal; prioritize immediate callback.
4. **Working Professionals** — Higher financial readiness and course-fit than unspecified occupation groups.
5. **Total Time Spent on Website** — Website engagement is a reliable behavioral conversion proxy.
6. **SMS Sent as Last Activity** — Indicates recent engagement; SMS-responsive leads convert at higher rates.

<a id="negative-predictors"></a>
### Top Predictors of Non-Conversion (Negative Coefficients)

- **Occupation: Other** (coeff: -3.73) — Ambiguous occupational context correlates with low conversion.
- **Last Activity: Email Bounced** (coeff: -1.81) — Invalid or unreachable contact.
- **Tags: Ringing** (coeff: -1.17) — Unresponsive on calls; low priority.

<a id="sales-strategy"></a>
### Scenario-Based Sales Strategy

**Scenario 1 — Aggressive Mode (Intern Season):** When the team scales up, focus all outreach on Working Professionals, high website engagement leads, SMS-responsive leads, and management specialization tracks (Finance, HR, Marketing, Operations Management). Introduce time-limited enrollment incentives to accelerate decisions.

**Scenario 2 — Conservation Mode (Target Already Met):** Deprioritize phone calls entirely. Shift to automated email nurturing for mid-tier leads. Ignore leads tagged "Ringing," "Might be," or "Worst." Reserve calls only for top-decile lead scores (80+).

---

<a id="tech-stack"></a>
## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Manipulation | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | scikit-learn (LogisticRegression, RFE, StandardScaler, metrics) |
| Statistical Modeling | statsmodels (GLM, Binomial family) |
| Notebook | Jupyter Notebook |
| Evaluation | Confusion Matrix, ROC-AUC, Precision-Recall Curve, Sensitivity/Specificity tradeoff |

---

<a id="getting-started"></a>
## 🚀 Getting Started

<a id="prerequisites"></a>
### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels jupyter
```

<a id="run-notebook"></a>
### Run the Notebook

```bash
git clone https://github.com/smtypradhan/ML_for_eCommerce_Leads_Scoring.git
cd ML_for_eCommerce_Leads_Scoring
jupyter notebook "1__Jupyter_Notebook__python_code__Lead_Scoring_Case_Study.ipynb"
```

The notebook is self-contained and runs sequentially from data loading through model evaluation and lead score generation.

---

<a id="results-summary"></a>
## 📈 Results Summary

- ✅ Converted a **30% baseline conversion rate** into a model targeting **80%+** — exceeding the CEO's goal
- ✅ **92.89% accuracy** on training data, **91.85%** on held-out test data
- ✅ **AUC-ROC = 0.97** — near-perfect discriminatory power
- ✅ **0–100 lead scores** generated for every lead in the dataset
- ✅ **12-variable parsimonious model** selected after 9 iterative GLM refinements using RFE + VIF + p-value pruning
- ✅ Actionable sales playbooks derived for both aggressive and conservative outreach scenarios

---

<a id="author"></a>
## 👤 Author

**Smty Pradhan**
MS Data Analytics | Touro Graduate School of Technology
[LinkedIn](https://linkedin.com) · [GitHub](https://github.com/smtypradhan)

---

<a id="license"></a>
## 📄 License

This project is for educational and portfolio purposes.
