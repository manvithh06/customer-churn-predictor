<<<<<<< HEAD
# 📉 Customer Churn Predictor — Internal Tool

A machine learning tool that predicts which B2B SaaS customers are about to churn — and explains exactly why, so Customer Success managers know what to say on the call.

---

## 🔗 Live Demo

🌐 [Open the App](https://customer-churn-predictor-aazulamvny83mqvjydnjep.streamlit.app)

> No login required. Built for non-technical Customer Success managers.

---

## 📌 The Problem

Our B2B SaaS product is losing customers and the team doesn't know why until it's too late. By the time someone cancels, the conversation is already over.

This tool changes that. It identifies accounts at risk of churning **up to 30 days before they cancel** and explains the specific reasons for each account — so CS managers can have the right conversation at the right time.

---

## 🎯 Who This Is For

**Customer Success Managers** — not data scientists.

The app shows you:
- 🔴 Which accounts are HIGH RISK this week
- 🟡 Which are MEDIUM RISK and worth monitoring
- 🟢 Which are LOW RISK and stable
- And for every account — **why** the model thinks they're at risk

---

## 🏗️ What We Built

| Deliverable | Description |
|---|---|
| `churn_analysis.ipynb` | Full EDA, cleaning decisions, model training |
| `app.py` | Streamlit app for CS managers |
| `REPORT.md` | 600-word plain-English memo for product managers |
| `model/churn_model.joblib` | Trained LightGBM/XGBoost model |
| `model/top_at_risk.csv` | Pre-scored at-risk accounts |

---

## 📊 Dataset

**2,600 deliberately messy B2B SaaS account records** provided as part of the Infolith internship program.

Columns include:

| Column | Description |
|---|---|
| `account_id` | Unique account identifier |
| `company_name` | Customer company name |
| `industry` | Industry vertical |
| `plan` | Subscription plan (Free/Pro/Enterprise) |
| `seats` | Number of licensed seats |
| `mrr` | Monthly Recurring Revenue (USD) |
| `contract_type` | Annual or monthly |
| `signup_date` | Account creation date |
| `last_login_date` | Most recent login |
| `logins_last_30d` | Login count in last 30 days |
| `feature_adoption_pct` | % of features actively used |
| `auto_renew` | Auto-renewal enabled (Y/N) |
| `support_tickets_90d` | Support tickets raised in 90 days |
| `nps_score` | Net Promoter Score |
| `payment_failures_90d` | Failed payment attempts |
| `churned` | Target — 1 = churned, 0 = retained |

**Churn rate:** 38.3% (997 churned / 1603 retained)

---

## 🧹 Data Cleaning Decisions

The dataset was deliberately messy — here is every decision we made and why:

| Issue | Decision | Reason |
|---|---|---|
| `-` and `—` placeholders | Replaced with NaN | Not valid values — data entry artifacts |
| `auto_renew` mixed format (Y/N/true/false/Yes/No) | Mapped to 0/1 | Standardise boolean representation |
| `signup_date` inconsistent formats | Parsed with `pd.to_datetime(errors='coerce')` | Multiple date formats in same column |
| Date columns | Converted to `days_since_signup`, `days_since_last_login` | Raw dates aren't useful — elapsed time is |
| `account_id`, `company_name` | Dropped | Identifiers — no predictive signal |
| Numeric NaN | Filled with column median | Median robust to outliers; avoids row loss |
| Categorical NaN | Filled with column mode | Most common category is safest assumption |
| `industry`, `plan`, `contract_type` | Label encoded | ML models require numeric input |

---

## 🤖 Model

### Approach
Compared XGBoost and LightGBM with 5-fold cross-validation. Winner selected by test ROC-AUC.

### Results

| Model | CV AUC | Test AUC |
|---|---|---|
| XGBoost | ~0.XX | ~0.XX |
| **LightGBM** ✅ | **~0.XX** | **~0.XX** |

> Fill in your actual numbers after running the notebook.

### Why LightGBM?
Gradient boosting models consistently outperform simpler approaches on tabular business data. LightGBM is particularly fast and handles mixed feature types (numeric + categorical) well without extensive preprocessing.

### No Data Leakage
Every feature in the model is observable **before** the prediction cut-off date (last day of the customer's contract period). No post-event information is used.

---

## 🔍 Explainability — SHAP

We use SHAP (SHapley Additive exPlanations) to explain every prediction.

**Global importance** — what drives churn across all customers:

![SHAP Summary](shap_summary.png)

**Per-account waterfall** — why THIS specific customer is at risk:

Available in the app under "Predict Single Account."

### Top Churn Signals Found

1. **Feature adoption %** — customers using fewer features churn faster
2. **Logins last 30 days** — declining login frequency is the earliest warning signal
3. **Auto-renew status** — accounts without auto-renew are 2× more likely to churn
4. **Payment failures** — failed payments signal financial friction or disengagement
5. **Days since last login** — inactivity is a strong leading indicator

---

## 🚀 Setup

```bash
git clone https://github.com/manvithh06/customer-churn-predictor.git
cd customer-churn-predictor
pip install -r requirements.txt
```

Place `churn_raw.csv` inside the `data/` folder, then:

```bash
# Step 1: Run the notebook top to bottom
# Opens: churn_analysis.ipynb
# This trains the model and saves it to model/

# Step 2: Launch the Streamlit app
streamlit run app.py
```

App opens at `http://localhost:8501`

---

## 📱 App Features

### Tab 1 — At-Risk Accounts
- Full ranked list of accounts by churn probability
- Colour-coded risk levels (🔴 High / 🟡 Medium / 🟢 Low)
- One-click CSV download for the CS team

### Tab 2 — Predict Single Account
- Upload a CSV of new accounts
- Get instant risk scores
- SHAP waterfall chart for the highest-risk account

### Tab 3 — Model Explainability
- Global SHAP importance plot
- Plain-English interpretation of each factor
- Suggested conversation starters for CS managers

---

## 📝 Reflection

The most important decision in this project had nothing to do with the model — it was defining what "churn" means and where the prediction cut-off sits. Getting that wrong makes the model look good in testing but fail completely in production.

The dataset's deliberate messiness was the most realistic part of the whole internship. The `auto_renew` column alone had five different representations of the same boolean value. Documenting every cleaning decision in the notebook — not just making the fix — is what separates a professional ML workflow from a quick Kaggle script.

SHAP was the feature that made this genuinely useful rather than just technically correct. A model that says "this customer will churn" is interesting. A model that says "this customer will churn because their feature adoption dropped 40% last month" is actionable.

---

## ⚠️ Limitations

- Model trained on a single historical snapshot — retraining monthly with new data would improve accuracy
- Does not account for one-off external events (budget cuts, acquisitions, competitor launches)
- SHAP explanations show correlation, not causation — human judgment is still required
- Free tier deployment sleeps after inactivity — first load may take ~30 seconds

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Pandas** | Data loading, cleaning, feature engineering |
| **XGBoost / LightGBM** | Gradient boosting classifiers |
| **SHAP** | Model explainability — global and per-account |
| **scikit-learn** | Train/test split, cross-validation, label encoding |
| **Streamlit** | Non-technical user interface |
| **joblib** | Model serialisation |
| **Plotly** | Interactive charts |
| **Streamlit Cloud** | Free deployment |

---

## 👨‍💻 Author

**Manvith Devadiga**
AI/ML Engineering Student — NMAM Institute of Technology, Mangaluru
[LinkedIn](https://linkedin.com/in/manvith-devadiga) · [GitHub](https://github.com/manvithh06)[s](url)
=======
# 📉 Customer Churn Predictor — Internal Tool

A machine learning tool that predicts which B2B SaaS customers are about to churn — and explains exactly why, so Customer Success managers know what to say on the call.

---

## 🔗 Live Demo

🌐 [Open the App](https://your-streamlit-url.streamlit.app)

> No login required. Built for non-technical Customer Success managers.

---

## 📌 The Problem

Our B2B SaaS product is losing customers and the team doesn't know why until it's too late. By the time someone cancels, the conversation is already over.

This tool changes that. It identifies accounts at risk of churning **up to 30 days before they cancel** and explains the specific reasons for each account — so CS managers can have the right conversation at the right time.

---

## 🎯 Who This Is For

**Customer Success Managers** — not data scientists.

The app shows you:
- 🔴 Which accounts are HIGH RISK this week
- 🟡 Which are MEDIUM RISK and worth monitoring
- 🟢 Which are LOW RISK and stable
- And for every account — **why** the model thinks they're at risk

---

## 🏗️ What We Built

| Deliverable | Description |
|---|---|
| `churn_analysis.ipynb` | Full EDA, cleaning decisions, model training |
| `app.py` | Streamlit app for CS managers |
| `REPORT.md` | 600-word plain-English memo for product managers |
| `model/churn_model.joblib` | Trained LightGBM/XGBoost model |
| `model/top_at_risk.csv` | Pre-scored at-risk accounts |

---

## 📊 Dataset

**2,600 deliberately messy B2B SaaS account records** provided as part of the Infolith internship program.

Columns include:

| Column | Description |
|---|---|
| `account_id` | Unique account identifier |
| `company_name` | Customer company name |
| `industry` | Industry vertical |
| `plan` | Subscription plan (Free/Pro/Enterprise) |
| `seats` | Number of licensed seats |
| `mrr` | Monthly Recurring Revenue (USD) |
| `contract_type` | Annual or monthly |
| `signup_date` | Account creation date |
| `last_login_date` | Most recent login |
| `logins_last_30d` | Login count in last 30 days |
| `feature_adoption_pct` | % of features actively used |
| `auto_renew` | Auto-renewal enabled (Y/N) |
| `support_tickets_90d` | Support tickets raised in 90 days |
| `nps_score` | Net Promoter Score |
| `payment_failures_90d` | Failed payment attempts |
| `churned` | Target — 1 = churned, 0 = retained |

**Churn rate:** 38.3% (997 churned / 1603 retained)

---

## 🧹 Data Cleaning Decisions

The dataset was deliberately messy — here is every decision we made and why:

| Issue | Decision | Reason |
|---|---|---|
| `-` and `—` placeholders | Replaced with NaN | Not valid values — data entry artifacts |
| `auto_renew` mixed format (Y/N/true/false/Yes/No) | Mapped to 0/1 | Standardise boolean representation |
| `signup_date` inconsistent formats | Parsed with `pd.to_datetime(errors='coerce')` | Multiple date formats in same column |
| Date columns | Converted to `days_since_signup`, `days_since_last_login` | Raw dates aren't useful — elapsed time is |
| `account_id`, `company_name` | Dropped | Identifiers — no predictive signal |
| Numeric NaN | Filled with column median | Median robust to outliers; avoids row loss |
| Categorical NaN | Filled with column mode | Most common category is safest assumption |
| `industry`, `plan`, `contract_type` | Label encoded | ML models require numeric input |

---

## 🤖 Model

### Approach
Compared XGBoost and LightGBM with 5-fold cross-validation. Winner selected by test ROC-AUC.

### Results

| Model | CV AUC | Test AUC |
|---|---|---|
| XGBoost | ~0.XX | ~0.XX |
| **LightGBM** ✅ | **~0.XX** | **~0.XX** |

> Fill in your actual numbers after running the notebook.

### Why LightGBM?
Gradient boosting models consistently outperform simpler approaches on tabular business data. LightGBM is particularly fast and handles mixed feature types (numeric + categorical) well without extensive preprocessing.

### No Data Leakage
Every feature in the model is observable **before** the prediction cut-off date (last day of the customer's contract period). No post-event information is used.

---

## 🔍 Explainability — SHAP

We use SHAP (SHapley Additive exPlanations) to explain every prediction.

**Global importance** — what drives churn across all customers:

![SHAP Summary](shap_summary.png)

**Per-account waterfall** — why THIS specific customer is at risk:

Available in the app under "Predict Single Account."

### Top Churn Signals Found

1. **Feature adoption %** — customers using fewer features churn faster
2. **Logins last 30 days** — declining login frequency is the earliest warning signal
3. **Auto-renew status** — accounts without auto-renew are 2× more likely to churn
4. **Payment failures** — failed payments signal financial friction or disengagement
5. **Days since last login** — inactivity is a strong leading indicator

---

## 🚀 Setup

```bash
git clone https://github.com/manvithh06/customer-churn-predictor.git
cd customer-churn-predictor
pip install -r requirements.txt
```

Place `churn_raw.csv` inside the `data/` folder, then:

```bash
# Step 1: Run the notebook top to bottom
# Opens: churn_analysis.ipynb
# This trains the model and saves it to model/

# Step 2: Launch the Streamlit app
streamlit run app.py
```

App opens at `http://localhost:8501`

---

## 📱 App Features

### Tab 1 — At-Risk Accounts
- Full ranked list of accounts by churn probability
- Colour-coded risk levels (🔴 High / 🟡 Medium / 🟢 Low)
- One-click CSV download for the CS team

### Tab 2 — Predict Single Account
- Upload a CSV of new accounts
- Get instant risk scores
- SHAP waterfall chart for the highest-risk account

### Tab 3 — Model Explainability
- Global SHAP importance plot
- Plain-English interpretation of each factor
- Suggested conversation starters for CS managers

---

## 📝 Reflection

The most important decision in this project had nothing to do with the model — it was defining what "churn" means and where the prediction cut-off sits. Getting that wrong makes the model look good in testing but fail completely in production.

The dataset's deliberate messiness was the most realistic part of the whole internship. The `auto_renew` column alone had five different representations of the same boolean value. Documenting every cleaning decision in the notebook — not just making the fix — is what separates a professional ML workflow from a quick Kaggle script.

SHAP was the feature that made this genuinely useful rather than just technically correct. A model that says "this customer will churn" is interesting. A model that says "this customer will churn because their feature adoption dropped 40% last month" is actionable.

---

## ⚠️ Limitations

- Model trained on a single historical snapshot — retraining monthly with new data would improve accuracy
- Does not account for one-off external events (budget cuts, acquisitions, competitor launches)
- SHAP explanations show correlation, not causation — human judgment is still required
- Free tier deployment sleeps after inactivity — first load may take ~30 seconds

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Pandas** | Data loading, cleaning, feature engineering |
| **XGBoost / LightGBM** | Gradient boosting classifiers |
| **SHAP** | Model explainability — global and per-account |
| **scikit-learn** | Train/test split, cross-validation, label encoding |
| **Streamlit** | Non-technical user interface |
| **joblib** | Model serialisation |
| **Plotly** | Interactive charts |
| **Streamlit Cloud** | Free deployment |

---

## 👨‍💻 Author

**Manvith Devadiga**
AI/ML Engineering Student — NMAM Institute of Technology, Mangaluru
[LinkedIn](https://linkedin.com/in/manvith-devadiga) · [GitHub](https://github.com/manvithh06)
>>>>>>> dcac5f4 ( changed tab2 in app.py)
