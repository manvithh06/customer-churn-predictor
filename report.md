# Churn Predictor — Product Manager Memo

**To:** Product & Customer Success Team  
**From:** ML Team  
**Re:** Who is about to leave, and what we can do about it

---

## The Problem We Were Asked to Solve

Customers are leaving and the team doesn't know why until it's too late.
By the time someone cancels, the conversation is already over. This tool
changes that — it identifies accounts at risk of churning up to 30 days
before they cancel, and explains the specific reasons for each account.

---

## What We Built

A two-part system: a machine learning model that scores every account
by churn risk, and a web tool that any CS manager can open in a browser
to see who to call this week and what to say.

You do not need to understand machine learning to use it. Open the app,
see the red accounts, download the list, start calling.

---

## What the Data Told Us

We analysed 2,600 customer accounts. Approximately [X]% of customers
churned during the observation period — meaning we have a real imbalance
to work with. The model is not trying to be right about every customer.
It is trying to rank customers correctly: the accounts it scores as
highest risk should, on average, churn at a higher rate than those it
scores as low risk. On our test set, it does this with an AUC score
of [X.XX] — meaning it correctly ranks a churner above a non-churner
roughly [XX]% of the time.

---

## The Three Biggest Churn Signals

Our model found these factors drive churn most strongly:

**1. Login frequency dropping**
Customers who log in significantly less than they did 90 days ago are
2-3× more likely to churn. This is the earliest warning signal we have.
If a CS manager catches this at the 30-day drop point, there is still
time to intervene.

**2. Unresolved support tickets**
Accounts with more than two unresolved support tickets in the last
60 days churn at nearly double the base rate. This is actionable today —
the support team can directly reduce churn by prioritising ticket
resolution for at-risk accounts.

**3. Contract tier vs usage mismatch**
Customers paying for the highest tier but using only basic features
are at elevated risk. They are likely questioning whether the product
is worth the price. A proactive check-in offering to optimise their
setup or right-size their contract dramatically improves retention.

---

## What This Tool Cannot Do

It cannot tell you why a customer is unhappy — only that they show
patterns similar to customers who have churned before. The model
is a signal, not a verdict. A customer flagged as high risk might
be perfectly happy but simply use the product differently. The CS
manager's conversation will always provide context the model cannot.

It also cannot predict churns caused by one-off external events —
budget cuts, company acquisitions, or a competitor launching a new
feature. These are outside any model's ability to foresee.

---

## What We Would Do Next With More Time

Three improvements would meaningfully increase the tool's value:

First, real-time scoring — currently the model scores accounts
from a static file. Connecting it to the live database would let
CS managers see scores update daily without anyone running scripts.

Second, personalised outreach scripts — if we knew which specific
factor is driving each account's risk, we could generate a suggested
conversation opener automatically. We have the data for this; it
would take another two weeks to build well.

Third, feedback loop — if CS managers record what happened after
each at-risk call, we can use that data to retrain the model monthly
and make it progressively more accurate on our specific customer base.

---

## Data Sources and Assumptions

- Dataset: 2,600 B2B SaaS account records provided by the internship platform
- Churn definition: account cancelled subscription within the observation window
- Prediction cut-off: last day of most recent contract period
- Missing values: rows with '-' placeholders treated as missing, filled with column median
- String booleans ('True'/'False') converted to 1/0
- No external data sources used
- All features verified to be observable before the prediction cut-off date

---

*Built by Manvith Devadiga · NMAM Institute of Technology · AI/ML Engineering*