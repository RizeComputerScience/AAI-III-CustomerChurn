# Synthetic Churn + LTV Time Series Dataset

This dataset is purpose-built for three tasks:
1) **Predict next-month churn likelihood** per customer-month.  
2) **Estimate short-/mid-horizon value** (e.g., 3–6 month LTV proxy).  
3) **Recommend an intervention** that balances churn risk and value **net of intervention cost**.

All data are fully synthetic (no real users). Time range: **Jan 2023 – Aug 2025** (monthly snapshots).

---

## Files

- **`customers.csv`** — 8,000 rows. Static attributes + latent traits.  
- **`churn_timeseries.csv`** — 22,395 rows. Monthly panel with usage, payments, interventions, labels.  
- **`interventions_lookup.csv`** — 6 rows. Intervention names and costs.

> Download:  
> • `customers.csv` — see link in chat  
> • `churn_timeseries.csv` — see link in chat  
> • `interventions_lookup.csv` — see link in chat

---

## Targets & Labels

- **Churn classifier target:** `churned_next_month` (0/1). Train on rows where the customer is **active at period t** (`is_active==1`).  
- **LTV/Value targets:** `revenue_next_3m`, `revenue_next_6m` (nonnegative floats). These exclude revenue from the current month by construction (t+1 onward).  
- **Action policy:** choose among values in `assigned_intervention` with a resource budget and per-action `intervention_cost` to maximize expected **(retention/value uplift − cost)**.

> **Important leakage note:** Columns `baseline_churn_hazard` and `churn_hazard_after_intervention` are *latent* (not observable in real life). **Do not use** them as features for predictive models. They are provided for evaluation/sanity checks only.

---

## Recommended Train/Val/Test Split (Time-Based)

- **Train:** 2023-01 through **2024-12**  
- **Validation:** 2025-01 through **2025-04**  
- **Test:** 2025-05 through **2025-08**

Always use **time-based splits** (not random row splits) to avoid future leakage.

---

## Feature Engineering Hints

- Recent-activity windows: rolling 3-month aggregates/deltas for `sessions`, `active_days`, `feature_*`, `support_tickets`, `failed_payments`.  
- Recency: `days_since_last_login`, slope of usage over last N months.  
- Price pressure: `discount_pct`, `price_paid` relative to `base_price`.  
- Tenure: `months_since_signup` and nonlinear transforms (e.g., log, spline).  
- Seasonality: month-of-year encoded (sin/cos or categorical).  
- Contracting: `contract_term`, `auto_renew`.  
- Geography/industry/size: one-hot or target-encoded.

Exclude the hazard columns; exclude any label-like future sums when building features for t (they’re provided as **labels**).

---

## Evaluation

- **Churn:** AUROC, AUPRC, calibration (Brier). Consider decision-focused metrics at risk thresholds (precision@k, recall@k).  
- **LTV:** RMSE/MAE; also **value-weighted** errors (e.g., MAPE on high spenders).  
- **Policy:** Off-policy evaluation via **inverse propensity weighting** or **doubly robust** estimates. As a simple classroom baseline, simulate a budget-constrained policy on the test months and compare **net revenue over next 3–6 months** vs. `None` or vs. historical `assigned_intervention`.

> **Logged policy is confounded:** Interventions are more likely for high-risk/high-value states. A practical approach is to **estimate propensities** by fitting a multinomial model of `assigned_intervention ~ state` on the train split, then use those scores for off-policy evaluation/training (IPS/DR).

---

## Baseline Modeling Recipes

**Churn (binary classification @ t → t+1):**
- Model: Logistic Regression / XGBoost / LightGBM.  
- Features: usage last month + 3-month trends, failed payments, tickets, discount, tenure, contract flags, geography/industry.  
- Label: `churned_next_month`. Train on rows where `is_active==1` at t.

**LTV (regression @ t → t+1..t+6):**
- Model: Gradient boosting regression.  
- Label: `revenue_next_6m` (or `revenue_next_3m`).  
- Consider quantile regression for risk-sensitive planning.

**Intervention policy (greedy baseline):**
1. Score risk `p_churn` (from churn model) and value `v = E[revenue_next_6m]`.  
2. Compute a **priority score** `S = p_churn * v`.  
3. Sort customers by S (descending).  
4. Assign actions by tier: e.g., top decile → `AccountManagerCall`, next decile → `PrioritySupport`, medium risk / high value → `Discount30`, low risk → `EmailNudge`/`None`, while honoring a **monthly budget** using `intervention_cost`.

---

## Data Generation Notes (for instructors)

- Interventions exhibit **heterogeneous effects** tied to latent traits:  
  - Discounts help **price_sensitivity**; support helps **support_need**; high-touch calls help **Enterprise** best.  
- Assignment policy is **imperfect** and **noisy** (mild confounding), enabling causal learning exercises.  
- Post-churn rows are **removed**; the final row for each customer may be their churn month. Labels were computed **before** trimming to preserve `churned_next_month`/future-revenue correctness for the pre-churn month.

---

## Column Dictionary

### `customers.csv`
| column                | type                                                  | description                                                                 |
|:----------------------|:------------------------------------------------------|:----------------------------------------------------------------------------|
| customer_id           | int                                                   | Unique customer identifier                                                  |
| signup_date           | date (YYYY-MM-DD)                                     | First active month (aligned to month-end in panel)                          |
| plan_tier_initial     | category {Basic, Pro, Enterprise}                     | Plan at signup                                                              |
| region                | category {NA, EU, LatAm, APAC}                        | Geography                                                                   |
| acquisition_channel   | category {Ads, SEO, Referral, Outbound, Partnership}  | Acquisition source                                                          |
| industry              | category                                              | Customer industry segment                                                   |
| company_size          | category {'1-10','11-50','51-200','201-1000','1000+'} | Employee count band                                                         |
| base_price            | float (USD)                                           | List price implied by plan at signup                                        |
| price_sensitivity     | float [0,1]                                           | Latent trait; higher → discounts matter more & payment failures more likely |
| support_need          | float [0,1]                                           | Latent trait; higher → more tickets; support helps more                     |
| engagement_propensity | float [0,1]                                           | Latent trait; higher → more organic usage/lower churn                       |

### `interventions_lookup.csv`
| column       | type                                                                                     | description                                           |
|:-------------|:-----------------------------------------------------------------------------------------|:------------------------------------------------------|
| intervention | category {None, EmailNudge, Discount10, Discount30, PrioritySupport, AccountManagerCall} | Type of action taken in a month                       |
| approx_cost  | float (USD)                                                                              | Rough cost to deliver the intervention for that month |
| description  | text                                                                                     | Human description                                     |

### `churn_timeseries.csv`
| column                          | type                              | description                                                                     |
|:--------------------------------|:----------------------------------|:--------------------------------------------------------------------------------|
| customer_id                     | int                               | Join key to customers.csv                                                       |
| period                          | date (month-end)                  | Monthly snapshot timestamp                                                      |
| months_since_signup             | int ≥0                            | Tenure in months at snapshot                                                    |
| plan_tier                       | category {Basic, Pro, Enterprise} | Current plan (may upgrade/downgrade)                                            |
| region                          | category                          | Carried from customers.csv                                                      |
| industry                        | category                          | Carried from customers.csv                                                      |
| company_size                    | category                          | Carried from customers.csv                                                      |
| acquisition_channel             | category                          | Carried from customers.csv                                                      |
| base_price                      | float (USD)                       | List price for current plan                                                     |
| discount_pct                    | float ∈ {0, 0.10, 0.30}           | Promo/discount in the month (incl. intervention overrides)                      |
| price_paid                      | float (USD)                       | base_price × (1 - discount_pct)                                                 |
| sessions                        | int ≥0                            | Session count (usage)                                                           |
| active_days                     | int [0,30]                        | Days active in the month                                                        |
| time_in_app_minutes             | float ≥0                          | Approx total minutes in product                                                 |
| feature_a_actions               | int ≥0                            | Product feature A usage                                                         |
| feature_b_actions               | int ≥0                            | Product feature B usage                                                         |
| feature_c_actions               | int ≥0                            | Product feature C usage                                                         |
| support_tickets                 | int ≥0                            | Tickets opened in the month                                                     |
| failed_payments                 | binary {0,1}                      | Payment failure indicator this month                                            |
| days_since_last_login           | int ≥0                            | Heuristic inverse activity signal                                               |
| nps                             | int [-100,100]                    | Net Promoter Score proxy (synthetic)                                            |
| csat                            | float [1,5]                       | Customer satisfaction proxy (synthetic)                                         |
| contract_term                   | category {'Monthly','Annual'}     | Billing term flavor                                                             |
| auto_renew                      | binary {0,1}                      | Account on auto-renewal                                                         |
| assigned_intervention           | category                          | Action delivered this month                                                     |
| intervention_cost               | float (USD)                       | Cost of assigned_intervention (from lookup)                                     |
| baseline_churn_hazard           | float [0,1]                       | Pre-intervention monthly churn hazard (latent; DO NOT use in production models) |
| churn_hazard_after_intervention | float [0,1]                       | Post-intervention hazard (latent; DO NOT use in models)                         |
| is_active                       | binary {0,1}                      | Active status at end of month (0 after first churn)                             |
| churned_this_month              | binary {0,1}                      | Event indicator realized this month                                             |
| churned_next_month              | binary {0,1}                      | Label for next-month churn (target for classifier)                              |
| revenue_this_month              | float ≥0 (USD)                    | Realized revenue this month (0 if inactive)                                     |
| revenue_next_3m                 | float ≥0 (USD)                    | Sum of revenue for months t+1..t+3 (target for short-horizon value)             |
| revenue_next_6m                 | float ≥0 (USD)                    | Sum of revenue for months t+1..t+6 (target for LTV)                             |

---

## Quick Start (Python)

```python
import pandas as pd

cust = pd.read_csv("customers.csv", parse_dates=["signup_date"])
panel = pd.read_csv("churn_timeseries.csv", parse_dates=["period"])

# Time-based split
train = panel[(panel["period"] >= "2023-01-31") & (panel["period"] <= "2024-12-31") & (panel["is_active"]==1)]
valid = panel[(panel["period"] >= "2025-01-31") & (panel["period"] <= "2025-04-30") & (panel["is_active"]==1)]
test  = panel[(panel["period"] >= "2025-05-31") & (panel["period"] <= "2025-08-31") & (panel["is_active"]==1)]

# Simple feature set
feat_cols = [
    "months_since_signup","sessions","active_days","time_in_app_minutes",
    "feature_a_actions","feature_b_actions","feature_c_actions",
    "support_tickets","failed_payments","days_since_last_login",
    "discount_pct","price_paid","nps","csat",
    "auto_renew"
]
X_train = train[feat_cols]
y_train = train["churned_next_month"]
```

---

## Gotchas / Tips

- Use **only information available at period _t_** to predict outcomes at _t+1_.._t+6_.  
- Don’t train on `is_active==0` rows; by definition they’re post-churn.  
- Beware distribution shift across months; prefer **temporal CV** or expanding-window training.  
- For policy learning, start with **budgeted greedy** or **contextual bandits**; later, explore **DR estimator** and **Causal Forest uplift** as stretch goals.

---

## License

This dataset is released for educational use. No warranty; synthetic only; no PII.
