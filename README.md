# Telco Customer Churn Prediction: End-to-End ML Pipeline

A complete, reproducible machine-learning project that predicts which telecom customers are likely to cancel their service, and turns those predictions into a **profit-optimised retention decision**. The whole workflow lives in a single notebook: [`telco_churn_pipeline.ipynb`](telco_churn_pipeline.ipynb).

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![License](https://img.shields.io/badge/code%20license-MIT-green)

---

## Table of contents
1. [Problem statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Project structure](#3-project-structure)
4. [Quick start](#4-quick-start)
5. [Kaggle data access options](#5-kaggle-data-access-options)
6. [Pipeline walkthrough](#6-pipeline-walkthrough)
7. [Methodology decisions](#7-methodology-decisions)
8. [Results](#8-results)
9. [Using the trained model](#9-using-the-trained-model)
10. [Reproducibility](#10-reproducibility)
11. [Limitations & ethical considerations](#11-limitations--ethical-considerations)
12. [Roadmap](#12-roadmap)
13. [Troubleshooting](#13-troubleshooting)
14. [License & acknowledgements](#14-license--acknowledgements)

---

## 1. Problem statement

Keeping an existing customer is usually much cheaper than acquiring a new one. A telecom operator can run retention campaigns (discounts, plan changes, proactive support), but contacting everyone is expensive and contacting no one loses revenue.

**Goal:** score every customer with a churn probability, then contact only those where the expected benefit of the offer exceeds its cost.

| Item | Value |
|---|---|
| Task | Supervised binary classification |
| Target | `Churn` (`Yes` = 1, `No` = 0) |
| Challenge | Class imbalance (about 1 in 4 customers churn), so accuracy is misleading |
| Model-selection metric | ROC-AUC (5-fold stratified CV) |
| Decision metric | Expected retention profit at a tuned probability threshold |

## 2. Dataset

* **Source:** [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`blastchar/telco-customer-churn`). It is a sample dataset originally published by IBM.
* **Size:** about 7,043 customers x 21 columns.
* **Content:** one row per customer.

| Group | Columns |
|---|---|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Identifier | `customerID` (dropped, no signal) |
| Target | `Churn` |

**Known data-quality quirks handled in the notebook**
* `TotalCharges` is stored as text with 11 blank values. All belong to customers with `tenure = 0` (not yet billed), so they are set to `0`.
* `SeniorCitizen` is 0/1 while other binary columns are Yes/No, so it is harmonised.

> The data is **not** committed to this repository (see `.gitignore`). Check the licence/terms on the Kaggle dataset page before redistributing it.

## 3. Project structure

```
.
├── telco_churn_pipeline.ipynb   # the whole project: EDA → model → evaluation → inference
├── requirements.txt             # Python dependencies
├── .gitignore                   # excludes data, models, credentials, caches
├── README.md                    # this file
├── data/                        # (git-ignored) cached CSV, created on first run
└── artifacts/                   # (git-ignored) churn_model.joblib + metadata.json
```

## 4. Quick start

```bash
# 1. Clone
git clone https://github.com/<your-username>/telco-churn-prediction.git
cd telco-churn-prediction

# 2. Create an isolated environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) register the kernel
python -m ipykernel install --user --name telco-churn

# 5. Launch and run all cells
jupyter lab telco_churn_pipeline.ipynb
```

Run headless (e.g. in CI) and save an executed copy:

```bash
jupyter nbconvert --to notebook --execute telco_churn_pipeline.ipynb --output executed.ipynb
```

Total runtime is typically a few minutes on a laptop CPU (dominated by the randomised search).

## 5. Kaggle data access options

The notebook looks for the data in this order:

| Priority | Method | How |
|---|---|---|
| 1 | Explicit path | `export CHURN_DATA_PATH=/path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| 2 | Local cache | Put the CSV in `./data/` |
| 3 | Automatic download | `kagglehub` downloads it using your Kaggle credentials |

**Setting up Kaggle credentials** (only needed for option 3): create an API token in your Kaggle account settings, then either place the downloaded `kaggle.json` in `~/.kaggle/` (`chmod 600` on Linux/macOS), or set `KAGGLE_USERNAME` and `KAGGLE_KEY` as environment variables. Never commit credentials. `.gitignore` already blocks `kaggle.json` and `.env`.

Alternatively, download the CSV manually from the dataset page and drop it into `data/`.

## 6. Pipeline walkthrough

| # | Stage | What happens |
|---|---|---|
| 1 | Problem framing | Business context, ML formulation, metrics |
| 2 | Setup | Imports, seed, configuration (including business assumptions) |
| 3 | Data loading | Three-tier loader with local caching |
| 4 | Data audit | Types, missing values, duplicates, the `TotalCharges` quirk |
| 5 | Split | Stratified 80/20 train/test **before** any exploration |
| 6 | Cleaning & features | One stateless function, `clean_and_engineer` (6 engineered features) |
| 7 | EDA | Target balance, tenure, churn rate by category, correlations (train only) |
| 8 | Preprocessing | `ColumnTransformer`: median-impute + scale numerics; mode-impute + one-hot categoricals |
| 9 | Baselines | Dummy, Logistic Regression, Random Forest, HistGradientBoosting (5-fold CV) |
| 10 | Tuning | `RandomizedSearchCV` on the best family, scoring ROC-AUC |
| 11 | Threshold | Profit-optimal cut-off chosen on **out-of-fold** predictions |
| 12 | Final evaluation | One-time test-set evaluation: ROC/PR, confusion matrix, calibration, bootstrap CI, decile lift, profit vs naive strategies |
| 13 | Interpretation | Permutation importance on raw columns |
| 14 | Persistence | `joblib` bundle (model + threshold + metadata) and a `predict_churn` helper |
| 15 | Conclusions | Limitations and next steps |

```
raw DataFrame ─► clean_and_engineer ─► ColumnTransformer ─► estimator ─► probability ─► threshold ─► contact / don't contact
                                         ├─ numeric: impute → scale
                                         └─ categorical: impute → one-hot
```

### Engineered features

| Feature | Definition | Rationale |
|---|---|---|
| `num_services` | Count of subscribed services | More services mean higher switching cost |
| `has_protection` | Any of security / backup / device protection / tech support | Protected customers are stickier |
| `avg_monthly_spend` | `TotalCharges / max(tenure, 1)` | Historical price level |
| `charge_gap` | `MonthlyCharges − avg_monthly_spend` | Proxy for a recent price increase |
| `auto_pay` | Automatic payment method | Convenience lowers churn |
| `tenure_group` | 0-12 / 13-24 / 25-48 / 49+ months | Non-linear tenure effect |

## 7. Methodology decisions

* **Split first, explore second.** The test set is held out before EDA and used exactly once.
* **Leakage-proof preprocessing.** Imputation, scaling and encoding live inside the `Pipeline`, so they are re-fitted on each training fold.
* **Pipeline accepts raw data.** Cleaning and feature engineering are part of the model object, so training and serving cannot drift apart.
* **Ranking metrics for selection, business metric for the decision.** ROC-AUC picks the model; expected profit picks the threshold.
* **Threshold chosen on out-of-fold predictions**, not on the test set, to avoid optimistic bias.
* **Uncertainty reported.** A bootstrap 95% CI on test ROC-AUC shows how much the estimate can move on ~1,400 test rows.
* **Business assumptions are explicit.** `CLV_SAVED`, `OFFER_COST` and `OFFER_SUCCESS` live in one config cell. Edit them to match your economics, and the threshold updates automatically.

## 8. Results

Numbers depend on your library versions and the Kaggle file, so run the notebook to populate the table below. On this dataset, well-tuned models typically land in the low-to-mid 0.80s ROC-AUC, with logistic regression often matching boosted trees.

| Metric | Value |
|---|---|
| CV ROC-AUC (best tuned model) | _fill in after running_ |
| Test ROC-AUC (95% bootstrap CI) | _fill in_ |
| Test PR-AUC | _fill in_ |
| Chosen threshold | _fill in_ |
| Test precision / recall / F1 at threshold | _fill in_ |
| Profit per customer: model vs contact-everyone vs contact-nobody | _fill in_ |

Tip: after running, save a few figures (ROC/PR curves, feature importance) to a `figures/` folder and embed them here with `![alt](figures/roc.png)`.

## 9. Using the trained model

After a full run, `artifacts/churn_model.joblib` contains a dictionary with `model`, `threshold` and `metadata`.

```python
import joblib, pandas as pd

# The pipeline references `clean_and_engineer`, so define it (plus SERVICE_COLS and
# PROTECTION_COLS) in the loading process, e.g. by copying them from notebook section 6.
bundle = joblib.load("artifacts/churn_model.joblib")

new_customers = pd.read_csv("new_customers.csv")   # raw Telco columns, without Churn/customerID
proba = bundle["model"].predict_proba(new_customers)[:, 1]
contact = proba >= bundle["threshold"]
```

For production, move the helper functions into an importable package so the pickle resolves cleanly (see [Roadmap](#12-roadmap)). Only load `.joblib` files you created yourself, because pickle files can execute arbitrary code.

## 10. Reproducibility

* Global seed `SEED = 42`, used for the split, CV folds, models, search and bootstrap.
* Dependency ranges in `requirements.txt`. For exact replication, freeze your environment with `pip freeze > requirements.lock.txt`.
* The saved metadata records scikit-learn and Python versions.
* Different scikit-learn or pandas versions can change results slightly.

## 11. Limitations & ethical considerations

* **Snapshot data.** There is no time dimension, so the model cannot say *when* a customer will churn, and drift cannot be monitored from this data alone.
* **Small sample.** With about 7k rows, differences between top models are often within CV noise.
* **Assumed economics.** The cost and value parameters are illustrative.
* **Predictive, not causal.** A high-risk score does not mean a given offer will work. Use uplift modelling or an A/B test to measure incremental retention.
* **Fairness.** `gender` and `SeniorCitizen` are sensitive attributes. Audit error rates across groups before deployment, and consider removing them.
* **Dataset provenance.** This is a sample/synthetic-style dataset, so real-world performance will differ.

## 12. Roadmap

- [ ] Move `clean_and_engineer` into a `src/` package with unit tests
- [ ] Add GitHub Actions to execute the notebook on every push
- [ ] Add SHAP values for per-customer reason codes
- [ ] Probability calibration (`CalibratedClassifierCV`)
- [ ] Try XGBoost / LightGBM / CatBoost
- [ ] Uplift modelling for treatment-effect targeting
- [ ] Serve with FastAPI and add drift monitoring

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `OSError: Could not find kaggle.json` or a 401/403 from kagglehub | Set up credentials (section 5) or place the CSV in `data/` |
| `TypeError: ... sparse_output` | Upgrade scikit-learn to 1.2 or newer (`pip install -U scikit-learn`) |
| `AttributeError: ... clean_and_engineer` when loading the model | Define the helper functions before `joblib.load` (section 9) |
| Notebook is slow | Reduce `N_ITER` or `N_FOLDS` in the config cell |
| Different numbers than a teammate | Compare library versions and confirm the same dataset file |

## 14. License & acknowledgements

* Code: MIT (add a `LICENSE` file to your repository).
* Data: © original authors, see the [Kaggle dataset page](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) for terms.
* Built with pandas, scikit-learn, matplotlib and seaborn.
