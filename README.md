# Financial Transaction Intelligence

**End-to-end credit card fraud detection: a leak-tested model, a prediction API, and an interactive analyst dashboard.**

Built on 1.85M simulated card transactions with a strict time-based split and per-cardholder behavioural features. The model reaches **0.917 PR-AUC on a test set used only once**, and the dashboard lets an analyst explore transactions, review alerts, and inspect every prediction.

> **Data note:** the dataset is simulated (Sparkov). Results show the method works on this data, not that the model is production-ready. See [Limitations](#limitations).

## At a glance

| | |
|---|---|
| **Data** | 1,852,394 transactions, 999 cardholders, 2019–2020 |
| **Model** | LightGBM on 35 features, including 5 per-card history features |
| **Test PR-AUC** | **0.917** (seen cards), evaluated once with a frozen threshold |
| **Precision / recall** | 90.3% / 81.8% at threshold 0.329 (seen cards) |
| **Lift from personalization** | Validation PR-AUC 0.865 → 0.913 |
| **Interfaces** | FastAPI prediction endpoint · 6-page Streamlit dashboard |

## Contents

[Dashboard](#dashboard) · [Results](#results) · [Method](#method) · [Explainability](#explainability) · [Quick start](#quick-start) · [Repository structure](#repository-structure) · [Limitations](#limitations) · [Project status](#project-status)

---

## Dashboard

A Streamlit application with six connected pages that share one dataset, one set of filters and one review database.

| Page | What it does |
|---|---|
| **Overview** | Volume, model-flagged count and rate, average amount, activity trend, historical labels vs predictions, recent suspicious transactions |
| **Transactions** | Search by transaction ID, merchant or card; filter by date, category, amount, prediction, risk and review outcome; sort and paginate 1.85M rows |
| **Fraud Alerts** | Review queue of model-flagged transactions with New / Under Review / Resolved workflow, saved to SQLite |
| **Cardholder Insights** | Spend trend, category mix, time-of-day pattern, behavioural baseline, cold-start detection |
| **Transaction Investigation** | Case view: fraud probability, TreeSHAP score drivers, comparison with the card's earlier history, personalised vs general model score, and a place to record the review outcome (confirmed fraud or not fraud, including fraud the model missed) |
| **Model Analytics** | PR-AUC, precision, recall, F1, PR curve and confusion matrix by split and seen/unseen cards; feature importance; general vs personalised comparison |

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/overview.png" alt="Overview"><br><sub><b>Overview:</b> volume, model-flagged activity and recent suspicious transactions</sub></td>
    <td width="50%"><img src="docs/screenshots/transactions.png" alt="Transactions"><br><sub><b>Transactions:</b> search, filters and review outcome across 1.85M rows</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/fraud_alerts.png" alt="Fraud Alerts"><br><sub><b>Fraud Alerts:</b> review queue with saved status and outcome</sub></td>
    <td width="50%"><img src="docs/screenshots/cardholder_insights.png" alt="Cardholder Insights"><br><sub><b>Cardholder Insights:</b> spend patterns and behavioural baseline per card</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/investigation.png" alt="Transaction Investigation"><br><sub><b>Transaction Investigation:</b> score, drivers and comparison with the card's history</sub></td>
    <td width="50%"><img src="docs/screenshots/model_analytics.png" alt="Model Analytics"><br><sub><b>Model Analytics:</b> PR curve, confusion matrix and feature importance</sub></td>
  </tr>
</table>

### Design principles

- **Predictions, labels and outcomes stay separate.** The model's score, the dataset's historical label and a reviewer's decision are always shown as three different things.
- **Honest evaluation.** Metrics come from saved predictions on validation and test data. Training-period results are marked in-sample.
- **No invented values.** When something cannot be computed, the page says so ("Insufficient history", "Unavailable") instead of showing a placeholder.
- **Privacy-minded.** Cardholder identifiers are masked in tables.
- **One source of truth.** All pages read through a shared data layer and shared state, so an alert status or review outcome changes everywhere at once. Light and dark themes are supported.
- **Reviewer decisions persist** in a local SQLite database, including outcomes on transactions the model did not flag.

### How it works

```
fraudTrain.csv + fraudTest.csv
        │  scripts/build_dashboard_data.py
        ▼
history features → saved pipeline → LightGBM scores (+ TreeSHAP for flagged rows)
        ▼
data/processed/*.parquet ──► shared data layer (utils/) ──► 6 Streamlit pages
                                          ▲
                              alerts.db (review status and outcomes)
```

Nothing is retrained when the app opens. `scripts/train_general_baseline.py` is an optional one-time step that trains the non-personalised comparison model.

---

## Results

Scores are on **seen cards** (cards that also appear in training) unless stated. See [Limitations](#limitations).

**Validation**

| Model | PR-AUC |
|---|---|
| Baseline (no history features) | 0.8646 |
| LightGBM (final) | 0.9131 |
| XGBoost (final) | 0.9093 |

**Test** (evaluated once, thresholds frozen on validation)

| Model | Threshold | Rows | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **LightGBM** | 0.329 | seen cards | **0.9166** | 0.903 | 0.818 | 0.858 |
| LightGBM | 0.329 | all rows | 0.9215 | 0.909 | 0.823 | 0.864 |
| XGBoost | 0.342 | seen cards | 0.9122 | 0.907 | 0.809 | 0.855 |

- Test fraud rate is 0.33%, so a no-skill model scores about 0.003 PR-AUC.
- In plain terms: about 82 of every 100 frauds are caught, and about 9 in 10 alerts are real fraud. The false alarm rate is about 3 per 10,000 legitimate transactions.
- PR-AUC is the primary metric. Accuracy is not reported, because flagging nothing already scores 99.67%.

---

## Method

**Data.** Kaggle *Credit Card Transactions Fraud Detection Dataset* (Sparkov), about 0.5% fraud. The raw CSVs are not included in this repository.

**Chronological split (70 / 15 / 15), never random:**

| Set | Rows | Frauds | Fraud rate |
|---|---|---|---|
| Train | 1,296,675 | 7,506 | 0.579% |
| Validation | 277,859 | 1,221 | 0.439% |
| Test | 277,860 | 924 | 0.333% |

**Leakage prevention**

- Encoders, thresholds and row filters are fitted on train only.
- History features use only earlier transactions of the same card. Each was verified by a hand check and a **truncation test** (all passed).
- All time calculations use one clock, `trans_date_trans_time`. The `unix_time` column sits on a different calendar and is not used.
- No feature uses past fraud labels. Thresholds were chosen on validation and frozen before the test run.

**Features (35).** Transaction and customer (10), personalised history (5), binary (2), merchant category one-hot (14), time slot one-hot (4).

| Personalised history feature | Meaning |
|---|---|
| `secs_since_last_txn` | Seconds since the card's previous transaction |
| `amt_vs_card_mean` | Current amount divided by the card's earlier mean |
| `txn_count_1h` / `txn_count_24h` | Earlier transactions on the card in the last hour / 24 hours |
| `card_same_slot_share` | Share of earlier transactions in the same time slot |

**Key experiments and decisions**

| Experiment | Result | Decision |
|---|---|---|
| Class weights on boosted trees | LightGBM PR-AUC fell to 0.08 | Removed; imbalance handled by threshold tuning |
| SMOTE | 0.8677 vs 0.8733 without | No gain, not used |
| Linear models | PR-AUC about 0.23 | Fraud patterns are non-linear; dropped |
| History features (same rows, same settings) | 0.8646 → 0.9131 | Kept all five |
| 74 cards with ≤ 15 training transactions | All 74 are 100% fraud | Excluded from training |
| Seed noise | About 0.005–0.01 between seeds | Differences below 0.01 treated as ties |

---

## Explainability

SHAP (`TreeExplainer`, 5,000-row validation sample) ranks `amt_log`, `amt_vs_card_mean`, `hour`, `city_pop_log` and `time_slot_Night` highest. About **25%** of total absolute SHAP impact comes from the five history features, so personalization is used by the model. The dashboard's Investigation page shows the same kind of per-transaction contributions (LightGBM's built-in TreeSHAP) for flagged transactions.

![SHAP importance](images/shap_importance.png)
![SHAP summary](images/shap_summary.png)

SHAP shows what the model uses, not what causes fraud. `city_pop_log`, `age_at_transaction` and `long` are nearly fixed per card, so part of their impact is the model recognising a cardholder.

---

## Quick start

Requires Python (developed on 3.13). Large data files are not committed.

### Dashboard

```bash
python -m venv .venv
.venv\Scripts\activate                      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dashboard.txt

# 1. Put fraudTrain.csv and fraudTest.csv in data/raw/
python scripts/build_dashboard_data.py      # one-time: scores all transactions (a few minutes)
python scripts/train_general_baseline.py    # optional: enables the general-vs-personalised comparison

streamlit run app.py
```

### Prediction API

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --reload               # then open http://127.0.0.1:8000/docs
```

Generate `models/card_history.parquet` with the saving cell in notebook 02 first (large, not committed). The API returns the fraud probability, the decision at the frozen threshold (0.329) and the history features used. It was verified against the notebook output (0.99981 vs 0.9998) and against batch features on 2,000 validation transactions.

### Notebooks

1. `03_personalized_feature_engineering.ipynb` creates `history_features.parquet`.
2. `02_train_validation_test_split.ipynb` builds the pipeline, models, thresholds, test evaluation and the saved API files.
3. `04_model_explainability_SHAP.ipynb` runs the SHAP analysis.

All random seeds are fixed (`random_state=42`).

---

## Repository structure

```
financial-transaction-intelligence/
├── app.py                       Streamlit entry point
├── pages/                       Overview, Transactions, Fraud Alerts, Cardholder Insights,
│                                Transaction Investigation, Model Analytics
├── components/                  Reusable UI: tables, charts, metric cards, sidebar
├── utils/                       Shared data layer, state, theme, alerts (SQLite), evaluation
├── scripts/                     build_dashboard_data.py, train_general_baseline.py
├── api/main.py                  FastAPI prediction endpoint
├── src/                         features.py, history.py (shared with the API)
├── models/                      Saved model, pipeline, config
├── images/                      SHAP figures
├── 01–04_*.ipynb                Audit, split and modelling, feature engineering, SHAP
├── requirements.txt             Notebooks
├── requirements-api.txt         API
└── requirements-dashboard.txt   Dashboard
```

---

## Limitations

- **Simulated data.** Results show the method works here. They do not prove production readiness.
- **New cards are all fraud in this dataset** (all 74 short-history cards in train, all 106 transactions from 11 unseen validation cards). A model could learn "tiny history means fraud", which would fail on real data. Short cards were removed from training and headline results use seen cards. Cold-start behaviour cannot be measured reliably here.
- **Same cardholders in train and test.** The model may partly recognise individual cards. Performance on brand-new customers is untested.
- **Fraud rate falls over time** (0.58%, 0.44%, 0.33%), so thresholds may drift.
- **Overfitting gap.** Training PR-AUC is 0.988, against 0.913 on validation and 0.917 on test.
- **Test-label exposure.** Early exploratory analysis touched labels across the whole dataset. Nothing was tuned on the test set, and it was evaluated once.
- **Sensitive attribute.** `gender` is a model input. A real system should review whether to use it.
- **Dashboard scope.** Predictions are computed offline, not on a live stream. Reviewer decisions are stored in a local SQLite file and there is no authentication, so it is a single-user prototype.
- **API history.** The API does not add new transactions to a card's history.

---

## Project status

- [x] Data cleaning, chronological split, feature pipeline
- [x] Baselines, personalised history features (leak-tested), tuning, single test evaluation
- [x] SHAP analysis
- [x] FastAPI prediction endpoint (verified against the notebook)
- [x] Interactive dashboard: overview, transactions, alert review workflow, cardholder insights, investigation, model analytics
- [x] General vs personalised model comparison
- [ ] Cold-start routing: send cards with little history to a general model
- [ ] API that updates card history after each transaction
- [ ] Multi-user dashboard with authentication and a shared database

**Tech stack:** Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, SHAP, FastAPI, Streamlit, Plotly, SQLite, imbalanced-learn, Matplotlib.