# Financial Transaction Intelligence: Credit Card Fraud Detection

A fraud detection model for credit card transactions, built with a strict time-based split, leak-tested per-cardholder history features, and gradient boosting (LightGBM and XGBoost). The main result: adding five personalized history features raised validation PR-AUC from 0.865 to 0.913, and the final model reached **0.917 PR-AUC on a test set that was used only once**. The model is served through a FastAPI prediction endpoint that was checked against the notebook output.

> **Data note:** the dataset is simulated (Sparkov). Results show the method works on this data, not that the model is ready for production. See [Limitations](#limitations).

---

## Contents

1. [Dataset](#dataset)
2. [Approach](#approach)
3. [Leakage prevention](#leakage-prevention)
4. [Features](#features)
5. [Experiments and decisions](#experiments-and-decisions)
6. [Results](#results)
7. [Explainability (SHAP)](#explainability-shap)
8. [Run the API](#run-the-api)
9. [Limitations](#limitations)
10. [Project status](#project-status)
11. [Repository structure and how to run the notebooks](#repository-structure-and-how-to-run-the-notebooks)

---

## Dataset

- **Source:** Kaggle, *Credit Card Transactions Fraud Detection Dataset* (simulated US credit card transactions generated with Sparkov). Files: `fraudTrain.csv` and `fraudTest.csv`.
- **Size:** 1,852,394 transactions from 999 cardholders, covering 2019 to 2020.
- **Target:** `is_fraud` (about 0.5% of transactions).
- The two original files were combined and re-split by time (below). The raw CSV files are **not** included in this repository.

## Approach

1. **Combine and clean.** Merge both files, parse timestamps, check missing values and duplicates, drop `Unnamed: 0`, `first` and `last`.
2. **Chronological split (70 / 15 / 15)**, never random:

| Set | Rows | Frauds | Fraud rate |
|---|---|---|---|
| Train | 1,296,675 | 7,506 | 0.579% |
| Validation | 277,859 | 1,221 | 0.439% |
| Test | 277,860 | 924 | 0.333% |

3. **EDA and feature selection on train only:** variance, correlation, ANOVA, chi-square and mutual information.
4. **Feature pipeline** (scikit-learn `FunctionTransformer` + `ColumnTransformer`): fitted on train, applied unchanged to validation and test.
5. **Baseline models**, then **personalized history features**, **tuning**, **threshold selection** on validation, and a **single test evaluation**.
6. **Packaging:** the model, pipeline, feature code and threshold are saved and served through an API.

## Leakage prevention

- Anything that learns from data (encoders, thresholds, row filters) is fitted on train only.
- Split by time, so the model always predicts the future from the past.
- **History features use only earlier transactions of the same card.** Each was verified with a hand check on one card and a **truncation test**: compute the feature on the full table and on a table cut at a middle date; values for rows before the cut must be identical (all passed).
- The same check confirmed that validation and test rows do not affect any training feature.
- **One clock:** all time calculations use `trans_date_trans_time`. The `unix_time` column sits on a different calendar (it is 7 years earlier than the timestamp) and produced 559 negative time gaps, so it is not used.
- No feature uses past fraud labels, because a fraud is not known at the moment it happens.
- Decision thresholds were chosen on validation and frozen before the test run.

## Features

The final model uses **35 columns**.

| Group | Columns |
|---|---|
| Transaction and customer (10) | `amt_log`, `hour`, `day_sin`, `day_cos`, `month_sin`, `month_cos`, `age_at_transaction`, `city_pop_log`, `lat`, `long` |
| Personalized history (5) | `secs_since_last_txn`, `amt_vs_card_mean`, `txn_count_1h`, `txn_count_24h`, `card_same_slot_share` |
| Binary (2) | `gender`, `is_weekend` |
| Category one-hot (14) | one column per merchant category |
| Time slot one-hot (4) | `Early_Morning` (5-8h), `Daytime` (9-16h), `Evening` (17-21h), `Night` |

**Excluded on purpose:** IDs and raw text (`cc_num`, `trans_num`, `street`, `merchant`, `city`, `state`, `job`, `zip`), raw dates and `unix_time`, year columns (they act like a time index), and `merch_lat` / `merch_long` (correlation 0.99+ with `lat` / `long`).

### Personalized history features

Each uses only earlier transactions of the same card.

| Feature | Meaning |
|---|---|
| `secs_since_last_txn` | Seconds since the card previous transaction (empty for the first one) |
| `amt_vs_card_mean` | Current amount divided by the mean of the card earlier amounts |
| `txn_count_1h` | Earlier transactions on the card in the previous hour |
| `txn_count_24h` | Earlier transactions on the card in the previous 24 hours |
| `card_same_slot_share` | Share of the card earlier transactions in the same time slot |

Median values for fraud versus normal transactions (all data): time gap 4,915 s vs 15,743 s, amount ratio 5.3 vs 0.66.

## Experiments and decisions

| Experiment | Result | Decision |
|---|---|---|
| Class weights (`scale_pos_weight`) on boosted trees | LightGBM PR-AUC fell to 0.08 | Removed for boosted trees; imbalance handled by threshold tuning |
| SMOTE (fraud raised to 1/3 of rows) | 0.8677 vs 0.8733 without | No gain, not used |
| Linear models (LogReg, LinearSVM) | PR-AUC about 0.23 | Fraud patterns are non-linear; dropped |
| History features, fair comparison (same rows, same settings, seen cards) | 0.8646 to 0.9131 | Kept all five |
| 74 cards with 15 or fewer training transactions | All 74 are 100% fraud (722 fraud rows) | Excluded from training; seen-card PR-AUC changed by only about 0.003 |
| `txn_count_1h` ablation | One run showed a large drop; three seeds showed no difference | Run-to-run noise; kept |
| Hyperparameter tuning | LightGBM: top settings tied; XGBoost: default best | Regularized LightGBM, default XGBoost |
| Seed noise | Same model on different seeds varies by about 0.005 to 0.01 | Differences below 0.01 treated as ties |

## Results

All scores are on **seen cards** (cards that also appear in training) unless stated. See [Limitations](#limitations) for why.

### Validation

| Model | PR-AUC |
|---|---|
| Baseline (no history features) | 0.8646 |
| LightGBM (final) | 0.9131 |
| XGBoost (final) | 0.9093 |

### Test (evaluated once, with frozen thresholds)

| Model | Threshold | Rows | PR-AUC | Precision | Recall | F1 | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| **LightGBM** | 0.329 | seen cards | 0.9166 | 0.903 | 0.818 | 0.858 | 709 | 158 | 76 | 276,860 |
| LightGBM | 0.329 | all rows | 0.9215 | 0.909 | 0.823 | 0.864 | 760 | 164 | 76 | 276,860 |
| XGBoost | 0.342 | seen cards | 0.9122 | 0.907 | 0.809 | 0.855 | 701 | 166 | 72 | 276,864 |
| XGBoost | 0.342 | all rows | 0.9162 | 0.913 | 0.814 | 0.860 | 752 | 172 | 72 | 276,864 |

- The fraud rate in test is 0.33%, so a model with no skill would score a PR-AUC of about 0.003. The final model scores about 0.92.
- The false alarm rate is about 0.027%, roughly 3 false alarms per 10,000 legitimate transactions.
- In plain words: for every 100 frauds the model catches about 82, and about 9 of every 10 alerts are real fraud.
- LightGBM is the final model (slightly ahead and faster to train); XGBoost is a near-tie within seed noise.
- Primary metric: PR-AUC. Accuracy is not reported, because flagging nothing would already score 99.67%.

## Explainability (SHAP)

SHAP values were computed with `TreeExplainer` on a 5,000-row validation sample (`04_model_explainability_SHAP.ipynb`). The most influential features by mean absolute SHAP value are `amt_log`, `amt_vs_card_mean`, `hour`, `city_pop_log` (see the caution below) and `time_slot_Night`. High amounts, amounts far above the card normal spending, and night-time transactions push predictions toward fraud, while some categories (`shopping_pos`, `home`) push away from it. `secs_since_last_txn`, `txn_count_24h` and `card_same_slot_share` are also in the top 15, so the personalized features are used by the model. About **25%** of the total absolute SHAP impact comes from the five history features.

<!-- After adding the images to an images/ folder, remove this comment markup so they show:
![SHAP importance](images/shap_importance.png)
![SHAP summary](images/shap_summary.png)
![SHAP single transaction](images/shap_waterfall.png)
![secs_since_last_txn dependence](images/shap_dependence.png)
-->

- **Single-transaction example (the highest-scoring transaction in the sample):** an amount of about $826 that is 13.4 times the card average, made at 23:00 (night time slot), pushed the model output from an average of -10.15 to +5.53 (log-odds), a fraud probability of about 99.6%. The largest contributions were `amt_log` (+6.39), `amt_vs_card_mean` (+2.32), `time_slot_Night` (+1.95) and `hour` (+1.81); the history features `txn_count_1h`, `secs_since_last_txn` and `txn_count_24h` added about +1.25 together.
- **`secs_since_last_txn` is not a straight line.** Its impact is highest for gaps of roughly 10 to 25 hours, near zero or slightly negative for gaps beyond about 2 days, and mostly negative for gaps under an hour, except for night-time transactions, which can reach about +1. So the model did not learn "short gap means fraud"; it combines the gap with the time of day.

SHAP shows what the model uses, not what causes fraud. `city_pop_log`, `age_at_transaction` and `long` are almost fixed for each card, so part of their impact is the model recognizing a cardholder.

## Run the API

The final LightGBM model is served with FastAPI. It builds the same features as the notebooks and returns the fraud probability, the decision at the frozen threshold (0.329), and the history features it used.

1. Install: `pip install -r requirements-api.txt`
2. Generate `models/card_history.parquet` with the cell in notebook 02 that saves it. The file is large, so it is not committed. The other files in `models/` (`lgbm_final.joblib`, `feature_pipe.joblib`, `model_config.json`, `template_row.parquet`) are committed.
3. Start the server from the repository root: `uvicorn api.main:app --reload`
4. Open `http://127.0.0.1:8000/docs`, choose `POST /predict`, and send a transaction.

Example response for a high-risk test transaction:

```json
{
  "fraud_probability": 0.9998,
  "is_fraud": true,
  "threshold": 0.329,
  "prior_transactions_on_card": 619,
  "history_features": {
    "secs_since_last_txn": 61334,
    "amt_vs_card_mean": 4.7579,
    "txn_count_1h": 0,
    "txn_count_24h": 8,
    "card_same_slot_share": 0.2391
  }
}
```

**Verification:** for this transaction the notebook model gives 0.99981 and the API returns 0.9998. The history function in `src/history.py` was also compared with the batch features from notebook 03 on 2,000 validation transactions, and all five features matched.

**Limitation:** the API reads each card past transactions from `card_history.parquet` and does not add the new transaction to that history, so it is not yet ready for a live stream.

## Limitations

- **Simulated data.** Results show that the method works here. They do not prove production readiness.
- **All new cards are fraud.** In this dataset, every card with a very short history is fraud (all 74 short cards in train, and all 106 transactions from 11 unseen cards in validation). A model can learn "tiny history means fraud", which would fail on real data. Short cards were removed from training, and the main results are reported on **seen cards only**. Cold-start behavior cannot be measured reliably, because there are no legitimate new-card examples. A cold-start model without history features scored 0.776 PR-AUC on seen cards and caught 80 of 106 unseen-card frauds on validation.
- **Same cardholders in train and test.** The model may partly recognize individual cards. Performance on brand-new customers is untested.
- **Fraud rate falls over time** (0.58%, 0.44%, 0.33%). Precision and thresholds may drift on later data.
- **Overfitting gap.** Training PR-AUC is 0.988, against 0.913 on validation and 0.917 on test. Test performance did not drop, but the gap is real.
- **Test-label exposure.** Early exploratory analysis used fraud labels across the whole dataset, including the test period. No model, feature, threshold or setting was tuned on the test set, and it was evaluated once.
- **Sensitive attribute.** `gender` is a model input and contributes to some predictions (about +0.46 in log-odds in the explained example). A real system should review whether it should be used at all.
- **API history.** The API does not update a card history with new transactions (see above).
- **Minor:** 88 transactions (0.005%) share an exact timestamp with another transaction on the same card; the effect is negligible.

## Project status

- [x] Data cleaning and chronological split
- [x] Feature selection and feature pipeline
- [x] Baseline models and metrics
- [x] Personalized history features (leak-tested)
- [x] Tuning, threshold selection, single test evaluation
- [x] SHAP analysis (global importance, single-transaction explanation, feature dependence)
- [x] Saved model, pipeline and feature code; FastAPI prediction endpoint (verified against the notebook)
- [ ] Cold-start routing: send cards with little history to a general model (optional)
- [ ] API that updates card history after each transaction
- [ ] Dashboard (frontend)

## Repository structure and how to run the notebooks

```
financial-transaction-intelligence/
├── 01_dataset_audit.ipynb
├── 02_train_validation_test_split.ipynb
├── 03_personalized_feature_engineering.ipynb
├── 04_model_explainability_SHAP.ipynb
├── api/
│   └── main.py                  FastAPI prediction endpoint
├── src/
│   ├── features.py              row-level features used by the pipeline
│   └── history.py               per-card history features for one transaction
├── models/                      saved model, pipeline, config, template row
├── requirements.txt             everything for the notebooks
├── requirements-api.txt         only what the API needs
├── LICENSE
└── README.md
```

1. Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle and place them in a folder (the notebooks use a Google Drive path stored in the `DATA` variable at the top).
2. Run `03_personalized_feature_engineering.ipynb` to create `history_features.parquet`.
3. Run `02_train_validation_test_split.ipynb` for the pipeline, models, thresholds, test evaluation and the saved API files.
4. Run `04_model_explainability_SHAP.ipynb` for the SHAP analysis.

Large files (`*.csv`, `*.parquet`, `venv/`) are not committed, with the exception of `models/template_row.parquet`, which is small. All random seeds are fixed (`random_state=42`).

**Tech stack:** Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, SHAP, FastAPI, imbalanced-learn (SMOTE experiment), Matplotlib.
