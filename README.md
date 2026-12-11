# Financial Transaction Intelligence: Credit Card Fraud Detection

A fraud detection model for credit card transactions, built with a strict time-based split, leak-tested per-cardholder history features, and gradient boosting (LightGBM and XGBoost). The main result: adding five personalized history features raised validation PR-AUC from 0.865 to 0.913, and the final model reached **0.917 PR-AUC on a test set that was used only once**.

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
8. [Limitations](#limitations)
9. [Project status](#project-status)
10. [Repository structure and how to run](#repository-structure-and-how-to-run)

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

A first SHAP summary plot (`TreeExplainer`, validation sample) was made in notebook 02. A full SHAP analysis notebook is planned. The most influential features are `amt_log`, `amt_vs_card_mean`, `hour` and `time_slot_Night`. High amounts, amounts far above the card normal spending, and night-time transactions push predictions toward fraud, while some categories (`shopping_pos`, `home`) push away from it. `secs_since_last_txn`, `txn_count_24h` and `card_same_slot_share` are also in the top 15, so the personalized features are used by the model.

SHAP shows what the model uses, not what causes fraud. `city_pop_log`, `age_at_transaction` and `long` are almost fixed for each card, so part of their impact is the model recognizing a cardholder.

## Limitations

- **Simulated data.** Results show that the method works here. They do not prove production readiness.
- **All new cards are fraud.** In this dataset, every card with a very short history is fraud (all 74 short cards in train, and all 106 transactions from 11 unseen cards in validation). A model can learn "tiny history means fraud", which would fail on real data. Short cards were removed from training, and the main results are reported on **seen cards only**. Cold-start behavior cannot be measured reliably, because there are no legitimate new-card examples. A cold-start model without history features scored 0.776 PR-AUC on seen cards and caught 80 of 106 unseen-card frauds on validation.
- **Same cardholders in train and test.** The model may partly recognize individual cards. Performance on brand-new customers is untested.
- **Fraud rate falls over time** (0.58%, 0.44%, 0.33%). Precision and thresholds may drift on later data.
- **Overfitting gap.** Training PR-AUC is 0.988, against 0.913 on validation and 0.917 on test. Test performance did not drop, but the gap is real.
- **Test-label exposure.** Early exploratory analysis used fraud labels across the whole dataset, including the test period. No model, feature, threshold or setting was tuned on the test set, and it was evaluated once.
- **Minor:** 88 transactions (0.005%) share an exact timestamp with another transaction on the same card; the effect is negligible.

## Project status

- [x] Data cleaning and chronological split
- [x] Feature selection and feature pipeline
- [x] Baseline models and metrics
- [x] Personalized history features (leak-tested)
- [x] Tuning, threshold selection, single test evaluation
- [x] SHAP summary plot (notebook 02)
- [ ] Full SHAP analysis notebook (planned)
- [ ] Cold-start routing: send cards with little history to a general model (optional)
- [ ] Save model and pipeline; prediction API; dashboard

## Repository structure and how to run

```
Financial-Transaction-Intelligence/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_train_validation_test_split.ipynb
│   ├── 03_personalized_feature_engineering.ipynb
│   └── 04_model_explainability_SHAP.ipynb   (planned, not yet added)
├── requirements.txt
└── README.md
```

1. Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle and place them in a folder (the notebooks use a Google Drive path stored in the `DATA` variable at the top).
2. Run `03_personalized_feature_engineering.ipynb` to create `history_features.parquet`.
3. Run `02_train_validation_test_split.ipynb` for the pipeline, models, thresholds and test evaluation.

Large files (`*.csv`, `*.parquet`, saved models) are not committed. All random seeds are fixed (`random_state=42`).

**Tech stack:** Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, SHAP, imbalanced-learn (SMOTE experiment), Matplotlib.
