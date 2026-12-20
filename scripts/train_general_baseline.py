"""
Train the GENERAL (non-personalised) comparison model for the Model Analytics page.

Run ONCE from the repository root, after scripts/build_dashboard_data.py:
    python scripts/train_general_baseline.py

Same recipe as models/lgbm_final.joblib, with one difference: it does NOT use the five per-card history features
(secs_since_last_txn, amt_vs_card_mean, txn_count_1h, txn_count_24h, card_same_slot_share).
  - same LightGBM settings (read from the saved model)
  - same time-based 70/15/15 split
  - same training rows (train period, with cards of <= 15 training transactions removed, as in notebook 02)
Outputs: models/lgbm_general.joblib and data/processed/general_predictions.parquet (validation + test rows).
The dashboard never trains anything; it only reads these saved results.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "scripts"))
from build_dashboard_data import add_history, RAW, CHUNK      # reuse the exact history-feature code

OUT_MODEL = ROOT / "models" / "lgbm_general.joblib"
OUT_PRED = ROOT / "data" / "processed" / "general_predictions.parquet"
HISTORY = ["secs_since_last_txn", "amt_vs_card_mean", "txn_count_1h", "txn_count_24h", "card_same_slot_share"]
SHORT_CARD_MAX = 15            # notebook 02: cards with <= 15 training transactions are dropped from training


def main():
    files = [RAW / "fraudTrain.csv", RAW / "fraudTest.csv"]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        sys.exit("Missing raw files (put the Kaggle CSVs in data/raw/):\n  " + "\n  ".join(missing))

    print("Loading raw data…")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    data["trans_date_trans_time"] = pd.to_datetime(data["trans_date_trans_time"])
    data = data.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
    data = data.drop(columns=[c for c in ["Unnamed: 0", "first", "last"] if c in data.columns])
    n = len(data)
    ts = data["trans_date_trans_time"]
    train_cut, val_cut = ts.iloc[int(n * 0.70)], ts.iloc[int(n * 0.85)]
    split = np.where(ts < train_cut, "train", np.where(ts < val_cut, "validation", "test"))

    print("Computing features…")
    data = add_history(data)
    pipe = joblib.load(ROOT / "models" / "feature_pipe.joblib")
    saved = joblib.load(ROOT / "models" / "lgbm_final.joblib")
    cfg = json.load(open(ROOT / "models" / "model_config.json"))
    cols = [c for c in cfg["columns"] if c not in HISTORY]
    print(f"General model uses {len(cols)} of {len(cfg['columns'])} features (history features removed).")
    feats = data.drop(columns=["is_fraud"])
    X = pd.concat([pipe.transform(feats.iloc[i:i + CHUNK])[cols] for i in range(0, n, CHUNK)])
    y = data["is_fraud"].to_numpy()

    tr = split == "train"
    counts = data.loc[tr].groupby("cc_num").size()
    short = counts[counts <= SHORT_CARD_MAX].index
    keep = tr & ~data["cc_num"].isin(short).to_numpy()
    print(f"Training on {int(keep.sum()):,} rows ({int(y[keep].sum()):,} fraud); {len(short)} short cards removed.")

    params = {k: v for k, v in saved.get_params().items() if v is not None}
    params.update(n_jobs=-1, verbose=-1)
    model = LGBMClassifier(**params)
    model.fit(X[keep], y[keep])
    joblib.dump(model, OUT_MODEL)

    rows = split != "train"
    probs = model.predict_proba(X[rows])[:, 1].astype("float32")
    pd.DataFrame({"txn_id": data.loc[rows, "trans_num"].astype(str).to_numpy(),
                  "general_probability": probs}).to_parquet(OUT_PRED, index=False)
    print(f"Saved {OUT_MODEL.name} and predictions for {int(rows.sum()):,} validation/test rows -> {OUT_PRED}")


if __name__ == "__main__":
    main()