"""
Build the scored transaction table used by the Streamlit dashboard.

Run ONCE from the repository root (and again only if the model or data changes):
    python scripts/build_dashboard_data.py

Inputs : data/raw/fraudTrain.csv, data/raw/fraudTest.csv
         models/feature_pipe.joblib, models/lgbm_final.joblib, models/model_config.json
Output : data/processed/transactions_scored.parquet

It reuses your own feature pipeline and saved model. Nothing is retrained.
History features are computed exactly as in notebook 03 (earlier transactions of the same card only).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))            # joblib needs to import features.py
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "transactions_scored.parquet"
EXPL_OUT = ROOT / "data" / "processed" / "explanations.parquet"
CHUNK = 250_000


# ---- history features (copied from notebook 03) --------------------------------------------
def count_in_window(df, window_sec):
    secs = (df["trans_date_trans_time"] - pd.Timestamp("1970-01-01")).dt.total_seconds().values
    out = np.zeros(len(df))
    for _, idx in df.groupby("cc_num").indices.items():
        t = secs[idx]
        left = np.searchsorted(t, t - window_sec, side="left")
        out[idx] = np.arange(len(t)) - left
    return pd.Series(out, index=df.index)


def same_slot_share(df):
    h = df["trans_date_trans_time"].dt.hour
    slot = np.select([h.between(5, 8), h.between(9, 16), h.between(17, 21)],
                     ["Early_Morning", "Daytime", "Evening"], default="Night")
    tmp = pd.DataFrame({"cc_num": df["cc_num"], "slot": slot})
    same_before = tmp.groupby(["cc_num", "slot"]).cumcount()
    all_before = df.groupby("cc_num").cumcount()
    return same_before / all_before.replace(0, np.nan)


def add_history(data):
    g = data.groupby("cc_num")
    data["secs_since_last_txn"] = g["trans_date_trans_time"].diff().dt.total_seconds()
    prev_sum = g["amt"].cumsum() - data["amt"]
    prev_cnt = g.cumcount()
    data["amt_vs_card_mean"] = data["amt"] / (prev_sum / prev_cnt.replace(0, np.nan))
    data["txn_count_1h"] = count_in_window(data, 3600)
    data["txn_count_24h"] = count_in_window(data, 24 * 3600)
    data["card_same_slot_share"] = same_slot_share(data)
    return data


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
    data["split"] = np.where(ts < train_cut, "train", np.where(ts < val_cut, "validation", "test"))
    print(data["split"].value_counts().to_string())

    print("Computing history features…")
    data = add_history(data)

    print("Scoring with the saved pipeline + LightGBM model…")
    pipe = joblib.load(ROOT / "models" / "feature_pipe.joblib")
    model = joblib.load(ROOT / "models" / "lgbm_final.joblib")
    cfg = json.load(open(ROOT / "models" / "model_config.json"))
    feats = data.drop(columns=["is_fraud"])
    probs = np.empty(n, dtype="float32")
    for i in range(0, n, CHUNK):
        X = pipe.transform(feats.iloc[i:i + CHUNK])[cfg["columns"]]
        probs[i:i + CHUNK] = model.predict_proba(X)[:, 1]
        print(f"  scored {min(i + CHUNK, n):,}/{n:,}")

    # ---- feature contributions (LightGBM's built-in TreeSHAP) for model-flagged rows only ----------
    thr = cfg.get("threshold")
    if thr is not None:
        try:
            pos = np.flatnonzero(probs >= thr)
            names = list(cfg["columns"])
            C, V = [], []
            for i in range(0, len(pos), CHUNK):
                X = pipe.transform(feats.iloc[pos[i:i + CHUNK]])[names]
                C.append(np.asarray(model.predict(X, pred_contrib=True), dtype="float32"))
                V.append(X.to_numpy(dtype="float32"))
            C, V = np.vstack(C), np.vstack(V)
            ex = pd.DataFrame(C[:, :-1], columns=["c__" + n for n in names])
            ex = pd.concat([ex, pd.DataFrame(V, columns=["v__" + n for n in names])], axis=1)
            ex.insert(0, "bias", C[:, -1])
            ex.insert(0, "txn_id", data["trans_num"].astype(str).to_numpy()[pos])
            ex.to_parquet(EXPL_OUT, index=False)
            print(f"Saved contributions for {len(ex):,} flagged transactions -> {EXPL_OUT}")
        except Exception as e:                      # model type without pred_contrib -> page shows 'unavailable'
            print("Skipping feature contributions:", e)

    train_cards = set(data.loc[data["split"] == "train", "cc_num"].unique())
    out = pd.DataFrame({
        "txn_id": data["trans_num"].astype(str),
        "timestamp": data["trans_date_trans_time"],
        "cardholder_id": data["cc_num"].astype("int64"),
        "merchant": data["merchant"].astype(str).str.removeprefix("fraud_").astype("category"),
        "category": data["category"].astype("category"),
        "amount": data["amt"].astype("float32"),
        "city": data["city"].astype("category"),
        "state": data["state"].astype("category"),
        "actual_fraud": data["is_fraud"].astype("int8"),
        "fraud_probability": probs,
        "split": data["split"].astype("category"),
        "seen_card": data["cc_num"].isin(train_cards),
    })
    for c in ["secs_since_last_txn", "amt_vs_card_mean", "txn_count_1h",
              "txn_count_24h", "card_same_slot_share"]:
        out[c] = data[c].astype("float32")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"Saved {len(out):,} rows -> {OUT}")


if __name__ == "__main__":
    main()