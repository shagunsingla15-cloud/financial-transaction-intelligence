import sys, json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE / "src"))          # needed so joblib can import features.py
from history import history_features

pipe = joblib.load(BASE / "models" / "feature_pipe.joblib")
model = joblib.load(BASE / "models" / "lgbm_final.joblib")
cfg = json.load(open(BASE / "models" / "model_config.json"))
template = pd.read_parquet(BASE / "models" / "template_row.parquet")
hist = pd.read_parquet(BASE / "models" / "card_history.parquet")
by_card = {k: g for k, g in hist.groupby("cc_num")}

app = FastAPI(title="Fraud detection API")

class Transaction(BaseModel):
    cc_num: int
    trans_date_trans_time: str
    category: str
    amt: float
    gender: str
    lat: float
    long: float
    city_pop: int
    dob: str
    merch_lat: float
    merch_long: float

@app.post("/predict")
def predict(t: Transaction):
    ts = pd.Timestamp(t.trans_date_trans_time)
    g = by_card.get(t.cc_num)
    past = g[g["trans_date_trans_time"] < ts] if g is not None else hist.iloc[0:0]
    hf = history_features(ts, t.amt, past)          # only strictly earlier transactions

    row = template.copy()
    for k, v in t.model_dump().items():
        row[k] = ts if k == "trans_date_trans_time" else v
    for k, v in hf.items():
        row[k] = v

    X = pipe.transform(row)[cfg["columns"]]
    p = float(model.predict_proba(X)[:, 1][0])
    return {
        "fraud_probability": round(p, 4),
        "is_fraud": bool(p >= cfg["threshold"]),
        "threshold": cfg["threshold"],
        "prior_transactions_on_card": int(len(past)),
        "history_features": {k: (None if pd.isna(v) else float(v)) for k, v in hf.items()},
    }