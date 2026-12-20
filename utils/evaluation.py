"""
Model evaluation computed from the SAVED predictions in the scored table (never retrains, never re-scores).
Metrics are shown per split (validation / test / train) and per card type (seen / unseen in training).
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve
from utils import data_repository as repo
from utils.helpers import ROOT
from utils.prediction import get_threshold_info

MODELS_DIR = ROOT / "models"
PRIMARY_MODEL = "lgbm_final.joblib"
SPLITS = ["validation", "test", "train"]
SUBSETS = {"All cards": "all", "Seen cards": "seen", "Unseen cards": "unseen"}

def list_models():
    return sorted(p.name for p in MODELS_DIR.glob("*.joblib") if "pipe" not in p.name.lower())

def _metrics(y, p, thr):
    n, pos = len(y), int(y.sum())
    if n == 0 or pos == 0 or pos == n:
        return dict(n=n, positives=pos, ok=False)
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec) if prec and (prec + rec) else None
    pr, rc, _ = precision_recall_curve(y, p)
    step = max(1, len(pr) // 800)                              # thin the curve for plotting
    return dict(n=n, positives=pos, ok=True, pr_auc=float(average_precision_score(y, p)),
                precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn,
                curve=(rc[::step], pr[::step]))

@st.cache_resource(show_spinner="Evaluating saved predictions…")
def evaluate():
    df = repo.get_dataset()
    thr = get_threshold_info().get("threshold")
    if df is None or thr is None or not df["fraud_probability"].notna().any():
        return None
    split = df["split"].astype(str).to_numpy()
    seen = df["seen_card"].to_numpy(dtype=bool)
    y_all = df["actual_fraud"].to_numpy()
    p_all = df["fraud_probability"].to_numpy(dtype="float64")
    out = {}
    for s in SPLITS:
        for name, key in SUBSETS.items():
            m = split == s
            if key == "seen":
                m &= seen
            elif key == "unseen":
                m &= ~seen
            out[(s, key)] = _metrics(y_all[m], p_all[m], thr)
    ctx = []
    for s in SPLITS:
        d = df[split == s]
        ctx.append(dict(split=s.capitalize(), rows=len(d), start=d["timestamp"].min(), end=d["timestamp"].max(),
                        fraud=int(d["actual_fraud"].sum()), seen=int(d["seen_card"].sum()),
                        unseen=int((~d["seen_card"]).sum())))
    return dict(results=out, context=pd.DataFrame(ctx), threshold=thr)

@st.cache_resource(show_spinner="Reading model…")
def feature_importance():
    """Gain importance read from the saved LightGBM model (no training)."""
    try:
        import joblib
        m = joblib.load(MODELS_DIR / PRIMARY_MODEL)
        b = m.booster_
        gain = np.asarray(b.feature_importance(importance_type="gain"), dtype="float64")
        s = pd.Series(gain, index=b.feature_name())
        return (s / s.sum()).sort_values(ascending=False)
    except Exception:
        return None


# ---- general (non-personalised) comparison ------------------------------------------------------
GENERAL_PRED_PATH = ROOT / "data" / "processed" / "general_predictions.parquet"

def general_available() -> bool:
    return GENERAL_PRED_PATH.exists()

@st.cache_resource(show_spinner="Evaluating general model…")
def evaluate_general():
    """Same metrics as evaluate(), for the general model, on validation/test only, at the SAME saved threshold."""
    df = repo.get_dataset()
    thr = get_threshold_info().get("threshold")
    if df is None or thr is None or not GENERAL_PRED_PATH.exists():
        return None
    gp = pd.read_parquet(GENERAL_PRED_PATH).set_index("txn_id")["general_probability"]
    sub = df[df["split"].astype(str).isin(["validation", "test"])]
    p = gp.reindex(sub["txn_id"]).to_numpy(dtype="float64")
    ok = ~np.isnan(p)
    sub, p = sub[ok], p[ok]
    split = sub["split"].astype(str).to_numpy()
    seen = sub["seen_card"].to_numpy(dtype=bool)
    y = sub["actual_fraud"].to_numpy()
    out = {}
    for s in ("validation", "test"):
        for key in ("all", "seen", "unseen"):
            m = split == s
            if key == "seen":
                m &= seen
            elif key == "unseen":
                m &= ~seen
            out[(s, key)] = _metrics(y[m], p[m], thr)
    return out


@st.cache_resource(show_spinner=False)
def _general_series():
    if not GENERAL_PRED_PATH.exists():
        return None
    return pd.read_parquet(GENERAL_PRED_PATH).set_index("txn_id")["general_probability"]

def general_score(txn_id):
    """General-model fraud probability for one transaction (validation/test periods only), else None."""
    s = _general_series()
    if s is None or txn_id not in s.index:
        return None
    return float(s.loc[txn_id])