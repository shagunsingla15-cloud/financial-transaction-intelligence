import pandas as pd
import streamlit as st
from utils.data_loader import load_scored, data_loaded_at
from utils.prediction import get_threshold_info

@st.cache_resource(show_spinner="Preparing dataset…")
def get_dataset():
    """Single source of truth for every page. Treat the returned DataFrame as read-only."""
    df = load_scored()
    if df is None:
        return None
    thr = get_threshold_info().get("threshold")
    if thr is not None:
        flag = (df["fraud_probability"] >= thr).astype("boolean")
        df = df.assign(predicted_fraud=flag.where(df["fraud_probability"].notna()))
    else:
        df = df.assign(predicted_fraud=pd.array([pd.NA] * len(df), dtype="boolean"))
    return df

def status():
    df = get_dataset()
    info = get_threshold_info()
    return dict(
        rows=0 if df is None else len(df),
        predictions=df is not None and bool(df["fraud_probability"].notna().any()),
        threshold=info.get("threshold"),
        model_version=info.get("model_version"),
        loaded_at=data_loaded_at(),
    )

def date_bounds(df):
    return df["timestamp"].min().date(), df["timestamp"].max().date()

def filter_dates(df, start, end):
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) + pd.Timedelta(days=1)
    return df[(df["timestamp"] >= s) & (df["timestamp"] < e)]

def summarize(df):
    n = len(df)
    has_pred = bool(df["predicted_fraud"].notna().any())
    flagged = int((df["predicted_fraud"] == True).sum()) if has_pred else None  # noqa: E712
    labelled = int(df["actual_fraud"].sum())
    in_sample = float((df["split"] == "train").mean()) if n else 0.0
    return dict(
        total=n, has_pred=has_pred, flagged=flagged,
        flagged_rate=(flagged / n) if has_pred and n else None,
        labelled=labelled, labelled_rate=(labelled / n) if n else None,
        avg_amount=float(df["amount"].mean()) if n else None,
        train_share=in_sample,
    )

def recent_flagged(df, n=8):
    if not df["predicted_fraud"].notna().any():
        return None
    return df[df["predicted_fraud"] == True].nlargest(n, "timestamp")  # noqa: E712