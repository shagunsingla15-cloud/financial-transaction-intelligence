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


# ---------------------------------------------------------------------------------------------
# Transaction search / filtering (shared by Transactions and any page that links to it).
# Returns row POSITIONS instead of copying a filtered DataFrame, so it stays fast on 1.85M rows.
# ---------------------------------------------------------------------------------------------
import numpy as np

SORT_OPTIONS = ["Newest first", "Oldest first", "Highest fraud probability", "Highest amount"]

def _search_mask(df, q):
    q = q.strip()
    mask = np.zeros(len(df), dtype=bool)
    ql = q.lower()
    if len(ql) >= 6 and all(c in "0123456789abcdef" for c in ql):      # transaction ID prefix
        mask |= df["txn_id"].str.startswith(ql).to_numpy(dtype=bool, na_value=False)
    cats = df["merchant"].cat.categories                               # merchant name contains
    hit = cats[cats.str.contains(q, case=False, regex=False)]
    if len(hit):
        mask |= df["merchant"].isin(hit).to_numpy()
    digits = q.replace(" ", "").replace("•", "")                       # cardholder id (full or last digits)
    if digits.isdigit() and len(digits) >= 4:
        cards = df["cardholder_id"].unique()
        hit = [c for c in cards if digits in str(c)]
        if hit:
            mask |= df["cardholder_id"].isin(hit).to_numpy()
    return mask

def query_positions(df, filters, date_range=None, outcome_map=None):
    """Row positions (into df) matching the filters, ordered as filters['sort']."""
    mask = np.ones(len(df), dtype=bool)
    if date_range:
        s = pd.Timestamp(date_range[0])
        e = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        ts = df["timestamp"]
        mask &= ((ts >= s) & (ts < e)).to_numpy()
    if filters.get("search", "").strip():
        mask &= _search_mask(df, filters["search"])
    if filters.get("category"):
        mask &= df["category"].isin(filters["category"]).to_numpy()
    if filters.get("amount_range"):
        lo, hi = filters["amount_range"]
        if lo is not None:
            mask &= (df["amount"] >= lo).to_numpy()
        if hi is not None:
            mask &= (df["amount"] <= hi).to_numpy()
    if filters.get("cardholder_id") is not None:
        mask &= (df["cardholder_id"].to_numpy() == filters["cardholder_id"])

    pred = df["predicted_fraud"]
    known = pred.notna().to_numpy()
    flagged = pred.fillna(False).to_numpy(dtype=bool)
    # Risk level has two tiers, both derived from the project's saved decision threshold:
    # High = probability >= threshold (flagged), Low = below it.
    if filters.get("prediction") == "Flagged" or filters.get("risk") == "High":
        mask &= flagged
    if filters.get("prediction") == "Not flagged" or filters.get("risk") == "Low":
        mask &= known & ~flagged

    oc = filters.get("outcome", "All")
    if oc != "All":                                  # reviewer outcome: txn_id -> 'Confirmed fraud' / 'Not fraud'
        m = outcome_map or {}
        if oc == "Not recorded":
            if m:
                mask &= ~df["txn_id"].isin(list(m)).to_numpy()
        else:
            ids = [t for t, o in m.items() if o == oc]
            mask &= df["txn_id"].isin(ids).to_numpy() if ids else np.zeros(len(df), dtype=bool)

    idx = np.flatnonzero(mask)                      # ascending time (data is time-sorted)
    sort = filters.get("sort", "Newest first")
    if sort == "Newest first":
        idx = idx[::-1]
    elif sort == "Highest fraud probability":
        p = np.nan_to_num(df["fraud_probability"].to_numpy(), nan=-1.0)
        idx = idx[np.argsort(-p[idx], kind="stable")]
    elif sort == "Highest amount":
        a = df["amount"].to_numpy()
        idx = idx[np.argsort(-a[idx], kind="stable")]
    return idx

def page_of(df, positions, page, page_size):
    start = page * page_size
    return df.iloc[positions[start:start + page_size]]