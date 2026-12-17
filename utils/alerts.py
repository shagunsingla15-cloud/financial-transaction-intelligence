"""
Fraud-alert queue.

An alert = one model-flagged transaction (fraud probability >= the saved decision threshold).
Alert IDs are derived from the transaction ID, so they are stable and never depend on row order.
Review statuses are saved in a local SQLite file (data/processed/alerts.db) and survive restarts.
A missing row means the alert is still "New".
"""
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from utils import data_repository as repo
from utils.helpers import ROOT
from utils.prediction import get_severity_config

DB_PATH = ROOT / "data" / "processed" / "alerts.db"
STATUSES = ["New", "Under Review", "Resolved"]


# ---- persistence ---------------------------------------------------------------------------
def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("CREATE TABLE IF NOT EXISTS alert_status ("
                "alert_id TEXT PRIMARY KEY, txn_id TEXT NOT NULL, "
                "status TEXT NOT NULL, updated_at TEXT NOT NULL)")
    return con

def load_statuses() -> dict:
    """Read every saved status from the database and mirror it into st.session_state."""
    with closing(_conn()) as con:
        d = dict(con.execute("SELECT alert_id, status FROM alert_status").fetchall())
    st.session_state.alert_status_by_id = d
    return d

def set_status(pairs, status: str):
    """pairs: iterable of (alert_id, txn_id). Saves to SQLite, then refreshes shared state."""
    if status not in STATUSES:
        raise ValueError(status)
    now = datetime.now().isoformat(timespec="seconds")
    with closing(_conn()) as con, con:                     # `with con` commits the transaction
        for alert_id, txn_id in pairs:
            if status == "New":
                con.execute("DELETE FROM alert_status WHERE alert_id = ?", (alert_id,))
            else:
                con.execute("INSERT INTO alert_status (alert_id, txn_id, status, updated_at) VALUES (?,?,?,?) "
                            "ON CONFLICT(alert_id) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at",
                            (alert_id, txn_id, status, now))
    load_statuses()


# ---- alert table ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Building alert queue…")
def get_alerts():
    df = repo.get_dataset()
    if df is None or not df["predicted_fraud"].notna().any():
        return None
    cols = ["txn_id", "timestamp", "cardholder_id", "merchant", "category",
            "amount", "fraud_probability", "split"]
    sub = df.loc[df["predicted_fraud"].fillna(False).to_numpy(dtype=bool), cols].copy()
    for c in ["merchant", "category", "split"]:
        sub[c] = sub[c].astype(str)
    for n in (12, 16, 32):                                  # stable ID; lengthen only if it ever collides
        ids = "ALR-" + sub["txn_id"].str[:n].str.upper()
        if not ids.duplicated().any():
            break
    sub["alert_id"] = ids
    high_min = get_severity_config()["high_min"]
    if high_min is None:
        sub["severity"] = "Flagged"
    else:
        sub["severity"] = np.where(sub["fraud_probability"] >= high_min, "High", "Medium")
    return sub.reset_index(drop=True)

def severity_defined() -> bool:
    return get_severity_config()["high_min"] is not None

def in_window(alerts, date_range):
    """Alerts inside the date range, with their current saved status attached."""
    statuses = load_statuses()
    a = alerts
    if date_range:
        s = pd.Timestamp(date_range[0])
        e = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        a = a[(a["timestamp"] >= s) & (a["timestamp"] < e)]
    return a.assign(status=a["alert_id"].map(statuses).fillna("New"))

def counts(w) -> dict:
    return dict(
        total=len(w),
        new=int((w["status"] == "New").sum()),
        review=int((w["status"] == "Under Review").sum()),
        resolved=int((w["status"] == "Resolved").sum()),
        high=int((w["severity"] == "High").sum()) if severity_defined() else None,
    )

def alert_for_transaction(txn_id):
    """For other pages (e.g. Investigation): the alert and saved status for a transaction, or None."""
    a = get_alerts()
    if a is None:
        return None
    hit = a[a["txn_id"] == txn_id]
    if hit.empty:
        return None
    r = hit.iloc[0]
    return dict(alert_id=r["alert_id"], severity=r["severity"],
                status=load_statuses().get(r["alert_id"], "New"))