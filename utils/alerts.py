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
                "status TEXT NOT NULL, updated_at TEXT NOT NULL, outcome TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS txn_review ("
                "txn_id TEXT PRIMARY KEY, outcome TEXT NOT NULL, updated_at TEXT NOT NULL)")
    cols = [r[1] for r in con.execute("PRAGMA table_info(alert_status)")]
    if "outcome" not in cols:                              # upgrade a database created before outcomes existed
        con.execute("ALTER TABLE alert_status ADD COLUMN outcome TEXT")
        con.commit()
    return con

def load_statuses() -> dict:
    """Read every saved status from the database and mirror it into st.session_state."""
    with closing(_conn()) as con:
        d = dict(con.execute("SELECT alert_id, status FROM alert_status").fetchall())
    st.session_state.alert_status_by_id = d
    return d

OUTCOMES = ["Confirmed fraud", "Not fraud"]          # recorded by a reviewer when an alert is Resolved

def load_outcomes() -> dict:
    with closing(_conn()) as con:
        return {a: o for a, o in con.execute("SELECT alert_id, outcome FROM alert_status") if o}

def set_review(txn_id, outcome):
    """Record (or clear, with outcome=None) a reviewer's outcome for a transaction that has NO alert,
    e.g. one the model did not flag. Use outcome='Confirmed fraud' for fraud the model missed."""
    if outcome is not None and outcome not in OUTCOMES:
        raise ValueError(outcome)
    with closing(_conn()) as con, con:
        if outcome is None:
            con.execute("DELETE FROM txn_review WHERE txn_id = ?", (txn_id,))
        else:
            con.execute("INSERT INTO txn_review (txn_id, outcome, updated_at) VALUES (?,?,?) "
                        "ON CONFLICT(txn_id) DO UPDATE SET outcome=excluded.outcome, updated_at=excluded.updated_at",
                        (txn_id, outcome, datetime.now().isoformat(timespec="seconds")))

def all_outcomes() -> dict:
    """txn_id -> reviewer outcome, for every reviewed transaction (flagged or not). Single source of truth."""
    with closing(_conn()) as con:
        d = {t: o for t, o in con.execute("SELECT txn_id, outcome FROM alert_status WHERE outcome IS NOT NULL AND outcome != ''")}
        d.update({t: o for t, o in con.execute("SELECT txn_id, outcome FROM txn_review")})
    return d

def set_status(pairs, status: str, outcome: str = None):
    """pairs: iterable of (alert_id, txn_id). Saves to SQLite, then refreshes shared state.
    outcome ('Confirmed fraud' / 'Not fraud') is kept only when status is 'Resolved'."""
    if status not in STATUSES:
        raise ValueError(status)
    if outcome is not None and outcome not in OUTCOMES:
        raise ValueError(outcome)
    outcome = outcome if status == "Resolved" else None
    now = datetime.now().isoformat(timespec="seconds")
    with closing(_conn()) as con, con:                     # `with con` commits the transaction
        for alert_id, txn_id in pairs:
            if status == "New":
                con.execute("DELETE FROM alert_status WHERE alert_id = ?", (alert_id,))
            else:
                con.execute("INSERT INTO alert_status (alert_id, txn_id, status, updated_at, outcome) VALUES (?,?,?,?,?) "
                            "ON CONFLICT(alert_id) DO UPDATE SET status=excluded.status, "
                            "updated_at=excluded.updated_at, outcome=excluded.outcome",
                            (alert_id, txn_id, status, now, outcome))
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
    outcomes = load_outcomes()
    a = alerts
    if date_range:
        s = pd.Timestamp(date_range[0])
        e = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        a = a[(a["timestamp"] >= s) & (a["timestamp"] < e)]
    return a.assign(status=a["alert_id"].map(statuses).fillna("New"),
                    outcome=a["alert_id"].map(outcomes).fillna(""))

def counts(w) -> dict:
    return dict(
        total=len(w),
        new=int((w["status"] == "New").sum()),
        review=int((w["status"] == "Under Review").sum()),
        resolved=int((w["status"] == "Resolved").sum()),
        confirmed=int((w["outcome"] == "Confirmed fraud").sum()),
        not_fraud=int((w["outcome"] == "Not fraud").sum()),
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
                status=load_statuses().get(r["alert_id"], "New"),
                outcome=load_outcomes().get(r["alert_id"], ""))