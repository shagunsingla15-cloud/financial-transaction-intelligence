"""Cardholder helpers. Everything is computed from the shared scored dataset; nothing is fabricated."""
import pandas as pd
import streamlit as st
from utils import data_repository as repo

@st.cache_resource(show_spinner="Indexing cardholders…")
def card_summary():
    """One row per cardholder: txn count, flagged count, seen-in-training. Sorted: most flagged first."""
    df = repo.get_dataset()
    if df is None:
        return None
    g = df.assign(_flag=df["predicted_fraud"].fillna(False).astype(bool)).groupby("cardholder_id", observed=True)
    out = pd.DataFrame({
        "txns": g.size(),
        "flagged": g["_flag"].sum().astype(int),
        "seen_card": g["seen_card"].max(),
    }).reset_index()
    return out.sort_values(["flagged", "txns"], ascending=False).reset_index(drop=True)

def card_rows(df, cardholder_id):
    """All of one card's transactions (time-ordered, because the dataset is time-sorted)."""
    return df[df["cardholder_id"].to_numpy() == cardholder_id]

def fmt_duration(seconds) -> str:
    if seconds is None or pd.isna(seconds):
        return "Insufficient history"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds / 86400:.1f} days"