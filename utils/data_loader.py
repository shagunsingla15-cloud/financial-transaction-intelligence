from datetime import datetime
import pandas as pd
import streamlit as st
from utils.helpers import ROOT

# Created by:  python scripts/build_dashboard_data.py
SCORED_PATH = ROOT / "data" / "processed" / "transactions_scored.parquet"

@st.cache_resource(show_spinner="Loading transactions…")
def load_scored():
    """Scored transaction table (read-only; shared by every page)."""
    if not SCORED_PATH.exists():
        return None
    return pd.read_parquet(SCORED_PATH)

def data_loaded_at():
    return datetime.fromtimestamp(SCORED_PATH.stat().st_mtime) if SCORED_PATH.exists() else None