"""
Per-transaction feature contributions, produced by scripts/build_dashboard_data.py using the model's own
TreeSHAP (LightGBM pred_contrib). They exist ONLY for model-flagged transactions. Nothing is estimated here.
"""
import pandas as pd
import streamlit as st
from utils.helpers import ROOT

EXPL_PATH = ROOT / "data" / "processed" / "explanations.parquet"

@st.cache_resource(show_spinner="Loading explanations…")
def _load():
    if not EXPL_PATH.exists():
        return None
    return pd.read_parquet(EXPL_PATH).set_index("txn_id")

def available() -> bool:
    return _load() is not None

def explain(txn_id, top_n=8):
    """DataFrame(feature, value, contribution) of the top_n drivers by |contribution|, or None."""
    ex = _load()
    if ex is None or txn_id not in ex.index:
        return None
    r = ex.loc[txn_id]
    feats = [c[3:] for c in ex.columns if c.startswith("c__")]
    out = pd.DataFrame({"feature": feats,
                        "value": [r["v__" + f] for f in feats],
                        "contribution": [r["c__" + f] for f in feats]})
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).head(top_n)