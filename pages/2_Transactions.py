import math
import streamlit as st
from components.page_header import page_header
from components.tables import transactions_table
from utils import alerts as al
from utils import data_repository as repo
from utils.helpers import fmt_int, mask_id, esc
from utils.state import DEFAULT_FILTERS, open_transaction

df = repo.get_dataset()

if df is None:
    page_header("Transactions", "Search and explore the available transaction records.")
    st.error("Scored data not found. From the project root run:  python scripts/build_dashboard_data.py")
    st.stop()

stat = repo.status()
has_pred = stat["predictions"] and stat["threshold"] is not None
lo, hi = repo.date_bounds(df)
f = {**DEFAULT_FILTERS, **st.session_state.transaction_filters}
st.session_state.transaction_filters = f
WIDGET_KEYS = ["tx_search", "tx_date", "tx_category", "tx_min", "tx_max", "tx_prediction",
               "tx_risk", "tx_outcome", "tx_sort", "tx_pagesize"]


# ---- callbacks: widgets -> shared state --------------------------------------------------
def _sync():
    ss, f = st.session_state, st.session_state.transaction_filters
    f["search"] = ss.get("tx_search", f["search"])
    f["category"] = list(ss.get("tx_category", f["category"]))
    f["prediction"] = ss.get("tx_prediction", f["prediction"])
    f["risk"] = ss.get("tx_risk", f["risk"])
    f["outcome"] = ss.get("tx_outcome", f["outcome"])
    f["sort"] = ss.get("tx_sort", f["sort"])
    f["page_size"] = ss.get("tx_pagesize", f["page_size"])
    mn, mx = ss.get("tx_min"), ss.get("tx_max")
    f["amount_range"] = (mn, mx) if (mn is not None or mx is not None) else None
    d = ss.get("tx_date")
    if isinstance(d, (tuple, list)) and len(d) == 2:
        ss.date_range = tuple(d)
    f["page"] = 0

def _reset():
    st.session_state.transaction_filters = dict(DEFAULT_FILTERS)
    st.session_state.date_range = None
    for k in WIDGET_KEYS:
        st.session_state.pop(k, None)

def _clear_card():
    st.session_state.transaction_filters["cardholder_id"] = None
    st.session_state.transaction_filters["page"] = 0

def _move(delta):
    st.session_state.transaction_filters["page"] += delta


# ---- query -------------------------------------------------------------------------------
date_range = st.session_state.date_range or (lo, hi)
outcome_map = al.all_outcomes()
positions = repo.query_positions(df, f, date_range, outcome_map)
total = len(positions)

head_l, head_r = st.columns([4, 2], vertical_alignment="bottom")
with head_l:
    page_header("Transactions", "Search and explore the available transaction records.")
with head_r:
    st.markdown(f'<div style="text-align:right" class="fti-desc"><b style="font-size:1.25rem">{fmt_int(total)}</b>'
                f' of {fmt_int(len(df))} transactions match</div>', unsafe_allow_html=True)

# ---- filters -----------------------------------------------------------------------------
with st.container(key="panel_tx_filters"):
    r1a, r1b = st.columns([5, 1], vertical_alignment="bottom")
    r1a.text_input("Search", value=f["search"], key="tx_search", on_change=_sync,
                   placeholder="Search by transaction ID, merchant, or cardholder ID (full or last digits)")
    r1b.button("Reset filters", on_click=_reset, width="stretch")

    c1, c2, c3, c4, c5 = st.columns([2.2, 2.2, 1.6, 1.6, 1.6])
    c1.date_input("Date range", value=date_range, min_value=lo, max_value=hi,
                  format="YYYY-MM-DD", key="tx_date", on_change=_sync)
    cats = sorted(df["category"].cat.categories.tolist())
    c2.multiselect("Category", cats, default=[c for c in f["category"] if c in cats],
                   key="tx_category", on_change=_sync, placeholder="All categories")
    amin, amax = (f["amount_range"] or (None, None))
    c3.number_input("Min amount ($)", min_value=0.0, value=amin, step=1.0, format="%.2f",
                    key="tx_min", on_change=_sync, placeholder="No min")
    c4.number_input("Max amount ($)", min_value=0.0, value=amax, step=1.0, format="%.2f",
                    key="tx_max", on_change=_sync, placeholder="No max")
    c5.selectbox("Sort by", repo.SORT_OPTIONS, index=repo.SORT_OPTIONS.index(f["sort"]),
                 key="tx_sort", on_change=_sync)

    d1, d2, d2b, d3 = st.columns([1.6, 1.6, 1.8, 3.4], vertical_alignment="bottom")
    pred_opts, risk_opts = ["All", "Flagged", "Not flagged"], ["All", "High", "Low"]
    d1.selectbox("Prediction status", pred_opts, index=pred_opts.index(f["prediction"]),
                 key="tx_prediction", on_change=_sync, disabled=not has_pred)
    d2.selectbox("Risk level", risk_opts, index=risk_opts.index(f["risk"]),
                 key="tx_risk", on_change=_sync, disabled=not has_pred)
    out_opts = ["All", "Not recorded", "Confirmed fraud", "Not fraud"]
    d2b.selectbox("Review outcome", out_opts, index=out_opts.index(f["outcome"]) if f["outcome"] in out_opts else 0,
                  key="tx_outcome", on_change=_sync,
                  help="Your own review decisions. Combine with Prediction status = Flagged to find flagged "
                       "transactions you marked Not fraud, or with Not flagged to find fraud the model missed.")
    if f["cardholder_id"] is not None:
        d3.button(f"Cardholder {mask_id(f['cardholder_id'])}  ✕  clear", on_click=_clear_card)
    elif has_pred:
        d3.caption(f"Risk level: High = fraud probability ≥ {stat['threshold']} (the model's saved decision "
                   "threshold), Low = below it. Predictions are model output, not confirmed fraud.")
    else:
        d3.caption("Prediction and risk filters are unavailable: no predictions/threshold loaded.")

st.write("")

# ---- table + pagination ------------------------------------------------------------------
with st.container(key="panel_tx_table"):
    if total == 0:
        st.info("No transactions match these filters. Try widening the date range or use **Reset filters**.")
    else:
        size = f["page_size"]
        pages = max(1, math.ceil(total / size))
        f["page"] = min(max(f["page"], 0), pages - 1)
        rows = repo.page_of(df, positions, f["page"], size)
        transactions_table(rows, on_open=open_transaction, outcomes=outcome_map)

        st.markdown('<hr class="fti-hr">', unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns([1, 1, 4, 1.4], vertical_alignment="center")
        p1.button("← Previous", on_click=_move, args=(-1,), disabled=f["page"] == 0, width="stretch")
        p2.button("Next →", on_click=_move, args=(1,), disabled=f["page"] >= pages - 1, width="stretch")
        a = f["page"] * size + 1
        b = min((f["page"] + 1) * size, total)
        p3.markdown(f'<div class="fti-td">Rows {a:,}–{b:,} of {total:,} · Page {f["page"] + 1:,} of {pages:,}</div>',
                    unsafe_allow_html=True)
        sizes = [25, 50, 100]
        p4.selectbox("Rows per page", sizes, index=sizes.index(size) if size in sizes else 0,
                     key="tx_pagesize", on_change=_sync, label_visibility="collapsed")