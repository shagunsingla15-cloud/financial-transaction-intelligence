import math
import streamlit as st
from components.page_header import page_header
from components.metric_cards import metric_cards
from components.tables import alerts_table
from utils import alerts as al
from utils import data_repository as repo
from utils.helpers import fmt_int, fmt_pct
from utils.state import DEFAULT_ALERT_FILTERS, open_transaction

page_header("Fraud Alerts",
            "A review queue of model-generated flags. An alert means the model scored a transaction "
            "as Predicted Suspicious. It is not proof of fraud.")

df = repo.get_dataset()
stat = repo.status()
alerts = al.get_alerts() if df is not None else None
if alerts is None:
    st.error("Alerts are unavailable: no model predictions or threshold are loaded. "
             "Run  python scripts/build_dashboard_data.py  and check models/model_config.json.")
    st.stop()

lo, hi = repo.date_bounds(df)
sev_on = al.severity_defined()
f = {**DEFAULT_ALERT_FILTERS, **st.session_state.alert_filters}
st.session_state.alert_filters = f
WIDGET_KEYS = ["al_status", "al_outcome", "al_severity", "al_date", "al_sort", "al_pagesize"]


# ---- callbacks ---------------------------------------------------------------------------
def _sync():
    ss, f = st.session_state, st.session_state.alert_filters
    f["status"] = ss.get("al_status", f["status"])
    f["outcome"] = ss.get("al_outcome", f["outcome"])
    f["severity"] = ss.get("al_severity", f["severity"])
    f["sort"] = ss.get("al_sort", f["sort"])
    f["page_size"] = ss.get("al_pagesize", f["page_size"])
    d = ss.get("al_date")
    if isinstance(d, (tuple, list)) and len(d) == 2:
        ss.date_range = tuple(d)
    f["page"] = 0

def _reset():
    st.session_state.alert_filters = dict(DEFAULT_ALERT_FILTERS)
    st.session_state.date_range = None
    for k in WIDGET_KEYS:
        st.session_state.pop(k, None)

def _move(delta):
    st.session_state.alert_filters["page"] += delta

def _set_status(alert_id, txn_id, status):
    al.set_status([(alert_id, txn_id)], status)
    st.toast(f"{alert_id} → {status}")


# ---- data for this view --------------------------------------------------------------------
date_range = st.session_state.date_range or (lo, hi)
win = al.in_window(alerts, date_range)
cnt = al.counts(win)

metric_cards([
    dict(label="Total alerts", value=fmt_int(cnt["total"]),
         sub=f"{fmt_int(cnt['new'])} new · {date_range[0]} → {date_range[1]}", accent="accent"),
    dict(label="High risk", value=fmt_int(cnt["high"]) if sev_on else "Not defined",
         sub="At or above the High-risk probability" if sev_on
         else "No severity bands in project config", accent="fraud"),
    dict(label="Under review", value=fmt_int(cnt["review"]),
         sub=f"{fmt_pct(cnt['review'] / cnt['total'], 1) if cnt['total'] else '—'} of alerts"),
    dict(label="Resolved", value=fmt_int(cnt["resolved"]),
         sub=f"{fmt_int(cnt['confirmed'])} confirmed fraud · {fmt_int(cnt['not_fraud'])} not fraud"),
])
st.write("")

# ---- filters -------------------------------------------------------------------------------
status_opts = ["All"] + al.STATUSES
sev_opts = ["All", "High", "Medium"] if sev_on else ["All"]
sort_opts = ["Newest first", "Oldest first", "Highest fraud probability"]
with st.container(key="panel_al_filters"):
    c1, c1b, c2, c3, c4, c5 = st.columns([1.5, 1.6, 1.4, 2.2, 1.8, 1.1], vertical_alignment="bottom")
    c1.selectbox("Review status", status_opts, index=status_opts.index(f["status"]),
                 key="al_status", on_change=_sync)
    out_opts = ["All", "Not recorded", "Confirmed fraud", "Not fraud"]
    c1b.selectbox("Review outcome", out_opts, index=out_opts.index(f["outcome"]) if f["outcome"] in out_opts else 0,
                  key="al_outcome", on_change=_sync,
                  help="Choose Not fraud to see model-flagged transactions you reviewed and cleared.")
    c2.selectbox("Severity", sev_opts, index=sev_opts.index(f["severity"]) if f["severity"] in sev_opts else 0,
                 key="al_severity", on_change=_sync, disabled=not sev_on,
                 help=None if sev_on else "Severity bands are not defined. See HIGH_RISK_MIN_PROBABILITY in utils/prediction.py")
    c3.date_input("Date range", value=date_range, min_value=lo, max_value=hi,
                  format="YYYY-MM-DD", key="al_date", on_change=_sync)
    c4.selectbox("Sort by", sort_opts, index=sort_opts.index(f["sort"]), key="al_sort", on_change=_sync)
    c5.button("Reset filters", on_click=_reset, width="stretch")

view = win
if f["status"] != "All":
    view = view[view["status"] == f["status"]]
if f["outcome"] == "Not recorded":
    view = view[view["outcome"] == ""]
elif f["outcome"] != "All":
    view = view[view["outcome"] == f["outcome"]]
if sev_on and f["severity"] != "All":
    view = view[view["severity"] == f["severity"]]
if f["sort"] == "Newest first":
    view = view.sort_values("timestamp", ascending=False, kind="stable")
elif f["sort"] == "Oldest first":
    view = view.sort_values("timestamp", ascending=True, kind="stable")
else:
    view = view.sort_values("fraud_probability", ascending=False, kind="stable")
total = len(view)

train_share = float((win["split"] == "train").mean()) if len(win) else 0.0
st.caption(f"Showing {fmt_int(total)} of {fmt_int(len(win))} alerts in this date range. "
           "Status changes are saved to a local database file (data/processed/alerts.db) and persist after restart."
           + (f" {train_share * 100:.0f}% of these alerts fall in the model's training period (in-sample predictions)."
              if train_share > 0 else ""))
st.write("")

# ---- table + pagination --------------------------------------------------------------------
with st.container(key="panel_al_table"):
    if total == 0:
        st.info("No alerts match these filters." if len(win) else "No alerts in this date range.")
    else:
        size = f["page_size"]
        pages = max(1, math.ceil(total / size))
        f["page"] = min(max(f["page"], 0), pages - 1)
        rows = view.iloc[f["page"] * size:(f["page"] + 1) * size]
        alerts_table(rows, on_view=open_transaction, on_status=_set_status)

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
                     key="al_pagesize", on_change=_sync, label_visibility="collapsed")