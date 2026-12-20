import streamlit as st
from components.page_header import page_header
from components.metric_cards import metric_cards
from components.tables import recent_flagged_table
from components import charts
from utils import data_repository as repo
from utils import alerts as al
from utils.helpers import fmt_int, fmt_pct, fmt_currency, fmt_dt, esc
from utils.state import open_transaction, open_transactions

df_all = repo.get_dataset()

left, right = st.columns([5, 3], vertical_alignment="top")
with left:
    page_header("Overview", "Transaction activity, model-flagged risk, and recent suspicious activity.")

if df_all is None:
    st.error("Scored data not found. From the project root run:  python scripts/build_dashboard_data.py")
    st.stop()

stat = repo.status()
lo, hi = repo.date_bounds(df_all)
default = st.session_state.date_range or (lo, hi)

with right:
    picked = st.date_input("Date window", value=default, min_value=lo, max_value=hi,
                           format="YYYY-MM-DD", label_visibility="collapsed")
    r1, r2 = st.columns([1, 2], vertical_alignment="center")
    if r1.button("Refresh"):
        st.cache_resource.clear()
        st.rerun()
    r2.caption(f"Scored data built: {fmt_dt(stat['loaded_at'])}")

if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
    st.info("Select an end date to apply the date window.")
    st.stop()
st.session_state.date_range = tuple(picked)

df = repo.filter_dates(df_all, *picked)
if df.empty:
    st.warning("No transactions in this date window.")
    st.stop()
s = repo.summarize(df)

# Status indicator (actual loaded state)
ok = stat["predictions"] and stat["threshold"] is not None
pred_txt = f"Model: {stat['model_version']} · threshold {stat['threshold']}" if ok else "Predictions or threshold unavailable"
chips = (f'<span class="fti-chip muted">{stat["rows"]:,} transactions loaded</span> '
         f'<span class="fti-chip {"legit" if ok else "review"}">{esc(pred_txt)}</span>')
_alerts = al.get_alerts()
if _alerts is not None:
    ac = al.counts(al.in_window(_alerts, picked))
    chips += (f' <span class="fti-chip review">Alerts: {ac["new"]:,} new · {ac["review"]:,} under review · '
              f'{ac["resolved"]:,} resolved'
              + (f' · {ac["confirmed"]:,} confirmed fraud · {ac["not_fraud"]:,} not fraud'
                 if ac["confirmed"] or ac["not_fraud"] else '') + '</span>')
st.markdown(chips, unsafe_allow_html=True)
if s["train_share"] > 0:
    st.caption(f"{s['train_share'] * 100:.0f}% of this window falls in the model's training period, "
               "where predictions are in-sample and look better than they would on new data. "
               "Choose later dates (test period) for out-of-sample behaviour.")
st.write("")

# KPI cards
metric_cards([
    dict(label="Total transactions", value=fmt_int(s["total"]), sub=f"{picked[0]} → {picked[1]}"),
    dict(label="Predicted fraud", value=fmt_int(s["flagged"]) if s["has_pred"] else "Unavailable",
         sub="Model-flagged, not confirmed" if s["has_pred"] else "Needs predictions + threshold", accent="fraud"),
    dict(label="Predicted fraud rate", value=fmt_pct(s["flagged_rate"]) if s["has_pred"] else "Unavailable",
         sub=f"Historical label rate: {fmt_pct(s['labelled_rate'])}", accent="fraud"),
    dict(label="Avg transaction amount", value=fmt_currency(s["avg_amount"]), sub="Mean of all transactions", accent="accent"),
])
st.write("")

# Charts row 1
c1, c2 = st.columns([3, 2])
with c1.container(key="panel_activity"):
    st.markdown('<div class="fti-panel-title">Transaction activity over time</div>'
                '<div class="fti-panel-sub">Volume, with model-flagged count on the right axis</div>', unsafe_allow_html=True)
    st.plotly_chart(charts.activity_over_time(df), width="stretch", theme=None)
with c2.container(key="panel_dist"):
    st.markdown('<div class="fti-panel-title">Historical labels vs model predictions</div>'
                '<div class="fti-panel-sub">Two separate sources, shown side by side — not summed</div>', unsafe_allow_html=True)
    st.plotly_chart(charts.label_vs_prediction(df), width="stretch", theme=None)

st.write("")

# Row 2
c3, c4 = st.columns([2, 3])
with c3.container(key="panel_category"):
    fig, src = charts.flagged_by_category(df)
    st.markdown('<div class="fti-panel-title">Flagged activity by category</div>'
                f'<div class="fti-panel-sub">Source: {esc(src)} · top 10</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", theme=None)
with c4.container(key="panel_recent"):
    h1, h2 = st.columns([3, 1], vertical_alignment="center")
    h1.markdown('<div class="fti-panel-title">Recent suspicious transactions</div>'
                '<div class="fti-panel-sub">Model-flagged (Predicted Suspicious) · most recent first</div>', unsafe_allow_html=True)
    go_all = h2.button("View all")
    recent = repo.recent_flagged(df, 8)
    if recent is None:
        st.info("Unavailable: no model predictions/threshold loaded.")
    elif recent.empty:
        st.info("No model-flagged transactions in this date window.")
    else:
        recent_flagged_table(recent, on_open=open_transaction)
    if go_all:
        open_transactions(prediction="Flagged")