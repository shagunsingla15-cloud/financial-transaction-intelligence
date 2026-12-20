import numpy as np
import pandas as pd
import streamlit as st
from components import charts
from components.metric_cards import metric_cards
from components.page_header import page_header
from components.tables import transactions_table
from utils import alerts as al
from utils import data_repository as repo
from utils.cardholders import card_rows, card_summary, fmt_duration
from utils.helpers import esc, fmt_currency, fmt_int, fmt_pct, fmt_prob, fmt_dt, mask_id
from utils.state import open_transaction, open_transactions

page_header("Cardholder Insights",
            "Spending patterns and behavioural context for one cardholder. Identifiers are masked; "
            "only history that exists in the data is shown.")

df = repo.get_dataset()
summ = card_summary() if df is not None else None
if df is None or summ is None:
    st.error("Scored data not found. From the project root run:  python scripts/build_dashboard_data.py")
    st.stop()

stat = repo.status()
has_pred = stat["predictions"] and stat["threshold"] is not None
lo, hi = repo.date_bounds(df)
date_range = st.session_state.date_range or (lo, hi)


def _date_sync():
    d = st.session_state.get("ci_date")
    if isinstance(d, (tuple, list)) and len(d) == 2:
        st.session_state.date_range = tuple(d)


# ---- selector ------------------------------------------------------------------------------
with st.container(key="panel_ci_select"):
    c1, c2, c3 = st.columns([2, 3, 2.4], vertical_alignment="bottom")
    q = c1.text_input("Find cardholder", placeholder="Digits, e.g. last 4", key="ci_search").replace(" ", "")
    opts_df = summ[summ["cardholder_id"].astype(str).str.contains(q, regex=False)] if q else summ
    if opts_df.empty:
        c2.info("No cardholder matches that search.")
        st.stop()
    info = opts_df.set_index("cardholder_id")
    options = [int(x) for x in opts_df["cardholder_id"]]
    current = st.session_state.selected_cardholder_id
    idx = options.index(int(current)) if current is not None and int(current) in options else 0
    cid = c2.selectbox(
        "Cardholder", options, index=idx, key="ci_card",
        format_func=lambda x: f"{mask_id(x)}  ·  {int(info.loc[x, 'txns']):,} transactions  ·  "
                              f"{int(info.loc[x, 'flagged']):,} flagged")
    st.session_state.selected_cardholder_id = cid
    c3.date_input("Date range", value=date_range, min_value=lo, max_value=hi,
                  format="YYYY-MM-DD", key="ci_date", on_change=_date_sync)

# ---- this card's data ----------------------------------------------------------------------
all_rows = card_rows(df, cid)                                   # full history in the dataset
s_, e_ = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.offsets.Day(1)
d = all_rows[(all_rows["timestamp"] >= s_) & (all_rows["timestamp"] < e_)]
seen = bool(all_rows["seen_card"].iloc[0]) if len(all_rows) else False

alerts = al.get_alerts()
card_alerts = None
if alerts is not None:
    w = al.in_window(alerts[alerts["cardholder_id"] == cid], date_range)
    card_alerts = al.counts(w)

chips = f'<span class="fti-chip muted">Card {esc(mask_id(cid))}</span> '
chips += (f'<span class="fti-chip legit">Seen in model training data</span> ' if seen else
          f'<span class="fti-chip review">Cold-start card: not in model training data</span> ')
if card_alerts is not None:
    chips += (f'<span class="fti-chip review">Alerts: {card_alerts["new"]:,} new · '
              f'{card_alerts["review"]:,} under review · {card_alerts["resolved"]:,} resolved</span>')
st.markdown(chips, unsafe_allow_html=True)
st.write("")

if d.empty:
    st.info("This cardholder has no transactions in the selected date range.")
    st.stop()

n = len(d)
flagged = int((d["predicted_fraud"] == True).sum()) if has_pred else None      # noqa: E712
maxp = d["fraud_probability"].max() if has_pred else None
metric_cards([
    dict(label="Total spend", value=fmt_currency(float(d["amount"].sum())),
         sub=f"{date_range[0]} → {date_range[1]}", accent="accent"),
    dict(label="Transactions", value=fmt_int(n), sub=f"Average {fmt_currency(float(d['amount'].mean()))}"),
    dict(label="Model-flagged", value=fmt_int(flagged) if has_pred else "Unavailable",
         sub=(f"{fmt_pct(flagged / n, 1)} of this card's transactions · not confirmed") if has_pred
         else "Needs predictions + threshold", accent="fraud"),
    dict(label="Highest fraud probability", value=fmt_prob(maxp) if has_pred else "Unavailable",
         sub=f"Historical fraud labels: {int(d['actual_fraud'].sum()):,}"),
])
st.write("")

# ---- charts --------------------------------------------------------------------------------
a1, a2 = st.columns([3, 2])
with a1.container(key="panel_ci_trend"):
    fig, label = charts.card_spend_trend(d)
    st.markdown(f'<div class="fti-panel-title">Spending trend</div>'
                f'<div class="fti-panel-sub">{label} spend</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", theme=None)
with a2.container(key="panel_ci_cat"):
    st.markdown('<div class="fti-panel-title">Spend by category</div>'
                '<div class="fti-panel-sub">Top 8 by amount</div>', unsafe_allow_html=True)
    st.plotly_chart(charts.card_category_spend(d), width="stretch", theme=None)

st.write("")
b1, b2 = st.columns([2, 3])
with b1.container(key="panel_ci_hour"):
    st.markdown('<div class="fti-panel-title">Time-of-day activity</div>'
                '<div class="fti-panel-sub">Transactions by hour</div>', unsafe_allow_html=True)
    st.plotly_chart(charts.card_hour_activity(d), width="stretch", theme=None)

# ---- personalised behaviour (full history; nothing invented) -----------------------------------
with b2.container(key="panel_ci_behaviour"):
    st.markdown('<div class="fti-panel-title">Behavioural baseline</div>'
                '<div class="fti-panel-sub">Computed from this card\'s full history in the dataset</div>',
                unsafe_allow_html=True)
    total_hist = len(all_rows)
    enough = total_hist >= 2
    gaps = all_rows["secs_since_last_txn"].dropna()
    busiest = all_rows["timestamp"].dt.hour.value_counts().idxmax() if total_hist else None
    INS = "Insufficient history"
    base = [
        ("Transactions in history", fmt_int(total_hist)),
        ("Average amount", fmt_currency(float(all_rows["amount"].mean())) if enough else INS),
        ("Median amount", fmt_currency(float(all_rows["amount"].median())) if enough else INS),
        ("Typical gap between transactions", fmt_duration(gaps.median()) if len(gaps) else INS),
        ("Busiest hour of day", f"{int(busiest):02d}:00" if enough else INS),
    ]
    last = all_rows.iloc[-1]
    feats = [
        ("Seconds since previous transaction", fmt_duration(last["secs_since_last_txn"])),
        ("Amount vs card average", f"{last['amt_vs_card_mean']:.2f}×" if pd.notna(last["amt_vs_card_mean"]) else INS),
        ("Transactions in prior hour", f"{int(last['txn_count_1h'])}"),
        ("Transactions in prior 24 hours", f"{int(last['txn_count_24h'])}"),
        ("Share in same time slot", fmt_pct(last["card_same_slot_share"], 0) if pd.notna(last["card_same_slot_share"]) else INS),
    ]
    k1, k2 = st.columns(2)
    for col, title, rows in ((k1, "Baseline", base), (k2, f"Model history features · at {fmt_dt(last['timestamp'])}", feats)):
        col.markdown(f'<div class="fti-th">{esc(title)}</div><hr class="fti-hr">', unsafe_allow_html=True)
        for lab, val in rows:
            col.markdown(f'<div class="fti-td" style="display:flex;justify-content:space-between;gap:.5rem">'
                         f'<span style="opacity:.75">{esc(lab)}</span><b>{esc(val)}</b></div>', unsafe_allow_html=True)

st.write("")

# ---- recent activity -----------------------------------------------------------------------
with st.container(key="panel_ci_recent"):
    h1, h2 = st.columns([3, 1.4], vertical_alignment="center")
    h1.markdown('<div class="fti-panel-title">Recent activity</div>'
                '<div class="fti-panel-sub">Latest 10 transactions in the date range · '
                'Prediction = model output, not confirmed fraud</div>', unsafe_allow_html=True)
    go_tx = h2.button("All transactions for this card →", width="stretch")
    transactions_table(d.sort_values("timestamp", ascending=False).head(10),
                       on_open=open_transaction, key="ci", show_card=False,
                       outcomes=al.all_outcomes())
    if go_tx:
        open_transactions(cardholder_id=int(cid))