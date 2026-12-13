import streamlit as st
from utils.helpers import esc, fmt_currency, fmt_dt, fmt_prob

def recent_flagged_table(df, on_open, key="recent"):
    widths = [1.7, 1.5, 2.0, 1.5, 1.0, 1.0, 0.9]
    heads = ["Transaction ID", "Date / time", "Merchant", "Category", "Amount", "Fraud prob.", ""]
    for c, h in zip(st.columns(widths), heads):
        c.markdown(f'<div class="fti-th">{h}</div>', unsafe_allow_html=True)
    st.markdown('<hr class="fti-hr">', unsafe_allow_html=True)
    for r in df.itertuples(index=False):
        c = st.columns(widths, vertical_alignment="center")
        c[0].markdown(f'<div class="fti-td fti-mono">{esc(str(r.txn_id)[:14])}…</div>', unsafe_allow_html=True)
        c[1].markdown(f'<div class="fti-td">{fmt_dt(r.timestamp)}</div>', unsafe_allow_html=True)
        c[2].markdown(f'<div class="fti-td">{esc(r.merchant)}</div>', unsafe_allow_html=True)
        c[3].markdown(f'<div class="fti-td">{esc(r.category)}</div>', unsafe_allow_html=True)
        c[4].markdown(f'<div class="fti-td">{fmt_currency(r.amount)}</div>', unsafe_allow_html=True)
        c[5].markdown(f'<div class="fti-td">{fmt_prob(r.fraud_probability)}</div>', unsafe_allow_html=True)
        if c[6].button("Open", key=f"{key}_{r.txn_id}"):
            on_open(r.txn_id)