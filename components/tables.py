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


def _chip(text, kind):
    return f'<span class="fti-chip {kind}">{esc(text)}</span>'

def transactions_table(df, on_open, key="tx", show_card=True, outcomes=None):
    """Compact transaction table; one Open button per row. df rows need the repository columns."""
    from utils.helpers import mask_id
    cols = [("Transaction ID", 1.5), ("Date / time", 1.3), ("Merchant", 1.8), ("Category", 1.4)]
    if show_card:
        cols.append(("Card", 0.8))
    cols += [("Amount", 0.9), ("Fraud prob.", 0.8), ("Risk", 0.8), ("Prediction", 1.0)]
    if outcomes is not None:
        cols.append(("Review", 1.1))
    cols.append(("", 0.7))
    widths = [w for _, w in cols]
    for c, (h, _) in zip(st.columns(widths), cols):
        c.markdown(f'<div class="fti-th">{h}</div>', unsafe_allow_html=True)
    st.markdown('<hr class="fti-hr">', unsafe_allow_html=True)
    for r in df.itertuples(index=False):
        known = r.predicted_fraud is not None and r.predicted_fraud == r.predicted_fraud  # not NA
        flagged = bool(r.predicted_fraud) if known else False
        cells = [
            f'<div class="fti-td fti-mono">{esc(str(r.txn_id)[:12])}…</div>',
            f'<div class="fti-td">{fmt_dt(r.timestamp)}</div>',
            f'<div class="fti-td">{esc(r.merchant)}</div>',
            f'<div class="fti-td">{esc(r.category)}</div>',
        ]
        if show_card:
            cells.append(f'<div class="fti-td fti-mono">{esc(mask_id(r.cardholder_id))}</div>')
        cells += [
            f'<div class="fti-td">{fmt_currency(r.amount)}</div>',
            f'<div class="fti-td">{fmt_prob(r.fraud_probability)}</div>',
            _chip("High", "fraud") if flagged else (_chip("Low", "legit") if known else _chip("n/a", "muted")),
            _chip("Flagged", "fraud") if flagged else (_chip("Not flagged", "muted") if known else _chip("n/a", "muted")),
        ]
        if outcomes is not None:
            o = outcomes.get(r.txn_id, "")
            cells.append(_chip("Confirmed fraud", "fraud") if o == "Confirmed fraud"
                         else (_chip("Not fraud", "legit") if o == "Not fraud" else _chip("—", "muted")))
        c = st.columns(widths, vertical_alignment="center")
        for col, html in zip(c, cells):
            col.markdown(html, unsafe_allow_html=True)
        if c[-1].button("Open", key=f"{key}_open_{r.txn_id}"):
            on_open(r.txn_id)


_STATUS_CHIP = {"New": "fraud", "Under Review": "review", "Resolved": "legit"}
_SEVERITY_CHIP = {"High": "fraud", "Medium": "review", "Flagged": "fraud"}
_STATUS_ACTIONS = {            # status -> [(button label, target status)]
    "New": [("Review", "Under Review"), ("Resolve", "Resolved")],
    "Under Review": [("Resolve", "Resolved"), ("Mark new", "New")],
    "Resolved": [("Review", "Under Review"), ("Mark new", "New")],
}

def alerts_table(df, on_view, on_status, key="al"):
    """df needs: alert_id, timestamp, txn_id, amount, fraud_probability, severity, status."""
    widths = [1.5, 1.3, 1.5, 0.9, 0.8, 0.9, 1.5, 0.6, 0.7, 0.8]
    heads = ["Alert ID", "Date / time", "Transaction ID", "Amount", "Fraud prob.",
             "Severity", "Status", "", "Set status", ""]
    for c, h in zip(st.columns(widths), heads):
        c.markdown(f'<div class="fti-th">{h}</div>', unsafe_allow_html=True)
    st.markdown('<hr class="fti-hr">', unsafe_allow_html=True)
    for r in df.itertuples(index=False):
        c = st.columns(widths, vertical_alignment="center")
        c[0].markdown(f'<div class="fti-td fti-mono">{esc(r.alert_id)}</div>', unsafe_allow_html=True)
        c[1].markdown(f'<div class="fti-td">{fmt_dt(r.timestamp)}</div>', unsafe_allow_html=True)
        c[2].markdown(f'<div class="fti-td fti-mono">{esc(str(r.txn_id)[:12])}…</div>', unsafe_allow_html=True)
        c[3].markdown(f'<div class="fti-td">{fmt_currency(r.amount)}</div>', unsafe_allow_html=True)
        c[4].markdown(f'<div class="fti-td">{fmt_prob(r.fraud_probability)}</div>', unsafe_allow_html=True)
        c[5].markdown(_chip(r.severity, _SEVERITY_CHIP.get(r.severity, "muted")), unsafe_allow_html=True)
        out = getattr(r, "outcome", "")
        status_txt = f"Resolved · {out}" if r.status == "Resolved" and out else r.status
        c[6].markdown(_chip(status_txt, _STATUS_CHIP.get(r.status, "muted")), unsafe_allow_html=True)
        if c[7].button("View", key=f"{key}_view_{r.alert_id}"):
            on_view(r.txn_id)
        for col, (label, target) in zip((c[8], c[9]), _STATUS_ACTIONS[r.status]):
            col.button(label, key=f"{key}_{target}_{r.alert_id}", on_click=on_status,
                       args=(r.alert_id, r.txn_id, target), width="stretch")