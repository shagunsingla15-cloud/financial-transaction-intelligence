import numpy as np
import pandas as pd
import streamlit as st
from components import charts
from components.page_header import page_header
from components.tables import transactions_table
from utils import alerts as al
from utils import data_repository as repo
from utils import evaluation as ev
from utils import explanations as ex
from utils.cardholders import card_rows, fmt_duration
from utils.helpers import esc, fmt_currency, fmt_dt, fmt_int, fmt_pct, fmt_prob, mask_id, page_exists
from utils.prediction import get_severity_config
from utils.state import open_transactions

INS = "Insufficient history"
page_header("Transaction Investigation",
            "A case view for one transaction and the model's assessment of it. A prediction is not a "
            "confirmed outcome.")

df = repo.get_dataset()
if df is None:
    st.error("Scored data not found. From the project root run:  python scripts/build_dashboard_data.py")
    st.stop()
stat = repo.status()
has_pred = stat["predictions"] and stat["threshold"] is not None


def _chip(text, kind):
    return f'<span class="fti-chip {kind}">{esc(text)}</span>'

def _kv(col, rows):
    for lab, val in rows:
        col.markdown(f'<div class="fti-td" style="display:flex;justify-content:space-between;gap:.6rem">'
                     f'<span style="opacity:.75">{esc(lab)}</span><b style="text-align:right">{val}</b></div>',
                     unsafe_allow_html=True)


# ---- selection ---------------------------------------------------------------------------
def _select(txn_id):
    st.session_state.selected_transaction_id = txn_id
    st.session_state.pop("_inv_msg", None)

def _lookup():
    q = st.session_state.get("inv_q", "").strip().lower()
    if not q:
        return
    d = repo.get_dataset()
    m = np.flatnonzero(d["txn_id"].str.startswith(q).to_numpy(dtype=bool, na_value=False))
    if len(m) == 1:
        _select(d["txn_id"].iloc[m[0]])
    elif len(m) == 0:
        st.session_state._inv_msg = "No transaction found with that ID."
    else:
        st.session_state._inv_msg = f"{len(m):,} transactions start with that. Enter more characters."

def _pick():
    v = st.session_state.get("inv_pick")
    if v:
        _select(v)

def _rerun_select(txn_id):
    _select(txn_id)
    st.rerun()

def _set_review(txn_id, outcome):
    al.set_review(txn_id, outcome)
    st.toast(f"Recorded: {outcome}" if outcome else "Review cleared")

def _set_status(alert_id, txn_id, status, outcome=None):
    al.set_status([(alert_id, txn_id)], status, outcome)
    st.toast(f"{alert_id} → {status}" + (f" ({outcome})" if outcome else ""))


alerts = al.get_alerts()
with st.container(key="panel_inv_lookup"):
    c1, c2, c3 = st.columns([3, 3, 1.6], vertical_alignment="bottom")
    c1.text_input("Look up a transaction ID", key="inv_q", on_change=_lookup,
                  placeholder="Paste the full ID or its first 6+ characters")
    if alerts is not None and len(alerts):
        rec = alerts.sort_values("timestamp", ascending=False).head(15)
        lab = {r.txn_id: f"{r.alert_id} · {fmt_dt(r.timestamp)} · {fmt_currency(r.amount)}" for r in rec.itertuples()}
        c2.selectbox("…or pick a recent alert", [None] + list(lab), format_func=lambda x: "Select…" if x is None else lab[x],
                     key="inv_pick", on_change=_pick)
    if c3.button("← Back to Transactions", width="stretch") and page_exists("pages/2_Transactions.py"):
        st.switch_page("pages/2_Transactions.py")          # filters are kept in session state
    if st.session_state.get("_inv_msg"):
        st.warning(st.session_state._inv_msg)

sel = st.session_state.selected_transaction_id
if not sel:
    st.info("No transaction selected. Look one up above, pick a recent alert, or press **Open** / **View** "
            "on the Overview, Transactions, Fraud Alerts or Cardholder Insights pages.")
    st.stop()

hit = np.flatnonzero(df["txn_id"].to_numpy() == sel)
if len(hit) == 0:
    st.error("That transaction ID was not found in the loaded dataset.")
    st.session_state.selected_transaction_id = None
    st.stop()
pos = int(hit[0])
row = df.iloc[pos]
all_rows = card_rows(df, row["cardholder_id"])
prior = all_rows[all_rows.index < df.index[pos]]                 # history BEFORE this transaction only
known = pd.notna(row["predicted_fraud"])
flagged = bool(row["predicted_fraud"]) if known else False
prob = row["fraud_probability"]
alert = al.alert_for_transaction(sel) if alerts is not None else None
outcome = al.all_outcomes().get(sel, "")                       # reviewer outcome for ANY transaction
st.write("")

# ---- row 1: details + prediction ----------------------------------------------------------
a, b = st.columns([2, 3])
with a.container(key="panel_inv_details"):
    st.markdown('<div class="fti-panel-title">Transaction details</div>', unsafe_allow_html=True)
    _kv(a, [
        ("Transaction ID", f'<span class="fti-mono">{esc(sel)}</span>'),
        ("Date / time", esc(fmt_dt(row["timestamp"]))),
        ("Merchant", esc(row["merchant"])),
        ("Category", esc(row["category"])),
        ("Amount", esc(fmt_currency(float(row["amount"])))),
        ("Cardholder", f'<span class="fti-mono">{esc(mask_id(row["cardholder_id"]))}</span>'),
        ("Location", esc(f'{row["city"]}, {row["state"]}')),
        ("Dataset split", esc(str(row["split"]).capitalize())),
    ])
with b.container(key="panel_inv_prediction"):
    st.markdown('<div class="fti-panel-title">Model assessment</div>', unsafe_allow_html=True)
    if not has_pred or not known:
        st.info("Unavailable: no model prediction or threshold is loaded for this transaction.")
    else:
        sev = get_severity_config()["high_min"]
        risk = ("High" if flagged else "Low") if sev is None else ("High" if prob >= sev else ("Medium" if flagged else "Low"))
        k1, k2 = st.columns([1, 1.4])
        k1.markdown(f'<div class="fti-card-label">Fraud probability</div>'
                    f'<div class="fti-card-value" style="color:{"#C0392B" if flagged else "inherit"}">{fmt_prob(prob)}</div>',
                    unsafe_allow_html=True)
        _kv(k2, [
            ("Predicted class", _chip("Predicted suspicious", "fraud") if flagged else _chip("Predicted legitimate", "legit")),
            ("Risk level", _chip(risk, {"High": "fraud", "Medium": "review", "Low": "legit"}[risk])),
            ("Decision threshold", esc(str(stat["threshold"]))),
            ("Model", esc(str(stat["model_version"]))),
        ])
        st.markdown('<hr class="fti-hr">', unsafe_allow_html=True)
        lab = int(row["actual_fraud"])
        _kv(b, [
            ("Dataset label (historical)", _chip("Labelled fraud", "review") if lab else _chip("Labelled not fraud", "muted")),
            ("Confirmed review outcome",
             {"Confirmed fraud": _chip("Confirmed fraud", "fraud"),
              "Not fraud": _chip("Reviewed: not fraud", "legit")}.get(outcome, _chip("Not recorded", "muted"))),
        ])
        notes = ["The dataset label is the original data's label, not the result of a review in this dashboard."]
        if row["split"] == "train":
            notes.append("This transaction is in the model's training period, so the prediction is in-sample.")
        st.caption(" ".join(notes))
        if alert:
            st.markdown('<hr class="fti-hr">', unsafe_allow_html=True)
            st.markdown(f'<div class="fti-td"><span class="fti-mono">{esc(alert["alert_id"])}</span> '
                        + _chip(alert["status"], {"New": "fraud", "Under Review": "review", "Resolved": "legit"}[alert["status"]])
                        + "</div>", unsafe_allow_html=True)
            st.markdown('<div class="fti-panel-sub">Record your review decision (saved and shared with the alerts pages)</div>',
                        unsafe_allow_html=True)
            actions = [("Under review", "Under Review", None), ("Confirmed fraud", "Resolved", "Confirmed fraud"),
                       ("Not fraud", "Resolved", "Not fraud"), ("Reopen", "New", None)]
            for col, (label, tgt, out) in zip(st.columns(4), actions):
                current = alert["status"] == tgt and alert["outcome"] == (out or "")
                col.button(label, key=f"inv_{label}", on_click=_set_status,
                           args=(alert["alert_id"], sel, tgt, out), disabled=current, width="stretch")
        else:
            st.markdown('<hr class="fti-hr">', unsafe_allow_html=True)
            st.markdown('<div class="fti-panel-sub">The model did not flag this transaction, so it has no alert. '
                        'You can still record your own review: use Confirmed fraud for fraud the model missed.</div>',
                        unsafe_allow_html=True)
            for col, (label, out) in zip(st.columns(3), [("Confirmed fraud", "Confirmed fraud"),
                                                         ("Not fraud", "Not fraud"), ("Clear", "")]):
                col.button(label, key=f"rev_{label}", on_click=_set_review, args=(sel, out or None),
                           disabled=(outcome == out), width="stretch")

st.write("")

# ---- personalised vs general model (any transaction) ---------------------------------------
with st.container(key="panel_inv_compare"):
    st.markdown('<div class="fti-panel-title">Personalised vs general model</div>'
                '<div class="fti-panel-sub">The same transaction scored by both models. General = same settings, '
                'trained without the five per-card history features.</div>', unsafe_allow_html=True)
    gscore = ev.general_score(sel)
    if not has_pred or not known:
        st.info("Unavailable: no personalised prediction for this transaction.")
    elif gscore is None:
        st.info("Unavailable: run  python scripts/train_general_baseline.py  to save general-model scores."
                if not ev.general_available() else
                "Unavailable: general-model scores are saved for the validation and test periods only, and this "
                "transaction is in the training period.")
    else:
        thr = stat["threshold"]
        def _dec(p):
            return _chip("Would flag", "fraud") if p >= thr else _chip("Would not flag", "muted")
        g1, g2, g3 = st.columns(3)
        _kv(g1, [("Personalised model", f"<b>{fmt_prob(prob)}</b>"), ("Decision", _dec(prob))])
        _kv(g2, [("General model", f"<b>{fmt_prob(gscore)}</b>"), ("Decision", _dec(gscore))])
        _kv(g3, [("Difference (personalised − general)", f"{(prob - gscore) * 100:+.1f} pts"),
                 ("Models agree on the decision", "Yes" if (prob >= thr) == (gscore >= thr) else "No")])
        st.caption(f"Decisions use the same saved threshold ({thr}) for both models; it was set for the "
                   "personalised model, so it is not tuned for the general one.")

st.write("")

# ---- row 2: behaviour vs card history + feature contributions ------------------------------
c, d = st.columns([3, 2])
with c.container(key="panel_inv_behaviour"):
    st.markdown('<div class="fti-panel-title">Compared with this card\'s earlier history</div>'
                f'<div class="fti-panel-sub">Based on {fmt_int(len(prior))} earlier transaction(s) on this card</div>',
                unsafe_allow_html=True)
    n = len(prior)
    amt = float(row["amount"])
    rows_ = []
    if n >= 2:
        mean, med = float(prior["amount"].mean()), float(prior["amount"].median())
        pct = float((prior["amount"] < amt).mean())
        rows_.append(("Amount", fmt_currency(amt), f"mean {fmt_currency(mean)} · median {fmt_currency(med)}",
                      f"{amt / mean:.1f}× the card average; larger than {pct:.0%} of earlier transactions"))
    else:
        rows_.append(("Amount", fmt_currency(amt), INS, ""))
    gap = row["secs_since_last_txn"]
    gaps = prior["secs_since_last_txn"].dropna()
    rows_.append(("Time since previous transaction", fmt_duration(gap) if pd.notna(gap) else INS,
                  f"typical {fmt_duration(gaps.median())}" if len(gaps) else INS, ""))
    if n >= 1:
        kc = int((prior["category"].astype(str) == str(row["category"])).sum())
        km = int((prior["merchant"].astype(str) == str(row["merchant"])).sum())
        rows_.append(("Category", esc(row["category"]), f"{kc} of {n} earlier transactions", f"{kc / n:.0%} of this card's history"))
        rows_.append(("Merchant", esc(row["merchant"]), f"{km} earlier transaction(s)", "First time at this merchant" if km == 0 else ""))
    else:
        rows_ += [("Category", esc(row["category"]), INS, ""), ("Merchant", esc(row["merchant"]), INS, "")]
    ss = row["card_same_slot_share"]
    rows_.append(("Same time-of-day slot", fmt_pct(ss, 0) if pd.notna(ss) else INS, "share of earlier transactions", ""))
    rows_.append(("Recent activity", f'{int(row["txn_count_1h"])} in prior hour · {int(row["txn_count_24h"])} in prior 24 h', "", ""))
    html = ('<div style="display:grid;grid-template-columns:1.5fr 1.2fr 1.6fr 1.8fr;gap:.25rem .8rem">'
            + "".join(f'<div class="fti-th">{h}</div>' for h in ["Measure", "This transaction", "Card history", "Note"]))
    for r_ in rows_:
        html += "".join(f'<div class="fti-td" style="white-space:normal">{v}</div>' for v in r_)
    st.markdown(html + "</div>", unsafe_allow_html=True)
    if n >= 2:
        st.plotly_chart(charts.card_amount_context(prior, row), width="stretch", theme=None)

with d.container(key="panel_inv_explain"):
    st.markdown('<div class="fti-panel-title">What drove the score</div>', unsafe_allow_html=True)
    e = ex.explain(sel)
    if e is not None:
        st.markdown('<div class="fti-panel-sub">Top contributions from the model\'s built-in TreeSHAP. '
                    'Red pushes toward fraud, green away from it.</div>', unsafe_allow_html=True)
        st.plotly_chart(charts.contribution_chart(e), width="stretch", theme=None)
    elif not ex.available():
        st.info("Unavailable: the explanations file was not found. Re-run  python scripts/build_dashboard_data.py")
    else:
        st.info("Unavailable: feature contributions are generated only for model-flagged transactions.")

st.write("")

# ---- recent cardholder history -------------------------------------------------------------
with st.container(key="panel_inv_history"):
    h1, h2, h3 = st.columns([3, 1.5, 1.8], vertical_alignment="center")
    h1.markdown('<div class="fti-panel-title">Cardholder\'s recent transactions</div>'
                '<div class="fti-panel-sub">The 10 latest up to and including this one · Open loads it here</div>',
                unsafe_allow_html=True)
    if h2.button("Card insights →", width="stretch") and page_exists("pages/4_Cardholder_Insights.py"):
        st.session_state.selected_cardholder_id = int(row["cardholder_id"])
        st.switch_page("pages/4_Cardholder_Insights.py")
    if h3.button("All transactions for this card →", width="stretch"):
        open_transactions(cardholder_id=int(row["cardholder_id"]))
    upto = all_rows[all_rows.index <= df.index[pos]].sort_values("timestamp", ascending=False).head(10)
    transactions_table(upto, on_open=_rerun_select, key="inv", show_card=False,
                       outcomes=al.all_outcomes())