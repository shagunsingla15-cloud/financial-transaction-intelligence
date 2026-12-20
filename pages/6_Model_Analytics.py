import streamlit as st
from components import charts
from components.metric_cards import metric_cards
from components.page_header import page_header
from utils import evaluation as ev
from utils import data_repository as repo
from utils.helpers import ROOT, esc, fmt_int, fmt_pct

page_header("Model Analytics",
            "How well the saved model performs, computed from its saved predictions on each data split. "
            "Nothing is retrained when you open this page.")

df = repo.get_dataset()
res = ev.evaluate() if df is not None else None
if res is None:
    st.error("Evaluation is unavailable: scored predictions or the saved threshold are missing. "
             "Run  python scripts/build_dashboard_data.py")
    st.stop()
thr = res["threshold"]
stat = repo.status()

# ---- selectors -----------------------------------------------------------------------------
with st.container(key="panel_ma_select"):
    c1, c2, c3 = st.columns([2, 2.4, 2.4], vertical_alignment="bottom")
    models = ev.list_models() or [ev.PRIMARY_MODEL]
    model = c1.selectbox("Model", models, key="ma_model",
                         help="Models found in the models/ folder. Metrics exist only for the model whose predictions were saved.")
    split = c2.radio("Evaluation split", ["Validation", "Test", "Train"], index=1, horizontal=True, key="ma_split",
                     help="Validation and Test are later time periods the model did not train on. Train is in-sample and optimistic.").lower()
    subset_label = c3.radio("Cards", list(ev.SUBSETS), horizontal=True, key="ma_subset",
                            help="Seen = the card appears in the training period. Unseen = it does not (cold start).")
    subset = ev.SUBSETS[subset_label]

if model != ev.PRIMARY_MODEL:
    st.info(f"No saved evaluation exists for {model}. Only {ev.PRIMARY_MODEL} has saved predictions.")
    st.stop()

m = res["results"][(split, subset)]
label = f"{split.capitalize()} · {subset_label.lower()}"
if split == "train":
    st.warning("Train results are in-sample: the model learned from these rows, so they look better than "
               "performance on new data. Use Validation or Test to judge the model.")
if not m["ok"]:
    st.info(f"Unavailable for {label}: {fmt_int(m['n'])} transactions with {fmt_int(m['positives'])} fraud "
            "cases. Metrics need both classes present.")
else:
    metric_cards([
        dict(label="PR-AUC", value=f"{m['pr_auc']:.3f}", sub=f"{label} · {fmt_int(m['n'])} transactions",
             help="Area under the precision-recall curve (average precision). Summarises precision/recall trade-offs; "
                  "the key metric when fraud is rare.", accent="accent"),
        dict(label="Precision", value=fmt_pct(m["precision"], 1) if m["precision"] is not None else "n/a",
             sub=f"{fmt_int(m['tp'])} of {fmt_int(m['tp'] + m['fp'])} flagged were fraud",
             help="Of the transactions the model flagged, the share that were actually fraud."),
        dict(label="Recall", value=fmt_pct(m["recall"], 1),
             sub=f"{fmt_int(m['tp'])} of {fmt_int(m['positives'])} fraud cases caught",
             help="Of all actual fraud, the share the model flagged."),
        dict(label="F1 score", value=f"{m['f1']:.3f}" if m["f1"] is not None else "n/a",
             sub="Balance of precision and recall",
             help="Harmonic mean of precision and recall at the decision threshold."),
        dict(label="Decision threshold", value=f"{thr}", sub="Saved in models/model_config.json",
             help="Transactions with fraud probability at or above this value are flagged."),
    ])
    st.write("")
    a, b = st.columns([3, 2])
    with a.container(key="panel_ma_pr"):
        st.markdown('<div class="fti-panel-title">Precision-recall curve</div>'
                    f'<div class="fti-panel-sub">{esc(label)} · marker = the saved threshold</div>', unsafe_allow_html=True)
        rc, pr = m["curve"]
        st.plotly_chart(charts.pr_curve(rc, pr, (m["recall"], m["precision"]), m["positives"] / m["n"]),
                        width="stretch", theme=None)
    with b.container(key="panel_ma_cm"):
        st.markdown('<div class="fti-panel-title">Confusion matrix</div>'
                    f'<div class="fti-panel-sub">{esc(label)} · at threshold {thr}</div>', unsafe_allow_html=True)
        st.plotly_chart(charts.confusion_matrix_chart(m["tp"], m["fp"], m["fn"], m["tn"]), width="stretch", theme=None)

st.write("")

# ---- importance + general vs personalised ---------------------------------------------------
x, y = st.columns([3, 2])
with x.container(key="panel_ma_imp"):
    imp = ev.feature_importance()
    st.markdown('<div class="fti-panel-title">Feature importance</div>'
                '<div class="fti-panel-sub">Share of total gain read from the saved LightGBM model (how much each '
                'feature improved its splits). This describes the model overall, not any single transaction.</div>',
                unsafe_allow_html=True)
    if imp is None:
        st.info("Unavailable: the saved model could not be read.")
    else:
        st.plotly_chart(charts.importance_chart(imp), width="stretch", theme=None)
    shap_imgs = [(ROOT / "images" / n) for n in ("shap_summary.png", "shap_importance.png")]
    shap_imgs = [p for p in shap_imgs if p.exists()]
    if shap_imgs:
        with st.expander("SHAP plots saved from notebook 04"):
            for p in shap_imgs:
                st.image(str(p), caption=f"{p.name} (generated in the explainability notebook)")
with y.container(key="panel_ma_general"):
    st.markdown('<div class="fti-panel-title">General vs personalised model</div>'
                '<div class="fti-panel-sub">Personalised = the saved model. General = same settings and training rows, '
                'trained without the five per-card history features.</div>', unsafe_allow_html=True)
    gen = ev.evaluate_general() if ev.general_available() else None
    if gen is None:
        st.info("Unavailable: no general-model predictions are saved yet. Run once:  "
                "python scripts/train_general_baseline.py")
    elif split == "train":
        st.info("The comparison covers the Validation and Test splits only. Select one of them above.")
    else:
        g = gen[(split, subset)]
        if not (m["ok"] and g["ok"]):
            st.info(f"Unavailable for {label}: not enough fraud cases to compare.")
        else:
            def _v(x, kind):
                if x is None:
                    return "n/a"
                return f"{x:.3f}" if kind == "n" else f"{x * 100:.1f}%"
            def _d(a, b, kind):
                if a is None or b is None:
                    return "—"
                dv = a - b
                return f"{dv:+.3f}" if kind == "n" else f"{dv * 100:+.1f} pts"
            rows_ = [("PR-AUC", "pr_auc", "n"), ("Precision", "precision", "p"),
                     ("Recall", "recall", "p"), ("F1 score", "f1", "n")]
            html = ('<div style="display:grid;grid-template-columns:1.2fr 1fr 1fr 1fr;gap:.3rem .6rem">'
                    + "".join(f'<div class="fti-th">{h}</div>' for h in ["Metric", "Personalised", "General", "Difference"]))
            for name, k, kind in rows_:
                html += "".join(f'<div class="fti-td">{esc(v)}</div>' for v in
                                [name, _v(m[k], kind), _v(g[k], kind), _d(m[k], g[k], kind)])
            st.markdown(html + "</div>", unsafe_allow_html=True)
            st.caption(f"{label}. PR-AUC does not depend on a threshold. Precision, recall and F1 use the same "
                       f"saved threshold ({thr}) for both models; it was set for the personalised model, "
                       "so it is not tuned for the general one. Difference = personalised minus general.")

st.write("")

# ---- evaluation details ---------------------------------------------------------------------
with st.container(key="panel_ma_details"):
    st.markdown('<div class="fti-panel-title">Evaluation details</div>'
                '<div class="fti-panel-sub">Transactions were ordered by time and split 70% train / 15% validation / '
                '15% test, so validation and test are strictly later than the data the model trained on.</div>',
                unsafe_allow_html=True)
    ctx = res["context"]
    cols = [("Split", 1.2), ("Date range", 2.6), ("Transactions", 1.2), ("Fraud cases", 1.1),
            ("Fraud rate", 1.0), ("Seen-card rows", 1.2), ("Unseen-card rows", 1.3)]
    html = (f'<div style="display:grid;grid-template-columns:{" ".join(f"{w}fr" for _, w in cols)};gap:.3rem .8rem">'
            + "".join(f'<div class="fti-th">{h}</div>' for h, _ in cols))
    for r in ctx.itertuples():
        vals = [r.split, f"{r.start:%Y-%m-%d} → {r.end:%Y-%m-%d}", f"{r.rows:,}", f"{r.fraud:,}",
                f"{r.fraud / r.rows:.2%}" if r.rows else "—", f"{r.seen:,}", f"{r.unseen:,}"]
        html += "".join(f'<div class="fti-td">{esc(v)}</div>' for v in vals)
    st.markdown(html + "</div>", unsafe_allow_html=True)
    st.caption(f"Model: {stat['model_version']} · decision threshold {thr}. Metrics are computed here from the saved "
               "predictions and true labels; the project had no separate saved evaluation file.")