import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.theme import tokens

def _layout(fig, height=300):
    t = tokens()
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["text"], size=12),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color=t["muted"])),
    )
    fig.update_xaxes(gridcolor=t["grid"], zeroline=False, linecolor=t["border"], automargin=True)
    fig.update_yaxes(gridcolor=t["grid"], zeroline=False, linecolor=t["border"], automargin=True)
    return fig

def _count_by_period(ts: pd.Series, freq: str) -> pd.Series:
    return pd.Series(1, index=pd.DatetimeIndex(ts.values), dtype="int32").resample(freq).sum()

def activity_over_time(df):
    t = tokens()
    ts = df["timestamp"]
    span = (ts.max() - ts.min()).days if len(df) else 0
    freq, label = ("D", "Daily") if span <= 92 else (("W", "Weekly") if span <= 730 else ("MS", "Monthly"))
    total = _count_by_period(ts, freq)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=total.index, y=total.values, name=f"{label} transactions",
                             line=dict(color=t["accent"], width=2), fill="tozeroy",
                             fillcolor="rgba(43,179,191,.12)"), secondary_y=False)
    if df["predicted_fraud"].notna().any():
        fl = _count_by_period(ts[df["predicted_fraud"] == True], freq).reindex(total.index, fill_value=0)  # noqa: E712
        fig.add_trace(go.Scatter(x=fl.index, y=fl.values, name="Predicted fraud (right axis)",
                                 line=dict(color=t["fraud"], width=1.6)), secondary_y=True)
    fig.update_yaxes(showgrid=False, secondary_y=True)
    return _layout(fig)

def label_vs_prediction(df):
    """Counts of historical labels vs model predictions, kept clearly separate."""
    t = tokens()
    labelled = df["actual_fraud"] == 1
    has_pred = df["predicted_fraud"].notna().any()
    names, vals, colors = ["Historical fraud label"], [int(labelled.sum())], [t["review"]]
    if has_pred:
        pred = df["predicted_fraud"] == True  # noqa: E712
        names += ["Model predicted fraud", "Both (label & prediction)"]
        vals += [int(pred.sum()), int((pred & labelled).sum())]
        colors += [t["fraud"], t["accent"]]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=colors, text=[f"{v:,}" for v in vals],
                           textposition="outside"))
    fig.update_yaxes(rangemode="tozero")
    return _layout(fig)

def flagged_by_category(df):
    t = tokens()
    has_pred = df["predicted_fraud"].notna().any()
    sub = df[df["predicted_fraud"] == True] if has_pred else df[df["actual_fraud"] == 1]  # noqa: E712
    counts = sub["category"].astype(str).value_counts().head(10).sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h",
                           marker_color=t["fraud"] if has_pred else t["review"]))
    return _layout(fig), ("Predicted fraud" if has_pred else "Historical fraud label")


# ---- cardholder charts ------------------------------------------------------------------------
def card_spend_trend(d):
    t = tokens()
    ts = d["timestamp"]
    span = (ts.max() - ts.min()).days if len(d) else 0
    freq, label = ("D", "Daily") if span <= 60 else (("W", "Weekly") if span <= 400 else ("MS", "Monthly"))
    s = pd.Series(d["amount"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(ts.values)).resample(freq).sum()
    fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=t["accent"], name=f"{label} spend"))
    fig.update_yaxes(tickprefix="$", rangemode="tozero")
    return _layout(fig), label

def card_category_spend(d):
    t = tokens()
    s = d.assign(category=d["category"].astype(str)).groupby("category")["amount"].sum()
    s = s.sort_values().tail(8)
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=t["accent"]))
    fig.update_xaxes(tickprefix="$")
    return _layout(fig)

def card_hour_activity(d):
    t = tokens()
    hours = d["timestamp"].dt.hour
    c = hours.value_counts().reindex(range(24), fill_value=0).sort_index()
    fig = go.Figure(go.Bar(x=c.index, y=c.values, marker_color=t["review"]))
    fig.update_xaxes(title_text="Hour of day", dtick=3)
    return _layout(fig)


# ---- investigation charts ---------------------------------------------------------------------
def contribution_chart(ex):
    """ex: DataFrame(feature, value, contribution). Red = pushes toward fraud, green = away."""
    t = tokens()
    e = ex.iloc[::-1]
    labels = [f"{f} = {v:,.2f}" for f, v in zip(e["feature"], e["value"])]
    colors = [t["fraud"] if c > 0 else t["legit"] for c in e["contribution"]]
    fig = go.Figure(go.Bar(x=e["contribution"], y=labels, orientation="h", marker_color=colors,
                           hovertemplate="%{y}<br>contribution %{x:+.3f}<extra></extra>"))
    fig.update_xaxes(zeroline=True, zerolinecolor=t["muted"], title_text="Contribution to model score (log-odds)")
    return _layout(fig, height=330)

def card_amount_context(prior, row):
    t = tokens()
    p = prior.tail(300)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["timestamp"], y=p["amount"], mode="markers", name="Earlier transactions",
                             marker=dict(color=t["muted"], size=5, opacity=.6)))
    fig.add_trace(go.Scatter(x=[row["timestamp"]], y=[row["amount"]], mode="markers", name="This transaction",
                             marker=dict(color=t["fraud"], size=12, symbol="diamond")))
    fig.update_yaxes(tickprefix="$", rangemode="tozero")
    return _layout(fig, height=230)


# ---- model analytics charts -------------------------------------------------------------------
def pr_curve(rc, pr, point, base_rate):
    t = tokens()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name="Precision-recall", line=dict(color=t["accent"], width=2)))
    fig.add_hline(y=base_rate, line_dash="dot", line_color=t["muted"],
                  annotation_text=f"No-skill baseline ({base_rate:.2%})", annotation_font_color=t["muted"])
    if point[0] is not None and point[1] is not None:
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers", name="At decision threshold",
                                 marker=dict(color=t["fraud"], size=11, symbol="diamond")))
    fig.update_xaxes(title_text="Recall", range=[0, 1.02])
    fig.update_yaxes(title_text="Precision", range=[0, 1.02])
    return _layout(fig, height=330)

def confusion_matrix_chart(tp, fp, fn, tn):
    t = tokens()
    z = [[tn, fp], [fn, tp]]
    tot = tp + fp + fn + tn
    text = [[f"{v:,}<br>{v / tot:.2%}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=[[0, 1], [1, 0]], x=["Predicted not fraud", "Predicted fraud"],
                               y=["Actually not fraud", "Actually fraud"], text=text, texttemplate="%{text}",
                               colorscale=[[0, t["panel"]], [1, t["border"]]], showscale=False,
                               hoverinfo="skip", textfont=dict(size=14, color=t["text"])))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=330)

def importance_chart(s):
    t = tokens()
    s = s.head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values * 100, y=s.index, orientation="h", marker_color=t["accent"]))
    fig.update_xaxes(title_text="Share of total gain (%)")
    return _layout(fig, height=420)