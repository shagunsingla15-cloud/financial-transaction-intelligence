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
    fig.update_xaxes(gridcolor=t["grid"], zeroline=False, linecolor=t["border"])
    fig.update_yaxes(gridcolor=t["grid"], zeroline=False, linecolor=t["border"])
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