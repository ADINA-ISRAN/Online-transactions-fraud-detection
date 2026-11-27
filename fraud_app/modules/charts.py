"""Plotly figures returned as plain dicts (rendered client-side with Plotly.js)."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from modules import data as D

L = config.LABEL
TEAL, RED, BLUE = "#14b8a6", "#f43f5e", "#6366f1"


def d(fig, height=360):
    fig.update_layout(margin=dict(l=45, r=20, t=50, b=45), height=height, legend=dict(orientation="h", y=-0.22),
                      title_font_size=15)
    out = json.loads(fig.to_json())
    out["layout"].pop("template", None)
    return out


def kpis(df):
    fr = df[L] == 1
    return {"total": int(len(df)), "fraud": int(fr.sum()), "legit": int((~fr).sum()),
            "pct": round(100 * float(fr.mean()), 3), "amount": float(df["amount"].sum()),
            "fraud_amount": float(df.loc[fr, "amount"].sum())}


def type_distribution(df):
    c = df["type"].value_counts().reset_index()
    c.columns = ["type", "count"]
    return d(px.pie(c, names="type", values="count", hole=0.55, title="Transaction type distribution"))


def class_balance(df):
    c = df[L].map({0: "Legitimate", 1: "Fraud"}).value_counts().reset_index()
    c.columns = ["class", "count"]
    return d(px.bar(c, x="class", y="count", color="class", log_y=True, title="Class balance (log scale)",
                    color_discrete_map={"Legitimate": TEAL, "Fraud": RED}))


def fraud_by_type(df):
    g = df.groupby("type")[L].agg(["sum", "count"]).reset_index()
    g["rate"] = 100 * g["sum"] / g["count"]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=g["type"], y=g["sum"], name="Fraud count", marker_color=RED)
    fig.add_scatter(x=g["type"], y=g["rate"], name="Fraud rate (%)", mode="lines+markers",
                    marker_color=BLUE, secondary_y=True)
    fig.update_layout(title="Fraud distribution by transaction type")
    return d(fig)


def amount_box(df):
    s = pd.concat([df[df[L] == 1].head(10000), df[df[L] == 0].head(10000)])
    s = s.assign(cls=s[L].map({0: "Legitimate", 1: "Fraud"}))
    return d(px.box(s[s["amount"] > 0], x="cls", y="amount", color="cls", log_y=True,
                    title="Amount by class (log scale)", color_discrete_map={"Legitimate": TEAL, "Fraud": RED}))


def correlation(df):
    cols = D.NUMERIC + [L]
    cm = df[cols].corr().round(2)
    return d(px.imshow(cm, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                       title="Feature correlation"))


def _periods(df):
    if "date" in df.columns:
        t = pd.to_datetime(df["date"], errors="coerce")
        if t.notna().any():
            return t.dt.strftime("%Y-%m-%d"), t.dt.strftime("%Y-%m"), "Date", "Month"
    if "step" in df.columns:
        s = pd.to_numeric(df["step"], errors="coerce")
        if s.notna().any():
            day = (s - 1) // 24 + 1
            return day, (day - 1) // 30 + 1, "Day (from step)", "Month (30-day blocks)"
    return None


def trends(df):
    p = _periods(df)
    if p is None:
        return None, None
    figs = []
    for per, label in ((p[0], p[2]), (p[1], p[3])):
        g = df.assign(p=per).dropna(subset=["p"]).groupby("p")[L].agg(["sum", "count"]).sort_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        x = g.index.astype(str)
        fig.add_bar(x=x, y=g["sum"], name="Fraud count", marker_color=RED)
        fig.add_scatter(x=x, y=100 * g["sum"] / g["count"], name="Fraud rate (%)", mode="lines",
                        line_color=BLUE, secondary_y=True)
        fig.update_layout(title=f"Fraud trend by {label.lower()}")
        fig.update_xaxes(type="category", title=label)
        figs.append(d(fig))
    return figs[0], figs[1]


def model_metrics(results):
    fig = go.Figure()
    for m, col in zip(["accuracy", "precision", "recall", "f1", "roc_auc"], px.colors.qualitative.Set2):
        fig.add_bar(name=m.upper() if m == "roc_auc" else m.capitalize(), x=list(results),
                    y=[results[n]["test"][m] for n in results], marker_color=col)
    fig.update_layout(barmode="group", title="Model comparison (test set)", yaxis_range=[0, 1.05])
    return d(fig)


def roc(results):
    fig = go.Figure()
    for n, r in results.items():
        fig.add_scatter(x=r["test"]["roc"]["fpr"], y=r["test"]["roc"]["tpr"], mode="lines", name=n)
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="grey"), name="Chance")
    fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate", yaxis_title="True positive rate")
    return d(fig)


def confusion(cm, name):
    fig = px.imshow(cm, text_auto=True, x=["Pred. legit", "Pred. fraud"], y=["Actual legit", "Actual fraud"],
                    color_continuous_scale="Teal", title=name)
    fig.update_coloraxes(showscale=False)
    return d(fig, 280)


def contrib_bar(contribs, n=8):
    top = contribs[:n][::-1]
    fig = go.Figure(go.Bar(x=[c["shap"] for c in top], y=[c["feature"] for c in top], orientation="h",
                           marker_color=[RED if c["shap"] > 0 else TEAL for c in top]))
    fig.update_layout(title="Feature contributions (red = pushes toward fraud, teal = toward legitimate)",
                      xaxis_title="SHAP value")
    return d(fig, 340)


def risk_distribution(risks):
    c = pd.Series(risks).value_counts().reindex(["Low", "Medium", "High"]).fillna(0).reset_index()
    c.columns = ["risk", "count"]
    return d(px.bar(c, x="risk", y="count", color="risk", title="Risk category distribution",
                    color_discrete_map={"Low": TEAL, "Medium": "#f59e0b", "High": RED}), 300)
