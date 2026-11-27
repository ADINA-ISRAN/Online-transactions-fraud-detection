"""SHAP explanations. Uses the explainer that matches the selected model and always
returns SHAP values for the FRAUD class (class 1)."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from modules.storage import upath

FRIENDLY = {"amount": "Transaction amount", "oldbalanceOrg": "Old balance (origin)",
            "newbalanceOrig": "New balance (origin)", "balance_diff": "Balance change (old - new)"}


def friendly(n):
    return FRIENDLY.get(n) or ("Type = " + n[5:] if n.startswith("type_") else n)


def _explainer(model, background):
    if isinstance(model, (RandomForestClassifier, DecisionTreeClassifier, XGBClassifier)):
        return shap.TreeExplainer(model)
    return shap.LinearExplainer(model, background)


def _fraud_values(sv):
    if isinstance(sv, list):                       # older SHAP: [class0, class1]
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:                               # newer SHAP: (n, features, classes)
        sv = sv[:, :, 1]
    return sv


def _base(ex):
    arr = np.atleast_1d(np.asarray(ex.expected_value))
    return float(arr[1] if len(arr) > 1 else arr[0])


def shap_values(model, X, background):
    ex = _explainer(model, background)
    return _fraud_values(ex.shap_values(X)), _base(ex)


def explain_row(model, Xt, background, names):
    sv, base = shap_values(model, Xt, background)
    contribs = [{"feature": friendly(n), "raw": n, "shap": float(v)} for n, v in zip(names, sv[0])]
    contribs.sort(key=lambda c: abs(c["shap"]), reverse=True)
    return contribs, base


def build_global(outdir):
    meta = json.load(open(upath("model_meta.json")))
    model = joblib.load(upath("best_model.joblib"))
    Xs, bg = joblib.load(upath("shap_sample.joblib")), joblib.load(upath("shap_bg.joblib"))
    names = [friendly(n) for n in meta["feature_names"]]
    sv, _ = shap_values(model, Xs, bg)
    for fname, kind in (("summary.png", "dot"), ("importance.png", "bar")):
        plt.figure(figsize=(8, 5))
        shap.summary_plot(sv, Xs, feature_names=names, plot_type=kind, show=False)
        plt.tight_layout()
        plt.savefig(upath(fname), dpi=130, bbox_inches="tight")
        plt.close("all")
    imp = np.abs(sv).mean(0)
    ranked = sorted(zip(names, imp.tolist()), key=lambda t: -t[1])
    with open(upath("shap_importance.json"), "w") as f:
        json.dump([{"feature": n, "mean_abs": v} for n, v in ranked], f)


def narrative(prob, pred, risk, contribs, units):
    verdict = "flagged as FRAUD" if pred else "classified as LEGITIMATE"
    bits = [f"{c['feature']} {'increased' if c['shap'] > 0 else 'decreased'} the fraud risk" for c in contribs[:3]]
    return (f"This transaction was {verdict} with a fraud probability of {prob * 100:.1f}% ({risk} risk). "
            f"The strongest influences were: " + "; ".join(bits) + f". (SHAP units: {units}.)")


def observations(v):
    """Plain rule-of-thumb checks on the inputs (separate from the model's explanation)."""
    out = []
    if v["oldbalanceOrg"] > 0 and v["newbalanceOrig"] == 0 and abs(v["amount"] - v["oldbalanceOrg"]) < 0.01:
        out.append("The transaction empties the origin account completely.")
    if abs((v["oldbalanceOrg"] - v["amount"]) - v["newbalanceOrig"]) > 0.01:
        out.append("The new balance does not equal old balance minus amount.")
    return out
