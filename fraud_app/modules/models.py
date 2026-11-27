"""Training, comparison, selection and inference."""
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config
from modules import data as D
from modules.storage import upath


def make_models(pos_weight):
    # Class imbalance is handled with class weights / scale_pos_weight (training split only).
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=3,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, scale_pos_weight=pos_weight,
                                 eval_metric="logloss", n_jobs=-1, random_state=42),
    }


def metrics(y, proba, with_curve=False):
    pred = (proba >= config.THRESHOLD).astype(int)
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba) if len(set(y)) > 1 else float("nan"),
        "cm": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "report": classification_report(y, pred, labels=[0, 1], target_names=["Legitimate", "Fraud"],
                                        output_dict=True, zero_division=0),
    }
    if with_curve:
        fpr, tpr, _ = roc_curve(y, proba)
        idx = np.unique(np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int))
        out["roc"] = {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()}
    return out


def train(df, outdir):
    work = df
    sampled = False
    if len(work) > config.MAX_TRAIN_ROWS:
        work, _ = train_test_split(work, train_size=config.MAX_TRAIN_ROWS, stratify=work[config.LABEL], random_state=42)
        sampled = True
    y = work[config.LABEL].astype(int)
    if y.value_counts().min() < 20:
        raise D.DataError("At least 20 fraud and 20 legitimate transactions are needed to train.")
    X = work[D.FEATURES]

    # train / validation / test  (60 / 20 / 20), stratified. Selection uses VALIDATION; reporting uses TEST.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=42)

    cats = sorted(X_fit["type"].unique())
    pre = D.build_preprocessor(cats)          # fitted on the fitting split only -> no leakage
    Xf, Xv, Xt = pre.fit_transform(X_fit), pre.transform(X_val), pre.transform(X_te)

    pos_weight = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    results, fitted = {}, {}
    for name, model in make_models(pos_weight).items():
        t0 = time.time()
        model.fit(Xf, y_fit)
        results[name] = {
            "val": metrics(y_val, model.predict_proba(Xv)[:, 1]),
            "test": metrics(y_te, model.predict_proba(Xt)[:, 1], with_curve=True),
            "seconds": round(time.time() - t0, 2),
        }
        fitted[name] = model

    def key(n):
        v = results[n]["val"]
        return (v["f1"], 0 if np.isnan(v["roc_auc"]) else v["roc_auc"])
    best = max(results, key=key)

    joblib.dump(pre, upath("preprocessor.joblib"))
    joblib.dump(fitted[best], upath("best_model.joblib"))
    rng = np.random.RandomState(42)
    joblib.dump(Xf[rng.choice(len(Xf), min(200, len(Xf)), replace=False)], upath("shap_bg.joblib"))
    fraud_i = np.where(y_te.values == 1)[0][:200]
    legit_i = np.where(y_te.values == 0)[0][: 500 - len(fraud_i)]
    joblib.dump(Xt[np.concatenate([fraud_i, legit_i])], upath("shap_sample.joblib"))

    meta = {
        "best": best, "results": results, "categories": cats, "feature_names": D.feature_names(cats),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "rows_used": int(len(work)), "sampled": sampled,
        "split": {"fit": int(len(X_fit)), "val": int(len(X_val)), "test": int(len(X_te))},
        "fraud_rate": round(float(y.mean()) * 100, 4), "pos_weight": round(pos_weight, 2),
        "imbalance_method": "class weights (balanced) / XGBoost scale_pos_weight, applied to the fitting split only",
        "selection_rule": "highest validation F1 (ties: ROC-AUC); metrics reported on the untouched test split",
        "shap_units": "log-odds" if best in ("Logistic Regression", "XGBoost") else "probability",
        "category_map": {c: i for i, c in enumerate(cats)},
    }
    import json
    with open(upath("model_meta.json"), "w") as f:
        json.dump(meta, f, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else float(o))
    return meta


def load_artifacts():
    return joblib.load(upath("preprocessor.joblib")), joblib.load(upath("best_model.joblib"))


def predict(df, pre, model):
    d = D.add_features(df)
    Xt = pre.transform(d[D.FEATURES])
    return model.predict_proba(Xt)[:, 1], Xt


def risk(p):
    return "High" if p >= config.RISK_HIGH else "Medium" if p >= config.RISK_LOW else "Low"
