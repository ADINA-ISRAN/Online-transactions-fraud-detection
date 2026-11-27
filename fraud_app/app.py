import io
import json
import os
from functools import wraps

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, redirect, render_template, request, send_file, jsonify, url_for)

import config
from modules import charts as C, data as D, db as DB, explain as X, models as M, storage as S

app = Flask(__name__)
app.config.update(SECRET_KEY=config.SECRET, MAX_CONTENT_LENGTH=config.MAX_UPLOAD_MB * 1024 * 1024)
os.makedirs(config.USERS, exist_ok=True)
DB.init()

NAV = [("home", "speedometer2", "Dashboard"), ("upload", "cloud-upload", "Dataset Upload"),
       ("preprocessing", "sliders", "Data Preprocessing"), ("visualization", "bar-chart-line", "Data Visualization"),
       ("training", "cpu", "Model Training"), ("comparison", "trophy", "Model Comparison"),
       ("predict", "search", "Individual Prediction"), ("bulk", "files", "Bulk Prediction"),
       ("shap_page", "lightbulb", "SHAP Explainable AI"), ("analytics", "graph-up-arrow", "Fraud Analytics"),
       ("alerts", "exclamation-triangle", "Fraud Alerts"), ("history", "clock-history", "Transaction History"),
       ("about", "info-circle", "About Project")]


@app.context_processor
def inject():
    return dict(NAV=NAV, has_data=S.exists("dataset.pkl"), has_model=S.exists("best_model.joblib"))


def needs_dataset(f):
    @wraps(f)
    def w(*a, **k):
        if not S.exists("dataset.pkl"):
            flash("Please upload a dataset first.", "warning")
            return redirect(url_for("upload"))
        return f(*a, **k)
    return w


def needs_model(f):
    @wraps(f)
    def w(*a, **k):
        if not S.exists("best_model.joblib"):
            flash("Please train the models first.", "warning")
            return redirect(url_for("training" if S.exists("dataset.pkl") else "upload"))
        return f(*a, **k)
    return w


def load_df():
    return pd.read_pickle(S.upath("dataset.pkl"))


@app.errorhandler(D.DataError)
def data_error(e):
    flash(str(e), "danger")
    return redirect(request.referrer or url_for("home"))


@app.errorhandler(413)
def too_large(_):
    flash(f"File too large (limit {config.MAX_UPLOAD_MB} MB).", "danger")
    return redirect(request.referrer or url_for("upload"))


# ---------------------------------------------------------------- dashboard / upload / preprocessing
@app.route("/")
def home():
    meta, mm, charts, k = S.load_json("dataset_meta.json"), S.load_json("model_meta.json"), {}, None
    if meta:
        df = load_df()
        k = C.kpis(df)
        charts["c_types"] = C.type_distribution(df)
    return render_template("home.html", meta=meta, mm=mm, k=k, charts=charts,
                           recent=DB.query(S.uid(), risk="High", limit=5), hist=DB.counts(S.uid()))


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not f.filename:
            raise D.DataError("Choose a CSV file to upload.")
        if not f.filename.lower().endswith(".csv"):
            raise D.DataError("Only .csv files are supported.")
        df, report = D.clean_training(D.read_csv(f))
        if len(df) > config.MAX_STORE_ROWS:
            df = df.sample(config.MAX_STORE_ROWS, random_state=42).reset_index(drop=True)
            report["sampled_to"] = config.MAX_STORE_ROWS
        S.reset()
        df.to_pickle(S.upath("dataset.pkl"))
        S.save_json("dataset_meta.json", dict(filename=f.filename, report=report, stats=D.stats(df),
                                              uploaded=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")))
        flash(f"Dataset loaded: {len(df):,} rows. Next: review preprocessing, then train models.", "success")
        return redirect(url_for("upload"))
    return render_template("upload.html", meta=S.load_json("dataset_meta.json"))


@app.route("/api/table")
@needs_dataset
def api_table():
    df = load_df()
    q = (request.args.get("q") or "").strip()
    if q:
        mask = pd.Series(False, index=df.index)
        for c in df.columns:
            mask |= df[c].astype(str).str.contains(q, case=False, na=False, regex=False)
        df = df[mask]
    size = min(max(int(request.args.get("size", 10)), 5), 100)
    page = max(int(request.args.get("page", 1)), 1)
    part = df.iloc[(page - 1) * size: page * size]
    return jsonify(columns=list(df.columns), rows=part.astype(object).where(part.notna(), "").values.tolist(),
                   total=int(len(df)), page=page, size=size)


@app.route("/preprocessing")
@needs_dataset
def preprocessing():
    mm = S.load_json("model_meta.json")
    preview = None
    if mm:
        pre, _ = M.load_artifacts()
        sample = load_df().head(8)
        preview = pd.DataFrame(pre.transform(sample[D.FEATURES]), columns=mm["feature_names"]).round(3)
    return render_template("preprocessing.html", meta=S.load_json("dataset_meta.json"), mm=mm, preview=preview)


@app.route("/visualization")
@needs_dataset
def visualization():
    df = load_df()
    charts = {"c_types": C.type_distribution(df), "c_bal": C.class_balance(df), "c_box": C.amount_box(df),
              "c_corr": C.correlation(df), "c_bytype": C.fraud_by_type(df)}
    return render_template("visualization.html", charts=charts)


# ---------------------------------------------------------------- training / comparison
@app.route("/training", methods=["GET", "POST"])
@needs_dataset
def training():
    if request.method == "POST":
        meta = M.train(load_df(), S.udir())
        try:
            X.build_global(S.udir())
        except Exception as e:  # noqa: BLE001
            app.logger.exception("SHAP failed")
            flash(f"Models trained, but SHAP plots failed: {e}", "warning")
        flash(f"Training complete. Best model: {meta['best']}.", "success")
        return redirect(url_for("comparison"))
    return render_template("training.html", meta=S.load_json("dataset_meta.json"), mm=S.load_json("model_meta.json"))


@app.route("/comparison")
@needs_model
def comparison():
    mm = S.load_json("model_meta.json")
    res = mm["results"]
    charts = {"c_metrics": C.model_metrics(res), "c_roc": C.roc(res)}
    for i, n in enumerate(res):
        charts[f"c_cm{i}"] = C.confusion(res[n]["test"]["cm"], n)
    return render_template("comparison.html", mm=mm, charts=charts)


# ---------------------------------------------------------------- prediction
def parse_txn(form, cats):
    vals, errs = {}, []
    t = (form.get("type") or "").strip().upper()
    if t not in cats:
        errs.append("Select a valid transaction type.")
    vals["type"] = t
    for k, label in (("amount", "Transaction amount"), ("oldbalanceOrg", "Old balance"), ("newbalanceOrig", "New balance")):
        try:
            v = float((form.get(k) or "").strip())
        except ValueError:
            errs.append(f"{label} must be a number.")
            continue
        if not np.isfinite(v) or v < 0:
            errs.append(f"{label} must be zero or greater.")
            continue
        vals[k] = v
    return vals, errs


def explanation_for(vals_df, pre, model, mm):
    proba, Xt = M.predict(vals_df, pre, model)
    bg = joblib.load(S.upath("shap_bg.joblib"))
    contribs, _ = X.explain_row(model, Xt, bg, mm["feature_names"])
    return float(proba[0]), contribs


@app.route("/predict", methods=["GET", "POST"])
@needs_model
def predict():
    mm = S.load_json("model_meta.json")
    result, charts, form = None, {}, {}
    if request.method == "POST":
        form = request.form
        vals, errs = parse_txn(form, mm["categories"])
        if errs:
            for e in errs:
                flash(e, "danger")
        else:
            pre, model = M.load_artifacts()
            df = pd.DataFrame([vals])
            contribs = None
            try:
                p, contribs = explanation_for(df, pre, model, mm)
            except Exception as e:  # noqa: BLE001
                app.logger.exception("SHAP failed")
                proba, _ = M.predict(df, pre, model)
                p = float(proba[0])
                flash(f"Prediction made, but SHAP explanation failed: {e}", "warning")
            pred, rk = int(p >= config.THRESHOLD), M.risk(p)
            result = dict(pred=pred, prob=p, risk=rk, vals=vals, obs=X.observations(vals),
                          text=X.narrative(p, pred, rk, contribs, mm["shap_units"]) if contribs else None)
            if contribs:
                charts["c_shap"] = C.contrib_bar(contribs)
            DB.add(S.uid(), [dict(source="individual", pred=pred, prob=p, risk=rk, model=mm["best"],
                                  explanation=contribs[:8] if contribs else None, **vals)])
    return render_template("predict.html", mm=mm, result=result, charts=charts, form=form)


@app.route("/bulk", methods=["GET", "POST"])
@needs_model
def bulk():
    mm = S.load_json("model_meta.json")
    summary = S.load_json("bulk_summary.json")
    charts, preview = {}, None
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not f.filename.lower().endswith(".csv"):
            raise D.DataError("Upload a .csv file containing the transactions to score.")
        raw = D.read_csv(f)
        D.check_columns(raw, need_label=False)
        if len(raw) > config.MAX_BULK_ROWS:
            raise D.DataError(f"Too many rows ({len(raw):,}). Limit is {config.MAX_BULK_ROWS:,}.")
        pre, model = M.load_artifacts()
        proba, _ = M.predict(raw, pre, model)
        out = raw.copy()
        out["predicted_fraud"] = (proba >= config.THRESHOLD).astype(int)
        out["fraud_probability"] = np.round(proba, 6)
        out["risk_category"] = [M.risk(p) for p in proba]
        out.to_csv(S.upath("bulk_results.csv"), index=False)
        summary = dict(file=f.filename, rows=int(len(out)), fraud=int(out["predicted_fraud"].sum()),
                       legit=int((out["predicted_fraud"] == 0).sum()),
                       risks=out["risk_category"].value_counts().to_dict())
        S.save_json("bulk_summary.json", summary)
        d = D.add_features(raw)
        order = np.argsort(-proba)[: config.MAX_DB_BULK_ROWS]       # keep the riskiest rows in history
        DB.add(S.uid(), [dict(source="bulk", type=d["type"].iloc[i], amount=_n(d["amount"].iloc[i]),
                              oldbalanceOrg=_n(d["oldbalanceOrg"].iloc[i]), newbalanceOrig=_n(d["newbalanceOrig"].iloc[i]),
                              pred=int(proba[i] >= config.THRESHOLD), prob=float(proba[i]), risk=M.risk(proba[i]),
                              model=mm["best"]) for i in order])
        flash(f"Scored {len(out):,} transactions.", "success")
        return redirect(url_for("bulk"))
    if summary and S.exists("bulk_results.csv"):
        res = pd.read_csv(S.upath("bulk_results.csv"), nrows=100)
        preview = res
        charts["c_risk"] = C.risk_distribution(sum(([k] * v for k, v in summary["risks"].items()), []))
    return render_template("bulk.html", mm=mm, summary=summary, preview=preview, charts=charts)


def _n(v):
    return None if pd.isna(v) else float(v)


@app.route("/download/bulk")
@needs_model
def download_bulk():
    if not S.exists("bulk_results.csv"):
        abort(404)
    return send_file(S.upath("bulk_results.csv"), as_attachment=True, download_name="fraud_predictions.csv")


@app.route("/download/template")
def download_template():
    csv = "type,amount,oldbalanceOrg,newbalanceOrig\nTRANSFER,181.0,181.0,0.0\nPAYMENT,9839.64,170136.0,160296.36\n"
    return send_file(io.BytesIO(csv.encode()), as_attachment=True, download_name="inference_template.csv",
                     mimetype="text/csv")


# ---------------------------------------------------------------- SHAP / analytics
@app.route("/shap")
@needs_model
def shap_page():
    imp = S.load_json("shap_importance.json")
    return render_template("shap.html", mm=S.load_json("model_meta.json"), imp=imp, has_plots=S.exists("summary.png"))


@app.route("/shap/img/<name>")
@needs_model
def shap_img(name):
    if name not in ("summary", "importance") or not S.exists(name + ".png"):
        abort(404)
    return send_file(S.upath(name + ".png"), mimetype="image/png")


@app.route("/analytics")
@needs_dataset
def analytics():
    df, mm = load_df(), S.load_json("model_meta.json")
    daily, monthly = C.trends(df)
    charts = {"c_types": C.type_distribution(df), "c_bytype": C.fraud_by_type(df)}
    if daily:
        charts["c_daily"], charts["c_monthly"] = daily, monthly
    if mm:
        charts["c_models"] = C.model_metrics(mm["results"])
    return render_template("analytics.html", k=C.kpis(df), charts=charts, mm=mm)


# ---------------------------------------------------------------- alerts / history
@app.route("/alerts")
def alerts():
    rows = DB.query(S.uid(), risk="High", limit=200)
    return render_template("alerts.html", rows=rows, hist=DB.counts(S.uid()))


@app.route("/history")
def history():
    f = {k: request.args.get(k, "") for k in ("pred", "risk", "source")}
    return render_template("history.html", rows=DB.query(S.uid(), f["pred"], f["risk"], f["source"]), f=f)


@app.route("/history/<int:rid>")
def history_detail(rid):
    row = DB.get(S.uid(), rid) or abort(404)
    contribs, regenerated, charts = None, False, {}
    if row["explanation"]:
        contribs = json.loads(row["explanation"])
    elif S.exists("best_model.joblib") and row["amount"] is not None:
        mm = S.load_json("model_meta.json")
        pre, model = M.load_artifacts()
        try:
            df = pd.DataFrame([dict(type=row["txn_type"], amount=row["amount"], oldbalanceOrg=row["old_balance"],
                                    newbalanceOrig=row["new_balance"])])
            _, contribs = explanation_for(df, pre, model, mm)
            regenerated = True
        except Exception:  # noqa: BLE001
            app.logger.exception("SHAP failed")
    if contribs:
        charts["c_shap"] = C.contrib_bar(contribs)
    return render_template("history_detail.html", row=row, contribs=contribs, regenerated=regenerated, charts=charts)


@app.route("/history/clear", methods=["POST"])
def history_clear():
    DB.clear(S.uid())
    flash("Prediction history cleared.", "success")
    return redirect(url_for("history"))


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
