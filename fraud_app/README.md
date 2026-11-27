# FraudShield – Online Transaction Fraud Detection (Flask + ML + SHAP)

## Run locally
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py                  # open http://127.0.0.1:5000
```
Internet is needed in the browser for the Bootstrap / Plotly CDNs. Set `SECRET_KEY` in production.

## Try it
1. **Dataset Upload** → `sample_data/sample_training.csv` (synthetic; replace with PaySim or your own).
2. **Model Training** → trains 4 models, picks the best, builds SHAP plots.
3. **Individual Prediction**, or **Bulk Prediction** with `sample_data/sample_bulk_inference.csv`.

## Structure
```
app.py            routes, validation, sessions
config.py         limits, thresholds, paths
modules/data.py      validation, cleaning, preprocessing pipeline
modules/models.py    training, comparison, selection, inference
modules/explain.py   SHAP (Tree / Linear explainers, class-1 values)
modules/charts.py    Plotly figures
modules/db.py        SQLite prediction history
modules/storage.py   per-session dataset/model storage
templates/, static/  UI (13 pages, light/dark mode)
```

## Method notes
- Split 60/20/20 stratified. The preprocessor (imputer, scaler, one-hot with fixed categories) is fitted on the 60% fitting split only.
- Imbalance: class weights / `scale_pos_weight` (no resampling, so no synthetic rows leak into evaluation). SMOTE can be added with `imbalanced-learn` inside the fitting split only.
- Best model = highest validation F1 (ties: ROC-AUC); metrics shown are from the untouched test split.
- Decision threshold 0.5; risk: Low <30%, Medium 30–70%, High ≥70% (`config.py`).
- Trends need a `step` (hourly, PaySim) or `date` column.
- Data lives per browser session in `instance/users/<id>/`; history in `instance/history.db`.
