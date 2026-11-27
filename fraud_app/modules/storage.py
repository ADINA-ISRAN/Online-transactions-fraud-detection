"""Per-session (per-user) file storage: dataset, models, plots and JSON metadata."""
import json
import os
import shutil
import uuid

from flask import session

import config

MODEL_FILES = ["best_model.joblib", "preprocessor.joblib", "model_meta.json", "shap_bg.joblib",
               "shap_sample.joblib", "summary.png", "importance.png", "shap_importance.json"]


def uid():
    if "uid" not in session:
        session["uid"] = uuid.uuid4().hex
    return session["uid"]


def udir():
    p = os.path.join(config.USERS, uid())
    os.makedirs(p, exist_ok=True)
    return p


def upath(name):
    return os.path.join(udir(), name)


def exists(name):
    return os.path.exists(upath(name))


def save_json(name, obj):
    with open(upath(name), "w") as f:
        json.dump(obj, f, default=str)


def load_json(name, default=None):
    p = upath(name)
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f)


def reset():
    """Remove everything for this user (called on new dataset upload)."""
    shutil.rmtree(udir(), ignore_errors=True)
    udir()


def clear_models():
    for n in MODEL_FILES:
        if exists(n):
            os.remove(upath(n))
