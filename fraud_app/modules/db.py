"""SQLite prediction history."""
import json
import sqlite3
from datetime import datetime

import config


def conn():
    c = sqlite3.connect(config.DB)
    c.row_factory = sqlite3.Row
    return c


def init():
    with conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, uid TEXT NOT NULL, created TEXT NOT NULL, source TEXT NOT NULL,
            txn_type TEXT, amount REAL, old_balance REAL, new_balance REAL, predicted_fraud INTEGER,
            fraud_probability REAL, risk TEXT, model_name TEXT, explanation TEXT)""")
        c.execute("CREATE INDEX IF NOT EXISTS ix_pred_uid ON predictions(uid, created)")


def add(uid, rows):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with conn() as c:
        c.executemany(
            "INSERT INTO predictions (uid,created,source,txn_type,amount,old_balance,new_balance,predicted_fraud,"
            "fraud_probability,risk,model_name,explanation) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(uid, now, r["source"], r["type"], r["amount"], r["oldbalanceOrg"], r["newbalanceOrig"], r["pred"],
              r["prob"], r["risk"], r["model"], json.dumps(r["explanation"]) if r.get("explanation") else None)
             for r in rows])


def query(uid, pred=None, risk=None, source=None, limit=500):
    sql, args = "SELECT * FROM predictions WHERE uid=?", [uid]
    if pred in ("0", "1"):
        sql += " AND predicted_fraud=?"; args.append(int(pred))
    if risk in ("Low", "Medium", "High"):
        sql += " AND risk=?"; args.append(risk)
    if source in ("individual", "bulk"):
        sql += " AND source=?"; args.append(source)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args)]


def counts(uid):
    with conn() as c:
        r = c.execute("SELECT COUNT(*) n, SUM(predicted_fraud) f, SUM(risk='High') h, AVG(fraud_probability) p "
                      "FROM predictions WHERE uid=?", [uid]).fetchone()
    return {"total": r["n"] or 0, "fraud": r["f"] or 0, "high": r["h"] or 0, "avg_prob": r["p"] or 0}


def get(uid, rid):
    with conn() as c:
        r = c.execute("SELECT * FROM predictions WHERE uid=? AND id=?", [uid, rid]).fetchone()
    return dict(r) if r else None


def clear(uid):
    with conn() as c:
        c.execute("DELETE FROM predictions WHERE uid=?", [uid])
