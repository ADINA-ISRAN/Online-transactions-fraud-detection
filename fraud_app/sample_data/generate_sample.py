"""Generates SYNTHETIC PaySim-style CSVs so you can try the app. Replace with your real dataset."""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
here = os.path.dirname(os.path.abspath(__file__))


def make(n, labelled=True):
    t = rng.choice(["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"], n, p=[.34, .22, .30, .10, .04])
    old = np.round(rng.lognormal(9, 1.8, n), 2)
    amt = np.round(np.minimum(old * rng.uniform(0.01, 0.9, n), rng.lognormal(7.5, 1.4, n)), 2)
    fraud = np.zeros(n, int)
    risky = np.isin(t, ["TRANSFER", "CASH_OUT"])
    fraud[risky & (rng.random(n) < 0.06)] = 1
    f = fraud == 1
    amt[f] = old[f] = np.round(rng.lognormal(11, 1.0, f.sum()), 2)      # fraud often empties the account
    new = np.where(t == "CASH_IN", old + amt, np.maximum(old - amt, 0))
    df = pd.DataFrame({"step": rng.integers(1, 744, n), "type": t, "amount": amt, "oldbalanceOrg": old,
                       "newbalanceOrig": np.round(new, 2)})
    if labelled:
        df["isFraud"] = fraud
    return df


make(30000).to_csv(os.path.join(here, "sample_training.csv"), index=False)
make(500, labelled=False).to_csv(os.path.join(here, "sample_bulk_inference.csv"), index=False)
print("written")
