"""Layer 2: unsupervised anomaly detection.

We use an Isolation Forest because in fraud you rarely have reliable labels,
and new abuse patterns don't match yesterday's labels anyway. The model learns
what "normal" behaviour looks like and scores how unusual each account is.

Features are log-scaled first: money amounts span 10 to 10,000, and without
the log the model would mostly learn "big accounts are unusual".

For explainability, each account also gets its top features by z-score, i.e.
"what is most different about this account compared with the population".
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from surveillance.features import MODEL_FEATURES


def _prepare(features: pd.DataFrame) -> np.ndarray:
    x = features[MODEL_FEATURES].astype(float).copy()
    signed = ["net_pnl"]
    for c in MODEL_FEATURES:
        if c in signed:
            x[c] = np.sign(x[c]) * np.log1p(np.abs(x[c]))
        else:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.values


def score_anomalies(features: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    x = _prepare(features)
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    forest = IsolationForest(n_estimators=300, contamination="auto", random_state=seed).fit(xs)
    raw = -forest.score_samples(xs)              # higher = more anomalous
    ml = (raw - raw.min()) / (raw.max() - raw.min())  # scale to 0..1 for this batch

    top = []
    for row in xs:
        order = np.argsort(-np.abs(row))[:3]
        top.append([{"feature": MODEL_FEATURES[i], "z": round(float(row[i]), 2)} for i in order])
    return pd.DataFrame({"account_id": features["account_id"], "ml_score": ml.round(3), "ml_top_features": top})
