"""Fit question->structure models on TRAIN gold SQL. Returns OOF probs for train rows."""
import sys; sys.path.insert(0,"submission")
import numpy as np
from sklearn.linear_model import LogisticRegression
from repair_agent.qmodel import PROPS, tokens, gold_props, predict
from repair_agent.features import structure

def labels(gold):
    return gold_props(structure(gold), gold)

def fit(items, C=1.0):
    """items: list of (question, gold_sql) -> model dict prop->{token:weight}"""
    vocab = sorted(set().union(*[tokens(q) for q, _ in items]))
    index = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(items), len(vocab)))
    for r, (q, _) in enumerate(items):
        for t in tokens(q): X[r, index[t]] = 1
    model = {}
    for prop in PROPS:
        y = np.array([bool(labels(g)[prop]) for _, g in items])
        if y.all() or not y.any():
            model[prop] = {"<bias>": 5.0 if y.all() else -5.0}; continue
        m = LogisticRegression(C=C, max_iter=3000).fit(X, y)
        w = {t: round(float(c), 4) for t, c in zip(vocab, m.coef_[0]) if abs(c) > 1e-3}
        w["<bias>"] = float(m.intercept_[0])
        model[prop] = w
    return model

def oof(rows, gold, dbof, k=5, C=1.0):
    dbs = sorted(set(dbof.values())); fold = {b: i % k for i, b in enumerate(dbs)}
    out = {}
    for f in range(k):
        tr = [(r["question"], gold[r["id"]]) for r in rows if fold[dbof[r["id"]]] != f]
        m = fit(tr, C)
        for r in rows:
            if fold[dbof[r["id"]]] == f: out[r["id"]] = predict(r["question"], m)
    return out
