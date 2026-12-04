"""Fit candidate ranker on train (offline). Emulates execute feedback on the public DB."""
import sys, json, pickle, random; sys.path.insert(0,"analysis"); sys.path.insert(0,"submission")
from multiprocessing import Pool
from oracle import *
from repair_agent.candidates import generate
from repair_agent.features import featurize, compare, result_key
import numpy as np, os
DEPTH=int(os.environ.get('DEPTH','1'))
from sklearn.linear_model import LogisticRegression

def schema_cols(db):
    return {t["name"].lower(): {c["name"].lower() for c in t["columns"]} for t in MANIFEST["databases"][db]["schema"]}

def pks_of(db):
    return {t["name"].lower(): {"cols": {c["name"].lower() for c in t["columns"]}, "fks": [(fk["from"].lower(), fk["table"].lower(), (fk.get("to") or "").lower()) for fk in t.get("foreign_keys", [])], "pk": [c["name"].lower() for c in sorted(t["columns"], key=lambda c: c["pk"]) if c["pk"]]} for t in MANIFEST["databases"][db]["schema"]}
def work(args):
    row, refs, qprobs = args
    from repair_agent.values import literals, lookup_sql, parse_lookup, MAX_LITERALS
    sc = schema_cols(row["db_id"]); hints = HINTS[row["id"]]["suggestions"]; values = None
    if os.environ.get("VALUES"):
        triples = []
        for sql in [row["issue_sql"]] + hints:
            for t in literals(sql, sc):
                if t not in triples: triples.append(t)
        triples = triples[:MAX_LITERALS]
        if triples:
            r = run(DATA/refs[0]["path"], lookup_sql(triples))
            values = parse_lookup(triples, {"ok": r["ok"], "rows": r["rows"][:8]})
    items = generate(row["issue_sql"], hints, row["example"]["columns"], sc, pks=pks_of(row["db_id"]), depth=DEPTH, values=values)
    for it in items:
        it["pm"], it["ok"] = grade(row, {row["id"]: refs}, it["sql"])
        r = run(DATA/refs[0]["path"], it["sql"])
        fb = {"ok": r["ok"], "columns": r["columns"], "rows": r["rows"][:8], "row_count": len(r["rows"]), "truncated": len(r["rows"])>8}
        it["match"] = compare(fb, row["example"], row["ordered"]); it["key"] = result_key(fb, row["ordered"])
    task = {"question": row["question"], "example": row["example"], "ordered": row["ordered"], "qprobs": qprobs}
    post = [featurize(it, task, items) for it in items]
    saved = [(it.get("match"), it.get("key")) for it in items]
    for it in items: it["match"]=None; it["key"]=None
    prior = [featurize(it, task, items) for it in items]
    for it,(m,k) in zip(items,saved): it["match"]=m; it["key"]=k
    return row["id"], [{"sql": it["sql"], "ok": it["ok"], "pm": it["pm"], "post": p, "prior": q, "votes": it["votes"], "sources": sorted(it["sources"]), "tags": sorted(it["tags"])} for it,p,q in zip(items,post,prior)]

QC=float(os.environ.get("QC","1.0"))
def qprobs_for(split):
    import qtrain
    train_rows = read_jsonl(DATA/"train.jsonl")
    gold = {r["id"]: r["gold_sql"] for r in read_jsonl(DATA/"train_memory.jsonl")}
    if os.environ.get("NOQ"): return {}, None
    if split == "train":
        return qtrain.oof(train_rows, gold, {r["id"]: r["db_id"] for r in train_rows}, C=QC), None
    model = qtrain.fit([(r["question"], gold[r["id"]]) for r in train_rows], C=QC)
    rows = read_jsonl(DATA/f"{split}.jsonl")
    from repair_agent.qmodel import predict
    return {r["id"]: predict(r["question"], model) for r in rows}, model

def dataset(split):
    rows, refs = load(split)
    qp, model = qprobs_for(split)
    with Pool(32) as p:
        return dict(p.map(work, [(r, refs[r["id"]], qp.get(r["id"])) for r in rows], chunksize=2)), model

def fit(data, kind, C):
    names = sorted(next(iter(data.values()))[0][kind])
    X = np.array([[c[kind][n] for n in names] for v in data.values() for c in v])
    y = np.array([c["ok"] for v in data.values() for c in v])
    m = LogisticRegression(C=C, max_iter=5000, fit_intercept=False).fit(X, y)
    return dict(zip(names, m.coef_[0].tolist()))

def select_acc(data, w, kind="post"):
    n = 0
    for v in data.values():
        best = max(v, key=lambda c: sum(w.get(k,0)*x for k,x in c[kind].items()))
        n += best["ok"]
    return n

if __name__ == "__main__":
    tr,_ = dataset("train"); va,qm = dataset("validation")
    pickle.dump({"train":tr,"validation":va,"qmodel":qm}, open("/tmp/feat.pkl","wb"))
    print("oracle train", sum(any(c["ok"] for c in v) for v in tr.values()), "val", sum(any(c["ok"] for c in v) for v in va.values()))
    for C in [0.03, 0.1, 0.3, 1, 3, 10]:
        wp = fit(tr, "post", C); wq = fit(tr, "prior", C)
        print(C, "post train", select_acc(tr, wp), "val", select_acc(va, wp), "| prior-only val", select_acc(va, wq, "prior"))
