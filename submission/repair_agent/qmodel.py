"""Question -> expected SQL structure (bag-of-words logistic models fitted on TRAIN golds).

Used only as soft ranking evidence: e.g. "different/distinct" -> DISTINCT, "both" ->
INTERSECT, "most" -> ORDER BY ... LIMIT. Weights live in config.json (no LLM)."""
import math
import re

PROPS = ("distinct", "group", "order", "limit", "intersect", "except", "union", "notin",
         "joins", "subq", "count_distinct", "having")


def tokens(question):
    words = re.findall(r"[a-z]+|\d+", question.lower())
    words = ["<num>" if w.isdigit() else w for w in words]
    return set(words) | {a + "_" + b for a, b in zip(words, words[1:])}


def predict(question, model):
    if not model:
        return {}
    toks = sorted(tokens(question))  # fixed order -> bit-identical sums across runs
    out = {}
    for prop, weights in model.items():
        z = weights.get("<bias>", 0.0) + sum(weights.get(t, 0.0) for t in toks)
        out[prop] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    return out


def gold_props(struct, sql_text):
    """Binary structure properties of a SQL (for candidates and for training labels)."""
    upper = sql_text.upper()
    return {
        "distinct": struct["distinct"], "group": struct["group"], "order": struct["order"],
        "limit": struct["limit"], "intersect": " INTERSECT " in f" {upper} ",
        "except": " EXCEPT " in f" {upper} ", "union": " UNION " in f" {upper} ",
        "notin": struct["notin"] or " NOT IN " in upper, "joins": struct["joins"] > 0,
        "subq": struct["subq"] > 0, "count_distinct": struct["count_distinct"],
        "having": struct["having"],
    }
