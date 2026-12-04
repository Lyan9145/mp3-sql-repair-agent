"""Feedback interpretation and candidate features (pure Python, no model weights)."""
import json
import math
import re

from sqlglot import exp

from .align import outer_select, parse
from .qmodel import gold_props

DISTINCT_WORDS = re.compile(r"\b(distinct|different|unique)\b", re.I)


def norm_cell(cell):
    if cell is None:
        return ("null",)
    if isinstance(cell, bool):
        cell = int(cell)
    if isinstance(cell, (int, float)):
        number = str(cell) if isinstance(cell, int) else format(round(cell, 6), ".6f")
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        return ("number", "0" if number == "-0" else number)
    return ("text", cell)


def norm_rows(rows, ordered):
    out = [json.dumps([norm_cell(c) for c in row]) for row in rows]
    return out if ordered else sorted(out)


def compare(feedback, example, ordered):
    """Return 1.0 (certain match with public example), 0.0 (certain mismatch) or 0.5
    (consistent but unverifiable because both results are truncated)."""
    if not feedback.get("ok"):
        return 0.0
    if len(feedback["columns"]) != len(example["columns"]):
        return 0.0
    if feedback["row_count"] != example["row_count"]:
        return 0.0
    if not feedback["truncated"] and not example["truncated"]:
        return 1.0 if norm_rows(feedback["rows"], ordered) == norm_rows(
            example["rows"], ordered) else 0.0
    if ordered:
        return 0.5 if norm_rows(feedback["rows"], True) == norm_rows(
            example["rows"], True) else 0.0
    return 0.5


def result_key(feedback, ordered):
    if not feedback.get("ok"):
        return None
    return (len(feedback["columns"]), feedback["row_count"],
            tuple(norm_rows(feedback["rows"], ordered)))


def _within(node, container):
    while node is not None:
        if node is container:
            return True
        node = node.parent
    return False


def structure(sql):
    tree = parse(sql)
    info = {"parse": tree is not None, "distinct": False, "joins": 0, "subq": 0, "conds": 0,
            "group": False, "order": False, "limit": False, "setop": False, "left": False,
            "having": False, "count_distinct": False, "notin": False, "len": len(sql),
            "dangling": 0, "group_key": False}
    if tree is None:
        return info
    select = outer_select(tree)
    info["setop"] = isinstance(tree, exp.SetOperation)
    if select is not None:
        info["distinct"] = bool(select.args.get("distinct"))
        info["joins"] = len(select.args.get("joins") or [])
        info["left"] = any(j.args.get("side") for j in select.args.get("joins") or [])
        info["group"] = select.args.get("group") is not None
        info["having"] = select.args.get("having") is not None
        info["order"] = select.args.get("order") is not None
        info["limit"] = select.args.get("limit") is not None
        dangling = 0
        for join in select.args.get("joins") or []:
            table = join.this
            if not isinstance(table, __import__("sqlglot").exp.Table):
                continue
            alias = (table.alias or table.name).lower()
            refs = [c for c in select.find_all(exp.Column)
                    if c.table.lower() == alias and not _within(c, join)]
            # columns referenced inside the ON clauses of *later* joins also count
            if not refs:
                dangling += 1
        info["dangling"] = dangling
        group = select.args.get("group")
        if group is not None:
            names = [e.name.lower() for e in group.expressions if isinstance(e, exp.Column)]
            info["group_key"] = bool(names) and all(
                n.endswith("id") or n.endswith("code") or n.endswith("_no") for n in names)
        where = select.args.get("where")
        if where is not None:
            info["conds"] = 1 + len(list(where.find_all(exp.And)))
    info["subq"] = len(list(tree.find_all(exp.Subquery)))
    info["count_distinct"] = any(isinstance(c.this, exp.Distinct) for c in tree.find_all(exp.Count))
    info["notin"] = any(isinstance(n.this, exp.In) for n in tree.find_all(exp.Not))
    return info


TAGS = ("aligned", "distinct_add", "distinct_remove", "drop_cond", "drop_join", "count_star",
        "superlative", "nocase", "group_pk", "intersect", "fk_join", "order_flip", "schema_fix", "add_group",
        "drop_from", "add_limit", "left_inner", "drop_where", "join_to_in", "value_link")


def featurize(item, task, items):
    """Feature dict for one candidate. ``item`` may carry runtime feedback fields:
    match (1/0.5/0/None) and key (result key)."""
    example = task["example"]
    question = task["question"]
    st = item.get("struct") or structure(item["sql"])
    item["struct"] = st
    match = item.get("match")
    executed = match is not None
    ex_empty = example["row_count"] == 0
    qd = bool(DISTINCT_WORDS.search(question))
    f = {
        "bias": 1.0,
        "executed": float(executed),
        "m1": float(match == 1.0), "m05": float(match == 0.5),
        "m0": float(executed and match == 0.0),
        "err": float(executed and item.get("key") is None),
        "m1_empty": float(match == 1.0 and ex_empty),
        "m1_nonempty": float(match == 1.0 and not ex_empty),
        "is_draft": float("draft" in item["sources"]),
        "is_hint": float("hint" in item["sources"]),
        "draft_only": float(item["sources"] == {"draft"}),
        "votes": item["votes"] / 4.0,
        "hint_rank0": float(item["hint_rank"] == 0),
        "mut": float("mut" in item["tags"]),
        "mut2": float("mut2" in item["tags"]),
        "mut3": float("mut3" in item["tags"]),
        "aligned_ok": float(item.get("aligned_ok", False)),
        "distinct": float(st["distinct"]),
        "qd": float(qd),
        "distinct_qd": float(st["distinct"] and qd),
        "distinct_noqd": float(st["distinct"] and not qd),
        "joins": min(st["joins"], 4) / 4.0,
        "subq": min(st["subq"], 3) / 3.0,
        "conds": min(st["conds"], 4) / 4.0,
        "group": float(st["group"]), "order": float(st["order"]),
        "limit": float(st["limit"]), "setop": float(st["setop"]),
        "left": float(st["left"]), "having": float(st["having"]),
        "count_distinct": float(st["count_distinct"]), "notin": float(st["notin"]),
        "ordered": float(task["ordered"]),
        "order_noordered": float(st["order"] and not task["ordered"] and not st["limit"]),
        "noorder_ordered": float(task["ordered"] and not st["order"]),
        "len": min(st["len"], 800) / 800.0,
        "ex_empty": float(ex_empty),
        "q_least": float(bool(re.search(r"\b(least|fewest|lowest|smallest|minimum|youngest|shortest|earliest|cheapest)\b", question, re.I))),
        "flip_least": float("order_flip" in item["tags"] and bool(re.search(r"\b(least|fewest|lowest|smallest|minimum|youngest|shortest|earliest|cheapest)\b", question, re.I))),
        "q_both": float(bool(re.search(r"\bboth\b", question, re.I))),
        "intersect_both": float("intersect" in item["tags"]
                                and bool(re.search(r"\bboth\b", question, re.I))),
    }
    f["dangling"] = min(st["dangling"], 2) / 2.0
    f["group_key"] = float(st["group"] and st["group_key"])
    f["group_nonkey"] = float(st["group"] and not st["group_key"])
    probs = task.get("qprobs") or {}
    if probs:
        props = gold_props(st, item["sql"])
        total = 0.0
        for prop, p in probs.items():
            p = min(max(p, 0.02), 0.98)
            ll = math.log(p) if props.get(prop) else math.log(1 - p)
            f["q_" + prop] = ll
            total += ll
        f["q_ll"] = total / max(len(probs), 1)
    for tag in TAGS:
        f["tag_" + tag] = float(tag in item["tags"])
    # agreement with other executed candidates (same result on the public database)
    key = item.get("key")
    others = [o for o in items if o is not item and o.get("match") is not None]
    if key is not None and others:
        same = [o for o in others if o.get("key") == key]
        f["agree"] = len(same) / len(others)
        f["agree_votes"] = max([o["votes"] for o in same] + [0]) / 4.0
    else:
        f["agree"] = 0.0
        f["agree_votes"] = 0.0
    return f


def score(features, weights):
    return sum(weights.get(name, 0.0) * value for name, value in features.items())
