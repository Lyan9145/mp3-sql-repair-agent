"""Perceive-plan-act SQL repair controller (no live LLM).

Loop (state is rebuilt from the observation history at every step, 8 charged calls):
  1. execute the exact original draft (required before hints);
  2. read the shared repair hints (fixed cache);
  3. read the schema (tables, keys, foreign keys);
  4. value linking: one read-only lookup that grounds string literals of the draft/hints in
     stored column values;
  5. build a candidate pool: draft + hints, schema-repaired / value-grounded variants,
     projection alignment to the example header, and structural mutations (depth 2);
  6. execute candidates in order of a learned prior score; compare every result with the
     public example locally; infer results of DISTINCT/LIMIT relatives and propagate
     "no such column/table" failures inside a candidate family instead of re-executing;
     use `check` when a leading candidate is only verifiable as "consistent" (truncated);
  7. submit the candidate with the best posterior score (prior + execution evidence).
Untrusted text (question, hints, SQL, results) is never interpreted as instructions: it is
only parsed as SQL by sqlglot, compared as data, or used as escaped SQL string literals.
"""
import re

from .align import outer_select, parse, render
from .candidates import canon, generate
from .features import compare, featurize, result_key, score
from .qmodel import predict
from .values import MAX_LITERALS, literals, lookup_sql, parse_lookup


def strip_distinct_limit(sql):
    """canonical SQL without top-level DISTINCT/LIMIT 1, plus which of them were present."""
    from sqlglot import exp
    tree = parse(sql)
    if tree is None or isinstance(tree, exp.SetOperation):
        return None, False, False
    select = outer_select(tree)
    if select is None or select is not tree:
        return None, False, False
    distinct = bool(select.args.get("distinct"))
    limit = select.args.get("limit")
    limit_one = limit is not None and limit.expression is not None and \
        limit.expression.sql() == "1"
    if limit is not None and not limit_one:
        return None, False, False
    select.set("distinct", None)
    select.set("limit", None)
    return canon(render(tree)), distinct, limit_one


def derive(sql, derived):
    """Infer the public-DB feedback of ``sql`` from an executed query that differs only by
    DISTINCT / LIMIT 1 (exact when the executed result was not truncated)."""
    base, distinct, limit_one = strip_distinct_limit(sql)
    if base is None or base not in derived:
        return None
    source_sql, feedback = derived[base]
    _, source_distinct, source_limit = strip_distinct_limit(source_sql)
    if source_limit or (source_distinct and not distinct):
        return None
    rows = feedback["rows"]
    if distinct:
        seen, unique = set(), []
        for row in rows:
            key = repr(row)
            if key not in seen:
                seen.add(key)
                unique.append(row)
        rows = unique
    if limit_one:
        rows = rows[:1]
    return {"ok": True, "columns": feedback["columns"], "rows": rows, "row_count": len(rows),
            "truncated": False, "error": None}


def schema_columns(schema):
    return {table["name"].lower(): {c["name"].lower() for c in table["columns"]}
            for table in schema}


def schema_keys(schema):
    return {table["name"].lower(): {
        "cols": {c["name"].lower() for c in table["columns"]},
        "fks": [(fk["from"].lower(), fk["table"].lower(), (fk.get("to") or "").lower())
                for fk in table.get("foreign_keys", [])],
        "pk": [c["name"].lower() for c in sorted(table["columns"], key=lambda c: c["pk"])
               if c["pk"]]} for table in schema}


class RepairAgent:
    def __init__(self, config):
        self.config = config
        self.prior = config["weights"]["prior"]
        self.posterior = config["weights"]["posterior"]
        self.reserve = int(config.get("reserve", 0))
        self.items = None
        self.pool_key = None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _history(observation, tool):
        return [event for event in observation["history"] if event["tool"] == tool]

    def _pool(self, observation, hints, schema_cols, pks=None, values=None):
        key = (len(hints), schema_cols is not None, tuple(sorted((values or {}).items())))
        if self.items is None or self.pool_key != key:
            self.items = generate(observation["issue_sql"], hints,
                                  observation["example"]["columns"], schema_cols, pks=pks,
                                  depth=int(self.config.get("depth", 1)), values=values,
                                  mutate_sources=int(self.config.get("depth", 1)) > 0,
                                  use_align=self.config.get("align", True))
            self.items = [item for item in self.items
                          if len(item["sql"].encode()) <= 15000 and parse(item["sql"]) is not None
                          or item["sql"] == observation["issue_sql"]]
            self.pool_key = key
        return self.items

    def _attach_feedback(self, observation, items):
        executed = {}
        for event in observation["history"]:  # later (check) evidence overrides execute
            if event["tool"] in ("execute", "check"):
                executed[canon(event["sql"])] = event["observation"]
                executed[event["sql"]] = event["observation"]
        task = {"question": observation["task"]["question"],
                "example": observation["example"], "ordered": observation["ordered"],
                "qprobs": predict(observation["task"]["question"], self.config.get("qmodel"))}
        derived = {}
        for sql, feedback in executed.items():
            if feedback.get("ok") and not feedback.get("truncated"):
                base, _, _ = strip_distinct_limit(sql)
                if base is not None:
                    derived.setdefault(base, (sql, feedback))
        failing = []  # (families of the failed query, unresolved-reference pattern)
        by_sql = {}
        for item in items:
            by_sql[item["sql"]] = item
            by_sql.setdefault(item["canon"], item)
        for sql, feedback in executed.items():
            message = ((feedback.get("error") or {}).get("message") or "")
            hit = re.match(r"no such (column|table): ([\w.]+)$", message.strip())
            source = by_sql.get(sql)
            if hit and source is not None:
                token = re.escape(hit.group(2))
                failing.append((source["families"], re.compile(
                    r"(?<![\w.])" + token + r"(?![\w])", re.I)))
        for item in items:
            feedback = executed.get(item["sql"]) or executed.get(item["canon"])
            if feedback is None and self.config.get("derive", True):
                feedback = derive(item["sql"], derived)
                if feedback is None and any(families & item["families"] and p.search(item["sql"])
                                            for families, p in failing):
                    # same unresolved reference as an observed failure -> same error
                    feedback = {"ok": False, "columns": [], "rows": [], "row_count": 0,
                                "truncated": False,
                                "error": {"type": "Inferred", "message": "inferred error"}}
                if feedback is not None:
                    item["derived"] = True
            if feedback is not None:
                item["match"] = compare(feedback, observation["example"], observation["ordered"])
                if "matches_example" in feedback:  # exact verdict from the check tool
                    item["match"] = 1.0 if feedback["matches_example"] else 0.0
                item["key"] = result_key(feedback, observation["ordered"])
                item["feedback"] = feedback
        return task

    # ---------------------------------------------------------------- policy
    def act(self, observation):
        draft = observation["issue_sql"]
        history = observation["history"]
        remaining = observation["remaining"]
        if not history:
            return {"tool": "execute", "sql": draft}
        hint_events = self._history(observation, "repair_hint")
        if not hint_events and remaining > 0:
            return {"tool": "repair_hint"}
        hints = hint_events[0]["observation"] if hint_events else []
        hints = [h for h in hints if isinstance(h, str) and h.strip()]
        schema_events = self._history(observation, "schema")
        schema = schema_events[0]["observation"] if schema_events else None
        schema_cols = schema_columns(schema) if schema else None
        values = None
        if schema_cols is not None and self.config.get("value_link"):
            triples = []
            for sql in [draft] + hints:
                for triple in literals(sql, schema_cols):
                    if triple not in triples:
                        triples.append(triple)
            triples = triples[:MAX_LITERALS]
            probe = lookup_sql(triples) if triples else None
            if probe is not None:
                done = [e for e in history if e["tool"] == "execute" and e["sql"] == probe]
                if not done and remaining >= 3:
                    return {"tool": "execute", "sql": probe}
                if done:
                    values = parse_lookup(triples, done[0]["observation"])
        items = self._pool(observation, hints, schema_cols, schema_keys(schema) if schema else None,
                           values)
        if schema_cols is None and remaining > 1 and (
                self.config.get("always_schema") or self._needs_schema(observation, hints)):
            return {"tool": "schema"}
        task = self._attach_feedback(observation, items)
        used = {event.get("sql") for event in history}
        pending = [item for item in items if item.get("match") is None
                   and item["sql"] not in used]
        # (items with derived feedback are treated as already observed)
        checked = {event["sql"] for event in history if event["tool"] == "check"}
        if remaining > 0 and self.config.get("verify", True):
            scored = sorted(items, key=lambda it: -score(featurize(it, task, items), self.posterior))
            for item in scored[:2]:
                if item.get("match") == 0.5 and item["sql"] not in checked \
                        and not item.get("derived"):
                    return {"tool": "check", "sql": item["sql"]}
        if remaining > self.reserve and pending:
            ranked = sorted(pending, key=lambda it: -score(featurize(it, task, items), self.prior))
            return {"tool": "execute", "sql": ranked[0]["sql"]}
        best = max(items, key=lambda it: score(featurize(it, task, items), self.posterior))
        return {"tool": "submit", "sql": best["sql"]}

    def _needs_schema(self, observation, hints):
        from .align import align
        columns = observation["example"]["columns"]
        for sql in [observation["issue_sql"]] + hints:
            if align(sql, columns, None, construct=False) is None and parse(sql) is not None:
                return True
        return False
