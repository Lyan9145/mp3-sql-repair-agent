"""Projection alignment: rewrite a candidate's outer SELECT list so that it matches the
column layout announced by the public example (names, order, multiplicity).

The public example's column names are part of the task observation; the fingerprint
compares cells positionally, so a query with the right rows but the wrong column order or
an extra helper column (e.g. ``COUNT(*) AS cnt`` used only for ordering) is wrong.
"""
import re

import sqlglot
from sqlglot import exp

_PARSE_CACHE = {}


def parse(sql):
    if sql in _PARSE_CACHE:
        tree = _PARSE_CACHE[sql]
        return tree.copy() if tree is not None else None
    try:
        trees = sqlglot.parse(sql, read="sqlite")
        tree = trees[0] if len(trees) == 1 and isinstance(
            trees[0], (exp.Select, exp.SetOperation)) else None
    except Exception:  # noqa: BLE001 - any parser failure means "not alignable"
        tree = None
    if len(_PARSE_CACHE) < 50000:
        _PARSE_CACHE[sql] = tree
    return tree.copy() if tree is not None else None


def render(tree):
    return tree.sql(dialect="sqlite")


def _strip_qualifiers(node):
    node = node.copy()
    for column in node.find_all(exp.Column):
        column.set("table", None)
        column.set("db", None)
    return node


def norm_expr(node):
    """Canonical text of an expression without table qualifiers/aliases/case/space."""
    if isinstance(node, exp.Alias):
        node = node.this
    text = _strip_qualifiers(node).sql(dialect="sqlite").lower()
    text = text.replace('"', "").replace("`", "")
    return re.sub(r"\s+", "", text)


def norm_name(text):
    """Canonical text of an example column header."""
    try:
        node = sqlglot.parse_one(text, read="sqlite")
        return norm_expr(node)
    except Exception:  # noqa: BLE001
        return re.sub(r"\s+", "", text.lower().replace('"', ""))


def _bare(node):
    return node.this if isinstance(node, exp.Alias) else node


def _output_name(node):
    if isinstance(node, exp.Alias):
        return node.alias.lower()
    if isinstance(node, exp.Column):
        return node.name.lower()
    return None


def outer_select(tree):
    """Left-most SELECT that defines the output column names."""
    node = tree
    while isinstance(node, exp.SetOperation):
        node = node.this
    while isinstance(node, exp.Subquery):
        node = node.this
    return node if isinstance(node, exp.Select) else None


def table_bindings(select, schema_cols):
    """alias(lower) -> table(lower) for tables in the FROM/JOIN of ``select``."""
    bindings = {}
    for table in select.find_all(exp.Table):
        # only tables of this select level (not nested subqueries)
        parent = table.parent_select
        if parent is not select:
            continue
        name = table.name.lower()
        alias = (table.alias or table.name).lower()
        if name in schema_cols:
            bindings[alias] = name
    return bindings


def qualify_like(node, select, schema_cols):
    """Re-qualify columns in an expression built from an example header using the
    table aliases visible in ``select`` (gold headers may carry T1/T2 aliases)."""
    node = _strip_qualifiers(node)
    bindings = table_bindings(select, schema_cols)
    for column in node.find_all(exp.Column):
        name = column.name.lower()
        owners = [alias for alias, table in bindings.items() if name in schema_cols[table]]
        if len(owners) >= 1:
            column.set("table", exp.to_identifier(owners[0]))
        elif not bindings:
            return None
    return node


def align(sql, columns, schema_cols=None, construct=True):
    """Return a rewritten SQL string whose outer projection follows ``columns``, the
    original string if it already does, or None if alignment is impossible."""
    tree = parse(sql)
    if tree is None or not columns:
        return None
    select = outer_select(tree)
    if select is None:
        return None
    exprs = list(select.expressions)
    if any(isinstance(_bare(e), exp.Star) or (isinstance(_bare(e), exp.Column)
                                              and isinstance(_bare(e).this, exp.Star))
           for e in exprs):
        return None
    is_set = isinstance(tree, exp.SetOperation)
    keys = [norm_expr(e) for e in exprs]
    names = [_output_name(e) for e in exprs]
    targets = [norm_name(c) for c in columns]
    plain_targets = [c.lower() for c in columns]
    if len(exprs) == len(columns) and all(k == t or n == p for k, t, n, p in
                                          zip(keys, targets, names, plain_targets)):
        return sql
    chosen = []
    taken = set()

    def first(predicate):
        # prefer an expression not yet used (repeated headers such as balance, balance)
        hits = [i for i in range(len(exprs)) if predicate(i)]
        fresh = [i for i in hits if i not in taken]
        return (fresh or hits or [None])[0]

    for target, plain, header in zip(targets, plain_targets, columns):
        index = first(lambda i: keys[i] == target)  # exact expression
        if index is None:  # output/alias name (a real schema column wins over an alias)
            index = first(lambda i: names[i] is not None and names[i] == plain and not (
                isinstance(exprs[i], exp.Alias) and schema_cols is not None
                and not isinstance(exprs[i].this, exp.Column)
                and any(plain in cols for cols in schema_cols.values())))
        if index is None:  # loose aggregate match: count(*) ~ count(x)
            index = first(lambda i: target.startswith("count(") and keys[i].startswith("count(")
                          and "distinct" not in target and "distinct" not in keys[i])
        if index is not None:
            taken.add(index)
            chosen.append(exprs[index].copy())
            continue
        if not construct or schema_cols is None or is_set:
            return None
        try:
            built = sqlglot.parse_one(header, read="sqlite")
        except Exception:  # noqa: BLE001
            return None
        built = qualify_like(built, select, schema_cols)
        if built is None:
            return None
        chosen.append(built)
    if is_set:
        if len(exprs) != len(columns):
            return None
        order = []
        for node in chosen:
            for i, e in enumerate(exprs):
                if e is node or (norm_expr(e) == norm_expr(node) and i not in order):
                    order.append(i)
                    break
        if len(order) != len(columns):
            return None
        # permute every branch in the same way
        def permute(sel):
            if isinstance(sel, exp.Select) and len(sel.expressions) == len(order):
                sel.set("expressions", [sel.expressions[i].copy() for i in order])
                return True
            return False
        ok = True
        stack = [tree]
        while stack:
            node = stack.pop()
            if isinstance(node, exp.SetOperation):
                stack.extend([node.this, node.expression])
            elif isinstance(node, exp.Subquery):
                stack.append(node.this)
            else:
                ok = ok and permute(node)
        return render(tree) if ok else None
    # drop aliases of removed expressions by inlining them where referenced
    kept_aliases = {e.alias.lower() for e in chosen if isinstance(e, exp.Alias)}
    removed = {e.alias.lower(): e.this for e in exprs
               if isinstance(e, exp.Alias) and e.alias.lower() not in kept_aliases}
    if removed:
        for clause in ("order", "having", "group"):
            part = select.args.get(clause)
            if part is None:
                continue
            def replace(node):
                if (isinstance(node, exp.Column) and not node.table
                        and node.name.lower() in removed):
                    return removed[node.name.lower()].copy()
                return node
            select.set(clause, part.transform(replace))
    select.set("expressions", chosen)
    return render(tree)
