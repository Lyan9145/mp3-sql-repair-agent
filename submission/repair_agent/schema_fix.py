"""Schema-grounded static repairs (perceive: schema + error feedback; act: SQL edit).

* re-resolve column qualifiers that point to unknown tables/aliases or to tables lacking the
  column (e.g. ``Cartoons.Channel`` -> ``Cartoon.Channel``);
* fuzzy-correct column names that exist in no table in scope;
* add a GROUP BY when aggregates are mixed with plain columns ("misuse of aggregate");
* drop a FROM table that is only referenced in the first join condition.
"""
import difflib

from sqlglot import exp

from .align import outer_select, parse, render


def _scope_bindings(select, schema_cols):
    """alias -> table for the select and all enclosing selects (correlation)."""
    bindings = {}
    node = select
    while node is not None:
        if isinstance(node, exp.Select):
            for table in node.find_all(exp.Table):
                if table.parent_select is node and table.name.lower() in schema_cols:
                    bindings.setdefault((table.alias or table.name).lower(), table.name.lower())
        node = node.parent
    return bindings


def _select_aliases(select):
    return {e.alias.lower() for e in select.expressions if isinstance(e, exp.Alias)}


def resolve_columns(sql, schema_cols):
    tree = parse(sql)
    if tree is None or not schema_cols:
        return None
    changed = False
    for column in list(tree.find_all(exp.Column)):
        if isinstance(column.this, exp.Star):
            continue
        select = column.parent_select
        if select is None:
            continue
        bindings = _scope_bindings(select, schema_cols)
        if not bindings:
            continue
        name = column.name.lower()
        qualifier = column.table.lower() if column.table else ""
        owners = [a for a, t in bindings.items() if name in schema_cols[t]]
        if qualifier:
            if qualifier in bindings and name in schema_cols[bindings[qualifier]]:
                continue
            if len(owners) >= 1 and (qualifier not in bindings or owners):
                # prefer the owner whose name is closest to the written qualifier
                best = max(owners, key=lambda a: difflib.SequenceMatcher(
                    None, a, qualifier).ratio())
                column.set("table", exp.to_identifier(best))
                changed = True
                continue
            target = bindings.get(qualifier)
            if target is None:
                close = difflib.get_close_matches(qualifier, list(bindings), n=1, cutoff=0.75)
                target = bindings[close[0]] if close else None
                if close:
                    column.set("table", exp.to_identifier(close[0]))
                    changed = True
            if target is not None and name not in schema_cols[target]:
                close = difflib.get_close_matches(name, sorted(schema_cols[target]), n=1,
                                                  cutoff=0.75)
                if close:
                    column.set("this", exp.to_identifier(close[0]))
                    changed = True
        else:
            if owners or name in _select_aliases(select):
                continue
            pool = sorted({c for t in bindings.values() for c in schema_cols[t]})
            close = difflib.get_close_matches(name, pool, n=1, cutoff=0.75)
            if close:
                column.set("this", exp.to_identifier(close[0]))
                changed = True
    return render(tree) if changed else None


def add_group_by(sql):
    tree = parse(sql)
    if tree is None or isinstance(tree, exp.SetOperation):
        return None
    select = outer_select(tree)
    if select is None or select.args.get("group") is not None:
        return None
    def has_agg(node):
        return any(isinstance(n, exp.AggFunc) for n in node.walk())
    plain = [e.unalias() for e in select.expressions if not has_agg(e)]
    order = select.args.get("order")
    aggregated = any(has_agg(e) for e in select.expressions) or (
        order is not None and has_agg(order))
    if not aggregated or not plain:
        return None
    if any(isinstance(p, exp.Star) for p in plain):
        return None
    select.set("group", exp.Group(expressions=[p.copy() for p in plain]))
    return render(tree)


def drop_dangling_from(sql):
    tree = parse(sql)
    if tree is None or isinstance(tree, exp.SetOperation):
        return None
    select = outer_select(tree)
    if select is None:
        return None
    joins = select.args.get("joins") or []
    source = select.args.get("from")
    if not joins or source is None or not isinstance(source.this, exp.Table):
        return None
    first = joins[0]
    if first.args.get("side") or not isinstance(first.this, exp.Table):
        return None
    alias = (source.this.alias or source.this.name).lower()
    for column in select.find_all(exp.Column):
        inside_first_on = False
        node = column
        while node is not None:
            if node is first:
                inside_first_on = True
                break
            node = node.parent
        if column.table.lower() == alias and not inside_first_on:
            return None
    new_from = first.this.copy()
    select.set("from", exp.From(this=new_from))
    select.set("joins", [j.copy() for j in joins[1:]])
    return render(tree)


def add_limit_one(sql):
    tree = parse(sql)
    if tree is None or isinstance(tree, exp.SetOperation):
        return None
    select = outer_select(tree)
    if select is None or select.args.get("order") is None or select.args.get("limit"):
        return None
    select.set("limit", exp.Limit(expression=exp.Literal.number(1)))
    return render(tree)
