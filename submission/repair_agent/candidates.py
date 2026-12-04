"""Candidate generation: draft + shared hints + structural mutations, each projected
onto the example's column layout."""
import re

from sqlglot import exp

from .align import align, outer_select, parse, render
from .values import substitute
from .schema_fix import add_group_by, add_limit_one, drop_dangling_from, resolve_columns


def canon(sql):
    tree = parse(sql)
    text = render(tree) if tree is not None else sql
    return re.sub(r"\s+", " ", text.strip().rstrip(";")).lower()


def _referenced_tables(node, skip=None):
    names = set()
    for column in node.find_all(exp.Column):
        if skip is not None and _inside(column, skip):
            continue
        if column.table:
            names.add(column.table.lower())
    return names


def _inside(node, container):
    while node is not None:
        if node is container:
            return True
        node = node.parent
    return False


def _conjuncts(node):
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    if isinstance(node, exp.Paren) and isinstance(node.this, exp.And):
        return _conjuncts(node.this)
    return [node]


def _and_all(parts):
    out = parts[0].copy()
    for part in parts[1:]:
        out = exp.and_(out, part.copy())
    return out


def mutate(sql, pks=None):
    """Yield (sql, tag) structural variants of a candidate."""
    tree = parse(sql)
    if tree is None:
        return
    select = outer_select(tree)
    if select is None:
        return
    is_set = isinstance(tree, exp.SetOperation)
    # 1. DISTINCT toggle on the defining SELECT (not for set operations)
    if not is_set:
        t = parse(sql)
        s = outer_select(t)
        if s.args.get("distinct"):
            s.set("distinct", None)
            yield render(t), "distinct_remove"
        elif not s.args.get("group") and not any(
                isinstance(e.unalias(), exp.AggFunc) for e in s.expressions):
            s.set("distinct", exp.Distinct())
            yield render(t), "distinct_add"
    # 2. drop single WHERE conjuncts (LLM drafts often add spurious filters)
    where = select.args.get("where")
    if where is not None and not is_set:
        parts = _conjuncts(where.this)
        if len(parts) >= 2:
            for i in range(len(parts)):
                t = parse(sql)
                s = outer_select(t)
                ps = _conjuncts(s.args["where"].this)
                rest = [p for j, p in enumerate(ps) if j != i]
                s.set("where", exp.Where(this=_and_all(rest)))
                yield render(t), "drop_cond"
    # 3. drop a joined table that is only referenced in its own ON clause
    joins = select.args.get("joins") or []
    if joins and not is_set:
        for i, join in enumerate(joins):
            table = join.this
            if not isinstance(table, exp.Table) or join.args.get("side"):
                continue
            alias = (table.alias or table.name).lower()
            t = parse(sql)
            s = outer_select(t)
            target = s.args["joins"][i]
            used = set()
            for node in [s] :
                for column in node.find_all(exp.Column):
                    if _inside(column, target):
                        continue
                    if column.table:
                        used.add(column.table.lower())
            if alias in used:
                continue
            # unqualified columns might belong to the dropped table; be conservative
            if any(not c.table for c in s.find_all(exp.Column) if not _inside(c, target)) \
                    and len(joins) == 1:
                pass
            target.pop()
            yield render(t), "drop_join"
    # 4. COUNT(x)/COUNT(DISTINCT x) -> COUNT(*) in the projection
    if not is_set:
        t = parse(sql)
        s = outer_select(t)
        changed = False
        for count in s.find_all(exp.Count):
            if count.parent_select is not s:
                continue
            if not isinstance(count.this, exp.Star):
                count.set("this", exp.Star())
                changed = True
        if changed:
            yield render(t), "count_star"
    # 5. WHERE col = (SELECT MAX/MIN(col) FROM t) -> ORDER BY col DESC/ASC LIMIT 1
    if where is not None and not is_set and not select.args.get("limit"):
        parts = _conjuncts(where.this)
        for i, part in enumerate(parts):
            if not isinstance(part, exp.EQ):
                continue
            left, right = part.this, part.expression
            if isinstance(right, exp.Subquery) and isinstance(right.this, exp.Select):
                inner = right.this
                if (len(inner.expressions) == 1 and not inner.args.get("where")
                        and isinstance(inner.expressions[0], (exp.Max, exp.Min))):
                    agg = inner.expressions[0]
                    t = parse(sql)
                    s = outer_select(t)
                    ps = _conjuncts(s.args["where"].this)
                    rest = [p for j, p in enumerate(ps) if j != i]
                    if rest:
                        s.set("where", exp.Where(this=_and_all(rest)))
                    else:
                        s.set("where", None)
                    s.set("order", exp.Order(expressions=[exp.Ordered(
                        this=left.copy(), desc=isinstance(agg, exp.Max))]))
                    s.set("limit", exp.Limit(expression=exp.Literal.number(1)))
                    yield render(t), "superlative"

    # 6. case-insensitive string equality (draft literals often mis-cased: 'Male' vs 'male')
    t = parse(sql)
    changed = False
    for eq in list(t.find_all(exp.EQ)):
        left, right = eq.this, eq.expression
        if isinstance(left, exp.Literal) and left.is_string:
            left, right = right, left
        if (isinstance(right, exp.Literal) and right.is_string and isinstance(left, exp.Column)
                and not re.search(r"[%_]", right.this)):
            eq.replace(exp.Like(this=left.copy(), expression=right.copy()))
            changed = True
    if changed:
        yield render(t), "nocase"
    # 7. GROUP BY a descriptive column -> GROUP BY the owning table's primary key
    group = select.args.get("group")
    if pks and group is not None and not is_set and len(group.expressions) == 1:
        column = group.expressions[0]
        if isinstance(column, exp.Column):
            bindings = {}
            for table in select.find_all(exp.Table):
                if table.parent_select is select:
                    bindings[(table.alias or table.name).lower()] = table.name.lower()
            owner = column.table.lower() if column.table else None
            if owner is None:
                owners = [a for a, tb in bindings.items()
                          if column.name.lower() in pks.get(tb, {}).get("cols", ())]
                owner = owners[0] if len(owners) == 1 else None
            info = pks.get(bindings.get(owner, ""), {}) if owner else {}
            key = info.get("pk") or []
            if len(key) == 1 and key[0] != column.name.lower():
                t = parse(sql)
                s = outer_select(t)
                s.set("group", exp.Group(expressions=[exp.column(key[0], table=owner)]))
                yield render(t), "group_pk"

    # 8. "both X and Y": col IN (a, b) or two conjuncts on one column -> INTERSECT
    if where is not None and not is_set and not select.args.get("group"):
        parts = _conjuncts(where.this)
        splits = []
        for i, part in enumerate(parts):
            if (isinstance(part, exp.In) and isinstance(part.this, exp.Column)
                    and len(part.expressions) == 2 and not part.args.get("query")):
                rest = [p for j, p in enumerate(parts) if j != i]
                splits.append((rest + [exp.EQ(this=part.this.copy(), expression=part.expressions[0].copy())],
                               rest + [exp.EQ(this=part.this.copy(), expression=part.expressions[1].copy())]))
        by_column = {}
        for i, part in enumerate(parts):
            if isinstance(part, (exp.EQ, exp.GT, exp.LT, exp.GTE, exp.LTE, exp.Like)) and \
                    isinstance(part.this, exp.Column) and not isinstance(part.expression, exp.Column):
                by_column.setdefault(part.this.sql().lower(), []).append(i)
        for indices in by_column.values():
            if len(indices) == 2:
                a, b = indices
                rest = [p for j, p in enumerate(parts) if j not in indices]
                splits.append((rest + [parts[a]], rest + [parts[b]]))
        for left_parts, right_parts in splits[:2]:
            branches = []
            for conds in (left_parts, right_parts):
                t = parse(sql)
                s = outer_select(t)
                s.set("where", exp.Where(this=_and_all(conds)))
                s.set("distinct", None)
                s.set("order", None)
                s.set("limit", None)
                branches.append(s)
            yield render(exp.Intersect(this=branches[0], expression=branches[1],
                                       distinct=True)), "intersect"

    # 9. join condition repair from declared foreign keys
    if pks and not is_set:
        bindings = {}
        for table in select.find_all(exp.Table):
            if table.parent_select is select:
                bindings[(table.alias or table.name).lower()] = table.name.lower()
        for i, join in enumerate(select.args.get("joins") or []):
            on = join.args.get("on")
            if not isinstance(on, exp.EQ) or not isinstance(on.this, exp.Column) \
                    or not isinstance(on.expression, exp.Column):
                continue
            a, b = on.this.table.lower(), on.expression.table.lower()
            if a not in bindings or b not in bindings or a == b:
                continue
            ta, tb = bindings[a], bindings[b]
            current = {(a, on.this.name.lower(), b, on.expression.name.lower()),
                       (b, on.expression.name.lower(), a, on.this.name.lower())}
            edges = []
            for (x, tx), (y, ty) in (((a, ta), (b, tb)), ((b, tb), (a, ta))):
                for src, dst_table, dst in pks.get(tx, {}).get("fks", ()):
                    if dst_table == ty:
                        dst = dst or (pks.get(ty, {}).get("pk") or [None])[0]
                        if dst:
                            edges.append((x, src, y, dst))
            if any(edge in current for edge in edges):
                continue
            for x, src, y, dst in edges[:2]:
                t = parse(sql)
                s = outer_select(t)
                s.args["joins"][i].set("on", exp.EQ(this=exp.column(src, table=x),
                                                    expression=exp.column(dst, table=y)))
                yield render(t), "fk_join"
    # 10. flip ordering direction of a top-k query (largest <-> smallest confusions)
    order = select.args.get("order")
    if order is not None and not is_set:
        t = parse(sql)
        s = outer_select(t)
        keys = s.args["order"].expressions if select.args.get("limit") is None \
            else s.args["order"].expressions[:1]
        for key in keys:
            key.set("desc", not key.args.get("desc"))
        yield render(t), "order_flip"
    # 14. JOIN used only as a filter -> semi-join (IN subquery), as Spider golds often do
    joins = select.args.get("joins") or []
    source = select.args.get("from")
    if (not is_set and len(joins) == 1 and source is not None
            and isinstance(source.this, exp.Table) and isinstance(joins[0].this, exp.Table)
            and not joins[0].args.get("side") and isinstance(joins[0].args.get("on"), exp.EQ)):
        a = (source.this.alias or source.this.name).lower()
        b = (joins[0].this.alias or joins[0].this.name).lower()
        on = joins[0].args["on"]
        left, right = on.this, on.expression
        if isinstance(left, exp.Column) and isinstance(right, exp.Column):
            if left.table.lower() == b:
                left, right = right, left
            outside = [c for c in select.find_all(exp.Column)
                       if not _inside(c, joins[0]) and c.parent_select is select]
            where = select.args.get("where")
            in_where = [c for c in outside if where is not None and _inside(c, where)]
            other = [c for c in outside if not (where is not None and _inside(c, where))]
            if (left.table.lower() == a and right.table.lower() == b and a != b
                    and all(c.table.lower() == a for c in other)
                    and not select.args.get("group")):
                t = parse(sql)
                s = outer_select(t)
                join_table = s.args["joins"][0].this.copy()
                s.set("joins", None)
                conds_a, conds_b = [], []
                w = s.args.get("where")
                if w is not None:
                    for part in _conjuncts(w.this):
                        tables = {c.table.lower() for c in part.find_all(exp.Column)}
                        if tables <= {a}:
                            conds_a.append(part)
                        elif tables <= {b}:
                            conds_b.append(part)
                        else:
                            conds_a = None
                            break
                if conds_a is not None:
                    inner = exp.select(right.copy()).from_(join_table)
                    if conds_b:
                        inner = inner.where(_and_all(conds_b))
                    semi = exp.In(this=left.copy(), query=exp.Subquery(this=inner))
                    s.set("where", exp.Where(this=_and_all(conds_a + [semi])))
                    yield render(t), "join_to_in"

    # 12. LEFT JOIN -> JOIN (counts/filters over outer joins differ from Spider-style joins)
    if not is_set and any(j.args.get("side") for j in select.args.get("joins") or []):
        t = parse(sql)
        s = outer_select(t)
        for j in s.args.get("joins") or []:
            if j.args.get("side"):
                j.set("side", None)
        yield render(t), "left_inner"
    # 13. drop a single (possibly spurious) WHERE filter
    if where is not None and not is_set and len(_conjuncts(where.this)) == 1 \
            and not list(where.find_all(exp.Subquery)):
        t = parse(sql)
        outer_select(t).set("where", None)
        yield render(t), "drop_where"

    # 11. aggregate/grouping and superlative completions, dangling FROM table
    for fixer, tag in ((add_group_by, "add_group"), (drop_dangling_from, "drop_from"),
                       (add_limit_one, "add_limit")):
        fixed = fixer(sql)
        if fixed is not None:
            yield fixed, tag


def generate(draft, hints, columns, schema_cols, mutate_sources=True, pks=None, depth=1,
             values=None, use_align=True):
    """Return list of dicts: sql, canon, features about provenance."""
    pool = {}
    hint_canons = [canon(h) for h in hints]

    family = [0]

    def add(sql, source, tags, parent_votes, hint_rank):
        if sql is None:
            return
        key = canon(sql)
        if key in pool:
            item = pool[key]
            item["families"].add(family[0])
            item["sources"].add(source)
            item["tags"].update(tags)
            item["votes"] = max(item["votes"], parent_votes)
            item["hint_rank"] = min(item["hint_rank"], hint_rank)
            return
        pool[key] = {"sql": sql, "canon": key, "sources": {source}, "tags": set(tags),
                     "votes": parent_votes, "hint_rank": hint_rank, "families": {family[0]}}

    bases = [(draft, "draft", 0, 9, [])]
    seen = set()
    for i, (hint, key) in enumerate(zip(hints, hint_canons)):
        if key in seen:
            continue
        seen.add(key)
        bases.append((hint, "hint", hint_canons.count(key), i, []))
    if schema_cols:
        for sql, source, votes, rank, _ in list(bases):
            fixed = resolve_columns(sql, schema_cols)
            if fixed is not None:
                bases.append((fixed, source, votes, rank, ["schema_fix"]))
    if values:
        for sql, source, votes, rank, tags in list(bases):
            grounded = substitute(sql, values)
            if grounded is not None:
                bases.append((grounded, source, votes, rank, tags + ["value_link"]))
    for number, (sql, source, votes, rank, base_tags) in enumerate(bases):
        family[0] = number
        add(sql, source, base_tags, votes, rank)
        aligned = align(sql, columns, schema_cols) if use_align else None
        if aligned is not None and canon(aligned) != canon(sql):
            add(aligned, source, ["aligned"] + base_tags, votes, rank)
        if mutate_sources:
            root = aligned if aligned is not None else sql
            for variant, tag in mutate(root, pks):
                fixed = align(variant, columns, schema_cols) if use_align else None
                first = fixed if fixed is not None else variant
                add(first, source, ["mut", tag] + base_tags, votes, rank)
                if depth >= 2 and tag != "intersect":
                    for variant2, tag2 in mutate(first, pks):
                        if tag2 == tag or {tag, tag2} == {"distinct_add", "distinct_remove"}:
                            continue
                        fixed2 = align(variant2, columns, schema_cols) if use_align else None
                        second = fixed2 if fixed2 is not None else variant2
                        add(second, source, ["mut", "mut2", tag, tag2] + base_tags, votes, rank)
                        if depth >= 3 and tag2 != "intersect":
                            for variant3, tag3 in mutate(second, pks):
                                if tag3 in (tag, tag2) or "distinct" in tag3 and (
                                        "distinct" in tag or "distinct" in tag2):
                                    continue
                                fixed3 = align(variant3, columns, schema_cols) if use_align else None
                                add(fixed3 if fixed3 is not None else variant3, source,
                                    ["mut", "mut2", "mut3", tag, tag2, tag3] + base_tags,
                                    votes, rank)
    items = list(pool.values())
    for item in items:
        item["aligned_ok"] = align(item["sql"], columns, schema_cols, construct=False) == item["sql"]
    return items
