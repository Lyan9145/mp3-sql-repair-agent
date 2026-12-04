"""Value linking: ground string literals in database values with ONE read-only query.

For each literal compared with a column (``col = 'x'``, ``col LIKE 'x'``, ``col IN (...)``),
the lookup returns the closest stored value of that column (exact > case-insensitive >
prefix/containment, shortest first). Candidates are then rewritten with the grounded value.
The lookup query is built only from schema identifiers and escaped literals.
"""
from sqlglot import exp

from .align import parse, render

MAX_LITERALS = 6


def _bindings(select, schema_cols):
    out = {}
    node = select
    while node is not None:
        if isinstance(node, exp.Select):
            for table in node.find_all(exp.Table):
                if table.parent_select is node and table.name.lower() in schema_cols:
                    out.setdefault((table.alias or table.name).lower(), table.name)
        node = node.parent
    return out


def _pairs(tree):
    for node in tree.find_all(exp.EQ, exp.Like, exp.NEQ, exp.In):
        if isinstance(node, exp.In):
            if isinstance(node.this, exp.Column):
                for value in node.expressions:
                    if isinstance(value, exp.Literal) and value.is_string:
                        yield node.this, value
            continue
        left, right = node.this, node.expression
        if isinstance(left, exp.Literal):
            left, right = right, left
        if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
            yield left, right


def literals(sql, schema_cols):
    """[(table, column, literal)] for string literals compared with resolvable columns."""
    tree = parse(sql)
    if tree is None:
        return []
    found = []
    for column, literal in _pairs(tree):
        select = column.parent_select
        if select is None:
            continue
        bindings = _bindings(select, schema_cols)
        name = column.name.lower()
        if column.table:
            table = bindings.get(column.table.lower())
            tables = [table] if table and name in schema_cols[table.lower()] else []
        else:
            tables = [t for t in bindings.values() if name in schema_cols[t.lower()]]
        if len(tables) != 1 or "%" in literal.this or "_" in literal.this:
            continue
        real = [c for c in schema_cols[tables[0].lower()] if c == name]
        found.append((tables[0], real[0] if real else name, literal.this))
    return found


def _quote(text):
    return "'" + text.replace("'", "''") + "'"


def _ident(text):
    return '"' + text.replace('"', '""') + '"'


def lookup_sql(triples):
    parts = []
    for k, (table, column, literal) in enumerate(triples[:MAX_LITERALS]):
        lit = _quote(literal)
        stem = _quote(literal.strip().lower()[:5])
        col = _ident(column)
        parts.append(
            f"SELECT * FROM (SELECT {k} AS k, {col} AS v FROM {_ident(table)} "
            f"WHERE typeof({col}) = 'text' AND ({col} = {lit} OR lower({col}) = lower({lit}) "
            f"OR lower({col}) LIKE '%' || {stem} || '%' "
            f"OR lower({lit}) LIKE '%' || lower(trim({col})) || '%') "
            f"GROUP BY {col} ORDER BY ({col} = {lit}) DESC, (lower({col}) = lower({lit})) DESC, "
            f"length({col}) LIMIT 1)")
    return " UNION ALL ".join(parts) if parts else None


def parse_lookup(triples, feedback):
    """{(column_lower, literal): grounded value} for literals whose stored value differs."""
    mapping = {}
    if not feedback or not feedback.get("ok"):
        return mapping
    for row in feedback.get("rows", []):
        if len(row) != 2 or not isinstance(row[1], str):
            continue
        k, value = row
        if isinstance(k, int) and 0 <= k < len(triples):
            table, column, literal = triples[k]
            if value != literal and len(value.strip()) > 0:
                mapping[(column.lower(), literal)] = value
    return mapping


def substitute(sql, mapping):
    if not mapping:
        return None
    tree = parse(sql)
    if tree is None:
        return None
    changed = False
    for column, literal in list(_pairs(tree)):
        value = mapping.get((column.name.lower(), literal.this))
        if value is not None:
            literal.replace(exp.Literal.string(value))
            changed = True
    return render(tree) if changed else None
