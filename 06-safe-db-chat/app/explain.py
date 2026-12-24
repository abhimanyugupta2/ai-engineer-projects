"""Say in plain words what each part of a query does, so a visitor can check the AI's work.

It only reads the text: nothing runs, and it decides nothing about safety. That is guard.py's job.
"""
import sqlglot
from sqlglot import exp

COMPARE = {exp.EQ: "is", exp.NEQ: "is not", exp.GT: "is more than", exp.GTE: "is at least", exp.LT: "is less than",
           exp.LTE: "is at most", exp.Like: "looks like", exp.ILike: "looks like", exp.And: "and", exp.Or: "or",
           exp.Add: "plus", exp.Sub: "minus", exp.Mul: "times", exp.Div: "divided by"}
NAMES = {"joined_on": "joining date", "applied_on": "application date", "due_on": "due date", "customer_id": "customer number",
         "loan_id": "loan number"}
SUMMARY = {exp.Sum: "the total of", exp.Avg: "the average of", exp.Min: "the lowest", exp.Max: "the highest"}


def say(node: exp.Expression) -> str:
    """One piece of SQL in words. Pieces without words here stay as SQL, so nothing is ever left out."""
    if type(node) in COMPARE:
        return f"{say(node.left)} {COMPARE[type(node)]} {say(node.right)}"
    if type(node) in SUMMARY:
        return f"{SUMMARY[type(node)]} {say(node.this)}"
    match node:
        case exp.Star():
            return "every column"
        case exp.Column():
            return "every column" if isinstance(node.this, exp.Star) else NAMES.get(node.name.lower(), node.name.replace("_", " "))
        case exp.Literal():
            return node.name
        case exp.Paren() if isinstance(node.this, exp.Connector):     # "a and (b or c)" means something else without them
            return f"({say(node.this)})"
        case exp.Alias() | exp.Paren() | exp.Cast() | exp.Round() | exp.Ordered():
            return say(node.this) + (", rounded" if isinstance(node, exp.Round) else "")
        case exp.Filter():
            return f"{say(node.this)} (only where {say(node.expression.this)})"
        case exp.Count(this=exp.Distinct() as different):
            return "how many different " + ", ".join(map(say, different.expressions))
        case exp.Count():
            return "the number of rows"
        case exp.Extract() | exp.TimestampTrunc() | exp.DateTrunc():
            unit, date = (node.this, node.expression) if isinstance(node, exp.Extract) else (node.args.get("unit"), node.this)
            return f"the {unit.name.lower()} of {say(date)}"
        case exp.In() if node.expressions:
            return f"{say(node.this)} is one of " + ", ".join(map(say, node.expressions))
        case exp.Between():
            return f"{say(node.this)} is from {say(node.args['low'])} to {say(node.args['high'])}"
    return node.sql(dialect="postgres")


def table(node: exp.Expression) -> str:
    return node.name if isinstance(node, exp.Table) else "a smaller query"


def clauses(tree: exp.Expression) -> list[tuple[str, str]]:
    """(the SQL, what it does) for each part, in the order they are written."""
    if isinstance(tree, exp.SetOperation):
        return [*clauses(tree.left), (tree.key.upper(), "Then combine that with a second list:"), *clauses(tree.right)]
    pg, out = lambda n: n.sql(dialect="postgres").strip(), []
    for block in (tree.args.get("with_") or tree.args.get("with") or exp.With()).expressions:
        out.append((f"WITH {pg(block)}", f"First make a helper list called {block.alias}."))
    unique = "DISTINCT " if tree.args.get("distinct") else ""
    out.append((f"SELECT {unique}{', '.join(map(pg, tree.expressions))}",
                f"Show {', and '.join(map(say, tree.expressions))}{', without repeats' if unique else ''}."))
    if start := tree.args.get("from_") or tree.args.get("from"):
        out.append((pg(start), f"Look in {table(start.this)}."))
    for join in tree.args.get("joins") or ():
        on = join.args.get("on")
        how = f"matching {say(on.left)} with {say(on.right)}" if isinstance(on, exp.EQ) else f"where {say(on)}" if on else "every row with every row"
        out.append((pg(join), f"Connect it with {table(join.this)}, {how}."))
    if where := tree.args.get("where"):
        out.append((pg(where), f"Keep only rows where {say(where.this)}."))
    if group := tree.args.get("group"):
        # "GROUP BY 1" means the first thing in the SELECT list
        by = [tree.expressions[int(g.name) - 1] if isinstance(g, exp.Literal) and g.name.isdigit()
              and 0 < int(g.name) <= len(tree.expressions) else g for g in group.expressions]
        out.append((pg(group), f"One result for each {' and '.join(say(b).removeprefix('the ') for b in by)}."))
    if having := tree.args.get("having"):
        out.append((pg(having), f"Keep only results where {say(having.this)}."))
    if order := tree.args.get("order"):
        out.append((pg(order), "Sort by " + ", then ".join(
            (f"result column {o.name}" if isinstance(o.this, exp.Literal) else say(o)) + (", highest first" if o.args.get("desc") else "")
            for o in order.expressions) + "."))
    if limit := tree.args.get("limit"):
        out.append((pg(limit), f"Stop after {say(limit.expression)}."))
    return out


def money(tree: exp.Expression) -> list[int]:
    """Which result columns are amounts in rupees: those made from an amount column, but not counts, shares or tests."""
    names = {"amount"}

    def is_money(node) -> bool:
        if isinstance(node, (exp.Count, exp.Predicate, exp.Case, exp.Window)) or not isinstance(node, exp.Expression):
            return False
        if isinstance(node, exp.Column):
            return node.name.lower() in names
        if isinstance(node, exp.Div):
            return is_money(node.left) and not is_money(node.right)
        return any(is_money(child) for child in node.iter_expressions())
    for _ in range(2):      # a name given in an inner query can be used in an outer one
        names |= {a.alias.lower() for a in tree.find_all(exp.Alias) if is_money(a.this)}
    while isinstance(tree, exp.SetOperation):
        tree = tree.left
    return [] if any(e.is_star for e in tree.expressions) else [i for i, e in enumerate(tree.expressions) if is_money(e)]


def explain(sql: str) -> dict:
    """For a query that already passed the checker."""
    try:
        tree = sqlglot.parse_one(sql, dialect="postgres")
        return {"parts": [{"sql": s[:600], "says": w[:400]} for s, w in clauses(tree)][:20], "money": money(tree)}
    except Exception:       # an extra, so a query it can't describe must never cost the visitor the answer
        return {"parts": [], "money": []}
