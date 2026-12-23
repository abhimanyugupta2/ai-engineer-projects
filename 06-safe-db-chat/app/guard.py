"""Lock 1: read the SQL like a compiler would, and only let known-safe pieces through.

It allows a short list and refuses everything else, because a list of "bad words" always misses some.
What runs afterwards is the SQL rebuilt from the parsed tree, never the original text, so comments and
odd spacing cannot hide anything.
"""
import sqlglot
from sqlglot import exp

TABLES = {"customers": ["id", "name", "city", "joined_on"],
          "loans": ["id", "customer_id", "product", "amount", "status", "applied_on"],
          "payments": ["id", "loan_id", "amount", "due_on", "status"]}
MAX_ROWS = 200
FUNCTIONS = {   # names as sqlglot knows them
    "COUNT", "SUM", "AVG", "MIN", "MAX", "ROUND", "ABS", "CEIL", "FLOOR", "COALESCE", "NULLIF", "GREATEST", "LEAST",
    "LOWER", "UPPER", "LENGTH", "TRIM", "SUBSTRING", "CONCAT", "CAST", "CASE", "IF", "AND", "OR", "XOR", "EXTRACT",
    "DATE_TRUNC", "TIMESTAMP_TRUNC", "CURRENT_DATE", "ROW_NUMBER", "RANK", "DENSE_RANK", "LAG", "LEAD",
    "TO_CHAR", "TIME_TO_STR", "EXISTS", "PERCENTILE_CONT", "STDDEV", "MEDIAN", "DATE", "DATE_PART"}
NODES = (   # the only kinds of building block a query may contain
    exp.Select, exp.SetOperation, exp.Subquery, exp.From, exp.Join, exp.Where, exp.Group, exp.Having, exp.Order,
    exp.Ordered, exp.Limit, exp.Offset, exp.Distinct, exp.With, exp.CTE, exp.Table, exp.TableAlias, exp.Alias, exp.Column,
    exp.Identifier, exp.Star, exp.Literal, exp.Boolean, exp.Null, exp.Paren, exp.Tuple, exp.Binary, exp.Unary, exp.Between,
    exp.In, exp.Case, exp.If, exp.Cast, exp.DataType, exp.DataTypeParam, exp.Interval, exp.Var, exp.Window, exp.WindowSpec,
    exp.Filter, exp.WithinGroup, exp.Func)
TYPES = {"INT", "BIGINT", "SMALLINT", "DECIMAL", "FLOAT", "DOUBLE", "TEXT", "VARCHAR", "DATE", "TIMESTAMP", "TIMESTAMPTZ", "BOOLEAN", "INTERVAL"}


class Blocked(Exception):
    """The message says why, in words a visitor can understand."""


def is_temporary(table: exp.Table) -> bool:
    """True if the name refers to a WITH block defined before this point.

    Position matters: in "WITH staff_notes AS (SELECT * FROM staff_notes) ..." the inner name is the real table."""
    inside, node = table, table.parent
    while node:
        with_ = node if isinstance(node, exp.With) else node.args.get("with_") or node.args.get("with")
        if with_:
            blocks = with_.expressions
            seen = blocks[:next((i for i, b in enumerate(blocks) if b is inside), len(blocks))]
            if any(b.alias.lower() == table.name.lower() for b in seen):
                return True
            if node is with_:           # inside this WITH: later blocks are not visible, so skip its owner
                inside, node = node.parent, node.parent.parent
                continue
        inside, node = node, node.parent
    return False


def check(text: str) -> str:
    """Return safe SQL to run, or raise Blocked."""
    if len(text) > 4000:
        raise Blocked("The query is too long.")
    try:
        statements = [s for s in sqlglot.parse(text, dialect="postgres") if s]
    except (sqlglot.errors.SqlglotError, RecursionError):
        raise Blocked("That isn't SQL I can read.") from None
    if len(statements) != 1:
        raise Blocked("Only one query at a time is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise Blocked("Only questions that read data (SELECT) are allowed.")
    for node in tree.walk():
        if not isinstance(node, NODES):
            raise Blocked(f"This part of SQL is not allowed: {node.key.upper()}.")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise Blocked("Recursive queries are not allowed.")
        if isinstance(node, exp.Func):
            name = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
            if name.upper() not in FUNCTIONS:
                raise Blocked(f"The function {name.lower()} is not allowed.")
        if isinstance(node, exp.DataType) and getattr(node.this, "name", "") not in TYPES:
            raise Blocked("That data type is not allowed.")
        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier):
                raise Blocked("Only the listed tables can be used.")
            if node.db or node.catalog or (node.name.lower() not in TABLES and not is_temporary(node)):
                raise Blocked(f"There is no table called {node.sql(dialect='postgres')[:60]} here.")
    return f"SELECT * FROM ({tree.sql(dialect='postgres', comments=False)}) AS answer LIMIT {MAX_ROWS}"
