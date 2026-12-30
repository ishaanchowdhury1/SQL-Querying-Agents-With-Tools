"""
SQL Querying Agents With Tools
Core safe SQLite layer and LangGraph agent factory.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, List, TypedDict

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import ConfigDict

MAX_ROWS = 50
MAX_QUERY_CHARS = 2000
MAX_VALUE_BYTES = 100_000
QUERY_TIMEOUT_SECONDS = 3.0
RECURSION_LIMIT = 15
DEFAULT_MODEL = "gpt-4o-mini"

_PROGRESS_CHECK_INTERVAL = 10_000
_MAX_DISTINCT_VALUES = 20

_ALLOWED_AUTHORIZER_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)

_TEXT_TYPE_HINTS = ("CHAR", "TEXT", "CLOB")


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass
class QueryResult:
    """Result and audit record for a single SafeDB.execute() call."""

    sql: str
    ok: bool
    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_count: int
    truncated: bool
    error: str | None
    duration_ms: float


# ---------------------------------------------------------------------------
# Sample Database Creation
# ---------------------------------------------------------------------------

def create_sample_db(path: str | Path) -> Path:
    """Create and populate the sample Users/Orders SQLite database at path."""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            """CREATE TABLE IF NOT EXISTS Users(
                id INTEGER PRIMARY KEY,
                name TEXT,
                email TEXT,
                signup_date DATE
            )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS Orders(
                id INTEGER PRIMARY KEY,
                user_id INTEGER,
                amount REAL,
                status TEXT,
                order_date DATE,
                FOREIGN KEY(user_id) REFERENCES Users(id)
            )"""
        )

        if con.execute("SELECT COUNT(*) FROM Users").fetchone()[0] == 0:
            con.executemany(
                "INSERT INTO Users VALUES (?,?,?,?)",
                [
                    (1, "Jack", "jack@example.com", "2024-05-01"),
                    (2, "Jark", "jark@example.com", "2024-05-05"),
                    (3, "Alice", "alice@example.com", "2024-04-10"),
                    (4, "Bob", "bob@example.com", "2024-03-22"),
                    (5, "Carol", "carol@example.com", "2024-06-01"),
                ],
            )

        if con.execute("SELECT COUNT(*) FROM Orders").fetchone()[0] == 0:
            con.executemany(
                "INSERT INTO Orders VALUES (?,?,?,?,?)",
                [
                    (1, 1, 25000.0, "Pending", "2024-06-02"),
                    (2, 2, 35000.0, "On the way", "2024-07-02"),
                    (3, 1, 12000.0, "Completed", "2024-07-15"),
                    (4, 3, 8000.0, "Completed", "2024-07-20"),
                ],
            )

        con.commit()
    finally:
        con.close()
    return db_path


# ---------------------------------------------------------------------------
# Safe Read-Only Database Wrapper
# ---------------------------------------------------------------------------

def _readable_error(exc: Exception, timeout_seconds: float) -> str:
    msg = str(exc)
    low = msg.lower()
    if isinstance(exc, sqlite3.OperationalError) and "interrupted" in low:
        return (
            f"Error: query exceeded the {timeout_seconds:g}s time limit. "
            "Simplify the query or add a LIMIT."
        )
    if isinstance(exc, sqlite3.ProgrammingError) and "one statement" in low:
        return "Error: only a single SQL statement is allowed per call."
    if isinstance(exc, sqlite3.DatabaseError) and (
        "not authorized" in low or "prohibited" in low
    ):
        return (
            "Error: query blocked by read-only policy "
            "(only SELECT queries on user tables are allowed)."
        )
    if isinstance(exc, sqlite3.DataError) or "string or blob too big" in low:
        return "Error: result value exceeds the maximum allowed size."
    if isinstance(exc, sqlite3.OperationalError) and "readonly" in low:
        return "Error: database is read-only."
    return f"Error: {msg}"


class SafeDB:
    """Read-only SQLite wrapper enforcing safety inside SQLite itself."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        timeout_seconds: float = QUERY_TIMEOUT_SECONDS,
        max_rows: int = MAX_ROWS,
        max_query_chars: int = MAX_QUERY_CHARS,
        max_value_bytes: int = MAX_VALUE_BYTES,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows
        self.max_query_chars = max_query_chars
        self.max_value_bytes = max_value_bytes
        self.log: list[QueryResult] = []

        uri = f"{self.db_path.as_uri()}?mode=ro"
        self._con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._con.execute("PRAGMA query_only = ON")
        self._schema_cache = self._introspect_schema()
        self._con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, self.max_value_bytes)
        self._con.set_authorizer(self._authorize)

    @staticmethod
    def _authorize(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        source: str | None,
    ) -> int:
        if action not in _ALLOWED_AUTHORIZER_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            if arg1 and arg1.lower().startswith("sqlite_"):
                return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            if arg2 and arg2.lower() == "load_extension":
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _introspect_schema(self) -> str:
        tables = [
            row[0]
            for row in self._con.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        ]
        lines: list[str] = []
        for table in tables:
            qt = _quote_ident(table)
            col_rows = self._con.execute(f"PRAGMA table_info({qt})").fetchall()
            col_parts = []
            text_cols: list[str] = []
            for _, name, col_type, _, _, pk in col_rows:
                type_label = col_type or "ANY"
                part = f"{name} {type_label}"
                if pk:
                    part += " PRIMARY KEY"
                col_parts.append(part)
                if any(hint in type_label.upper() for hint in _TEXT_TYPE_HINTS):
                    text_cols.append(name)

            lines.append(f"{table}({', '.join(col_parts)})")

            fk_rows = self._con.execute(f"PRAGMA foreign_key_list({qt})").fetchall()
            for _, _, ref_table, from_col, to_col, *_ in fk_rows:
                lines.append(f"  FK: {table}.{from_col} -> {ref_table}({to_col})")

            total_rows = self._con.execute(f"SELECT COUNT(*) FROM {qt}").fetchone()[0]
            if total_rows >= 2:
                for col in text_cols:
                    qc = _quote_ident(col)
                    distinct_count = self._con.execute(
                        f"SELECT COUNT(DISTINCT {qc}) FROM {qt} WHERE {qc} IS NOT NULL"
                    ).fetchone()[0]
                    if 0 < distinct_count <= _MAX_DISTINCT_VALUES and distinct_count < total_rows:
                        vals = [
                            r[0]
                            for r in self._con.execute(
                                f"SELECT DISTINCT {qc} FROM {qt} "
                                f"WHERE {qc} IS NOT NULL ORDER BY {qc}"
                            ).fetchall()
                        ]
                        formatted = ", ".join(repr(v) for v in vals)
                        lines.append(f"  Values({table}.{col}): {formatted}")
        return "\n".join(lines)

    def schema_text(self) -> str:
        """Return schema details, foreign keys, and low-cardinality text values."""
        return self._schema_cache

    def execute(self, sql: str) -> QueryResult:
        """Execute a single read-only SQL statement and record it in self.log."""
        started = time.monotonic()

        if not isinstance(sql, str) or not sql.strip():
            result = QueryResult(
                sql=sql if isinstance(sql, str) else "",
                ok=False,
                columns=[],
                rows=[],
                row_count=0,
                truncated=False,
                error="Error: query must be a non-empty SQL string.",
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
            self.log.append(result)
            return result

        if len(sql) > self.max_query_chars:
            result = QueryResult(
                sql=sql,
                ok=False,
                columns=[],
                rows=[],
                row_count=0,
                truncated=False,
                error=f"Error: query exceeds the {self.max_query_chars}-character limit.",
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
            self.log.append(result)
            return result

        deadline = started + self.timeout_seconds

        def _check_timeout() -> int:
            return 1 if time.monotonic() >= deadline else 0

        cur: sqlite3.Cursor | None = None
        try:
            self._con.set_progress_handler(_check_timeout, _PROGRESS_CHECK_INTERVAL)
            cur = self._con.execute(sql)
            if cur.description is None:
                result = QueryResult(
                    sql=sql,
                    ok=False,
                    columns=[],
                    rows=[],
                    row_count=0,
                    truncated=False,
                    error=(
                        "Error: query blocked by read-only policy "
                        "(only SELECT queries on user tables are allowed)."
                    ),
                    duration_ms=(time.monotonic() - started) * 1000.0,
                )
            else:
                raw_rows = cur.fetchmany(self.max_rows + 1)
                truncated = len(raw_rows) > self.max_rows
                rows = [tuple(r) for r in raw_rows[: self.max_rows]]
                columns = [desc[0] for desc in cur.description]
                result = QueryResult(
                    sql=sql,
                    ok=True,
                    columns=columns,
                    rows=rows,
                    row_count=len(rows),
                    truncated=truncated,
                    error=None,
                    duration_ms=(time.monotonic() - started) * 1000.0,
                )
        except sqlite3.Error as exc:
            result = QueryResult(
                sql=sql,
                ok=False,
                columns=[],
                rows=[],
                row_count=0,
                truncated=False,
                error=_readable_error(exc, self.timeout_seconds),
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
        finally:
            if cur is not None:
                cur.close()
            self._con.set_progress_handler(None, 0)

        self.log.append(result)
        return result

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> SafeDB:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def format_result(result: QueryResult) -> str:
    """Format a QueryResult into readable text with column names for the LLM."""
    if not result.ok:
        return result.error or "Error: query failed."
    if not result.columns:
        return "(0 rows)"
    header = " | ".join(result.columns)
    if not result.rows:
        return f"{header}\n(0 rows)"
    body = "\n".join(" | ".join(repr(v) for v in row) for row in result.rows)
    text = f"{header}\n{body}"
    if result.truncated:
        text += (
            f"\n(truncated: showing first {len(result.rows)} rows; "
            "more rows matched)"
        )
    return text


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def make_tools(db: SafeDB) -> list:
    """Create LangChain tools bound to a specific SafeDB instance."""

    @tool
    def get_schema() -> str:
        """Return tables, columns, foreign keys, and distinct low-cardinality text values."""
        return db.schema_text()

    @tool
    def execute_sql(query: str) -> str:
        """Execute a single read-only SELECT query and return up to 50 rows with column names."""
        result = db.execute(query)
        return format_result(result)

    return [get_schema, execute_sql]


# ---------------------------------------------------------------------------
# Agent State, LLM Factory & Graph
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]


SYSTEM_PROMPT = (
    "You are a helpful SQL assistant for a SQLite database. "
    "Always call get_schema first. Only run read-only SELECT queries. "
    "Text values can have capital letters (for example 'Completed' or 'On the way'), "
    "so check the distinct values shown by get_schema before filtering on a text column. "
    "Answer in short, plain English."
)


def build_openai_llm(api_key: str, model: str = DEFAULT_MODEL):
    """Create a ChatOpenAI instance holding api_key only in memory."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, temperature=0, api_key=api_key)


def build_agent(llm, db: SafeDB):
    """Build a LangGraph tool-calling agent bound to llm and db."""
    tools = make_tools(db)
    llm_with_tools = llm.bind_tools(tools)
    system_message = SystemMessage(content=SYSTEM_PROMPT)

    def agent_node(state: AgentState):
        response = llm_with_tools.invoke([system_message] + state["messages"])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("Agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "Agent")
    builder.add_conditional_edges("Agent", tools_condition)
    builder.add_edge("tools", "Agent")
    return builder.compile()


def run_query(
    agent,
    user_question: str,
    recursion_limit: int = RECURSION_LIMIT,
):
    """Run the agent on user_question with a LangGraph recursion limit."""
    inputs = {"messages": [HumanMessage(content=user_question)]}
    steps = []
    for output in agent.stream(inputs, config={"recursion_limit": recursion_limit}):
        for node, value in output.items():
            steps.append((node, value.get("messages", [])))
    final = steps[-1][1][-1].content if steps else "No response."
    return steps, final


# ---------------------------------------------------------------------------
# Scripted Demo Mode (No AI Model)
# ---------------------------------------------------------------------------

DEMO_SQL: dict[str, str] = {
    "How many users have not placed any orders?": (
        "SELECT COUNT(*) AS users_without_orders FROM Users "
        "WHERE id NOT IN (SELECT user_id FROM Orders)"
    ),
    "What is the total revenue from completed orders?": (
        "SELECT SUM(amount) AS completed_revenue FROM Orders "
        "WHERE status = 'Completed'"
    ),
    "Which user has spent the most?": (
        "SELECT u.name, SUM(o.amount) AS total_spent "
        "FROM Users u JOIN Orders o ON u.id = o.user_id "
        "GROUP BY u.id, u.name ORDER BY total_spent DESC LIMIT 1"
    ),
    "Show all pending orders with user names.": (
        "SELECT o.id AS order_id, u.name, o.amount, o.status, o.order_date "
        "FROM Orders o JOIN Users u ON o.user_id = u.id "
        "WHERE o.status = 'Pending' ORDER BY o.id"
    ),
    "What is the average order amount?": (
        "SELECT AVG(amount) AS avg_order_amount FROM Orders"
    ),
}

DEMO_QUESTIONS: list[str] = list(DEMO_SQL.keys())

_DEMO_SQL_LOOKUP: dict[str, str] = {
    q.strip().lower(): sql for q, sql in DEMO_SQL.items()
}
_DEMO_CANONICAL_LOOKUP: dict[str, str] = {
    q.strip().lower(): q for q in DEMO_QUESTIONS
}


def _parse_formatted_table(text: str) -> tuple[list[str], list[list[str]]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("(truncated:")]
    if not lines or lines[0] == "(0 rows)":
        return [], []
    cols = [c.strip() for c in lines[0].split(" | ")]
    if len(lines) == 1 or lines[1] == "(0 rows)":
        return cols, []
    rows = [[cell.strip() for cell in ln.split(" | ")] for ln in lines[1:]]
    return cols, rows


def _format_demo_answer(canonical_question: str, tool_output: str) -> str:
    if tool_output.startswith("Error:"):
        return f"The query failed: {tool_output}"
    cols, rows = _parse_formatted_table(tool_output)
    if not rows:
        return "No matching rows were found in the sample database."
    if canonical_question == "How many users have not placed any orders?":
        count = rows[0][0]
        return f"{count} users have not placed any orders."
    if canonical_question == "What is the total revenue from completed orders?":
        revenue = float(rows[0][0])
        return f"The total revenue from completed orders is {revenue:,.2f}."
    if canonical_question == "Which user has spent the most?":
        name = rows[0][0].strip("'")
        total = float(rows[0][1])
        return f"{name} has spent the most, with a total of {total:,.2f}."
    if canonical_question == "Show all pending orders with user names.":
        items = []
        for row in rows:
            order_id, name, amount, status, order_date = [c.strip("'") for c in row]
            items.append(
                f"Order #{order_id} by {name} for {float(amount):,.2f} ({status}, {order_date})"
            )
        return "Pending orders: " + "; ".join(items) + "."
    if canonical_question == "What is the average order amount?":
        avg = float(rows[0][0])
        return f"The average order amount is {avg:,.2f}."
    return f"Result ({', '.join(cols)}): {rows}"


class DemoLLM(BaseChatModel):
    """Scripted offline chat model that runs real SQL for DEMO_QUESTIONS."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "demo-scripted-llm"

    def bind_tools(self, tools, **kwargs: Any):
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: List[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        human_msgs = [m for m in messages if isinstance(m, HumanMessage)]
        question = human_msgs[-1].content.strip() if human_msgs else ""
        key = question.lower()

        if key not in _DEMO_SQL_LOOKUP:
            choices = "\n".join(f"- {q}" for q in DEMO_QUESTIONS)
            msg = AIMessage(
                content=(
                    "Demo mode uses scripted SQL (no AI model is called) and only "
                    "handles these example questions:\n" + choices
                )
            )
            return ChatResult(generations=[ChatGeneration(message=msg.model_copy(update={"id": None}))])

        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if len(tool_msgs) == 0:
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "get_schema", "args": {}, "id": "demo_schema_1"}],
            )
        elif len(tool_msgs) == 1:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute_sql",
                        "args": {"query": _DEMO_SQL_LOOKUP[key]},
                        "id": "demo_sql_1",
                    }
                ],
            )
        else:
            canonical = _DEMO_CANONICAL_LOOKUP[key]
            answer = _format_demo_answer(canonical, str(tool_msgs[-1].content))
            msg = AIMessage(content=answer)

        return ChatResult(generations=[ChatGeneration(message=msg.model_copy(update={"id": None}))])
