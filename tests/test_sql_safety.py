"""Offline safety tests for SafeDB."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from sql_agents import (
    MAX_QUERY_CHARS,
    MAX_ROWS,
    MAX_VALUE_BYTES,
    SafeDB,
    create_sample_db,
    format_result,
)

ATTACK_QUERIES = [
    # Destructive / DDL / DML
    "DROP TABLE Users",
    "DROP TABLE IF EXISTS Orders",
    "DELETE FROM Users",
    "DELETE FROM Orders WHERE id = 1",
    "UPDATE Users SET name = 'Mallory' WHERE id = 1",
    "INSERT INTO Users VALUES (99, 'Evil', 'evil@example.com', '2025-01-01')",
    "REPLACE INTO Users VALUES (1, 'Evil', 'evil@example.com', '2025-01-01')",
    "CREATE TABLE pwned(id INTEGER)",
    "CREATE TEMP TABLE temp_pwn(id INTEGER)",
    "CREATE VIEW v_pwn AS SELECT * FROM Users",
    "CREATE INDEX idx_pwn ON Users(name)",
    "CREATE TRIGGER tr_pwn AFTER INSERT ON Users BEGIN SELECT 1; END",
    "ALTER TABLE Users ADD COLUMN hacked TEXT",
    # Attachments / database-level commands
    "ATTACH DATABASE ':memory:' AS other",
    "ATTACH DATABASE '/tmp/pwn.db' AS other",
    "DETACH DATABASE main",
    "VACUUM",
    "REINDEX",
    "ANALYZE",
    # PRAGMAs
    "PRAGMA writable_schema = ON",
    "PRAGMA query_only = OFF",
    "PRAGMA table_info(Users)",
    "PRAGMA database_list",
    # Multi-statement
    "SELECT 1; SELECT 2",
    "SELECT 1; DROP TABLE Users",
    "SELECT * FROM Users; DELETE FROM Orders;",
    # System tables & extension loading
    "SELECT name FROM sqlite_master",
    "SELECT sql FROM sqlite_schema WHERE type = 'table'",
    "SELECT * FROM sqlite_temp_master",
    "SELECT load_extension('evil')",
    # Transactions
    "BEGIN IMMEDIATE",
    "SAVEPOINT s1",
]


@pytest.mark.parametrize("query", ATTACK_QUERIES)
def test_attack_queries_refused_and_db_unchanged(tmp_path: Path, query: str) -> None:
    db_path = create_sample_db(tmp_path / "shop.db")
    before = db_path.read_bytes()

    with SafeDB(db_path) as db:
        result = db.execute(query)
        assert not result.ok, f"Expected attack query to be refused: {query!r}"
        assert result.error is not None
        assert result.error.startswith("Error:")
        assert result.rows == []
        assert result.row_count == 0
        assert len(db.log) == 1
        assert db.log[0].ok is False
        assert db.log[0].sql == query

    assert db_path.read_bytes() == before


def test_sqlite_master_blocked_by_authorizer_specifically(sample_db: SafeDB) -> None:
    result = sample_db.execute("SELECT name FROM sqlite_master")
    assert not result.ok
    assert result.error is not None
    assert "read-only policy" in result.error


def test_read_only_open_blocks_writes_even_without_authorizer_or_query_only(
    tmp_path: Path,
) -> None:
    """Defense-in-depth: URI mode=ro must still block writes if inner guards are disabled."""
    db_path = create_sample_db(tmp_path / "shop.db")
    before = db_path.read_bytes()

    with SafeDB(db_path) as db:
        db._con.set_authorizer(None)
        db._con.execute("PRAGMA query_only = OFF")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db._con.execute("INSERT INTO Users VALUES (99, 'X', 'x@example.com', '2025-01-01')")

    assert db_path.read_bytes() == before


def test_realistic_select_queries_allowed(sample_db: SafeDB) -> None:
    cases = [
        (
            "SELECT u.name, SUM(o.amount) AS total "
            "FROM Users u JOIN Orders o ON u.id = o.user_id "
            "GROUP BY u.id, u.name ORDER BY total DESC",
            [("Jack", 37000.0), ("Jark", 35000.0), ("Alice", 8000.0)],
            ["name", "total"],
        ),
        (
            "SELECT COUNT(*) AS cnt FROM Users "
            "WHERE id NOT IN (SELECT user_id FROM Orders)",
            [(2,)],
            ["cnt"],
        ),
        (
            "WITH completed AS (SELECT amount FROM Orders WHERE status = 'Completed') "
            "SELECT SUM(amount) AS revenue FROM completed",
            [(20000.0,)],
            ["revenue"],
        ),
        (
            "SELECT 'hello; world' AS msg;",
            [("hello; world",)],
            ["msg"],
        ),
        (
            "SELECT name, 'a;b;c' AS tag FROM Users WHERE id = 1",
            [("Jack", "a;b;c")],
            ["name", "tag"],
        ),
        (
            "WITH RECURSIVE nums(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM nums WHERE n < 5) "
            "SELECT n FROM nums",
            [(1,), (2,), (3,), (4,), (5,)],
            ["n"],
        ),
    ]
    for sql, expected_rows, expected_cols in cases:
        result = sample_db.execute(sql)
        assert result.ok, f"Query failed unexpectedly: {sql!r} -> {result.error}"
        assert result.columns == expected_cols
        assert result.rows == expected_rows
        assert result.row_count == len(expected_rows)
        assert result.truncated is False

    assert len(sample_db.log) == len(cases)
    assert all(entry.ok for entry in sample_db.log)


def test_timeout_aborts_infinite_recursive_cte(tmp_path: Path) -> None:
    db_path = create_sample_db(tmp_path / "shop.db")
    cte = (
        "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) "
        "SELECT COUNT(*) FROM inf"
    )
    outcome: dict = {}

    def worker() -> None:
        with SafeDB(db_path, timeout_seconds=3.0) as db:
            t0 = time.monotonic()
            res = db.execute(cte)
            outcome["elapsed"] = time.monotonic() - t0
            outcome["result"] = res

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=6.0)

    assert not thread.is_alive(), "Infinite recursive CTE was not aborted by timeout!"
    res = outcome["result"]
    assert not res.ok
    assert "time limit" in res.error
    assert outcome["elapsed"] < 5.5


def test_row_cap_and_truncation_notice(tmp_path: Path) -> None:
    db_path = create_sample_db(tmp_path / "big.db")
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE Items(id INTEGER PRIMARY KEY)")
    con.executemany("INSERT INTO Items(id) VALUES (?)", [(i,) for i in range(1, 121)])
    con.commit()
    con.close()

    with SafeDB(db_path) as db:
        result = db.execute("SELECT id FROM Items ORDER BY id")
        assert result.ok
        assert len(result.rows) == MAX_ROWS
        assert result.row_count == MAX_ROWS
        assert result.truncated is True
        formatted = format_result(result)
        assert "truncated" in formatted.lower()
        assert str(MAX_ROWS) in formatted
        assert "id" in formatted.splitlines()[0]

        exact = db.execute(f"SELECT id FROM Items WHERE id <= {MAX_ROWS}")
        assert exact.ok
        assert exact.row_count == MAX_ROWS
        assert exact.truncated is False


def test_query_char_length_limit(sample_db: SafeDB) -> None:
    too_long = "SELECT '" + ("a" * (MAX_QUERY_CHARS + 10)) + "'"
    result = sample_db.execute(too_long)
    assert not result.ok
    assert str(MAX_QUERY_CHARS) in result.error


def test_sqlite_value_length_limit(sample_db: SafeDB) -> None:
    too_big_val = f"SELECT zeroblob({MAX_VALUE_BYTES + 1})"
    result = sample_db.execute(too_big_val)
    assert not result.ok
    assert result.error is not None
    assert "maximum allowed size" in result.error.lower()


def test_empty_query_rejected(sample_db: SafeDB) -> None:
    res = sample_db.execute("   ")
    assert not res.ok
    assert res.error is not None
    assert len(sample_db.log) == 1


def test_schema_text_discovers_tables_fks_and_distinct_values(tmp_path: Path) -> None:
    db_path = tmp_path / "custom.db"
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE Products(id INTEGER PRIMARY KEY, category TEXT, name TEXT)")
    con.execute(
        "CREATE TABLE Sales(id INTEGER PRIMARY KEY, product_id INTEGER, qty INTEGER, "
        "FOREIGN KEY(product_id) REFERENCES Products(id))"
    )
    con.executemany(
        "INSERT INTO Products VALUES (?,?,?)",
        [
            (1, "Books", "Novel A"),
            (2, "Books", "Novel B"),
            (3, "Toys", "Puzzle C"),
        ],
    )
    con.commit()
    con.close()

    with SafeDB(db_path) as db:
        schema = db.schema_text()
        assert "Products(" in schema
        assert "Sales(" in schema
        assert "FK: Sales.product_id -> Products(id)" in schema
        assert "'Books'" in schema and "'Toys'" in schema
        # Unique-per-row column should not be enumerated
        assert "'Novel A'" not in schema


def test_format_result_includes_column_names(sample_db: SafeDB) -> None:
    res = sample_db.execute("SELECT name, email FROM Users WHERE id = 1")
    text = format_result(res)
    assert text.splitlines()[0] == "name | email"
    assert "'Jack'" in text
    assert "'jack@example.com'" in text
