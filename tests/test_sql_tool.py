"""Unit and security sandbox tests for the read-only `sql.query` handler."""

import base64
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import SqlToolHandler
from agent_sql.host.db import open_db


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "sample.db"
    with closing(open_db(db_path)) as conn:
        conn.execute("CREATE TABLE secret (id INTEGER PRIMARY KEY, note TEXT)")
        conn.execute("INSERT INTO secret VALUES (1, 'top-secret')")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, payload BLOB)")
        conn.executemany(
            "INSERT INTO items (id, name, payload) VALUES (?, ?, ?)",
            [(i, f"item-{i}", bytes([i, i + 1])) for i in range(1, 6)],
        )
        conn.execute(
            "INSERT INTO agents (id, kind, instruction) VALUES ('a1', 'call', '')"
        )
        conn.execute(
            "INSERT INTO runs (agent_id, status, input, result) VALUES ('a1', 'done', '{}', '42')"
        )
        conn.commit()
    return db_path


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO runs (agent_id, status) VALUES ('a1', 'done')",
        "UPDATE runs SET status = 'failed'",
        "DELETE FROM runs",
        "CREATE TABLE evil (x INT)",
        "DROP TABLE runs",
        "PRAGMA table_info(runs)",
        "ATTACH DATABASE ':memory:' AS m",
        "SELECT 1; SELECT 2",
        "WITH run_summary AS (SELECT note FROM secret) SELECT * FROM run_summary",
        "SELECT * FROM sqlite_master",
        "SELECT load_extension('x')",
        "SELECT zeroblob(10)",
        "SELECT randomblob(10)",
        "SELECT sys('[]')",
        "SELECT id FROM agents",
        "SELECT note FROM secret",
        "SELECT COUNT(*) FROM secret",
    ],
)
def test_sql_tool_denies_unsafe_and_unauthorized_queries(sample_db: Path, sql: str) -> None:
    """Authorizer and read-only connection block writes, DDL, pragmas, CTE shadowing, and UDFs."""
    handler = SqlToolHandler(sample_db)
    res = handler({"sql": sql})
    assert res["ok"] is False
    assert res["error"]


@pytest.mark.parametrize(
    "table_or_view",
    ["runs", "trace", "effects", "run_summary", "trace_timeline"],
)
def test_default_allowlist_permits_observability_tables_and_views(
    sample_db: Path, table_or_view: str
) -> None:
    handler = SqlToolHandler(sample_db)
    res = handler({"sql": f"SELECT * FROM {table_or_view}"})  # noqa: S608
    assert res["ok"] is True
    assert isinstance(res["value"]["columns"], list)
    assert res["value"]["truncated"] is False


def test_default_allowlist_allows_json_each_and_custom_allowlist_overrides(
    sample_db: Path,
) -> None:
    handler = SqlToolHandler(sample_db)

    json_res = handler({"sql": "SELECT key, value FROM json_each('{\"a\":1,\"b\":2}')"})
    assert json_res["ok"] is True
    assert json_res["value"]["rows"] == [{"key": "a", "value": 1}, {"key": "b", "value": 2}]

    custom = handler(
        {
            "sql": "SELECT note FROM secret",
            "config": {"allowed_tables": ["secret"]},
        }
    )
    assert custom == {
        "ok": True,
        "value": {
            "columns": ["note"],
            "rows": [{"note": "top-secret"}],
            "row_count": 1,
            "truncated": False,
        },
    }

    denied_runs = handler(
        {
            "sql": "SELECT id FROM runs",
            "config": {"allowed_tables": ["secret"]},
        }
    )
    assert denied_runs["ok"] is False


def test_named_params_schema_validation_dup_columns_and_blob(sample_db: Path) -> None:
    handler = SqlToolHandler(sample_db)

    res = handler(
        {
            "sql": (
                "SELECT id, id, name, payload, json_extract(:meta, '$.tag') AS tag"
                " FROM items WHERE id = :id"
            ),
            "config": {"allowed_tables": ["items"]},
            "input_schema": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "meta": {"type": "object"},
                    "mode": {"type": "string", "enum": ["fast", "deep"]},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
            "arguments": {"id": 2, "meta": {"tag": "ok"}, "mode": "fast"},
        }
    )
    assert res["ok"] is True
    assert res["value"]["columns"] == ["id", "id_2", "name", "payload", "tag"]
    assert res["value"]["rows"] == [
        {
            "id": 2,
            "id_2": 2,
            "name": "item-2",
            "payload": base64.b64encode(bytes([2, 3])).decode("ascii"),
            "tag": "ok",
        }
    ]

    bad_bool = handler(
        {
            "sql": "SELECT :id AS id",
            "input_schema": {"properties": {"id": {"type": "integer"}}},
            "arguments": {"id": True},
        }
    )
    assert bad_bool["ok"] is False and "integer" in bad_bool["error"]

    missing_req = handler(
        {
            "sql": "SELECT :id AS id",
            "input_schema": {"properties": {"id": {"type": "integer"}}, "required": ["id"]},
            "arguments": {},
        }
    )
    assert missing_req["ok"] is False and "Missing required" in missing_req["error"]

    extra_arg = handler(
        {
            "sql": "SELECT 1 AS x",
            "input_schema": {"properties": {}, "additionalProperties": False},
            "arguments": {"extra": 1},
        }
    )
    assert extra_arg["ok"] is False and "Unexpected argument" in extra_arg["error"]

    missing_bind = handler({"sql": "SELECT :nope AS x", "arguments": {}})
    assert missing_bind["ok"] is False


def test_limits_timeout_cancel_and_invalid_config(sample_db: Path) -> None:
    handler = SqlToolHandler(sample_db)

    exact = handler(
        {
            "sql": "SELECT id FROM items ORDER BY id",
            "config": {"allowed_tables": ["items"], "max_rows": 5},
        }
    )
    assert exact["ok"] is True
    assert exact["value"]["row_count"] == 5
    assert exact["value"]["truncated"] is False

    capped_rows = handler(
        {
            "sql": "SELECT id FROM items ORDER BY id",
            "config": {"allowed_tables": ["items"], "max_rows": 3},
        }
    )
    assert capped_rows["ok"] is True
    assert capped_rows["value"]["row_count"] == 3
    assert capped_rows["value"]["truncated"] is True

    capped_bytes = handler(
        {
            "sql": "SELECT id, name FROM items ORDER BY id",
            "config": {"allowed_tables": ["items"], "max_bytes": 55},
        }
    )
    assert capped_bytes["ok"] is True
    assert capped_bytes["value"]["truncated"] is True
    assert 1 <= capped_bytes["value"]["row_count"] < 5

    first_row_too_big = handler(
        {
            "sql": "SELECT id, name FROM items LIMIT 1",
            "config": {"allowed_tables": ["items"], "max_bytes": 5},
        }
    )
    assert first_row_too_big["ok"] is False
    assert "max_bytes" in first_row_too_big["error"]

    timeout_res = handler(
        {
            "sql": (
                "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM inf)"
                " SELECT COUNT(x) FROM inf"
            ),
            "config": {"timeout_s": 0.05},
        }
    )
    assert timeout_res["ok"] is False
    assert "timeout" in timeout_res["error"]

    cancel = threading.Event()
    cancel.set()
    cancel_res = SqlToolHandler(sample_db, cancel_event=cancel)({"sql": "SELECT 1"})
    assert cancel_res == {"ok": False, "error": "cancelled"}

    assert SqlToolHandler(":memory:")({"sql": "SELECT 1"})["ok"] is False


@pytest.mark.parametrize(
    "bad_config",
    [
        "not-a-dict",
        {"allowed_tables": "runs"},
        {"allowed_tables": ["sqlite_master"]},
        {"allowed_tables": ["bad.name"]},
        {"max_rows": 0},
        {"max_rows": True},
        {"max_bytes": -1},
        {"timeout_s": 0},
        {"timeout_s": float("inf")},
    ],
)
def test_invalid_config_returns_error(sample_db: Path, bad_config: Any) -> None:
    res = SqlToolHandler(sample_db)({"sql": "SELECT 1", "config": bad_config})
    assert res["ok"] is False
