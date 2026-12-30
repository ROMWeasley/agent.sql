"""Unit and security sandbox tests for the read-only `sql.query` handler."""

import base64
import json
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import SqlToolHandler, make_py_call_handler, tool
from agent_sql.host.cli import main as cli_main
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import Tick, load_kernel_sql, run_agent, run_kernel
from agent_sql.host.sys import SysDispatcher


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


def test_self_inspecting_llm_sql_tools_and_deterministic_replay(tmp_path: Path) -> None:
    """An llm agent inspects past runs via sql.query (no Python tools) and replays identically."""
    db_path = tmp_path / "inspect.db"
    with closing(open_db(db_path)) as conn:
        conn.execute(
            "INSERT INTO agents (id, kind, instruction, config)"
            " VALUES ('seed_emit', 'call', 'seeded', '{\"op\":\"io.emit\"}')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('obs', 'sql')")
        conn.execute(
            "INSERT INTO tools (server_id, name, description, input_schema, body) VALUES"
            " ('obs', 'list_runs', 'Recent runs.', '{\"type\":\"object\",\"properties\":{}}',"
            "  'SELECT run_id, agent_id, status FROM run_summary ORDER BY run_id'),"
            " ('obs', 'run_timeline', 'Timeline for a run.',"
            "  '{\"type\":\"object\",\"properties\":{\"run_id\":{\"type\":\"integer\"}},"
            "    \"required\":[\"run_id\"]}',"
            "  'SELECT tick, phase, effect_summary FROM trace_timeline"
            "   WHERE run_id = :run_id AND phase = ''effect'' ORDER BY tick')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction)"
            " VALUES ('inspector', 'llm', 'demo', 'Inspect runs with SQL tools.')"
        )
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('inspector', 'obs', NULL)"
        )
        conn.commit()

    seed = run_agent(
        db_path,
        agent_id="seed_emit",
        handlers={"io.emit": lambda _a: {"ok": True, "value": None}},
        install_sigint=False,
    )
    assert seed.status == "done"

    def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
        last_role = args["messages"][-1]["role"]
        if last_role == "system":
            return {
                "ok": True,
                "value": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "list_runs", "arguments": "{}"},
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "run_timeline",
                                "arguments": json.dumps({"run_id": seed.run_id}),
                            },
                        },
                    ],
                },
            }
        tool_rows = [json.loads(m["content"]) for m in args["messages"] if m["role"] == "tool"]
        first_agent = tool_rows[0]["rows"][0]["agent_id"]
        first_eff = tool_rows[1]["rows"][0]["effect_summary"]
        return {"ok": True, "value": {"content": f"{first_agent}:{first_eff}"}}

    recorded: list[Tick] = []
    outcome = run_agent(
        db_path,
        agent_id="inspector",
        handlers={"llm.chat": fake_llm},
        on_tick=recorded.append,
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == "seed_emit:e2 io.emit -> ok"
    assert [len(t.pending) for t in recorded if t.phase == "effect"] == [1, 2, 1]

    with closing(connect_db(db_path)) as conn:
        defs = json.loads(
            conn.execute("SELECT definitions FROM runs WHERE id = ?", (outcome.run_id,)).fetchone()[
                0
            ]
        )
        assert {t["name"]: bool(t["body"]) for t in defs["tools"]} == {
            "list_runs": True,
            "run_timeline": True,
        }
        summaries = [
            r["effect_summary"]
            for r in conn.execute(
                "SELECT effect_summary FROM trace_timeline"
                " WHERE run_id = ? AND phase = 'effect' ORDER BY tick",
                (outcome.run_id,),
            ).fetchall()
        ]
        assert summaries[1] == "e3 sql.query(list_runs) -> ok, e4 sql.query(run_timeline) -> ok"

        replay_sys = SysDispatcher({}, writer=conn, run_id=outcome.run_id)
        replayed = list(
            run_kernel(conn, agent_id="inspector", input_data={}, sys_fn=replay_sys)
        )
    assert replayed == recorded


def test_parallel_sql_and_py_batch_with_error_recovery(tmp_path: Path) -> None:
    """Mixed sql.query + py.call batch runs together and SQL errors return as tool messages."""
    db_path = tmp_path / "mix.db"

    @tool
    def add_one(n: int) -> int:
        return n + 1

    py_reg = make_py_call_handler([add_one])
    with closing(open_db(db_path)) as conn:
        py_reg.sync_to_db(conn)
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('obs', 'sql')")
        conn.execute(
            "INSERT INTO tools (server_id, name, body) VALUES"
            " ('obs', 'good_sql', 'SELECT 41 AS val'),"
            " ('obs', 'bad_sql', 'SELECT id FROM agents')"
        )
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a', 'llm', 'demo')")
        conn.execute(
            "INSERT INTO agent_tools VALUES ('a', 'obs', NULL), ('a', 'python', 'add_one')"
        )
        conn.commit()

    def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
        if args["messages"][-1]["role"] == "user":
            return {
                "ok": True,
                "value": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "good_sql", "arguments": "{}"},
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "bad_sql", "arguments": "{}"},
                        },
                        {
                            "id": "c3",
                            "type": "function",
                            "function": {"name": "add_one", "arguments": '{"n":41}'},
                        },
                    ],
                },
            }
        msgs = {
            m["tool_call_id"]: json.loads(m["content"])
            for m in args["messages"]
            if m["role"] == "tool"
        }
        assert msgs["c1"]["rows"] == [{"val": 41}]
        assert "error" in msgs["c2"]
        assert msgs["c3"] == 42
        return {"ok": True, "value": {"content": "recovered"}}

    outcome = run_agent(
        db_path,
        agent_id="a",
        input_data={"prompt": "go"},
        handlers={"llm.chat": fake_llm, "py.call": py_reg},
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == "recovered"


def test_sequential_call_sql_map_over_custom_table(tmp_path: Path) -> None:
    """call step queries a custom allowed table with $ref, then map iterates $.found.rows."""
    db_path = tmp_path / "pipeline.db"
    emitted: list[str] = []
    with closing(open_db(db_path)) as conn:
        conn.execute("CREATE TABLE catalog (id INTEGER PRIMARY KEY, category TEXT, title TEXT)")
        conn.executemany(
            "INSERT INTO catalog (category, title) VALUES (?, ?)",
            [("sql", "CTE"), ("sql", "WAL"), ("other", "Skip")],
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES"
            " ('cat', 'sql', '{\"allowed_tables\":[\"catalog\"],\"timeout_s\":3}')"
        )
        conn.execute(
            "INSERT INTO tools (server_id, name, body) VALUES"
            " ('cat', 'by_cat', 'SELECT title FROM catalog WHERE category = :cat ORDER BY id')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, output_key, config) VALUES"
            " ('fetch', 'call', 'found',"
            "  '{\"tool\":\"by_cat\",\"arguments\":{\"cat\":{\"$ref\":\"$.cat\"}}}'),"
            " ('emit_item', 'call', NULL,"
            "  '{\"op\":\"io.emit\",\"arguments\":{\"text\":{\"$ref\":\"$.item.title\"}}}'),"
            " ('emit_all', 'map', 'emitted',"
            "  '{\"over\":\"$.found.rows\",\"item_key\":\"item\"}'),"
            " ('pipe', 'sequential', NULL, '{}')"
        )
        conn.execute("INSERT INTO agent_children VALUES ('emit_all', 0, 'emit_item', NULL)")
        conn.execute(
            "INSERT INTO agent_children VALUES"
            " ('pipe', 0, 'fetch', NULL), ('pipe', 1, 'emit_all', NULL)"
        )
        conn.commit()

    def _emit(a: dict[str, Any]) -> dict[str, Any]:
        emitted.append(a["text"])
        return {"ok": True, "value": a["text"]}

    outcome = run_agent(
        db_path,
        agent_id="pipe",
        input_data={"cat": "sql"},
        handlers={"io.emit": _emit},
        install_sigint=False,
    )
    assert outcome.status == "done"
    # Map children execute concurrently in one thread-pool batch; only the joined result is ordered.
    assert sorted(emitted) == ["CTE", "WAL"]
    assert outcome.result["found"]["row_count"] == 2
    assert outcome.result["emitted"] == ["CTE", "WAL"]


def test_validation_views_and_coroutine_plan_for_sql_tools() -> None:
    """definition_errors flags invalid sql server/tool configs; kernel stays CO-ROUTINE."""
    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES"
            " ('bad_tbl', 'sql', '{\"allowed_tables\":[\"sqlite_master\"]}'),"
            " ('bad_lim', 'sql', '{\"max_rows\":0,\"max_bytes\":-1,\"timeout_s\":\"fast\"}'),"
            " ('ok_sql', 'sql', '{}')"
        )
        conn.execute(
            "INSERT INTO tools (server_id, name, body) VALUES"
            " ('bad_tbl', 't1', 'SELECT 1'),"
            " ('bad_lim', 't2', 'SELECT 1'),"
            " ('ok_sql', 'empty_body', '  '),"
            " ('ok_sql', 'good', 'SELECT 1')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, config) VALUES"
            " ('c_bad_tbl', 'call', NULL, '{\"tool\":\"t1\"}'),"
            " ('c_empty', 'call', NULL, '{\"tool\":\"empty_body\"}'),"
            " ('l_ok', 'llm', 'm', '{}')"
        )
        conn.execute("INSERT INTO agent_tools VALUES ('l_ok', 'ok_sql', 'good')")
        conn.execute("INSERT INTO agent_tools VALUES ('l_ok', 'bad_lim', 't2')")

        all_errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("sql_server_invalid_config", "bad_tbl") in all_errs
        assert ("sql_server_invalid_config", "bad_lim") in all_errs
        assert ("sql_tool_missing_body", "ok_sql.empty_body") in all_errs

        c_tbl_errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors"
                " WHERE root_agent_id = 'c_bad_tbl'"
            ).fetchall()
        }
        assert ("sql_server_invalid_config", "bad_tbl") in c_tbl_errs

        c_empty_errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors"
                " WHERE root_agent_id = 'c_empty'"
            ).fetchall()
        }
        assert ("sql_tool_missing_body", "ok_sql.empty_body") in c_empty_errs

        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "l_ok", "input": "{}", "seed_messages": "[]"},
        ).fetchall()
        top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
        assert "CO-ROUTINE" in top_level
        assert "USE TEMP B-TREE" not in top_level
        assert "MATERIALIZE" not in top_level


def test_cli_sql_tool_end_to_end_without_tools_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """agent-sql runs and traces a SQL tool call agent with zero Python --tools modules."""
    db_path = tmp_path / "cli_sql.db"
    setup_sql = (
        "INSERT INTO tool_servers (id, kind) VALUES ('obs', 'sql');"
        "INSERT INTO tools (server_id, name, body)"
        " VALUES ('obs', 'count_runs', 'SELECT COUNT(*) AS n FROM runs');"
        "INSERT INTO agents (id, kind, config)"
        " VALUES ('counter', 'call', '{\"tool\":\"count_runs\"}');"
    )
    assert cli_main(["--db", str(db_path), "sql", setup_sql]) == 0
    assert cli_main(["--db", str(db_path), "check", "--no-color"]) == 0
    assert "ok (1 agents, 0 models, 1 tools)" in capsys.readouterr().out

    rc = cli_main(["--db", str(db_path), "run", "counter", "--stream", "--no-color"])
    assert rc == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["rows"] == [{"n": 1}]
    assert "effect  sql.query(count_runs)" in captured.err

    assert cli_main(["--db", str(db_path), "trace", "--no-color"]) == 0
    trace_out = capsys.readouterr().out
    assert "sql.query(count_runs) -> ok" in trace_out


@pytest.mark.parametrize("expr", ["1e999", "-1e999"])
def test_sql_tool_rejects_non_finite_floats(tmp_path: Path, expr: str) -> None:
    """Non-finite SQLite floats return error completions instead of breaking json_valid CHECK."""
    db_path = tmp_path / "nan.db"
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('obs', 'sql')")
        conn.execute(
            "INSERT INTO tools (server_id, name, body) VALUES ('obs', 'inf_q', ?)",
            (f"SELECT {expr} AS v",),
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('c', 'call', '{\"tool\":\"inf_q\"}')"
        )
        conn.commit()

    outcome = run_agent(db_path, agent_id="c", input_data={}, install_sigint=False)
    assert outcome.status == "failed"
    assert "CHECK constraint" not in outcome.result["error"]
    assert "Out of range float" in outcome.result["error"]


@pytest.mark.parametrize(
    ("sql", "expected_rows"),
    [
        (
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5)"
            " SELECT COUNT(*) AS n FROM c",
            [{"n": 5}],
        ),
        (
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5)"
            " SELECT COUNT(*) AS n FROM c JOIN runs",
            [{"n": 5}],
        ),
        (
            "WITH c(x) AS MATERIALIZED (SELECT 1 UNION ALL SELECT 2)"
            " SELECT COUNT(*) AS n FROM c",
            [{"n": 2}],
        ),
    ],
)
def test_sql_tool_allows_cte_count_star(
    sample_db: Path, sql: str, expected_rows: list[dict[str, Any]]
) -> None:
    """Columnless COUNT(*) over CTEs succeeds without opening real tables or vtabs."""
    res = SqlToolHandler(sample_db)({"sql": sql})
    assert res["ok"] is True
    assert res["value"]["rows"] == expected_rows


def test_sql_tool_recursive_cte_count_star_times_out(sample_db: Path) -> None:
    """Unbounded recursive CTE COUNT(*) hits timeout instead of authorizer denial."""
    res = SqlToolHandler(sample_db)(
        {
            "sql": (
                "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf)"
                " SELECT COUNT(*) FROM inf"
            ),
            "config": {"timeout_s": 0.05},
        }
    )
    assert res["ok"] is False
    assert "timeout" in res["error"]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM secret",
        "SELECT 1 FROM secret",
        "SELECT COUNT(*) FROM dbstat",
        "SELECT COUNT(*) FROM pragma_table_list",
        "WITH RECURSIVE secret(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM secret WHERE x < 3)"
        " SELECT COUNT(*) FROM secret",
    ],
)
def test_sql_tool_denies_disallowed_columnless_scans(sample_db: Path, sql: str) -> None:
    """Disallowed tables, vtabs, pragmas, and shadowing CTEs stay denied on COUNT(*)."""
    res = SqlToolHandler(sample_db)({"sql": sql})
    assert res["ok"] is False
    assert "not authorized" in res["error"]
