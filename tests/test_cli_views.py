"""Tests for SQL validation/trace views, trace_level='steps', and CLI."""

import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from helpers import llm_http_err, llm_http_ok, local_http_server, seed_model

from agent_sql.handlers import make_py_call_handler, tool
from agent_sql.host.cli import main as cli_main
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import run_agent


def test_definition_errors_view_catches_invalid_configs() -> None:
    """definition_errors reports missing/unknown models, empty sql tools, and bad settings."""
    with closing(open_db()) as conn:
        seed_model(conn, model_id="primary", model_name="test-model")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('ok_agent', 'llm', 'primary')"
        )
        assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        # Add various broken definitions (check agent_missing_model before default_model is set).
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('graph_agent', 'graph', NULL)"
        )
        conn.execute("PRAGMA ignore_check_constraints = OFF")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('no_model', 'llm', NULL)")
        assert (
            "agent_missing_model",
            "no_model",
        ) in {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }

        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('bad_model', 'llm', 'missing')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('sql_srv', 'sql')")
        conn.execute("INSERT INTO tools (server_id, name, body) VALUES ('sql_srv', 'q', '   ')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('empty_py', 'python')")
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('ok_agent', 'empty_py', NULL)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('trace_level', 'verbose')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('max_ticks', '0')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('effect_timeout_s', '-5')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'ghost')"
        )

        rows = conn.execute(
            "SELECT kind, entity_id FROM definition_errors ORDER BY kind, entity_id"
        ).fetchall()
        found = {(r["kind"], r["entity_id"]) for r in rows}

        assert ("agent_unsupported_kind", "graph_agent") in found
        assert ("agent_unknown_model", "bad_model") in found
        assert ("sql_tool_missing_body", "sql_srv.q") in found
        assert ("empty_tool_server_binding", "ok_agent->empty_py") in found
        assert ("invalid_setting", "trace_level") in found
        assert ("invalid_setting", "max_ticks") in found
        assert ("invalid_setting", "effect_timeout_s") in found
        assert ("invalid_setting", "default_model") in found


def test_run_agent_preflight_blocks_invalid_definitions_before_creating_run(
    tmp_path: Path,
) -> None:
    """run_agent rejects runs with definition_errors when using the live http.post handler."""
    db_path = tmp_path / "invalid.db"
    with closing(open_db(db_path)) as conn:
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('assistant', 'llm', 'unregistered')"
        )
        conn.commit()

    with pytest.raises(ValueError, match="Invalid definitions"):
        run_agent(db_path, agent_id="assistant", input_data={"prompt": "hi"}, install_sigint=False)

    with closing(connect_db(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


def test_trace_level_steps_and_observability_views(tmp_path: Path) -> None:
    """Default trace_level='steps' checkpoints effect/halt ticks and powers SQL summary views."""

    @tool
    def inc(n: int) -> int:
        return n + 1

    registry = make_py_call_handler([inc])
    db_path = tmp_path / "steps.db"
    with closing(open_db(db_path)) as conn:
        seed_model(conn, model_id="primary", model_name="test-model")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('assistant', 'llm', 'primary')"
        )
        registry.sync_to_db(conn, agent_id="assistant")
        conn.commit()

    turn = 0

    def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        turn += 1
        if turn == 1:
            return llm_http_ok(
                None,
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "inc", "arguments": '{"n":1}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "inc", "arguments": '{"n":2}'},
                    },
                ],
                usage={"total_tokens": 10},
            )
        return llm_http_ok("done: 2 and 3", usage={"total_tokens": 6})

    outcome = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "inc"},
        handlers={"http.post": fake_llm, "py.call": registry},
        install_sigint=False,
    )
    assert outcome.status == "done"

    with closing(connect_db(db_path)) as conn:
        # Checkpoints stored only on tick=0, phase='effect', and phase='halt'.
        rows = conn.execute(
            "SELECT tick, phase, tasks, contexts FROM trace"
            " WHERE run_id = ? ORDER BY tick",
            (outcome.run_id,),
        ).fetchall()
        for r in rows:
            expected = r["tick"] == 0 or r["phase"] in ("effect", "halt")
            assert (r["tasks"] is not None) is expected
            assert (r["contexts"] is not None) is expected
        final_row = rows[-1]
        assert final_row["phase"] == "halt"
        final_tasks_t1 = json.loads(final_row["tasks"])["t1"]
        final_ctx_t1 = json.loads(final_row["contexts"])["t1"]
        assert "messages" not in final_tasks_t1
        assert "input" not in final_tasks_t1
        assert "messages" in final_ctx_t1
        assert "input" in final_ctx_t1

        summary = conn.execute(
            "SELECT * FROM run_summary WHERE run_id = ?", (outcome.run_id,)
        ).fetchone()
        assert summary["agent_id"] == "assistant"
        assert summary["model_name"] == "test-model"
        assert summary["status"] == "done"
        assert summary["llm_calls"] == 2
        assert summary["tool_calls"] == 2
        assert summary["effect_count"] == 4
        assert summary["tokens"] == 16

        effects_timeline = conn.execute(
            "SELECT effect_summary, batch_ms, has_checkpoint FROM trace_timeline"
            " WHERE run_id = ? AND phase = 'effect' ORDER BY tick",
            (outcome.run_id,),
        ).fetchall()
        assert len(effects_timeline) == 3
        assert "http.post(test-model) -> ok" in effects_timeline[0]["effect_summary"]
        assert "py.call(inc) -> ok, " in effects_timeline[1]["effect_summary"]
        assert effects_timeline[1]["batch_ms"] is not None
        assert effects_timeline[1]["has_checkpoint"] == 1


def test_cli_sql_check_run_and_trace_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI executes SQL, validates definitions, runs live tool agents, and renders traces."""
    monkeypatch.setenv("TEST_API_KEY", "cli-test-placeholder")
    tools_file = tmp_path / "my_tools.py"
    tools_file.write_text(
        "from agent_sql.handlers import tool\n\n"
        "@tool\n"
        "def mul(a: int, b: int) -> int:\n"
        '    """Multiply two numbers."""\n'
        "    return a * b\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "cli.db"

    def api_responder(
        _path: str, _headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        if payload["messages"][-1]["role"] == "user":
            return (
                200,
                {},
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_mul",
                                        "type": "function",
                                        "function": {"name": "mul", "arguments": '{"a":6,"b":7}'},
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"total_tokens": 11},
                },
            )
        return (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"Answer={payload['messages'][-1]['content']}",
                        }
                    }
                ],
                "usage": {"total_tokens": 5},
            },
        )

    with local_http_server(api_responder) as (base_url, _log):
        setup_sql = tmp_path / "setup.sql"
        setup_sql.write_text(
            "INSERT INTO models (id, provider, model_name, base_url, api_key_env)\n"
            f"VALUES ('primary', 'test', 'test-model', '{base_url}', 'TEST_API_KEY');\n"
            "INSERT INTO agents (id, kind, model_id, instruction)\n"
            "VALUES ('calc', 'llm', 'primary', 'Use mul.');\n",
            encoding="utf-8",
        )
        assert cli_main(["--db", str(db_path), "sql", "--file", str(setup_sql)]) == 0
        assert cli_main(["--db", str(db_path), "check"]) == 0
        assert "ok (1 agents, 1 models, 0 tools)" in capsys.readouterr().out

        rc = cli_main(
            [
                "run",
                "--db",
                str(db_path),
                "calc",
                "multiply 6 and 7",
                "--tools",
                str(tools_file),
                "--bind-tools",
                "--stream",
                "--no-color",
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert captured.out.strip() == "Answer=42"
        assert "effect  http.post(test-model)" in captured.err
        assert "effect  py.call(mul)" in captured.err
        assert "done  tokens=16" in captured.err

    # Structured JSON input passes straight into t1.input, and `trace` / `runs` inspect it.
    assert (
        cli_main(["--db", str(db_path), "sql", "SELECT id, kind FROM agents ORDER BY id"]) == 0
    )
    sql_out = capsys.readouterr().out
    assert "calc" in sql_out

    assert cli_main(["--db", str(db_path), "trace", "--no-color"]) == 0
    trace_out = capsys.readouterr().out
    assert "run #1" in trace_out
    assert "py.call(mul) -> ok" in trace_out
    assert "result: Answer=42" in trace_out

    assert cli_main(["--db", str(db_path), "trace", "1", "--json"]) == 0
    trace_json = json.loads(capsys.readouterr().out)
    assert trace_json["summary"]["run_id"] == 1
    assert trace_json["summary"]["status"] == "done"

    assert (
        cli_main(
            [
                "--db",
                str(db_path),
                "sql",
                "SELECT run_id, agent_id, model_name, status FROM run_summary",
                "--no-color",
            ]
        )
        == 0
    )
    runs_out = capsys.readouterr().out
    assert "calc" in runs_out
    assert "test-model" in runs_out

    # Invalid definitions fail `check` cleanly with exit code 1.
    assert (
        cli_main(
            ["--db", str(db_path), "sql", "INSERT INTO agents (id, kind) VALUES ('broken', 'llm')"]
        )
        == 0
    )
    assert cli_main(["--db", str(db_path), "check", "--no-color"]) == 1
    assert "broken" in capsys.readouterr().err


def test_public_package_exports() -> None:
    """Top-level `agent_sql` package exports the documented Python API."""
    import agent_sql

    for sym in (
        "RunResult",
        "Tick",
        "ToolRegistry",
        "connect_db",
        "connect_readonly_db",
        "open_db",
        "run_agent",
        "run_kernel",
        "tool",
    ):
        assert hasattr(agent_sql, sym)


def test_scoped_preflight_allows_unrelated_broken_rows_and_blocks_unsupported_kind(
    tmp_path: Path,
) -> None:
    """Preflight rejects unsupported target agent kinds while ignoring unrelated broken rows."""
    db_path = tmp_path / "scoped.db"
    with closing(open_db(db_path)) as conn:
        seed_model(conn, model_id="primary", model_name="test-model")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('assistant', 'llm', 'primary')"
        )
        # Unrelated broken definitions in the same DB:
        conn.execute("INSERT INTO agents (id, kind) VALUES ('other_broken', 'llm')")
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("INSERT INTO agents (id, kind) VALUES ('graph_agent', 'graph')")
        conn.execute("PRAGMA ignore_check_constraints = OFF")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('sql_srv', 'sql')")
        conn.execute("INSERT INTO tools (server_id, name, body) VALUES ('sql_srv', 'bad', '')")
        conn.commit()

    # Running valid 'assistant' succeeds despite unrelated errors in the DB.
    outcome = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "hi"},
        handlers={"http.post": lambda _a: llm_http_ok("ok")},
        install_sigint=False,
    )
    assert outcome.status == "done"

    # Running unsupported 'graph_agent' fails preflight even with custom http.post handler.
    with pytest.raises(ValueError, match="not implemented yet"):
        run_agent(
            db_path,
            agent_id="graph_agent",
            input_data={"prompt": "hi"},
            handlers={"http.post": lambda _a: llm_http_ok("ok")},
            install_sigint=False,
        )

    # Full-DB `agent-sql check` still catches the unrelated broken rows.
    assert cli_main(["--db", str(db_path), "check", "--no-color"]) == 1


def test_cli_entrypoints_help() -> None:
    """Installed `agent-sql` script and `python -m agent_sql` both launch cleanly."""
    script_path = Path(sys.executable).with_name("agent-sql")
    assert script_path.is_file()
    proc_script = subprocess.run(  # noqa: S603
        [str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_script.returncode == 0
    assert "agent-sql" in proc_script.stdout

    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc_mod = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "agent_sql", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_mod.returncode == 0
    assert "agent-sql" in proc_mod.stdout


def test_schema_v4_tables_and_constraints() -> None:
    """Schema v4 defaults agents.kind='llm' and validates agent_tools safely without MCP FK."""
    import sqlite3

    with closing(open_db()) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        conn.execute("INSERT INTO agents (id) VALUES ('default_llm')")
        assert (
            conn.execute("SELECT kind FROM agents WHERE id = 'default_llm'").fetchone()[0] == "llm"
        )
        conn.execute("INSERT INTO agents (id, kind) VALUES ('parent', 'sequential')")
        conn.execute("INSERT INTO agents (id, kind) VALUES ('child', 'llm')")
        conn.execute("INSERT INTO agents (id, kind) VALUES ('sub', 'llm')")

        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id, condition)"
            " VALUES ('parent', 0, 'child', '{\"path\":\"$.ok\",\"op\":\"=\",\"value\":true}')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO agent_children (parent_id, position, child_id)"
                " VALUES ('parent', -1, 'child')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO agent_children (parent_id, position, child_id)"
                " VALUES ('parent', 0, 'sub')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO agent_children (parent_id, position, child_id, condition)"
                " VALUES ('parent', 1, 'sub', 'not-json')"
            )

        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('child', 'sub')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('child', 'sub')"
            )

        # Relaxed FK allows explicit/wildcard MCP bindings with zero tools rows,
        # while still enforcing identifier safety and flagging unknown python/sql tools.
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('mcp_srv', 'mcp', '{\"url\":\"http://mcp.local/mcp\"}')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py_srv', 'python')")
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('child', 'mcp_srv', 'remote_tool')"
        )
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('child', 'mcp_srv', NULL)"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
                " VALUES ('child', 'mcp_srv', 'bad.name')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
                " VALUES ('child', 'mcp_srv', '')"
            )
        mcp_errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("empty_tool_server_binding", "child->mcp_srv") not in mcp_errs
        assert ("agent_unknown_tool", "child") not in mcp_errs

        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('child', 'py_srv', 'ghost')"
        )
        all_errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("agent_unknown_tool", "child") in all_errs
        scoped_errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors"
                " WHERE root_agent_id = 'parent'"
            ).fetchall()
        }
        assert ("agent_unknown_tool", "child") in scoped_errs
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM agent_definition_errors WHERE root_agent_id = 'default_llm'"
                " AND kind = 'agent_unknown_tool'"
            ).fetchone()[0]
            == 0
        )

        run_id = int(
            conn.execute("INSERT INTO runs (agent_id) VALUES ('child') RETURNING id").fetchone()[0]
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO runs (agent_id, session_id) VALUES ('child', '')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO runs (agent_id, messages) VALUES ('child', '{}')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO runs (agent_id, messages) VALUES ('child', '{bad')")
        conn.execute("INSERT INTO runs (agent_id, messages) VALUES ('child', '[]')")
        conn.execute(
            "INSERT INTO trace (run_id, tick, seq, status, phase, contexts)"
            " VALUES (?, 0, 1, 'running', 'sched', '{\"t1\":{}}')",
            (run_id,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO trace (run_id, tick, seq, status, phase, contexts)"
                " VALUES (?, 1, 1, 'running', 'sched', '{bad')",
                (run_id,),
            )


def test_agent_definition_errors_checks_reachable_children_and_cycles(tmp_path: Path) -> None:
    """agent_definition_errors traverses agent_children and agent_subagents without looping."""
    db_path = tmp_path / "reachable.db"
    with closing(open_db(db_path)) as conn:
        seed_model(conn, model_id="primary", model_name="test-model")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('root', 'llm', 'primary')")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('mid', 'llm', 'primary')")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('leaf', 'llm', NULL)")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('unrelated', 'llm', 'missing')"
        )
        # Include a cycle mid -> root and a nested subagent -> child path.
        conn.execute("INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('root', 'mid')")
        conn.execute("INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('mid', 'root')")
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id) VALUES ('mid', 0, 'leaf')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('sql_srv', 'sql')")
        conn.execute("INSERT INTO tools (server_id, name, body) VALUES ('sql_srv', 'q', ' ')")
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('leaf', 'sql_srv', 'q')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'ghost')"
        )
        conn.commit()

        rows = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors"
            " WHERE root_agent_id = 'root' ORDER BY kind, entity_id"
        ).fetchall()
        found = {(r["kind"], r["entity_id"]) for r in rows}

        assert ("agent_unknown_model", "leaf") in found
        assert ("sql_tool_missing_body", "sql_srv.q") in found
        assert ("invalid_setting", "default_model") in found
        assert ("agent_unknown_model", "unrelated") not in found

    with pytest.raises(ValueError, match="sql_srv.q"):
        run_agent(
            db_path,
            agent_id="root",
            input_data={"prompt": "hi"},
            handlers={"http.post": lambda _a: llm_http_ok("ok")},
            install_sigint=False,
        )


def test_trace_timeline_isolates_run_local_effect_ids(tmp_path: Path) -> None:
    """trace_timeline joins effects by (run_id, effect_id) so runs sharing `e2` never mix."""
    db_path = tmp_path / "timeline_multi.db"
    with closing(open_db(db_path)) as conn:
        seed_model(conn, model_id="primary", model_name="test-model")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('assistant', 'llm', 'primary')"
        )
        conn.commit()

    r1 = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "ok"},
        handlers={"http.post": lambda _a: llm_http_ok("done")},
        install_sigint=False,
    )
    r2 = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "fail"},
        handlers={"http.post": lambda _a: llm_http_err("boom")},
        install_sigint=False,
    )

    with closing(connect_db(db_path)) as conn:
        t1 = conn.execute(
            "SELECT effect_summary FROM trace_timeline WHERE run_id = ? AND phase = 'effect'",
            (r1.run_id,),
        ).fetchone()
        t2 = conn.execute(
            "SELECT effect_summary FROM trace_timeline WHERE run_id = ? AND phase = 'effect'",
            (r2.run_id,),
        ).fetchone()
        assert t1["effect_summary"] == "e2 http.post(test-model) -> ok"
        assert t2["effect_summary"] == "e2 http.post(test-model) -> err"


def test_readonly_cli_inspection_and_missing_db_guard(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """check/trace open DBs read-only and fail without creating missing files."""
    import sqlite3

    from agent_sql.host.db import connect_readonly_db

    missing = tmp_path / "does_not_exist.db"
    for cmd in (["check"], ["trace"]):
        rc = cli_main(["--db", str(missing), *cmd, "--no-color"])
        assert rc == 1
        assert "not found" in capsys.readouterr().err
        assert not missing.exists()

    uninit = tmp_path / "uninit.db"
    with closing(sqlite3.connect(uninit)) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.commit()
    with pytest.raises(RuntimeError, match="Unsupported schema version 0"):
        connect_readonly_db(uninit)

    ro_db = tmp_path / "readonly.db"
    with closing(open_db(ro_db)) as conn:
        seed_model(conn, model_id="primary", model_name="test-model")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a', 'llm', 'primary')")
        conn.commit()
    run_agent(
        ro_db,
        agent_id="a",
        input_data={"prompt": "hi"},
        handlers={"http.post": lambda _a: llm_http_ok("ok")},
        install_sigint=False,
    )

    ro_db.chmod(0o444)
    try:
        assert cli_main(["--db", str(ro_db), "check", "--no-color"]) == 0
        assert cli_main(["--db", str(ro_db), "trace", "--no-color"]) == 0
    finally:
        ro_db.chmod(0o644)


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("SELECT 1; SELECT 2;", ["SELECT 1;", "SELECT 2;"]),
        ("SELECT 1", ["SELECT 1"]),
        ("SELECT 'a;b''c;d' AS s; SELECT 2;", ["SELECT 'a;b''c;d' AS s;", "SELECT 2;"]),
        ('SELECT 1 AS "a;b"; SELECT 2 AS `c;d`;', ['SELECT 1 AS "a;b";', "SELECT 2 AS `c;d`;"]),
        ("SELECT 1 AS [a;b]; -- trailing; comment\n/* block; */", ["SELECT 1 AS [a;b];"]),
        ("-- line; comment\nSELECT 1; /* block; */ SELECT 2", [
            "-- line; comment\nSELECT 1;",
            "/* block; */ SELECT 2",
        ]),
        (
            "CREATE TRIGGER t AFTER INSERT ON a BEGIN SELECT 1; SELECT 2; END; SELECT 3;",
            [
                "CREATE TRIGGER t AFTER INSERT ON a BEGIN SELECT 1; SELECT 2; END;",
                "SELECT 3;",
            ],
        ),
        ("   -- only comment\n   /* and block */  ", []),
        ("SELECT 1;; SELECT 2;", ["SELECT 1;", "SELECT 2;"]),
        ("-- c\n;SELECT 1;", ["SELECT 1;"]),
        (
            "SELECT '-- not comment'; SELECT '/* also not */';",
            ["SELECT '-- not comment';", "SELECT '/* also not */';"],
        ),
    ],
)
def test_split_sql_statements(script: str, expected: list[str]) -> None:
    from agent_sql.host.db import split_sql_statements

    assert split_sql_statements(script) == expected


def test_cli_sql_multi_statement_select_and_atomic_tools_rollback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """agent-sql sql prints all SELECT results and rolls back --tools on partial failure."""
    db_path = tmp_path / "multi.db"

    rc = cli_main(["--db", str(db_path), "sql", "SELECT 1 AS a; SELECT 2 AS b;", "--no-color"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "a" in out and "1" in out and "b" in out and "2" in out

    sql_ins = "INSERT INTO agents (id, kind) VALUES ('a1', 'call'); SELECT id FROM agents;"
    assert cli_main(["--db", str(db_path), "sql", sql_ins, "--no-color"]) == 0
    assert "a1" in capsys.readouterr().out

    tools_file = tmp_path / "rollback_tools.py"
    tools_file.write_text(
        "from agent_sql.handlers import tool\n\n"
        "@tool\n"
        "def sample_fn(x: int) -> int:\n"
        '    """Sample tool."""\n'
        "    return x\n",
        encoding="utf-8",
    )
    bad_db = tmp_path / "rollback.db"
    rc = cli_main(
        [
            "--db",
            str(bad_db),
            "sql",
            "--tools",
            str(tools_file),
            "INSERT INTO agents (id, kind) VALUES ('a1', 'call'); INVALID SQL HERE;",
            "--no-color",
        ]
    )
    assert rc == 1
    with closing(connect_db(bad_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM tools").fetchone()[0] == 0


@pytest.mark.parametrize("bad_path", ["", "   "])
@pytest.mark.parametrize("fn_name", ["connect_db", "open_db", "connect_readonly_db"])
def test_empty_db_path_rejected_by_db_helpers(bad_path: str, fn_name: str) -> None:
    """Reject empty/whitespace DB paths instead of opening a silent SQLite temp DB."""
    from agent_sql.host import db as db_mod

    with pytest.raises(ValueError, match="Database path must not be empty"):
        getattr(db_mod, fn_name)(bad_path)


@pytest.mark.parametrize(
    "sub_argv",
    [
        ["sql", "SELECT 1"],
        ["check"],
        ["run", "assistant"],
        ["trace"],
        ["discover"],
    ],
)
def test_cli_rejects_empty_db_flag(
    sub_argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every CLI command fails cleanly on --db '' with a clear error message."""
    rc = cli_main(["--db", "", "--no-color", *sub_argv])
    assert rc == 1
    assert "Database path must not be empty" in capsys.readouterr().err


def test_cli_empty_env_db_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty AGENT_SQL_DB env var falls back to agent.db."""
    from agent_sql.host.cli import _build_parser

    monkeypatch.setenv("AGENT_SQL_DB", "")
    assert _build_parser().parse_args(["check"]).db == "agent.db"
