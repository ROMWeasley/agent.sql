"""Tests for `call`, `human`, and built-in `io.emit` execution in `kernel.sql`."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import (
    GEMINI_HYDROGEN_MODEL,
    HumanAskHandler,
    IoEmitHandler,
    make_py_call_handler,
    register_google_model,
    tool,
)
from agent_sql.host.cli import main as cli_main
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _add_call_agent(
    conn: sqlite3.Connection,
    agent_id: str,
    config: dict[str, Any],
    *,
    instruction: str = "",
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, instruction, config) VALUES (?, 'call', ?, ?)",
        (agent_id, instruction, json.dumps(config)),
    )


def _add_human_agent(
    conn: sqlite3.Connection,
    agent_id: str,
    *,
    instruction: str = "",
    config: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, instruction, config) VALUES (?, 'human', ?, ?)",
        (agent_id, instruction, json.dumps(config or {})),
    )


def test_call_python_tool_explicit_args_and_timeout() -> None:
    """call agent emits an 8-tick py.call with explicit arguments and timeout_s."""

    @tool
    def mul(a: int, b: int) -> int:
        return a * b

    registry = make_py_call_handler([mul])
    calls: list[list[dict[str, Any]]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        calls.append(effects)
        eff = effects[0]
        return {eff["id"]: registry(eff["args"])}

    with closing(open_db()) as conn:
        registry.sync_to_db(conn)
        _add_call_agent(
            conn,
            "multiplier",
            {"tool": "mul", "arguments": {"a": 6, "b": 7}, "timeout_s": 15},
        )
        ticks = list(
            run_kernel(
                conn,
                agent_id="multiplier",
                input_data={"unused": 99},
                sys_fn=fake_sys,
            )
        )

    assert [t.phase for t in ticks] == [
        "sched",
        "call_step",
        "sched",
        "effect",
        "sched",
        "call_step",
        "sched",
        "halt",
    ]
    assert calls == [
        [
            {
                "id": "e2",
                "op": "py.call",
                "timeout_s": 15,
                "args": {"server": "python", "name": "mul", "arguments": {"a": 6, "b": 7}},
            }
        ]
    ]
    last = ticks[-1]
    assert last.status == "done"
    assert last.completions == {}
    assert last.tasks["t1"]["result"] == 42
    assert "messages" not in last.contexts["t1"]
    assert last.contexts["t1"]["input"] == {"unused": 99}


def test_call_arguments_omitted_vs_empty_object() -> None:
    """Omitting config.arguments forwards input; explicit {} passes {} instead of input."""
    seen: dict[str, dict[str, Any]] = {}

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        seen[eff["args"]["name"]] = eff["args"]["arguments"]
        return {eff["id"]: {"ok": True, "value": "ok"}}

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('python', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', 't_omit')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', 't_empty')")
        _add_call_agent(conn, "omit_agent", {"tool": "t_omit"})
        _add_call_agent(conn, "empty_agent", {"tool": "t_empty", "arguments": {}})

        list(
            run_kernel(
                conn,
                agent_id="omit_agent",
                input_data={"x": 1, "y": "hi"},
                sys_fn=fake_sys,
            )
        )
        list(
            run_kernel(
                conn,
                agent_id="empty_agent",
                input_data={"x": 1, "y": "hi"},
                sys_fn=fake_sys,
            )
        )

    assert seen["t_omit"] == {"x": 1, "y": "hi"}
    assert seen["t_empty"] == {}


@pytest.mark.parametrize(
    "payload",
    [
        None,
        True,
        False,
        0,
        42,
        3.14,
        "hello",
        '{"a":1}',
        [1, None, True, False],
        {"k": None, "b": True, "f": False, "s": "x"},
    ],
)
def test_call_preserves_strict_json_return_types(tmp_path: Path, payload: Any) -> None:
    """call_step completion preserves strict JSON types in both run_kernel and run_agent."""
    db_path = tmp_path / "types.db"
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('python', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', 'echo_val')")
        _add_call_agent(conn, "caller", {"tool": "echo_val"})
        conn.commit()

        ticks = list(
            run_kernel(
                conn,
                agent_id="caller",
                input_data={},
                sys_fn=lambda e: {e[0]["id"]: {"ok": True, "value": payload}},
            )
        )
    assert ticks[-1].status == "done"
    assert _strict_equal(ticks[-1].tasks["t1"]["result"], payload)

    outcome = run_agent(
        db_path,
        agent_id="caller",
        input_data={},
        handlers={"py.call": lambda _a: {"ok": True, "value": payload}},
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert _strict_equal(outcome.result, payload)


def test_call_multi_server_resolution_and_ambiguity() -> None:
    """Multi-server tool names fail when ambiguous and resolve via server or agent_tools."""
    sys_calls = 0

    def counting_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal sys_calls
        sys_calls += 1
        eff = effects[0]
        return {eff["id"]: {"ok": True, "value": eff["args"]["server"]}}

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('s1', 'python')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('s2', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('s1', 'ping')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('s2', 'ping')")
        _add_call_agent(conn, "ambig", {"tool": "ping"})
        _add_call_agent(conn, "by_server", {"tool": "ping", "server": "s2"})
        _add_call_agent(conn, "by_binding", {"tool": "ping"})
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('by_binding', 's2', 'ping')"
        )
        _add_call_agent(conn, "ambig_bound", {"tool": "ping"})
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('ambig_bound', 's1', NULL)"
        )
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('ambig_bound', 's2', 'ping')"
        )

        ambig_ticks = list(run_kernel(conn, agent_id="ambig", input_data={}, sys_fn=counting_sys))
        ambig_bound_ticks = list(
            run_kernel(conn, agent_id="ambig_bound", input_data={}, sys_fn=counting_sys)
        )
        assert sys_calls == 0
        assert ambig_ticks[-1].status == "failed"
        assert "Ambiguous tool" in ambig_ticks[-1].tasks["t1"]["result"]["error"]
        assert ambig_bound_ticks[-1].status == "failed"
        assert "Ambiguous tool" in ambig_bound_ticks[-1].tasks["t1"]["result"]["error"]

        srv_ticks = list(
            run_kernel(conn, agent_id="by_server", input_data={}, sys_fn=counting_sys)
        )
        bind_ticks = list(
            run_kernel(conn, agent_id="by_binding", input_data={}, sys_fn=counting_sys)
        )
        assert srv_ticks[-1].status == "done"
        assert srv_ticks[-1].tasks["t1"]["result"] == "s2"
        assert bind_ticks[-1].status == "done"
        assert bind_ticks[-1].tasks["t1"]["result"] == "s2"
        assert sys_calls == 2


def test_call_builtin_io_emit_precedence_and_no_default_model_snapshot(tmp_path: Path) -> None:
    """Built-in io.emit needs no tools rows, respects arg precedence, and skips default_model."""
    emitted: list[str] = []
    db_path = tmp_path / "emit.db"
    with closing(open_db(db_path)) as conn:
        register_google_model(
            conn,
            model_id="gemini",
            model_name=GEMINI_HYDROGEN_MODEL,
            set_default=True,
        )
        _add_call_agent(
            conn,
            "emit_args",
            {"op": "io.emit", "arguments": {"text": "from-args"}},
            instruction="ignored",
        )
        _add_call_agent(conn, "emit_instr", {"op": "io.emit"}, instruction="from-instr")
        _add_call_agent(conn, "emit_input", {"op": "io.emit"})
        conn.commit()

    io_handler = IoEmitHandler(output_fn=emitted.append)
    for agent_id, data in (
        ("emit_args", {"text": "from-input"}),
        ("emit_instr", {"text": "from-input"}),
        ("emit_input", {"text": "from-input"}),
    ):
        outcome = run_agent(
            db_path,
            agent_id=agent_id,
            input_data=data,
            handlers={"io.emit": io_handler},
            install_sigint=False,
        )
        assert outcome.status == "done"
        assert outcome.result is None

    assert emitted == ["from-args", "from-instr", "from-input"]

    with closing(connect_db(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0
        summaries = conn.execute(
            "SELECT agent_id, model_name, effect_count FROM run_summary ORDER BY run_id"
        ).fetchall()
        assert [(r["agent_id"], r["model_name"], r["effect_count"]) for r in summaries] == [
            ("emit_args", None, 1),
            ("emit_instr", None, 1),
            ("emit_input", None, 1),
        ]
        defs = json.loads(conn.execute("SELECT definitions FROM runs LIMIT 1").fetchone()[0])
        assert defs["model"] is None


def test_human_agent_prompt_precedence_timeout_and_run_agent(tmp_path: Path) -> None:
    """human agent emits human.ask with instruction > config.prompt > input.prompt > ''."""
    seen: list[dict[str, Any]] = []
    db_path = tmp_path / "human.db"
    with closing(open_db(db_path)) as conn:
        _add_human_agent(
            conn,
            "h_instr",
            instruction="instr prompt",
            config={"prompt": "cfg prompt", "timeout_s": 5.5},
        )
        _add_human_agent(conn, "h_cfg", config={"prompt": "cfg prompt"})
        _add_human_agent(conn, "h_input")
        _add_human_agent(conn, "h_empty")
        conn.commit()

    def fake_ask(prompt: str) -> str:
        seen.append({"prompt": prompt})
        return f"reply:{prompt}"

    ask_handler = HumanAskHandler(input_fn=fake_ask)
    for agent_id, data, expected_prompt in (
        ("h_instr", {"prompt": "in prompt"}, "instr prompt"),
        ("h_cfg", {"prompt": "in prompt"}, "cfg prompt"),
        ("h_input", {"prompt": "in prompt"}, "in prompt"),
        ("h_empty", {}, ""),
    ):
        outcome = run_agent(
            db_path,
            agent_id=agent_id,
            input_data=data,
            handlers={"human.ask": ask_handler},
            install_sigint=False,
        )
        assert outcome.status == "done"
        assert outcome.result == f"reply:{expected_prompt}"

    with closing(connect_db(db_path)) as conn:
        ticks = list(
            run_kernel(
                conn,
                agent_id="h_instr",
                input_data={},
                sys_fn=lambda e: {
                    e[0]["id"]: {"ok": True, "value": f"t={e[0].get('timeout_s')}"}
                },
            )
        )
    assert ticks[3].pending[0]["timeout_s"] == 5.5
    assert ticks[-1].tasks["t1"]["result"] == "t=5.5"


def test_call_and_human_errors_become_failed_without_spurious_sys_calls() -> None:
    """Handler ok=false and invalid runtime configs fail the task cleanly."""
    sys_calls = 0

    def counting_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal sys_calls
        sys_calls += 1
        return {effects[0]["id"]: {"ok": False, "error": "handler boom"}}

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('mcp_srv', 'mcp')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('mcp_srv', 'q')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('python', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', 'ok_tool')")
        _add_call_agent(conn, "bad_empty", {})
        _add_call_agent(conn, "bad_both", {"op": "io.emit", "tool": "ok_tool"})
        _add_call_agent(conn, "bad_op", {"op": "evil.op"})
        _add_call_agent(conn, "bad_args", {"op": "io.emit", "arguments": [1, 2]})
        _add_call_agent(conn, "bad_tool", {"tool": "missing"})
        _add_call_agent(conn, "bad_mcp", {"tool": "q"})
        _add_call_agent(conn, "bad_timeout", {"op": "io.emit", "timeout_s": 0})
        _add_human_agent(conn, "bad_human", config={"prompt": 123})
        _add_call_agent(conn, "handler_fail", {"tool": "ok_tool"})

        for agent_id, expected_err in (
            ("bad_empty", "requires config.tool or config.op"),
            ("bad_both", "both config.op and config.tool"),
            ("bad_op", "Unsupported call op"),
            ("bad_args", "must be a JSON object"),
            ("bad_tool", "Unknown tool"),
            ("bad_mcp", "Unsupported tool server kind: mcp"),
            ("bad_timeout", "timeout_s must be a positive number"),
            ("bad_human", "prompt must be a string"),
        ):
            ticks = list(run_kernel(conn, agent_id=agent_id, input_data={}, sys_fn=counting_sys))
            assert ticks[-1].status == "failed"
            assert expected_err in ticks[-1].tasks["t1"]["result"]["error"]

        assert sys_calls == 0

        fail_ticks = list(
            run_kernel(conn, agent_id="handler_fail", input_data={}, sys_fn=counting_sys)
        )
        assert sys_calls == 1
        assert fail_ticks[-1].status == "failed"
        assert fail_ticks[-1].tasks["t1"]["result"] == {"error": "handler boom"}


def test_definition_errors_and_view_upgrade(tmp_path: Path) -> None:
    """definition_errors catches call/human misconfigs and open_db upgrades stale views."""
    db_path = tmp_path / "views.db"
    with closing(open_db(db_path)) as conn:
        # Simulate an older v2 DB whose definition_errors view predates call/human support.
        conn.execute("DROP VIEW agent_definition_errors")
        conn.execute("DROP VIEW definition_errors")
        conn.execute(
            "CREATE VIEW definition_errors AS"
            " SELECT 'agent_unsupported_kind' AS kind, id AS entity_id, 'old' AS message"
            " FROM agents WHERE kind != 'llm'"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('ok_emit', 'call', '{\"op\":\"io.emit\"}')"
        )
        conn.commit()

    with closing(open_db(db_path)) as conn:
        # Re-opening refreshes views cleanly.
        assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('p1', 'python')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('p2', 'python')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('mcp1', 'mcp')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('p1', 'dup')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('p2', 'dup')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('mcp1', 'q')")

        _add_call_agent(conn, "c_empty", {})
        _add_call_agent(conn, "c_both", {"op": "io.emit", "tool": "dup"})
        _add_call_agent(conn, "c_op", {"op": "nope"})
        _add_call_agent(conn, "c_tool_type", {"tool": 42})
        _add_call_agent(conn, "c_srv_type", {"tool": "dup", "server": ""})
        _add_call_agent(conn, "c_args", {"op": "io.emit", "arguments": "x"})
        _add_call_agent(conn, "c_timeout", {"op": "io.emit", "timeout_s": -1})
        _add_call_agent(conn, "c_unknown", {"tool": "ghost"})
        _add_call_agent(conn, "c_ambig", {"tool": "dup"})
        _add_call_agent(conn, "c_mcp", {"tool": "q"})
        _add_human_agent(conn, "h_prompt", config={"prompt": False})
        _add_human_agent(conn, "h_timeout", config={"timeout_s": "5"})
        conn.commit()

        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("call_invalid_config", "c_empty") in found
        assert ("call_invalid_config", "c_both") in found
        assert ("call_invalid_config", "c_op") in found
        assert ("call_invalid_config", "c_tool_type") in found
        assert ("call_invalid_config", "c_srv_type") in found
        assert ("call_invalid_config", "c_args") in found
        assert ("call_invalid_config", "c_timeout") in found
        assert ("call_unknown_tool", "c_unknown") in found
        assert ("call_ambiguous_tool", "c_ambig") in found
        assert ("call_unsupported_tool_server", "c_mcp") in found
        assert ("human_invalid_config", "h_prompt") in found
        assert ("human_invalid_config", "h_timeout") in found

        scoped = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors"
                " WHERE root_agent_id = 'c_ambig'"
            ).fetchall()
        }
        assert scoped == {("call_ambiguous_tool", "c_ambig")}


def test_call_and_human_keep_coroutine_plan_and_jsonb_contexts() -> None:
    """EXPLAIN QUERY PLAN stays CO-ROUTINE and contexts stays JSONB blob on every tick."""
    base_sql = load_kernel_sql()
    outer_marker = (
        "SELECT tick, seq, status, phase, active_task, tasks,"
        " json(contexts) AS contexts, pending, completions, usage\nFROM world;"
    )
    probe_sql = base_sql.replace(
        outer_marker,
        "SELECT tick, phase, status, typeof(contexts) AS ctx_type, json(contexts) AS ctx\n"
        "FROM world;",
    )

    with closing(open_db()) as conn:
        _add_call_agent(conn, "emitter", {"op": "io.emit"}, instruction="hi")
        _add_human_agent(conn, "asker", instruction="name?")
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps({e["id"]: {"ok": True, "value": "ok"} for e in json.loads(p)}),
        )

        for agent_id in ("emitter", "asker"):
            plan = conn.execute(
                "\n".join(("EXPLAIN QUERY PLAN", base_sql)),
                {"agent_id": agent_id, "input": "{}", "seed_messages": "[]"},
            ).fetchall()
            top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
            assert "CO-ROUTINE" in top_level
            assert "USE TEMP B-TREE" not in top_level
            assert "MATERIALIZE" not in top_level

            rows = conn.execute(
                probe_sql, {"agent_id": agent_id, "input": "{}", "seed_messages": "[]"}
            ).fetchall()
            assert len(rows) == 8
            assert all(r["ctx_type"] == "blob" for r in rows)
            assert all("messages" not in json.loads(r["ctx"])["t1"] for r in rows)
            assert rows[-1]["status"] == "done"


def test_cli_check_run_and_trace_for_call_agent(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """agent-sql check/run/trace work end-to-end for a call agent without any LLM model."""
    tools_file = tmp_path / "calc_tools.py"
    tools_file.write_text(
        "from agent_sql.handlers import tool\n\n"
        "@tool\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "call_cli.db"

    assert (
        cli_main(
            [
                "--db",
                str(db_path),
                "sql",
                "INSERT INTO agents (id, kind, config)"
                " VALUES ('adder', 'call', '{\"tool\":\"add\"}');",
                "--tools",
                str(tools_file),
            ]
        )
        == 0
    )
    assert cli_main(["--db", str(db_path), "check", "--no-color"]) == 0
    assert "ok (1 agents, 0 models, 1 tools)" in capsys.readouterr().out

    rc = cli_main(
        [
            "--db",
            str(db_path),
            "run",
            "adder",
            '{"a":19,"b":23}',
            "--tools",
            str(tools_file),
            "--stream",
            "--no-color",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "42"
    assert "effect  py.call(add)" in captured.err

    assert cli_main(["--db", str(db_path), "trace", "--no-color"]) == 0
    trace_out = capsys.readouterr().out
    assert "run #1" in trace_out
    assert "py.call(add) -> ok" in trace_out
    assert "result: 42" in trace_out
