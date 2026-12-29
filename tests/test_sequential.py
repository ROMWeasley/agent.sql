"""Tests for the `sequential` composite agent engine in `kernel.sql`."""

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


def _add_agent(
    conn: sqlite3.Connection,
    agent_id: str,
    kind: str,
    *,
    model_id: str | None = None,
    instruction: str = "",
    output_key: str | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, output_key, config)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (agent_id, kind, model_id, instruction, output_key, json.dumps(config or {})),
    )


def _add_child(
    conn: sqlite3.Connection,
    parent_id: str,
    position: int,
    child_id: str,
    *,
    condition: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agent_children (parent_id, position, child_id, condition)"
        " VALUES (?, ?, ?, ?)",
        (parent_id, position, child_id, json.dumps(condition) if condition is not None else None),
    )


def test_sequential_mixed_children_positions_scope_and_pruning() -> None:
    """Children run in position order, propagate scope via output_key, and prune contexts."""

    @tool
    def echo_scope(prompt: str = "", answer: str = "", note: str = "") -> dict[str, Any]:
        return {"seen_prompt": prompt, "seen_answer": answer, "seen_note": note}

    registry = make_py_call_handler([echo_scope])
    order: list[str] = []
    llm_turn = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal llm_turn
        eff = effects[0]
        op = eff["op"]
        order.append(op)
        if op == "human.ask":
            assert eff["args"]["prompt"] == "Ask?"
            return {eff["id"]: {"ok": True, "value": "user-ans"}}
        if op == "io.emit":
            assert eff["args"] == {"prompt": "start", "answer": "user-ans"}
            return {eff["id"]: {"ok": True, "value": "ignored-emit"}}
        if op == "py.call":
            return {eff["id"]: registry(eff["args"])}
        assert op == "llm.chat"
        llm_turn += 1
        if llm_turn == 1:
            assert eff["args"]["messages"] == [
                {"role": "system", "content": "Summarize."},
                {"role": "user", "content": "start"},
            ]
            return {
                eff["id"]: {
                    "ok": True,
                    "value": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "echo_scope",
                                    "arguments": '{"prompt":"p","note":"n"}',
                                },
                            }
                        ],
                        "usage": {"total_tokens": 5},
                    },
                }
            }
        return {
            eff["id"]: {
                "ok": True,
                "value": {"content": "final", "usage": {"total_tokens": 3}},
            }
        }

    with closing(open_db()) as conn:
        registry.sync_to_db(conn)
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "ask", "human", instruction="Ask?", output_key="answer")
        _add_agent(conn, "emit", "call", config={"op": "io.emit"})  # no output_key
        _add_agent(conn, "call_step", "call", config={"tool": "echo_scope"}, output_key="checked")
        _add_agent(
            conn,
            "llm_step",
            "llm",
            model_id="m",
            instruction="Summarize.",
            output_key="summary",
        )
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('llm_step', 'python', 'echo_scope')"
        )
        # Non-contiguous positions verify ordinal `pc` indexing.
        _add_child(conn, "pipe", 10, "ask")
        _add_child(conn, "pipe", 20, "emit")
        _add_child(conn, "pipe", 30, "call_step")
        _add_child(conn, "pipe", 40, "llm_step")

        ticks = list(
            run_kernel(
                conn,
                agent_id="pipe",
                input_data={"prompt": "start"},
                sys_fn=fake_sys,
            )
        )

    assert order == ["human.ask", "io.emit", "py.call", "llm.chat", "py.call", "llm.chat"]
    last = ticks[-1]
    assert last.status == "done"
    assert last.phase == "halt"
    assert last.usage["tokens"] == 8
    expected_scope = {
        "prompt": "start",
        "answer": "user-ans",
        "checked": {"seen_prompt": "start", "seen_answer": "user-ans", "seen_note": ""},
        "summary": "final",
    }
    assert last.tasks["t1"]["result"] == expected_scope
    assert last.contexts == {"t1": {"scope": expected_scope}}
    # Child task rows remain in `tasks` with statuses intact; consumed results are cleared.
    child_statuses = {tid: t["status"] for tid, t in last.tasks.items() if tid != "t1"}
    assert list(child_statuses.values()) == ["done", "done", "done", "done"]
    assert all(t["result"] is None for tid, t in last.tasks.items() if tid != "t1")


@pytest.mark.parametrize(
    "payload",
    [
        None,
        True,
        False,
        0,
        3.14,
        "hello",
        '{"a":1}',
        [1, None, True, False],
        {"k": None, "b": True, "f": False},
    ],
)
def test_sequential_preserves_strict_json_types_and_overwrites_scope_key(payload: Any) -> None:
    """output_key preserves strict JSON types and overwrites prior keys in parent scope."""
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('python', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', 'produce')")
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "step1", "call", config={"tool": "produce"}, output_key="val")
        _add_agent(conn, "noop", "call", config={"op": "io.emit"})
        _add_child(conn, "pipe", 0, "step1")
        _add_child(conn, "pipe", 1, "noop")

        ticks = list(
            run_kernel(
                conn,
                agent_id="pipe",
                input_data={"val": "old", "keep": True},
                sys_fn=lambda e: {e[0]["id"]: {"ok": True, "value": payload}},
            )
        )

    last = ticks[-1]
    assert last.status == "done"
    result = last.tasks["t1"]["result"]
    assert _strict_equal(result["val"], payload)
    assert _strict_equal(result["keep"], True)


def test_sequential_nested_scope_isolation_and_pruning() -> None:
    """Nested sequential gets its own scope; outer only receives inner scope under output_key."""
    seen_args: dict[str, dict[str, Any]] = {}

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        name = eff["args"]["name"]
        seen_args[name] = eff["args"]["arguments"]
        return {eff["id"]: {"ok": True, "value": f"res:{name}"}}

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('python', 'python')")
        for name in ("inner_a", "outer_b"):
            conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', ?)", (name,))
        _add_agent(conn, "outer", "sequential")
        _add_agent(conn, "inner", "sequential", output_key="inner_out")
        _add_agent(conn, "inner_a", "call", config={"tool": "inner_a"}, output_key="secret")
        _add_agent(conn, "outer_b", "call", config={"tool": "outer_b"}, output_key="done_b")
        _add_child(conn, "outer", 0, "inner")
        _add_child(conn, "outer", 1, "outer_b")
        _add_child(conn, "inner", 0, "inner_a")

        ticks = list(run_kernel(conn, agent_id="outer", input_data={"seed": 1}, sys_fn=fake_sys))

    last = ticks[-1]
    assert last.status == "done"
    assert "secret" not in seen_args["outer_b"]
    assert seen_args["outer_b"] == {"seed": 1, "inner_out": {"seed": 1, "secret": "res:inner_a"}}
    assert list(last.contexts) == ["t1"]
    assert last.tasks["t1"]["result"] == {
        "seed": 1,
        "inner_out": {"seed": 1, "secret": "res:inner_a"},
        "done_b": "res:outer_b",
    }


def test_sequential_fail_fast_flat_and_nested() -> None:
    """Child failure stops before later siblings run, propagates error, and prunes context."""
    called: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        name = eff["args"]["name"]
        called.append(name)
        if name == "boom":
            return {eff["id"]: {"ok": False, "error": "step exploded"}}
        return {eff["id"]: {"ok": True, "value": "ok"}}

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('python', 'python')")
        for name in ("boom", "never"):
            conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', ?)", (name,))
        _add_agent(conn, "outer", "sequential")
        _add_agent(conn, "inner", "sequential", output_key="in_res")
        _add_agent(conn, "c_boom", "call", config={"tool": "boom"}, output_key="b")
        _add_agent(conn, "c_never", "call", config={"tool": "never"}, output_key="n")
        _add_child(conn, "inner", 0, "c_boom")
        _add_child(conn, "inner", 1, "c_never")
        _add_child(conn, "outer", 0, "inner")
        _add_child(conn, "outer", 1, "c_never")

        ticks = list(run_kernel(conn, agent_id="outer", input_data={}, sys_fn=fake_sys))

    assert called == ["boom"]
    last = ticks[-1]
    assert last.status == "failed"
    assert last.tasks["t1"]["result"] == {"error": "step exploded"}
    assert list(last.contexts) == ["t1"]


def test_sequential_definition_errors_and_runtime_bypass() -> None:
    """definition_errors catches empty/conditional sequential; bypassed runs do 0 sys() calls."""
    sys_calls = 0

    def counting_sys(_effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal sys_calls
        sys_calls += 1
        return {}

    with closing(open_db()) as conn:
        _add_agent(conn, "empty_seq", "sequential")
        _add_agent(conn, "cond_seq", "sequential")
        _add_agent(conn, "bad_parent", "sequential")
        _add_agent(conn, "ok_emit", "call", config={"op": "io.emit"})
        _add_agent(conn, "bad_child", "call", config={})
        _add_child(conn, "cond_seq", 0, "ok_emit")
        _add_child(conn, "cond_seq", 1, "ok_emit", condition={"path": "$.x", "op": "=", "value": 1})
        _add_child(conn, "bad_parent", 0, "bad_child")

        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("sequential_no_children", "empty_seq") in found
        assert ("sequential_child_condition", "cond_seq") in found
        assert ("call_invalid_config", "bad_child") in found

        scoped = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors"
                " WHERE root_agent_id = 'bad_parent'"
            ).fetchall()
        }
        assert scoped == {("call_invalid_config", "bad_child")}

        # Bypass preflight with run_kernel directly.
        empty_ticks = list(
            run_kernel(conn, agent_id="empty_seq", input_data={}, sys_fn=counting_sys)
        )
        cond_ticks = list(
            run_kernel(conn, agent_id="cond_seq", input_data={}, sys_fn=counting_sys)
        )

    assert sys_calls == 0
    assert empty_ticks[-1].status == "failed"
    assert "at least one child" in empty_ticks[-1].tasks["t1"]["result"]["error"]
    assert cond_ticks[-1].status == "failed"
    assert "cannot have a condition" in cond_ticks[-1].tasks["t1"]["result"]["error"]


def test_sequential_keeps_coroutine_plan_and_jsonb_contexts() -> None:
    """EXPLAIN QUERY PLAN stays CO-ROUTINE and contexts stays JSONB blob on every tick."""
    base_sql = load_kernel_sql()
    outer_marker = (
        "SELECT tick, seq, status, phase, active_task, tasks,"
        " json(contexts) AS contexts, pending, completions, usage\nFROM world;"
    )
    probe_sql = base_sql.replace(
        outer_marker,
        "SELECT tick, phase, status, typeof(contexts) AS ctx_type FROM world;",
    )

    with closing(open_db()) as conn:
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "step1", "call", config={"op": "io.emit"}, output_key="s1")
        _add_agent(conn, "step2", "human", instruction="go?", output_key="s2")
        _add_child(conn, "pipe", 0, "step1")
        _add_child(conn, "pipe", 1, "step2")
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps({e["id"]: {"ok": True, "value": "ok"} for e in json.loads(p)}),
        )

        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", base_sql)),
            {"agent_id": "pipe", "input": "{}", "seed_messages": "[]"},
        ).fetchall()
        top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
        assert "CO-ROUTINE" in top_level
        assert "USE TEMP B-TREE" not in top_level
        assert "MATERIALIZE" not in top_level

        rows = conn.execute(
            probe_sql, {"agent_id": "pipe", "input": "{}", "seed_messages": "[]"}
        ).fetchall()
        assert all(r["ctx_type"] == "blob" for r in rows)
        assert any(r["phase"] == "step" for r in rows)
        assert rows[-1]["status"] == "done"


def test_sequential_run_agent_and_cli_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_agent and CLI check/run/trace work end-to-end for a sequential workflow."""
    emitted: list[str] = []
    db_path = tmp_path / "seq_cli.db"
    with closing(open_db(db_path)) as conn:
        register_google_model(conn, model_id="gemini", model_name=GEMINI_HYDROGEN_MODEL)
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "greet", "call", config={"op": "io.emit"}, instruction="hi")
        _add_agent(conn, "ask", "human", instruction="Name?", output_key="name")
        _add_child(conn, "pipe", 0, "greet")
        _add_child(conn, "pipe", 1, "ask")
        conn.commit()

    outcome = run_agent(
        db_path,
        agent_id="pipe",
        input_data={"topic": "sql"},
        handlers={
            "io.emit": IoEmitHandler(output_fn=emitted.append),
            "human.ask": HumanAskHandler(input_fn=lambda _p: "Ada"),
        },
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == {"topic": "sql", "name": "Ada"}
    assert emitted == ["hi"]

    with closing(connect_db(db_path)) as conn:
        summary = conn.execute(
            "SELECT status, effect_count, result FROM run_summary WHERE run_id = ?",
            (outcome.run_id,),
        ).fetchone()
        assert summary["status"] == "done"
        assert summary["effect_count"] == 2
        assert json.loads(summary["result"]) == {"topic": "sql", "name": "Ada"}

    assert cli_main(["--db", str(db_path), "check", "--no-color"]) == 0
    assert "ok (3 agents, 1 models, 0 tools)" in capsys.readouterr().out
    assert cli_main(["--db", str(db_path), "trace", "--no-color"]) == 0
    trace_out = capsys.readouterr().out
    assert "run #1" in trace_out
    assert "io.emit -> ok" in trace_out
    assert "human.ask -> ok" in trace_out
