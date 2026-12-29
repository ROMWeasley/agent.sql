"""Tests for the `parallel` composite agent engine (`phase = 'fanout'`) in `kernel.sql`."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from agent_sql.handlers import IoEmitHandler
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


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
    condition: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agent_children (parent_id, position, child_id, condition)"
        " VALUES (?, ?, ?, ?)",
        (parent_id, position, child_id, json.dumps(condition) if condition is not None else None),
    )


def test_parallel_single_batch_types_isolation_and_pruning() -> None:
    """Children batch concurrently, keep strict JSON types, prune contexts, and keep tasks."""
    batches: list[list[dict[str, Any]]] = []
    values: dict[str, Any] = {
        "flag": True,
        "wipe": None,
        "raw": "[1,2]",
        "obj": {"a": 1, "arr": [False, None]},
        "side": "ignored",
    }

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        batches.append(effects)
        return {e["id"]: {"ok": True, "value": values[e["args"]["text"]]} for e in effects}

    with closing(open_db()) as conn:
        _add_agent(conn, "par", "parallel")
        _add_agent(
            conn, "c_flag", "call", config={"op": "io.emit"}, instruction="flag", output_key="flag"
        )
        _add_agent(
            conn, "c_wipe", "call", config={"op": "io.emit"}, instruction="wipe", output_key="wipe"
        )
        _add_agent(
            conn, "c_raw", "call", config={"op": "io.emit"}, instruction="raw", output_key="raw"
        )
        _add_agent(
            conn, "c_obj", "call", config={"op": "io.emit"}, instruction="obj", output_key="obj"
        )
        _add_agent(
            conn, "c_side", "call", config={"op": "io.emit"}, instruction="side", output_key=None
        )
        children = [
            (5, "c_flag"),
            (12, "c_wipe"),
            (20, "c_raw"),
            (30, "c_obj"),
            (40, "c_side"),
        ]
        for pos, cid in children:
            _add_child(conn, "par", pos, cid)

        ticks = list(
            run_kernel(
                conn,
                agent_id="par",
                input_data={"seed": 7, "wipe": "old"},
                sys_fn=fake_sys,
            )
        )

    assert len(batches) == 1
    assert [e["args"]["text"] for e in batches[0]] == ["flag", "wipe", "raw", "obj", "side"]
    last = ticks[-1]
    assert last.status == "done"
    assert last.tasks["t1"]["result"] == {
        "seed": 7,
        "flag": True,
        "wipe": None,
        "raw": "[1,2]",
        "obj": {"a": 1, "arr": [False, None]},
    }
    assert last.tasks["t1"]["result"]["flag"] is True
    assert list(last.contexts) == ["t1"]
    child_ids = last.tasks["t1"]["waiting_on"]
    assert child_ids == []
    child_statuses = {
        tid: info["status"] for tid, info in last.tasks.items() if tid != "t1"
    }
    assert len(child_statuses) == 5
    assert set(child_statuses.values()) == {"done"}
    assert all(info["result"] is None for tid, info in last.tasks.items() if tid != "t1")
    assert any(
        info["result"] == "ignored"
        for tick in ticks
        for tid, info in tick.tasks.items()
        if tid != "t1"
    )


def test_parallel_nested_multiturn_llm_and_sequential_composition() -> None:
    """Nested parallel isolates scope and runs multi-turn LLM tool loop alongside sequential."""
    batches: list[list[dict[str, Any]]] = []
    llm_turn = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal llm_turn
        batches.append(effects)
        out: dict[str, Any] = {}
        for eff in effects:
            op = eff["op"]
            if op == "llm.chat":
                llm_turn += 1
                if llm_turn == 1:
                    out[eff["id"]] = {
                        "ok": True,
                        "value": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": "{}"},
                                }
                            ],
                            "usage": {"total_tokens": 10},
                        },
                    }
                else:
                    out[eff["id"]] = {
                        "ok": True,
                        "value": {"content": "llm-done", "usage": {"total_tokens": 5}},
                    }
            elif op == "py.call":
                out[eff["id"]] = {"ok": True, "value": "pong"}
            else:
                out[eff["id"]] = {"ok": True, "value": f"emit:{eff['args']['text']}"}
        return out

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'ping')")
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "fan", "parallel", output_key="fan_out")
        _add_agent(conn, "thinker", "llm", instruction="Use ping.", output_key="llm_res")
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('thinker', 'py', 'ping')"
        )
        _add_agent(conn, "branch_seq", "sequential", output_key="seq_res")
        _add_agent(conn, "s1", "call", config={"op": "io.emit"}, instruction="one", output_key="k1")
        _add_agent(conn, "s2", "call", config={"op": "io.emit"}, instruction="two", output_key="k2")
        _add_agent(
            conn, "after", "call", config={"op": "io.emit"}, instruction="end", output_key="final"
        )
        _add_child(conn, "pipe", 0, "fan")
        _add_child(conn, "pipe", 1, "after")
        _add_child(conn, "fan", 0, "thinker")
        _add_child(conn, "fan", 1, "branch_seq")
        _add_child(conn, "branch_seq", 0, "s1")
        _add_child(conn, "branch_seq", 1, "s2")

        ticks = list(
            run_kernel(conn, agent_id="pipe", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    assert len(batches) == 4
    assert {e["op"] for e in batches[0]} == {"llm.chat", "io.emit"}
    assert {e["op"] for e in batches[1]} == {"py.call", "io.emit"}
    assert [e["op"] for e in batches[2]] == ["llm.chat"]
    assert [e["args"]["text"] for e in batches[3]] == ["end"]
    last = ticks[-1]
    assert last.status == "done"
    assert last.usage["tokens"] == 15
    assert "llm_res" not in last.tasks["t1"]["result"]
    assert "seq_res" not in last.tasks["t1"]["result"]
    assert last.tasks["t1"]["result"] == {
        "prompt": "go",
        "fan_out": {
            "prompt": "go",
            "llm_res": "llm-done",
            "seq_res": {"prompt": "go", "k1": "emit:one", "k2": "emit:two"},
        },
        "final": "emit:end",
    }
    assert list(last.contexts) == ["t1"]


def test_parallel_fail_fast_cancels_siblings_and_grandchildren() -> None:
    """When one branch fails, sibling sequential and its grandchild cancel and prune."""
    seen: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            tag = eff["args"]["text"]
            seen.append(tag)
            if tag == "boom":
                out[eff["id"]] = {"ok": False, "error": "branch exploded"}
            else:
                out[eff["id"]] = {"ok": True, "value": f"ok:{tag}"}
        return out

    with closing(open_db()) as conn:
        _add_agent(conn, "par", "parallel")
        _add_agent(
            conn, "bad", "call", config={"op": "io.emit"}, instruction="boom", output_key="a"
        )
        _add_agent(conn, "sib", "sequential", output_key="b")
        _add_agent(
            conn, "s1", "call", config={"op": "io.emit"}, instruction="step1", output_key="s1"
        )
        _add_agent(
            conn, "s2", "call", config={"op": "io.emit"}, instruction="step2", output_key="s2"
        )
        _add_child(conn, "par", 0, "bad")
        _add_child(conn, "par", 1, "sib")
        _add_child(conn, "sib", 0, "s1")
        _add_child(conn, "sib", 1, "s2")

        ticks = list(run_kernel(conn, agent_id="par", input_data={}, sys_fn=fake_sys))

    assert sorted(seen) == ["boom", "step1"]
    last = ticks[-1]
    assert last.status == "failed"
    assert last.tasks["t1"]["result"] == {"error": "branch exploded"}
    assert list(last.contexts) == ["t1"]
    by_agent = {info["agent"]: info["status"] for info in last.tasks.values()}
    assert by_agent == {"par": "failed", "bad": "failed", "sib": "cancelled", "s1": "cancelled"}


def test_parallel_fail_fast_deterministic_order_and_nested_cancel() -> None:
    """Simultaneous failures pick first child error; nested parallel cancels recursively."""

    def both_fail_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            e["id"]: {"ok": False, "error": f"err:{e['args']['text']}"}
            for e in effects
        }

    def nested_fail_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            e["id"]: (
                {"ok": False, "error": "outer boom"}
                if e["args"]["text"] == "outer_bad"
                else {"ok": True, "value": "ok"}
            )
            for e in effects
        }

    with closing(open_db()) as conn:
        _add_agent(conn, "both", "parallel")
        _add_agent(
            conn, "f1", "call", config={"op": "io.emit"}, instruction="first", output_key="a"
        )
        _add_agent(
            conn, "f2", "call", config={"op": "io.emit"}, instruction="second", output_key="b"
        )
        _add_child(conn, "both", 10, "f1")
        _add_child(conn, "both", 20, "f2")
        both_ticks = list(run_kernel(conn, agent_id="both", input_data={}, sys_fn=both_fail_sys))

    both_last = both_ticks[-1]
    assert both_last.status == "failed"
    assert both_last.tasks["t1"]["result"] == {"error": "err:first"}
    assert list(both_last.contexts) == ["t1"]
    assert {info["agent"]: info["status"] for info in both_last.tasks.values()} == {
        "both": "failed",
        "f1": "failed",
        "f2": "cancelled",
    }

    with closing(open_db()) as conn:
        _add_agent(conn, "outer", "parallel")
        _add_agent(
            conn,
            "outer_bad",
            "call",
            config={"op": "io.emit"},
            instruction="outer_bad",
            output_key="a",
        )
        _add_agent(conn, "inner", "parallel", output_key="inner_out")
        _add_agent(conn, "i1", "call", config={"op": "io.emit"}, instruction="i1", output_key="x")
        _add_agent(conn, "i2", "call", config={"op": "io.emit"}, instruction="i2", output_key="y")
        _add_child(conn, "outer", 0, "outer_bad")
        _add_child(conn, "outer", 1, "inner")
        _add_child(conn, "inner", 0, "i1")
        _add_child(conn, "inner", 1, "i2")
        nested_ticks = list(
            run_kernel(conn, agent_id="outer", input_data={}, sys_fn=nested_fail_sys)
        )

    nested_last = nested_ticks[-1]
    assert nested_last.status == "failed"
    assert nested_last.tasks["t1"]["result"] == {"error": "outer boom"}
    assert list(nested_last.contexts) == ["t1"]
    assert {info["agent"]: info["status"] for info in nested_last.tasks.values()} == {
        "outer": "failed",
        "outer_bad": "failed",
        "inner": "cancelled",
        "i1": "cancelled",
        "i2": "cancelled",
    }


def test_parallel_validation_in_views_and_kernel() -> None:
    """definition_errors, agent_definition_errors, and run_kernel reject invalid parallel defs."""
    calls: list[Any] = []
    with closing(open_db()) as conn:
        _add_agent(conn, "empty_p", "parallel")
        _add_agent(conn, "cond_p", "parallel")
        _add_agent(conn, "dup_p", "parallel")
        _add_agent(conn, "rep_dup_p", "parallel")
        _add_agent(conn, "ok_null_p", "parallel")
        _add_agent(conn, "root_seq", "sequential")

        _add_agent(conn, "a", "call", config={"op": "io.emit"}, instruction="a", output_key="same")
        _add_agent(conn, "b", "call", config={"op": "io.emit"}, instruction="b", output_key="same")
        _add_agent(conn, "n1", "call", config={"op": "io.emit"}, instruction="n1", output_key=None)
        _add_agent(conn, "n2", "call", config={"op": "io.emit"}, instruction="n2", output_key=None)

        _add_child(conn, "cond_p", 0, "n1", {"path": "$.x", "op": "exists"})
        _add_child(conn, "dup_p", 0, "a")
        _add_child(conn, "dup_p", 1, "b")
        _add_child(conn, "rep_dup_p", 0, "a")
        _add_child(conn, "rep_dup_p", 1, "a")
        _add_child(conn, "ok_null_p", 0, "n1")
        _add_child(conn, "ok_null_p", 1, "n2")
        _add_child(conn, "ok_null_p", 2, "n1")
        _add_child(conn, "root_seq", 0, "dup_p")

        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("parallel_no_children", "empty_p") in found
        assert ("parallel_child_condition", "cond_p") in found
        assert ("parallel_duplicate_output_key", "dup_p") in found
        assert ("parallel_duplicate_output_key", "rep_dup_p") in found
        assert not any(entity == "ok_null_p" for _kind, entity in found)

        scoped = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors"
            " WHERE root_agent_id = 'root_seq'"
        ).fetchall()
        assert [(r["kind"], r["entity_id"]) for r in scoped] == [
            ("parallel_duplicate_output_key", "dup_p")
        ]

        for bad_id in ("empty_p", "cond_p", "dup_p", "rep_dup_p"):
            res = list(
                run_kernel(
                    conn,
                    agent_id=bad_id,
                    input_data={},
                    sys_fn=lambda e: (calls.append(e), {})[1],
                )
            )
            assert res[-1].status == "failed"
        assert calls == []


def test_parallel_query_plan_jsonb_and_run_agent_persistence(tmp_path: Path) -> None:
    """Verify CO-ROUTINE plan, JSONB contexts on all ticks, and file-backed run_agent."""
    db_path = tmp_path / "parallel.db"
    emitted: list[str] = []
    with closing(open_db(db_path)) as conn:
        _add_agent(conn, "par", "parallel")
        _add_agent(conn, "c1", "call", config={"op": "io.emit"}, instruction="left", output_key="l")
        _add_agent(
            conn, "c2", "call", config={"op": "io.emit"}, instruction="right", output_key="r"
        )
        _add_child(conn, "par", 0, "c1")
        _add_child(conn, "par", 1, "c2")
        conn.commit()
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps(
                {e["id"]: {"ok": True, "value": e["args"]["text"]} for e in json.loads(p)}
            ),
        )
        base_sql = load_kernel_sql()
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", base_sql)),
            {"agent_id": "par", "input": "{}", "seed_messages": "[]"},
        ).fetchall()
        top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
        assert "CO-ROUTINE" in top_level
        assert "USE TEMP B-TREE" not in top_level
        assert "MATERIALIZE" not in top_level
        outer = (
            "SELECT tick, seq, status, phase, active_task, tasks,"
            " json(contexts) AS contexts, pending, completions, usage\nFROM world;"
        )
        probe = base_sql.replace(outer, "SELECT typeof(contexts) AS ctx_type FROM world;")
        assert all(
            r["ctx_type"] == "blob"
            for r in conn.execute(
                probe, {"agent_id": "par", "input": "{}", "seed_messages": "[]"}
            ).fetchall()
        )

    outcome = run_agent(
        db_path,
        agent_id="par",
        input_data={},
        handlers={"io.emit": IoEmitHandler(output_fn=emitted.append)},
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == {"l": None, "r": None}
    assert sorted(emitted) == ["left", "right"]
    with closing(connect_db(db_path)) as conn:
        row = conn.execute(
            "SELECT status, effect_count FROM run_summary WHERE run_id = ?",
            (outcome.run_id,),
        ).fetchone()
        assert (row["status"], row["effect_count"]) == ("done", 2)


def test_parallel_fail_fast_strips_cancelled_pending_and_completions() -> None:
    """Fail-fast strips cancelled siblings' pending/completed effects, keeping outer ones."""
    executed: list[tuple[str, str]] = []
    llm_turn = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal llm_turn
        out: dict[str, Any] = {}
        for eff in effects:
            op = eff["op"]
            if op == "llm.chat":
                llm_turn += 1
                if llm_turn == 1:
                    out[eff["id"]] = {
                        "ok": True,
                        "value": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_par",
                                    "type": "function",
                                    "function": {"name": "par", "arguments": "{}"},
                                },
                                {
                                    "id": "call_outer",
                                    "type": "function",
                                    "function": {"name": "io_outer", "arguments": "{}"},
                                },
                            ],
                        },
                    }
                else:
                    out[eff["id"]] = {"ok": True, "value": {"content": "parent recovered"}}
            else:
                name = eff["args"].get("name") or eff["args"].get("text", "")
                executed.append((op, name))
                if name == "fail_now":
                    out[eff["id"]] = {"ok": False, "error": "sibling boom"}
                else:
                    out[eff["id"]] = {"ok": True, "value": f"ok:{name}"}
        return out

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'slow_tool')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'io_outer')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'fail_now')")
        _add_agent(conn, "root", "llm")
        _add_agent(conn, "par", "parallel")
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('root', 'py', 'io_outer')"
        )
        conn.execute("INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('root', 'par')")

        # Scenario 1: sibling queues py.call(slow_tool) while bad_child fails in pure SQL ($ref).
        _add_agent(
            conn, "ok_child", "call", config={"server": "py", "tool": "slow_tool"}, output_key="a"
        )
        _add_agent(
            conn,
            "bad_child",
            "call",
            config={"server": "py", "tool": "slow_tool", "arguments": {"x": {"$ref": "$.miss"}}},
            output_key="b",
        )
        _add_child(conn, "par", 0, "ok_child")
        _add_child(conn, "par", 1, "bad_child")
        ticks = list(run_kernel(conn, agent_id="root", input_data={}, sys_fn=fake_sys))

    assert ("py.call", "slow_tool") not in executed
    assert ("py.call", "io_outer") in executed
    assert ticks[-1].status == "done"
    assert ticks[-1].completions == {}

    # Scenario 2: sibling seq_a already has a settled completion while child_b fails via effect.
    executed.clear()
    llm_turn = 0
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'side_a')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'io_outer')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'fail_now')")
        _add_agent(conn, "root", "llm")
        _add_agent(conn, "par", "parallel")
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('root', 'py', 'io_outer')"
        )
        conn.execute("INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('root', 'par')")
        _add_agent(conn, "seq_a", "sequential", output_key="a")
        _add_agent(conn, "step_a", "call", config={"server": "py", "tool": "side_a"})
        _add_agent(
            conn, "child_b", "call", config={"server": "py", "tool": "fail_now"}, output_key="b"
        )
        _add_child(conn, "seq_a", 0, "step_a")
        _add_child(conn, "par", 0, "seq_a")
        _add_child(conn, "par", 1, "child_b")
        ticks2 = list(run_kernel(conn, agent_id="root", input_data={}, sys_fn=fake_sys))

    assert ticks2[-1].status == "done"
    assert ticks2[-1].completions == {}
