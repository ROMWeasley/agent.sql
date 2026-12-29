"""Tests for pure-SQL logical llm.chat retries and max_retries validation."""

import json
import sqlite3
from contextlib import closing
from typing import Any

import pytest

from agent_sql.handlers import make_py_call_handler, tool
from agent_sql.host.db import open_db
from agent_sql.host.runner import load_kernel_sql, run_kernel


def _add_llm(
    conn: sqlite3.Connection,
    agent_id: str = "assistant",
    *,
    config: dict[str, Any] | None = None,
    model_id: str = "demo",
    instruction: str = "Be brief.",
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, config) VALUES (?, 'llm', ?, ?, ?)",
        (agent_id, model_id, instruction, json.dumps({} if config is None else config)),
    )


def _set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))


def _run(
    conn: sqlite3.Connection, agent_id: str, sys_fn: Any, prompt: str = "hi"
) -> list[Any]:
    return list(run_kernel(conn, agent_id=agent_id, input_data={"prompt": prompt}, sys_fn=sys_fn))


def _error_pairs(
    conn: sqlite3.Connection, root: str | None = None
) -> set[tuple[str, str]]:
    if root is None:
        rows = conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
    else:
        rows = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = ?",
            (root,),
        ).fetchall()
    return {(r["kind"], r["entity_id"]) for r in rows}


def test_llm_retry_recovers_with_fresh_effect_ids_and_clears_counter() -> None:
    """Two transient failures recover on attempt 3 with monotonic e<seq> and identical messages."""
    seen: list[dict[str, Any]] = []
    responses = [
        {"ok": False, "error": "transient 1"},
        {"ok": False, "error": "transient 2"},
        {"ok": True, "value": {"content": "recovered", "usage": {"total_tokens": 9}}},
    ]

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(effects[0])
        return {effects[0]["id"]: responses[len(seen) - 1]}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 2})
        ticks = _run(conn, "assistant", fake_sys)

    assert [e["id"] for e in seen] == ["e2", "e3", "e4"]
    assert seen[0]["args"]["messages"] == seen[1]["args"]["messages"] == seen[2]["args"]["messages"]
    assert [
        t.tasks["t1"].get("retries")
        for t in ticks
        if t.phase == "sched" and t.tasks["t1"]["status"] == "ready"
    ] == [None, 1, 2]
    last = ticks[-1]
    assert last.status == "done" and last.tasks["t1"]["result"] == "recovered"
    assert "retries" not in last.tasks["t1"] and last.completions == {}
    assert last.usage == {"tokens": 9}


def test_llm_retry_exhaustion_fails_with_last_error() -> None:
    """Exceeding max_retries settles the task as failed and retains the final retry count."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": False, "error": f"err {calls}"}}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 2})
        ticks = _run(conn, "assistant", fake_sys)

    last = ticks[-1]
    assert calls == 3 and last.status == "failed"
    assert last.tasks["t1"]["result"] == {"error": "err 3"}
    assert last.tasks["t1"]["retries"] == 2 and last.completions == {}


@pytest.mark.parametrize(
    ("agent_cfg", "setting_val", "expected_calls", "expected_status"),
    [
        (None, None, 1, "failed"),
        (None, "2", 3, "done"),
        ({"max_retries": 2}, "0", 3, "done"),
        ({"max_retries": 0}, "2", 1, "failed"),
    ],
)
def test_llm_retry_precedence_and_defaults(
    agent_cfg: dict[str, Any] | None,
    setting_val: str | None,
    expected_calls: int,
    expected_status: str,
) -> None:
    """agents.config.max_retries overrides settings.llm_max_retries (incl. explicit 0)."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls < 3:
            return {effects[0]["id"]: {"ok": False, "error": f"fail {calls}"}}
        return {effects[0]["id"]: {"ok": True, "value": {"content": "ok"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, config=agent_cfg)
        if setting_val is not None:
            _set_setting(conn, "llm_max_retries", setting_val)
        ticks = _run(conn, "assistant", fake_sys, prompt="go")

    assert calls == expected_calls and ticks[-1].status == expected_status


def test_llm_retry_resets_per_turn_in_tool_loop() -> None:
    """Successful llm.chat turn resets retry counter before the next tool-loop turn."""

    @tool
    def inc(n: int) -> int:
        return n + 1

    registry = make_py_call_handler([inc])
    llm_calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal llm_calls
        eff = effects[0]
        if eff["op"] == "py.call":
            return {eff["id"]: registry(eff["args"])}
        llm_calls += 1
        if llm_calls in (1, 3):
            return {eff["id"]: {"ok": False, "error": f"blip {llm_calls}"}}
        if llm_calls == 2:
            tc = {
                "id": "c1",
                "type": "function",
                "function": {"name": "inc", "arguments": '{"n":41}'},
            }
            return {eff["id"]: {"ok": True, "value": {"content": None, "tool_calls": [tc]}}}
        return {eff["id"]: {"ok": True, "value": {"content": "42"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 1})
        registry.sync_to_db(conn, agent_id="assistant")
        ticks = _run(conn, "assistant", fake_sys, prompt="go")

    assert llm_calls == 4 and ticks[-1].status == "done"
    assert ticks[-1].tasks["t1"]["result"] == "42" and "retries" not in ticks[-1].tasks["t1"]


def test_llm_retry_skips_cancelled_error() -> None:
    """error='cancelled' never retries even when max_retries > 0."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": False, "error": "cancelled"}}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 3})
        ticks = _run(conn, "assistant", fake_sys, prompt="go")

    assert calls == 1 and ticks[-1].status == "failed"
    assert ticks[-1].tasks["t1"]["result"] == {"error": "cancelled"}


@pytest.mark.parametrize("bad_value", [-1, 1.5, "2", True, None])
def test_invalid_agent_max_retries_rejected_in_views_and_kernel(bad_value: Any) -> None:
    """Invalid agents.config.max_retries is flagged by views (incl. reachable) and fails cleanly."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": True, "value": {"content": "never"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, "parent")
        _add_llm(conn, "child", config={"max_retries": bad_value})
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', 'child')"
        )
        assert ("llm_invalid_config", "child") in _error_pairs(conn)
        assert ("llm_invalid_config", "child") in _error_pairs(conn, "parent")
        ticks = _run(conn, "child", fake_sys, prompt="go")

    assert calls == 0 and ticks[-1].status == "failed"
    assert "max_retries" in ticks[-1].tasks["t1"]["result"]["error"]


@pytest.mark.parametrize("bad_value", ["", "-1", "1.5", "abc"])
def test_invalid_setting_llm_max_retries_rejected_in_views(bad_value: str) -> None:
    """Invalid settings.llm_max_retries is reported by both validation views."""
    with closing(open_db()) as conn:
        _add_llm(conn)
        _set_setting(conn, "llm_max_retries", bad_value)
        assert ("invalid_setting", "llm_max_retries") in _error_pairs(conn)
        assert ("invalid_setting", "llm_max_retries") in _error_pairs(conn, "assistant")


def test_explain_query_plan_stays_streaming_with_retries() -> None:
    """EXPLAIN QUERY PLAN keeps CO-ROUTINE with no top-level temp B-tree or materialize."""
    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 2})
        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "assistant", "input": '{"prompt":"hi"}'},
        ).fetchall()

    top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
    assert "CO-ROUTINE" in top_level
    assert "USE TEMP B-TREE" not in top_level
    assert "MATERIALIZE" not in top_level
