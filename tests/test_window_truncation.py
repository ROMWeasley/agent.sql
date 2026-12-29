"""Tests for pure-SQL tool-output truncation and turn-aligned message windowing."""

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
    instruction: str = "sys",
    config: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, config)"
        " VALUES (?, 'llm', 'demo', ?, ?)",
        (agent_id, instruction, json.dumps({} if config is None else config)),
    )


def _set_setting(conn: sqlite3.Connection, key: str, value: str | None) -> None:
    if value is None:
        conn.execute("DELETE FROM settings WHERE key = ?", (key,))
    else:
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))


def _error_pairs(conn: sqlite3.Connection, root: str | None = None) -> set[tuple[str, str]]:
    if root is None:
        rows = conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
    else:
        rows = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = ?",
            (root,),
        ).fetchall()
    return {(r["kind"], r["entity_id"]) for r in rows}


def _tc(call_id: str, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args or {})},
    }


def _msg_summary(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (m["role"], str(m.get("content") if m.get("content") is not None else "tc"))
        for m in messages
    ]


@pytest.mark.parametrize(
    ("max_chars", "payload_len", "expected"),
    [
        ("10", 10, "a" * 10),
        ("10", 25, "a" * 10 + "... [truncated 15 chars]"),
        (None, 25, "a" * 25),
    ],
)
def test_tool_output_truncation_py_tool(
    max_chars: str | None, payload_len: int, expected: str
) -> None:
    """tool_collect truncates py.call output strictly past max_tool_output_chars."""

    @tool
    def blob(n: int) -> str:
        return "a" * n

    registry = make_py_call_handler([blob])
    seen_tool: list[str] = []
    turn = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal turn
        eff = effects[0]
        if eff["op"] == "py.call":
            return {eff["id"]: registry(eff["args"])}
        turn += 1
        if turn == 1:
            tc = [_tc("c1", "blob", {"n": payload_len})]
            return {eff["id"]: {"ok": True, "value": {"content": None, "tool_calls": tc}}}
        seen_tool.append(eff["args"]["messages"][-1]["content"])
        return {eff["id"]: {"ok": True, "value": {"content": "done"}}}

    with closing(open_db()) as conn:
        _add_llm(conn)
        registry.sync_to_db(conn, agent_id="assistant")
        _set_setting(conn, "max_tool_output_chars", max_chars)
        ticks = list(
            run_kernel(conn, agent_id="assistant", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    assert ticks[-1].status == "done" and seen_tool == [expected]


@pytest.mark.parametrize("kind", ["sql", "subagent"])
def test_tool_output_truncation_applies_to_sql_and_subagents(kind: str) -> None:
    """Truncation applies uniformly to sql.query and dynamic agent_subagents results."""
    seen_tool: list[str] = []
    parent_turns = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal parent_turns
        eff = effects[0]
        if eff["op"] == "sql.query":
            return {eff["id"]: {"ok": True, "value": "s" * 20}}
        if eff["args"]["messages"][0]["content"] == "SUB":
            return {eff["id"]: {"ok": True, "value": {"content": "x" * 20}}}
        parent_turns += 1
        if parent_turns == 1:
            target = "q" if kind == "sql" else "sub"
            return {
                eff["id"]: {
                    "ok": True,
                    "value": {"content": None, "tool_calls": [_tc("c1", target)]},
                }
            }
        seen_tool.append(eff["args"]["messages"][-1]["content"])
        return {eff["id"]: {"ok": True, "value": {"content": "done"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, "parent", instruction="PARENT")
        _set_setting(conn, "max_tool_output_chars", "8")
        if kind == "sql":
            conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('s1', 'sql')")
            conn.execute(
                "INSERT INTO tools (server_id, name, body) VALUES ('s1', 'q', 'SELECT 1')"
            )
            conn.execute(
                "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
                " VALUES ('parent', 's1', 'q')"
            )
        else:
            _add_llm(conn, "sub", instruction="SUB")
            conn.execute(
                "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', 'sub')"
            )
        ticks = list(
            run_kernel(conn, agent_id="parent", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    char = "s" if kind == "sql" else "x"
    assert ticks[-1].status == "done"
    assert seen_tool == [char * 8 + "... [truncated 12 chars]"]


@pytest.mark.parametrize(
    ("max_turns", "instruction", "prompt", "expected_last_turn"),
    [
        (
            1,
            "SYS",
            "Q",
            [
                ("system", "SYS"),
                ("user", "Q"),
                ("assistant", "tc"),
                ("tool", "r3a"),
                ("tool", "r3b"),
            ],
        ),
        (
            2,
            "SYS",
            "Q",
            [
                ("system", "SYS"),
                ("user", "Q"),
                ("assistant", "tc"),
                ("tool", "r2"),
                ("assistant", "tc"),
                ("tool", "r3a"),
                ("tool", "r3b"),
            ],
        ),
        (
            1,
            "",
            "Q",
            [("user", "Q"), ("assistant", "tc"), ("tool", "r3a"), ("tool", "r3b")],
        ),
        (
            1,
            "SYS",
            None,
            [("system", "SYS"), ("assistant", "tc"), ("tool", "r3a"), ("tool", "r3b")],
        ),
    ],
)
def test_message_window_react_loop_preserves_pairs_and_pins_prompt(
    max_turns: int, instruction: str, prompt: str | None, expected_last_turn: list[tuple[str, str]]
) -> None:
    """ReAct window keeps system + pinned user, keeps assistant/tool* paired, trims in place."""
    seen_msgs: list[list[dict[str, Any]]] = []
    step = 0
    replies = {
        "c1": "r1",
        "c2": "r2",
        "c3a": "r3a",
        "c3b": "r3b",
    }

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal step
        if effects[0]["op"] == "py.call":
            return {e["id"]: {"ok": True, "value": replies[e["args"]["name"]]} for e in effects}
        seen_msgs.append(effects[0]["args"]["messages"])
        step += 1
        if step == 1:
            val = {"content": None, "tool_calls": [_tc("t1", "c1")]}
            return {effects[0]["id"]: {"ok": True, "value": val}}
        if step == 2:
            val = {"content": None, "tool_calls": [_tc("t2", "c2")]}
            return {effects[0]["id"]: {"ok": True, "value": val}}
        if step == 3:
            calls = [_tc("t3a", "c3a"), _tc("t3b", "c3b")]
            return {effects[0]["id"]: {"ok": True, "value": {"content": None, "tool_calls": calls}}}
        return {effects[0]["id"]: {"ok": True, "value": {"content": "ok"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, instruction=instruction, config={"max_turns": max_turns})
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py', 'python')")
        for name in replies:
            conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', ?)", (name,))
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
            " VALUES ('assistant', 'py', NULL)"
        )
        _set_setting(conn, "max_turns", "99")  # Agent config overrides global setting.
        data = {} if prompt is None else {"prompt": prompt}
        ticks = list(run_kernel(conn, agent_id="assistant", input_data=data, sys_fn=fake_sys))

    assert ticks[-1].status == "done"
    assert _msg_summary(seen_msgs[-1]) == expected_last_turn
    # Trimmed in place inside contexts[t1].messages (last turn + final assistant reply).
    assert _msg_summary(ticks[-1].contexts["t1"]["messages"]) == [
        *expected_last_turn,
        ("assistant", "ok"),
    ]


@pytest.mark.parametrize("bad_val", [0, -1, 1.5, "2", True, None])
def test_invalid_agent_max_turns_rejected(bad_val: Any) -> None:
    """Invalid agents.config.max_turns is caught in views (incl. reachable) and kernel."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": True, "value": {"content": "never"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, "parent")
        _add_llm(conn, "child", config={"max_turns": bad_val})
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', 'child')"
        )
        assert ("llm_invalid_config", "child") in _error_pairs(conn)
        assert ("llm_invalid_config", "child") in _error_pairs(conn, "parent")
        ticks = list(
            run_kernel(conn, agent_id="child", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    assert calls == 0 and ticks[-1].status == "failed"
    assert "max_turns" in ticks[-1].tasks["t1"]["result"]["error"]


@pytest.mark.parametrize(
    ("key", "bad_val"),
    [
        ("max_tool_output_chars", "0"),
        ("max_tool_output_chars", "-5"),
        ("max_tool_output_chars", "abc"),
        ("max_turns", "0"),
        ("max_turns", "-1"),
        ("max_turns", "1.5"),
    ],
)
def test_invalid_window_and_truncation_settings_rejected(key: str, bad_val: str) -> None:
    """definition_errors and agent_definition_errors reject invalid window/truncation settings."""
    with closing(open_db()) as conn:
        _add_llm(conn)
        _set_setting(conn, key, bad_val)
        assert ("invalid_setting", key) in _error_pairs(conn)
        assert ("invalid_setting", key) in _error_pairs(conn, "assistant")


def _seed_multiturn_query(conn: sqlite3.Connection, msgs: list[dict[str, Any]]) -> list[Any]:
    """Run kernel.sql with a seeded tick-0 messages array to verify multi-turn windowing."""
    sql = load_kernel_sql()
    anchor_start = sql.index("    SELECT\n        0,")
    anchor_end = sql.index("\n    UNION ALL\n")
    seed_world = json.dumps({"t1": {"input": {}, "messages": msgs}})
    seed_tasks = json.dumps(
        {
            "t1": {
                "seq": 1,
                "agent": "assistant",
                "status": "ready",
                "waiting_on": [],
                "result": None,
            }
        }
    )
    anchor = (
        f"    SELECT 0, 1, 'running', 'sched', NULL, '{seed_tasks}', jsonb('{seed_world}'),"
        " '[]', '{}', '{\"tokens\":0,\"input_tokens\":0,\"output_tokens\":0,"
        "\"cost_usd\":0.0,\"wall_ms\":0}'"
    )
    seen: list[Any] = []
    conn.create_function(
        "sys",
        1,
        lambda p: (
            seen.append(json.loads(p)[0]["args"]["messages"])
            or json.dumps({json.loads(p)[0]["id"]: {"ok": True, "value": {"content": "ok"}}})
        ),
    )
    patched = sql[:anchor_start] + anchor + sql[anchor_end:]
    conn.execute(patched, {"agent_id": "assistant", "input": "{}"}).fetchall()
    return seen[0]


_MT_CHAT = [
    {"role": "system", "content": "SYS"},
    {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
    {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"},
    {"role": "user", "content": "u3"}, {"role": "assistant", "content": "a3"},
    {"role": "user", "content": "u4"},
]
_MT_TOOLS = [
    {"role": "system", "content": "SYS"},
    {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
    {"role": "user", "content": "u2"},
    {"role": "assistant", "content": None, "tool_calls": [_tc("c1", "f")]},
    {"role": "tool", "tool_call_id": "c1", "content": "r1"},
    {"role": "assistant", "content": "a2"}, {"role": "user", "content": "u3"},
]


@pytest.mark.parametrize(
    ("max_turns", "msgs", "expected"),
    [
        (2, _MT_CHAT, [("system", "SYS"), ("user", "u3"), ("assistant", "a3"), ("user", "u4")]),
        (2, _MT_TOOLS, [("system", "SYS"), ("user", "u2"), ("assistant", "a2"), ("user", "u3")]),
        (1, _MT_TOOLS, [("system", "SYS"), ("user", "u3")]),
    ],
)
def test_message_window_multiturn_history_avoids_orphaned_assistant(
    max_turns: int, msgs: list[dict[str, Any]], expected: list[tuple[str, str]]
) -> None:
    """Multi-turn window drops oldest turns and pins preceding user when cut lands on assistant."""
    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_turns": max_turns})
        sent = _seed_multiturn_query(conn, msgs)
    assert _msg_summary(sent) == expected


def test_explain_query_plan_stays_streaming_with_window_and_truncation() -> None:
    """EXPLAIN QUERY PLAN keeps CO-ROUTINE with no top-level temp B-tree or materialize."""
    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_turns": 2})
        _set_setting(conn, "max_tool_output_chars", "100")
        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "assistant", "input": '{"prompt":"hi"}', "seed_messages": "[]"},
        ).fetchall()

    top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
    assert "CO-ROUTINE" in top_level
    assert "USE TEMP B-TREE" not in top_level
    assert "MATERIALIZE" not in top_level
