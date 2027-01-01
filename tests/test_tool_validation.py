"""Tests for pure-SQL JSON-Schema validation in `kernel.sql` (`tool_dispatch` & `call_step`)."""

import json
import sqlite3
from contextlib import closing
from textwrap import dedent
from typing import Any, Literal

import pytest
from helpers import llm_http_ok, seed_model

from agent_sql.handlers import make_py_call_handler, tool
from agent_sql.host.db import open_db
from agent_sql.host.runner import load_kernel_sql, run_kernel

_FULL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "count": {"type": "integer"},
        "score": {"type": "number"},
        "active": {"type": "boolean"},
        "nothing": {"type": "null"},
        "opt_text": {"type": ["string", "null"]},
        "tags": {"type": ["array", "null"], "items": {"type": "string"}},
        "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
                "additionalProperties": False,
            },
        },
        "meta": {"type": ["object", "null"], "additionalProperties": {"type": "integer"}},
        "grouped": {
            "type": "object",
            "additionalProperties": {"type": "array", "items": {"type": "string"}},
        },
        "mode": {"type": "string", "enum": ["fast", "deep"]},
        "mixed_enum": {"enum": ["a", 1, True, None, {"k": 1}]},
        "union_val": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        "opt_lit": {"anyOf": [{"enum": ["a", 1]}, {"type": "null"}]},
        "arr_or_map": {
            "anyOf": [
                {"type": "array", "items": {"type": "integer"}},
                {"type": "object", "additionalProperties": {"type": "string"}},
            ]
        },
        "a.b\"c'[0]$": {"type": "integer"},
    },
    "required": ["name"],
    "additionalProperties": False,
}


def _seed_tool(
    conn: sqlite3.Connection,
    server_id: str,
    kind: str,
    name: str,
    schema: dict[str, Any],
    *,
    body: str | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO tool_servers (id, kind, config) VALUES (?, ?, ?)",
        (server_id, kind, json.dumps(config or {})),
    )
    conn.execute(
        "INSERT INTO tools (server_id, name, description, input_schema, body)"
        " VALUES (?, ?, '', ?, ?)",
        (server_id, name, json.dumps(schema), body),
    )


@pytest.mark.parametrize(
    ("args", "expected_substr"),
    [
        # Valid payloads (including nullable fields, int-as-number, mixed enum, anyOf, weird key)
        (
            {
                "name": "ok",
                "count": 3,
                "score": 2,
                "active": True,
                "nothing": None,
                "opt_text": None,
                "tags": None,
                "matrix": [[1, 2], [3]],
                "items": [{"id": 1}],
                "meta": None,
                "grouped": {"g": ["x", "y"]},
                "mode": "fast",
                "mixed_enum": 1,
                "union_val": 42,
                "opt_lit": "a",
                "arr_or_map": [1, 2],
                "a.b\"c'[0]$": 7,
            },
            None,
        ),
        (
            {
                "name": "ok",
                "score": 3.5,
                "active": False,
                "opt_text": "hi",
                "tags": ["a"],
                "meta": {"x": 1},
                "mixed_enum": True,
                "union_val": "str",
                "opt_lit": None,
                "arr_or_map": {"k": "v"},
            },
            None,
        ),
        ({"name": "ok", "mixed_enum": {"k": 1}}, None),
        # required (top-level and nested)
        ({}, "Missing required argument 'name'"),
        ({"name": "ok", "items": [{}]}, "Missing required argument 'id' in items[0]"),
        # additionalProperties: false (top-level and nested)
        ({"name": "ok", "extra": 1}, "Unexpected argument 'extra'"),
        ({"name": "ok", "items": [{"id": 1, "bad": 2}]}, "Unexpected argument 'bad' in items[0]"),
        # scalar types & strict boolean vs integer/number
        ({"name": 123}, "name must be string"),
        ({"name": "ok", "count": True}, "count must be integer"),
        ({"name": "ok", "count": False}, "count must be integer"),
        ({"name": "ok", "count": 1.5}, "count must be integer"),
        ({"name": "ok", "score": True}, "score must be number"),
        ({"name": "ok", "active": 1}, "active must be boolean"),
        ({"name": "ok", "active": 0}, "active must be boolean"),
        ({"name": "ok", "nothing": "x"}, "nothing must be null"),
        ({"name": "ok", "tags": "nope"}, "tags must be one of"),
        ({"name": "ok", "meta": [1]}, "meta must be one of"),
        # nullable type arrays
        ({"name": "ok", "opt_text": 99}, "opt_text must be one of"),
        # enum strictness (bool != int)
        ({"name": "ok", "mode": "slow"}, "mode must be one of"),
        ({"name": "ok", "mixed_enum": False}, "mixed_enum must be one of"),
        ({"name": "ok", "mixed_enum": 2}, "mixed_enum must be one of"),
        # array items (primitives and nested)
        ({"name": "ok", "tags": ["ok", 2]}, "tags[1] must be string"),
        ({"name": "ok", "matrix": [[1, "x"]]}, "matrix[0][1] must be integer"),
        # object additionalProperties value schema
        ({"name": "ok", "meta": {"k": True}}, "meta.k must be integer"),
        ({"name": "ok", "grouped": {"g": ["ok", 3]}}, "grouped.g[1] must be string"),
        # anyOf
        ({"name": "ok", "union_val": True}, "union_val does not match expected schema"),
        ({"name": "ok", "opt_lit": True}, "opt_lit does not match expected schema"),
        ({"name": "ok", "arr_or_map": [1, "bad"]}, "arr_or_map does not match expected schema"),
        ({"name": "ok", "arr_or_map": {"k": 1}}, "arr_or_map does not match expected schema"),
        # adversarial property key with path metacharacters
        ({"name": "ok", "a.b\"c'[0]$": "bad"}, "a.b\"c'[0]$ must be integer"),
    ],
)
def test_schema_validation_in_llm_and_call_steps(
    args: dict[str, Any], expected_substr: str | None
) -> None:
    """Both tool_dispatch and call_step enforce input_schema with 0 sys() calls on errors."""
    with closing(open_db()) as conn:
        seed_model(conn, "m")
        _seed_tool(conn, "py", "python", "check", _FULL_SCHEMA)
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a_llm', 'llm', 'm')")
        conn.execute("INSERT INTO agent_tools VALUES ('a_llm', 'py', 'check')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call', 'call', ?)",
            (json.dumps({"tool": "check", "arguments": args}),),
        )

        # 1. llm tool_dispatch
        tool_sys_calls = 0
        turn = 0

        def llm_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal tool_sys_calls, turn
            out: dict[str, Any] = {}
            for eff in effects:
                if eff["op"] == "http.post":
                    turn += 1
                    if turn == 1:
                        out[eff["id"]] = llm_http_ok(
                            None,
                            tool_calls=[
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "check",
                                        "arguments": json.dumps(args),
                                    },
                                }
                            ],
                        )
                    else:
                        out[eff["id"]] = llm_http_ok("done")
                else:
                    tool_sys_calls += 1
                    out[eff["id"]] = {"ok": True, "value": "ran"}
            return out

        llm_ticks = list(run_kernel(conn, agent_id="a_llm", input_data={}, sys_fn=llm_sys))
        assert llm_ticks[-1].status == "done"
        tool_msg = next(m for m in llm_ticks[-1].contexts["t1"]["messages"] if m["role"] == "tool")
        if expected_substr is None:
            assert tool_sys_calls == 1
            assert tool_msg["content"] == "ran"
        else:
            assert tool_sys_calls == 0
            assert expected_substr in json.loads(tool_msg["content"])["error"]

        # 2. call_step
        call_sys_calls = 0

        def call_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal call_sys_calls
            call_sys_calls += len(effects)
            return {e["id"]: {"ok": True, "value": "ran"} for e in effects}

        call_ticks = list(run_kernel(conn, agent_id="a_call", input_data={}, sys_fn=call_sys))
        if expected_substr is None:
            assert call_sys_calls == 1
            assert call_ticks[-1].status == "done"
        else:
            assert call_sys_calls == 0
            assert call_ticks[-1].status == "failed"
            assert expected_substr in call_ticks[-1].tasks["t1"]["result"]["error"]


def test_zero_sys_calls_across_python_sql_mcp_and_subagents() -> None:
    """Invalid args short-circuit before sys() or child spawning for all 4 tool targets."""

    @tool
    def py_fn(n: int, mode: Literal["a", "b"] = "a") -> int:
        return n

    registry = make_py_call_handler([py_fn])
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    tool_calls_seen: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            body = eff["args"].get("body") or {}
            method = body.get("method")
            if method == "initialize":
                out[eff["id"]] = {
                    "ok": True,
                    "value": {
                        "status": 200,
                        "headers": {},
                        "body": {"jsonrpc": "2.0", "id": body.get("id"), "result": {}},
                    },
                }
            elif method == "notifications/initialized":
                out[eff["id"]] = {"ok": True, "value": {"status": 202, "headers": {}, "body": None}}
            elif method == "tools/list":
                out[eff["id"]] = {
                    "ok": True,
                    "value": {
                        "status": 200,
                        "headers": {},
                        "body": {
                            "jsonrpc": "2.0",
                            "id": body.get("id"),
                            "result": {"tools": [{"name": "mcp_fn", "inputSchema": schema}]},
                        },
                    },
                }
            elif eff["op"] == "http.post" and "messages" in body:
                out[eff["id"]] = (
                    llm_http_ok(
                        None,
                        tool_calls=[
                            {
                                "id": "c_py",
                                "function": {"name": "py_fn", "arguments": '{"n":true}'},
                            },
                            {
                                "id": "c_sql",
                                "function": {"name": "sql_fn", "arguments": '{"n":"bad"}'},
                            },
                            {
                                "id": "c_mcp",
                                "function": {"name": "mcp_fn", "arguments": "{}"},
                            },
                            {
                                "id": "c_sub_custom",
                                "function": {
                                    "name": "sub_custom",
                                    "arguments": '{"n":1,"extra":2}',
                                },
                            },
                            {
                                "id": "c_sub_default",
                                "function": {"name": "sub_default", "arguments": '{"prompt":42}'},
                            },
                        ],
                    )
                    if not tool_calls_seen
                    else llm_http_ok("recovered")
                )
                tool_calls_seen.append("llm")
            else:
                tool_calls_seen.append(method or eff["op"])
                out[eff["id"]] = {"ok": True, "value": "should-not-run"}
        return out

    with closing(open_db()) as conn:
        seed_model(conn, "m")
        registry.sync_to_db(conn)
        _seed_tool(conn, "obs", "sql", "sql_fn", schema, body="SELECT :n AS n")
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://mcp.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, input_schema) VALUES"
            " ('parent', 'llm', 'm', NULL),"
            " ('sub_custom', 'llm', 'm', ?),"
            " ('sub_default', 'llm', 'm', NULL)",
            (json.dumps({**schema, "additionalProperties": False}),),
        )
        conn.executemany(
            "INSERT INTO agent_tools VALUES ('parent', ?, ?)",
            [("python", "py_fn"), ("obs", "sql_fn"), ("srv", "mcp_fn")],
        )
        conn.executemany(
            "INSERT INTO agent_subagents VALUES ('parent', ?)",
            [("sub_custom",), ("sub_default",)],
        )
        ticks = list(run_kernel(conn, agent_id="parent", input_data={}, sys_fn=fake_sys))

    assert tool_calls_seen == ["llm", "llm"]
    last = ticks[-1]
    assert last.status == "done"
    # Zero child tasks spawned for either sub-agent.
    assert list(last.tasks) == ["t1"]
    msgs = {
        m["tool_call_id"]: json.loads(m["content"])["error"]
        for m in last.contexts["t1"]["messages"]
        if m["role"] == "tool"
    }
    assert "n must be integer" in msgs["c_py"]
    assert "n must be integer" in msgs["c_sql"]
    assert "Missing required argument 'n'" in msgs["c_mcp"]
    assert "Unexpected argument 'extra'" in msgs["c_sub_custom"]
    assert "prompt must be string" in msgs["c_sub_default"]


def test_call_step_validates_forwarded_input_and_ref_values() -> None:
    """call_step validates both omitted arguments (forwarded input) and resolved $ref values."""
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    sys_calls = 0

    def counting_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal sys_calls
        sys_calls += len(effects)
        return {e["id"]: {"ok": True, "value": "ok"} for e in effects}

    with closing(open_db()) as conn:
        _seed_tool(conn, "py", "python", "t", schema)
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES"
            " ('c_fwd', 'call', '{\"tool\":\"t\"}'),"
            " ('c_ref', 'call', '{\"tool\":\"t\",\"arguments\":{\"n\":{\"$ref\":\"$.v\"}}}')"
        )
        t_fwd = list(
            run_kernel(conn, agent_id="c_fwd", input_data={"n": True}, sys_fn=counting_sys)
        )
        t_ref = list(
            run_kernel(conn, agent_id="c_ref", input_data={"v": "nope"}, sys_fn=counting_sys)
        )
        # Raw SQL bypasses run_kernel's dict check to verify call_step guards non-object input.
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps({e["id"]: {"ok": True, "value": "ok"} for e in json.loads(p)}),
        )
        t_non_obj = conn.execute(
            load_kernel_sql(),
            {"agent_id": "c_fwd", "input": "[1, 2]", "session_id": None},
        ).fetchall()

    assert sys_calls == 0
    assert t_fwd[-1].status == "failed"
    assert "n must be integer" in t_fwd[-1].tasks["t1"]["result"]["error"]
    assert t_ref[-1].status == "failed"
    assert "n must be integer" in t_ref[-1].tasks["t1"]["result"]["error"]
    assert t_non_obj[-1]["status"] == "failed"
    assert "JSON object" in json.loads(t_non_obj[-1]["tasks"])["t1"]["result"]["error"]


def test_schema_validation_preserves_coroutine_query_plan() -> None:
    """EXPLAIN QUERY PLAN keeps CO-ROUTINE with no temp B-tree or materialization."""
    with closing(open_db()) as conn:
        _seed_tool(conn, "py", "python", "check", _FULL_SCHEMA)
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a_llm', 'llm', 'm')")
        conn.execute("INSERT INTO agent_tools VALUES ('a_llm', 'py', 'check')")
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('a_call', 'call', '{\"tool\":\"check\"}')"
        )
        conn.create_function("sys", 1, lambda _p: "{}")
        for agent_id in ("a_llm", "a_call"):
            plan = conn.execute(
                "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
                {"agent_id": agent_id, "input": "{}", "session_id": None},
            ).fetchall()
            top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
            assert "CO-ROUTINE" in top_level
            assert "USE TEMP B-TREE" not in top_level
            assert "MATERIALIZE" not in top_level


def test_kernel_schema_validator_blocks_stay_in_sync() -> None:
    """Both `WITH RECURSIVE chk(...)` blocks in kernel.sql must match after their anchor row."""
    lines = load_kernel_sql().splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip().startswith("WITH RECURSIVE chk(")]
    assert len(starts) == 2

    bodies: list[str] = []
    for i in starts:
        assert lines[i + 1].strip().startswith("SELECT ")
        assert lines[i + 2].strip() == "UNION ALL"
        end = next(j for j in range(i + 2, len(lines)) if lines[j].strip() == "LIMIT 1")
        bodies.append(dedent("\n".join(lines[i + 2 : end + 1])))

    assert bodies[0] == bodies[1]
