"""Kernel protocol, lazy discovery, validation, and query-plan tests for Streamable HTTP MCP."""

import json
from contextlib import closing
from typing import Any

import pytest
from helpers import llm_http_ok

from agent_sql.host.db import open_db
from agent_sql.host.runner import load_kernel_sql, run_kernel


def _http_ok(
    body: Any,
    *,
    headers: dict[str, str] | None = None,
    events: list[Any] | None = None,
    status: int = 200,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "status": status,
        "headers": {} if headers is None else headers,
        "body": body,
    }
    if events is not None:
        value["events"] = events
    return {"ok": True, "value": value}


def _make_mcp_router(
    tools: list[dict[str, Any]],
    call_fn: Any = None,
    *,
    session_id: str | None = "sess-1",
    page_size: int | None = None,
    capture: list[dict[str, Any]] | None = None,
    llm_fn: Any = None,
) -> Any:
    """Build a fake `http.post` sys_fn handling both OpenAI chat and Streamable HTTP MCP."""

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            if capture is not None:
                capture.append(eff)
            body = eff["args"].get("body") or {}
            if "messages" in body:
                out[eff["id"]] = llm_fn(eff) if llm_fn is not None else llm_http_ok("done")
                continue

            method = body.get("method")
            req_id = body.get("id")
            if method == "initialize":
                hdrs = {"mcp-session-id": session_id} if session_id is not None else {}
                out[eff["id"]] = _http_ok(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}},
                    },
                    headers=hdrs,
                )
            elif method == "notifications/initialized":
                out[eff["id"]] = _http_ok(None, status=202)
            elif method == "tools/list":
                if page_size is None:
                    out[eff["id"]] = _http_ok(
                        {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
                    )
                else:
                    cursor = (body.get("params") or {}).get("cursor")
                    start = int(cursor) if cursor is not None else 0
                    chunk = tools[start : start + page_size]
                    res: dict[str, Any] = {"tools": chunk}
                    if start + page_size < len(tools):
                        res["nextCursor"] = str(start + page_size)
                    out[eff["id"]] = _http_ok({"jsonrpc": "2.0", "id": req_id, "result": res})
            elif method == "tools/call":
                params = body.get("params") or {}
                out[eff["id"]] = call_fn(params["name"], params.get("arguments") or {}, eff)
            else:
                out[eff["id"]] = _http_ok(
                    {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "nope"}}
                )
        return out

    return fake_sys


def test_mcp_handshake_session_headers_auth_env_and_timeouts() -> None:
    mcp_cfg = {
        "url": "https://mcp.example/mcp",
        "auth_env": "MCP_TOKEN",
        "headers": {"X-Custom": "abc", "Accept": "application/json"},
        "timeout_s": 12,
    }
    tools = [
        {
            "name": "ping",
            "description": "Ping service",
            "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}},
        },
        {"name": "secret_op", "description": "Admin only"},
    ]
    seen: list[dict[str, Any]] = []
    llm_turn = 0

    def llm_fn(_eff: dict[str, Any]) -> dict[str, Any]:
        nonlocal llm_turn
        llm_turn += 1
        if llm_turn == 1:
            return llm_http_ok(
                None,
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": '{"n":3}'},
                    }
                ],
            )
        return llm_http_ok("done")

    fake_sys = _make_mcp_router(
        tools,
        lambda _name, _args, _eff: _http_ok(
            {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"pong": True}}}
        ),
        session_id="mcp-sess-42",
        capture=seen,
        llm_fn=llm_fn,
    )

    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://localhost')"
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('mcp1', 'mcp', ?)",
            (json.dumps(mcp_cfg),),
        )
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a_llm', 'llm', 'm')")
        # Explicit least-privilege binding with zero rows in `tools`.
        conn.execute("INSERT INTO agent_tools VALUES ('a_llm', 'mcp1', 'ping')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call_srv', 'call', ?)",
            (json.dumps({"server": "mcp1", "tool": "ping", "arguments": {"n": {"$ref": "$.x"}}}),),
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call_ovr', 'call', ?)",
            (json.dumps({"server": "mcp1", "tool": "ping", "timeout_s": 4}),),
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('mcp2', 'mcp', ?)",
            (json.dumps({"url": "http://mcp2.local/mcp"}),),
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call_bare', 'call', ?)",
            (json.dumps({"server": "mcp2", "tool": "ping"}),),
        )

        llm_ticks = list(run_kernel(conn, agent_id="a_llm", input_data={}, sys_fn=fake_sys))
        assert llm_ticks[-1].status == "done"
        assert llm_ticks[-1].contexts["_mcp"]["mcp1"]["status"] == "ready"
        assert llm_ticks[-1].contexts["_mcp"]["mcp1"]["session_id"] == "mcp-sess-42"
        assert [t["name"] for t in llm_ticks[-1].contexts["_mcp"]["mcp1"]["tools"]] == [
            "ping",
            "secret_op",
        ]

        # Handshake -> llm -> tools/call -> llm.
        methods = [e["args"]["body"].get("method", "llm") for e in seen]
        assert methods == [
            "initialize",
            "notifications/initialized",
            "tools/list",
            "llm",
            "tools/call",
            "llm",
        ]
        # Only `ping` is exposed to the LLM (not `secret_op`).
        llm_req = seen[3]
        assert [t["function"]["name"] for t in llm_req["args"]["body"]["tools"]] == ["ping"]

        init_eff, notif_eff, list_eff, call_eff = seen[0], seen[1], seen[2], seen[4]
        assert "id" not in notif_eff["args"]["body"]
        assert "Mcp-Session-Id" not in init_eff["args"]["headers"]
        for eff in (init_eff, notif_eff, list_eff, call_eff):
            assert eff["op"] == "http.post"
            assert eff["timeout_s"] == 12
            assert eff["args"]["timeout_s"] == 12
            assert eff["args"]["auth_env"] == "MCP_TOKEN"
            assert eff["args"]["headers"]["X-Custom"] == "abc"
            assert eff["args"]["headers"]["Accept"] == "application/json"
        for eff in (notif_eff, list_eff, call_eff):
            assert eff["args"]["headers"]["Mcp-Session-Id"] == "mcp-sess-42"
        assert call_eff["args"]["body"]["params"] == {"name": "ping", "arguments": {"n": 3}}
        assert llm_ticks[-1].contexts["t1"]["messages"][1] == {
            "role": "tool",
            "tool_call_id": "c1",
            "content": '{"pong":true}',
        }

        for agent_id, data, expected_args, expected_timeout in (
            ("a_call_srv", {"x": 9}, {"n": 9}, 12),
            ("a_call_ovr", {"k": "v"}, {"k": "v"}, 4),
            ("a_call_bare", {"k": "v"}, {"k": "v"}, None),
        ):
            seen.clear()
            ticks = list(run_kernel(conn, agent_id=agent_id, input_data=data, sys_fn=fake_sys))
            assert ticks[-1].status == "done"
            assert ticks[-1].tasks["t1"]["result"] == {"pong": True}
            call = seen[-1]
            assert call["op"] == "http.post"
            assert call["args"]["body"]["method"] == "tools/call"
            assert call["args"]["body"]["params"]["arguments"] == expected_args
            assert call.get("timeout_s") == expected_timeout
            assert call["args"].get("timeout_s") == expected_timeout
            if agent_id == "a_call_bare":
                assert call["args"]["headers"]["Accept"] == "application/json, text/event-stream"
                assert "auth_env" not in call["args"]


def test_mcp_least_privilege_wildcard_pagination_and_shared_init() -> None:
    tools = [
        {"name": "allowed", "description": "OK"},
        {"name": "forbidden", "description": "Nope"},
    ]
    seen: list[dict[str, Any]] = []
    llm_turns: dict[str, int] = {}

    def llm_fn(eff: dict[str, Any]) -> dict[str, Any]:
        sys_msg = eff["args"]["body"]["messages"][0]["content"]
        llm_turns[sys_msg] = llm_turns.get(sys_msg, 0) + 1
        if llm_turns[sys_msg] == 1:
            if sys_msg == "one":
                # Hallucinate calling an unbound server tool alongside an allowed one.
                return llm_http_ok(
                    None,
                    tool_calls=[
                        {"id": "c_ok", "function": {"name": "allowed", "arguments": "{}"}},
                        {"id": "c_no", "function": {"name": "forbidden", "arguments": "{}"}},
                    ],
                )
            return llm_http_ok(
                None,
                tool_calls=[{"id": "c_w", "function": {"name": "forbidden", "arguments": "{}"}}],
            )
        return llm_http_ok("ok")

    fake_sys = _make_mcp_router(
        tools,
        lambda name, _args, _eff: _http_ok(
            {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": name}]}}
        ),
        page_size=1,
        session_id=None,
        capture=seen,
        llm_fn=llm_fn,
    )

    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://localhost')"
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction) VALUES"
            " ('a_exp', 'llm', 'm', 'one'),"
            " ('a_wild', 'llm', 'm', 'two'),"
            " ('root', 'parallel', NULL, '')"
        )
        conn.execute("INSERT INTO agent_tools VALUES ('a_exp', 'srv', 'allowed')")
        conn.execute("INSERT INTO agent_tools VALUES ('a_wild', 'srv', NULL)")
        conn.execute("INSERT INTO agent_children VALUES ('root', 0, 'a_exp', NULL)")
        conn.execute("INSERT INTO agent_children VALUES ('root', 1, 'a_wild', NULL)")

        ticks = list(run_kernel(conn, agent_id="root", input_data={}, sys_fn=fake_sys))

    last = ticks[-1]
    assert last.status == "done"
    # Parallel siblings coordinate on a single initialize -> initialized -> 2-page tools/list.
    init_calls = [e for e in seen if e["args"]["body"].get("method") == "initialize"]
    list_calls = [e for e in seen if e["args"]["body"].get("method") == "tools/list"]
    tool_calls = [e for e in seen if e["args"]["body"].get("method") == "tools/call"]
    assert len(init_calls) == 1
    assert len(list_calls) == 2
    assert list_calls[1]["args"]["body"]["params"] == {"cursor": "1"}
    # Omitted Mcp-Session-Id is never sent back as a header.
    assert all("Mcp-Session-Id" not in e["args"].get("headers", {}) for e in seen)
    # `forbidden` was rejected in pure SQL for `a_exp`, so only `allowed` and `a_wild`'s call ran.
    assert [e["args"]["body"]["params"]["name"] for e in tool_calls] == ["allowed", "forbidden"]
    # Shared _mcp survives child-task context pruning inside parallel join.
    assert list(last.contexts) == ["t1", "_mcp"]


@pytest.mark.parametrize(
    ("resp", "expect_ok", "expected_val"),
    [
        (
            _http_ok(
                {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "hi"}]}}
            ),
            True,
            "hi",
        ),
        (
            _http_ok(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
                    },
                }
            ),
            True,
            "a\nb",
        ),
        (
            _http_ok(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "structuredContent": {"n": 7},
                        "content": [{"type": "text", "text": "skip"}],
                    },
                }
            ),
            True,
            {"n": 7},
        ),
        (
            _http_ok(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "content": [
                            {"type": "text", "text": "x"},
                            {"type": "image", "data": "AA=="},
                        ]
                    },
                }
            ),
            True,
            [{"type": "text", "text": "x"}, {"type": "image", "data": "AA=="}],
        ),
        (
            _http_ok(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"isError": True, "content": [{"type": "text", "text": "boom"}]},
                }
            ),
            False,
            "boom",
        ),
        (
            _http_ok(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "error": {"code": -32000, "message": "denied"},
                }
            ),
            False,
            "MCP error: denied",
        ),
        (
            {"ok": False, "error": "HTTP 502: bad gateway"},
            False,
            "HTTP 502: bad gateway",
        ),
        (
            _http_ok(
                {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"final": True}}},
                events=[
                    {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"p": 1}},
                    {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"final": True}}},
                ],
            ),
            True,
            {"final": True},
        ),
    ],
)
def test_mcp_call_result_shaping_in_call_and_llm(
    resp: dict[str, Any], expect_ok: bool, expected_val: Any
) -> None:
    tools = [{"name": "op"}]
    llm_turn = 0

    def llm_fn(_eff: dict[str, Any]) -> dict[str, Any]:
        nonlocal llm_turn
        llm_turn += 1
        if llm_turn == 1:
            return llm_http_ok(
                None, tool_calls=[{"id": "c1", "function": {"name": "op", "arguments": "{}"}}]
            )
        return llm_http_ok("done")

    fake_sys = _make_mcp_router(tools, lambda _n, _a, _e: resp, llm_fn=llm_fn)

    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://localhost')"
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c', 'call', '{\"server\":\"srv\",\"tool\":\"op\"}')"
        )
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('l', 'llm', 'm')")
        conn.execute("INSERT INTO agent_tools VALUES ('l', 'srv', NULL)")

        call_ticks = list(run_kernel(conn, agent_id="c", input_data={}, sys_fn=fake_sys))
        if expect_ok:
            assert call_ticks[-1].status == "done"
            assert call_ticks[-1].tasks["t1"]["result"] == expected_val
        else:
            assert call_ticks[-1].status == "failed"
            assert call_ticks[-1].tasks["t1"]["result"] == {"error": expected_val}

        llm_ticks = list(run_kernel(conn, agent_id="l", input_data={}, sys_fn=fake_sys))
        assert llm_ticks[-1].status == "done"
        tmsg = next(m for m in llm_ticks[-1].contexts["t1"]["messages"] if m["role"] == "tool")
        if expect_ok:
            expected_str = (
                expected_val
                if isinstance(expected_val, str)
                else json.dumps(expected_val, separators=(",", ":"))
            )
            assert tmsg["content"] == expected_str
        else:
            assert json.loads(tmsg["content"]) == {"error": expected_val}


def test_mcp_keeps_coroutine_plan_and_non_mcp_omits_contexts_key() -> None:
    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://localhost')"
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id) VALUES ('a_plain', 'llm', 'm')"
        )
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a_mcp', 'llm', 'm')")
        conn.execute("INSERT INTO agent_tools VALUES ('a_mcp', 'srv', NULL)")
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('a_call', 'call', '{\"server\":\"srv\",\"tool\":\"op\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('a_map', 'map', '{\"over\":\"$.items\"}')"
        )
        conn.execute("INSERT INTO agent_children VALUES ('a_map', 0, 'a_call', NULL)")

        plain_ticks = list(
            run_kernel(
                conn,
                agent_id="a_plain",
                input_data={},
                sys_fn=lambda effs: {e["id"]: llm_http_ok("hi") for e in effs},
            )
        )
        assert list(plain_ticks[-1].contexts) == ["t1"]

        conn.create_function("sys", 1, lambda _p: "{}")
        base_sql = load_kernel_sql()
        outer = (
            "SELECT tick, seq, status, phase, active_task, tasks,"
            " json(contexts) AS contexts, pending, completions, usage\nFROM world;"
        )
        probe = base_sql.replace(outer, "SELECT typeof(contexts) AS ctx_type FROM world;")
        for agent_id, payload in (
            ("a_mcp", "{}"),
            ("a_call", "{}"),
            ("a_map", '{"items":[{}]}'),
        ):
            params = {"agent_id": agent_id, "input": payload, "session_id": None}
            plan = conn.execute("\n".join(("EXPLAIN QUERY PLAN", base_sql)), params).fetchall()
            top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
            assert "CO-ROUTINE" in top_level
            assert "USE TEMP B-TREE" not in top_level
            assert "MATERIALIZE" not in top_level
            types = {row["ctx_type"] for row in conn.execute(probe, params).fetchall()}
            assert types == {"blob"}


@pytest.mark.parametrize(
    "bad_cfg",
    [
        "{}",
        '{"url": ""}',
        '{"url": "ftp://example.com/mcp"}',
        '{"url": "http://"}',
        '{"url": "http:///mcp"}',
        '{"url": "http://?q"}',
        '{"url": "http://#f"}',
        '{"url": "http://:80/mcp"}',
        '{"url": "http://@/mcp"}',
        '{"url": "https://example.com/a b"}',
        '{"url": "https://example.com/\\u000b"}',
        '{"url": "https://example.com/\\u0000"}',
        '{"url": "https://example.com/\\u007f"}',
        '{"url": "https://example.com/mcp", "auth_env": "bad_lower"}',
        '{"url": "https://example.com/mcp", "auth_env": "1BAD"}',
        '{"url": "https://example.com/mcp", "headers": "nope"}',
        '{"url": "https://example.com/mcp", "headers": {"": "v"}}',
        '{"url": "https://example.com/mcp", "headers": {"X-N": 1}}',
        '{"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer secret"}}',
        '{"url": "https://example.com/mcp", "headers": {"X-Bad:foo": "v"}}',
        '{"url": "https://example.com/mcp", "headers": {"X Bad": "v"}}',
        '{"url": "https://example.com/mcp", "headers": {"X-Bad\\n": "v"}}',
        '{"url": "https://example.com/mcp", "headers": {"X-A": "bad\\r\\nval"}}',
        '{"url": "https://example.com/mcp", "headers": {"X-A": "bad\\u000bval"}}',
        '{"url": "https://example.com/mcp", "headers": {"X-A": "bad\\u0000val"}}',
        '{"url": "https://example.com/mcp", "headers": {"X-A": "bad\\u007fval"}}',
        '{"url": "https://example.com/mcp", "timeout_s": 0}',
        '{"url": "https://example.com/mcp", "timeout_s": -1}',
        '{"url": "https://example.com/mcp", "timeout_s": 1e400}',
        '{"url": "https://example.com/mcp", "timeout_s": true}',
        '{"url": "https://example.com/mcp", "timeout_s": "5"}',
    ],
)
def test_definition_errors_mcp_invalid_config(bad_cfg: str) -> None:
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://h')")
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('bad', 'mcp', ?)", (bad_cfg,)
        )
        # Call and LLM agents point to bad MCP server directly with zero `tools` rows.
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c', 'call', '{\"server\":\"bad\",\"tool\":\"t\"}')"
        )
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('l', 'llm', 'm')")
        conn.execute("INSERT INTO agent_tools VALUES ('l', 'bad', NULL)")
        conn.execute("INSERT INTO agents (id, kind) VALUES ('seq', 'sequential')")
        conn.execute("INSERT INTO agent_children VALUES ('seq', 0, 'c', NULL)")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('ok', 'call', '{\"op\":\"io.emit\"}')"
        )
        errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("mcp_server_invalid_config", "bad") in errs
        scoped = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = 'seq'"
            ).fetchall()
        }
        assert ("mcp_server_invalid_config", "bad") in scoped
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM agent_definition_errors WHERE root_agent_id = 'ok'"
            ).fetchone()[0]
            == 0
        )

        # Kernel enforces identical guards at runtime with 0 sys() calls.
        sys_calls = 0

        def fail_sys(effs: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal sys_calls
            sys_calls += len(effs)
            return {}

        for aid in ("c", "l"):
            ticks = list(run_kernel(conn, agent_id=aid, input_data={}, sys_fn=fail_sys))
            assert ticks[-1].status == "failed"
            assert "mcp tool_server bad" in ticks[-1].tasks["t1"]["result"]["error"]
        assert sys_calls == 0


def test_stale_mcp_tools_row_does_not_skew_views_or_kernel() -> None:
    """Stale `tools` rows under an MCP server are ignored consistently in views and kernel."""
    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('bad_mcp', 'mcp', '{}')"
        )
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('bad_mcp', 'ghost')")
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c_unbound', 'call', '{\"tool\":\"ghost\"}')"
        )
        errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("call_unknown_tool", "c_unbound") in errs
        scoped = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors"
                " WHERE root_agent_id = 'c_unbound'"
            ).fetchall()
        }
        assert ("call_unknown_tool", "c_unbound") in scoped
        assert ("mcp_server_invalid_config", "bad_mcp") not in scoped

        ticks = list(
            run_kernel(conn, agent_id="c_unbound", input_data={}, sys_fn=lambda _e: {})
        )
        assert ticks[-1].status == "failed"
        assert "Unknown tool: ghost" in ticks[-1].tasks["t1"]["result"]["error"]


def test_definition_errors_llm_duplicate_tool_name() -> None:
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://h')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('s1', 'python')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('s2', 'python')")
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('m1', 'mcp', '{\"url\":\"http://m1.local/mcp\"}')"
        )
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('s1', 'dup'), ('s2', 'dup')")
        for aid in ("dup_exp", "dup_wild", "dup_mix", "dup_mcp", "same_srv_ok"):
            conn.execute("INSERT INTO agents (id, kind, model_id) VALUES (?, 'llm', 'm')", (aid,))
        conn.executemany(
            "INSERT INTO agent_tools VALUES (?, ?, ?)",
            [
                ("dup_exp", "s1", "dup"),
                ("dup_exp", "s2", "dup"),
                ("dup_wild", "s1", None),
                ("dup_wild", "s2", None),
                ("dup_mix", "s1", "dup"),
                ("dup_mix", "s2", None),
                ("dup_mcp", "s1", "dup"),
                ("dup_mcp", "m1", "dup"),
                ("same_srv_ok", "s1", "dup"),
                ("same_srv_ok", "s1", None),
            ],
        )
        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        for aid in ("dup_exp", "dup_wild", "dup_mix", "dup_mcp"):
            assert ("llm_duplicate_tool_name", aid) in found
        assert ("llm_duplicate_tool_name", "same_srv_ok") not in found
