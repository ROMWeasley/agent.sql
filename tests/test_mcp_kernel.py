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


def test_mcp_map_sequential_and_multi_server_coordination() -> None:
    """map shares one handshake, sequential reuses _mcp, and multi-server inits batch together."""
    batches: list[list[str]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        batches.append([e["args"]["body"].get("method", "llm") for e in effects])
        out: dict[str, Any] = {}
        for e in effects:
            srv_tools = [{"name": "op_b"}] if "srv_b" in e["args"]["url"] else [{"name": "op"}]
            out[e["id"]] = _make_mcp_router(
                srv_tools,
                lambda _n, args, _e: _http_ok(
                    {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": args}}
                ),
            )([e])[e["id"]]
        return out

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://h')")
        for sid in ("srv_a", "srv_b"):
            conn.execute(
                "INSERT INTO tool_servers (id, kind, config) VALUES (?, 'mcp', ?)",
                (sid, json.dumps({"url": f"http://{sid}.local/mcp"})),
            )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, config) VALUES"
            " ('c_op', 'call', NULL, '{\"server\":\"srv_a\",\"tool\":\"op\"}'),"
            " ('l_op', 'llm', 'm', '{}'),"
            " ('l_both', 'llm', 'm', '{}'),"
            " ('m_call', 'map', NULL, '{\"over\":\"$.items\",\"item_key\":\"v\"}'),"
            " ('m_llm', 'map', NULL, '{\"over\":\"$.items\",\"item_key\":\"v\"}'),"
            " ('seq', 'sequential', NULL, '{}')"
        )
        conn.execute("INSERT INTO agent_tools VALUES ('l_op', 'srv_a', NULL)")
        conn.execute(
            "INSERT INTO agent_tools VALUES ('l_both', 'srv_a', NULL), ('l_both', 'srv_b', NULL)"
        )
        conn.executemany(
            "INSERT INTO agent_children VALUES (?, 0, ?, NULL)",
            [("m_call", "c_op"), ("m_llm", "l_op"), ("seq", "c_op")],
        )
        conn.execute("INSERT INTO agent_children VALUES ('seq', 1, 'l_op', NULL)")

        # map over 3 call items: 1 handshake, 3 batched tools/call, _mcp survives pruning.
        ticks = list(
            run_kernel(conn, agent_id="m_call", input_data={"items": [1, 2, 3]}, sys_fn=fake_sys)
        )
        assert ticks[-1].status == "done"
        assert [r["v"] for r in ticks[-1].tasks["t1"]["result"]] == [1, 2, 3]
        assert sum(b.count("initialize") for b in batches) == 1
        assert ["tools/call", "tools/call", "tools/call"] in batches
        assert list(ticks[-1].contexts) == ["t1", "_mcp"]

        # map over 3 llm items shares 1 handshake too.
        batches.clear()
        ticks_l = list(
            run_kernel(conn, agent_id="m_llm", input_data={"items": [1, 2, 3]}, sys_fn=fake_sys)
        )
        assert ticks_l[-1].status == "done"
        assert sum(b.count("initialize") for b in batches) == 1
        assert ["llm", "llm", "llm"] in batches

        # sequential child 0 initializes srv_a; child 1 reuses _mcp without re-initializing.
        batches.clear()
        ticks_s = list(run_kernel(conn, agent_id="seq", input_data={}, sys_fn=fake_sys))
        assert ticks_s[-1].status == "done"
        assert sum(b.count("initialize") for b in batches) == 1

        # multi-server llm initializes srv_a and srv_b in the SAME effect batch.
        batches.clear()
        ticks_b = list(run_kernel(conn, agent_id="l_both", input_data={}, sys_fn=fake_sys))
        assert ticks_b[-1].status == "done"
        assert batches[0] == ["initialize", "initialize"]


def test_mcp_parallel_shared_init_failure_and_fail_fast_cancel() -> None:
    """Shared init failure fails cleanly once; sibling failure cancels mcp_wait cleanly."""
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://h')")
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, config) VALUES"
            " ('c_mcp', 'call', NULL, '{\"server\":\"srv\",\"tool\":\"op\"}'),"
            " ('c_bad', 'call', NULL, '{\"tool\":\"missing_local\"}'),"
            " ('p_fail_init', 'parallel', NULL, '{}'),"
            " ('p_fast', 'parallel', NULL, '{}'),"
            " ('parent_llm', 'llm', 'm', '{}')"
        )
        conn.executemany(
            "INSERT INTO agent_children VALUES (?, ?, ?, NULL)",
            [
                ("p_fail_init", 0, "c_mcp"),
                ("p_fail_init", 1, "c_mcp"),
                ("p_fast", 0, "c_mcp"),
                ("p_fast", 1, "c_bad"),
            ],
        )
        conn.execute("INSERT INTO agent_subagents VALUES ('parent_llm', 'p_fast')")

        inits = 0

        def fail_init(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal inits
            inits += sum(1 for e in effects if e["args"]["body"].get("method") == "initialize")
            return {e["id"]: {"ok": False, "error": "HTTP 503: down"} for e in effects}

        t_init = list(run_kernel(conn, agent_id="p_fail_init", input_data={}, sys_fn=fail_init))
        assert t_init[-1].status == "failed"
        assert inits == 1
        assert "HTTP 503: down" in t_init[-1].tasks["t1"]["result"]["error"]

        # Sibling B fails immediately while A waits on MCP init; both root parallel and subagent.
        t_fast = list(
            run_kernel(
                conn,
                agent_id="p_fast",
                input_data={},
                sys_fn=_make_mcp_router([{"name": "op"}]),
            )
        )
        assert t_fast[-1].status == "failed"
        assert "Unknown tool: missing_local" in t_fast[-1].tasks["t1"]["result"]["error"]

        turn = 0

        def parent_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal turn
            out: dict[str, Any] = {}
            for e in effects:
                if "messages" in (e["args"].get("body") or {}):
                    turn += 1
                    out[e["id"]] = (
                        llm_http_ok(
                            None,
                            tool_calls=[
                                {"id": "sc1", "function": {"name": "p_fast", "arguments": "{}"}}
                            ],
                        )
                        if turn == 1
                        else llm_http_ok("recovered")
                    )
                else:
                    out[e["id"]] = _make_mcp_router([{"name": "op"}])([e])[e["id"]]
            return out

        t_par = list(run_kernel(conn, agent_id="parent_llm", input_data={}, sys_fn=parent_sys))
        assert t_par[-1].status == "done"
        tmsg = next(m for m in t_par[-1].contexts["t1"]["messages"] if m["role"] == "tool")
        assert "Unknown tool: missing_local" in json.loads(tmsg["content"])["error"]


def test_mcp_empty_pages_and_empty_tool_list() -> None:
    """Empty intermediate pages continue pagination; empty tools: [] works for wildcard only."""
    pages = [
        {"tools": [{"name": "t1"}], "nextCursor": "c1"},
        {"tools": [], "nextCursor": "c2"},
        {"tools": [{"name": "t2"}]},
    ]
    idx = 0

    def paged_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal idx
        out: dict[str, Any] = {}
        for e in effects:
            body = e["args"]["body"]
            method, rid = body.get("method"), body.get("id")
            if method == "tools/list":
                res = pages[idx]
                idx += 1
                out[e["id"]] = _http_ok({"jsonrpc": "2.0", "id": rid, "result": res})
            else:
                out[e["id"]] = _make_mcp_router([])([e])[e["id"]]
        return out

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://h')")
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute("INSERT INTO agents (id, model_id) VALUES ('l_wild', 'm'), ('l_exp', 'm')")
        conn.execute(
            "INSERT INTO agent_tools VALUES ('l_wild', 'srv', NULL), ('l_exp', 'srv', 'need')"
        )

        ticks = list(run_kernel(conn, agent_id="l_wild", input_data={}, sys_fn=paged_sys))
        assert ticks[-1].status == "done"
        assert [t["name"] for t in ticks[-1].contexts["_mcp"]["srv"]["tools"]] == ["t1", "t2"]

        # Empty catalog: wildcard omits `tools` from LLM payload; explicit binding fails fast.
        llm_reqs: list[dict[str, Any]] = []
        empty_sys = _make_mcp_router([], capture=llm_reqs)
        t_wild = list(run_kernel(conn, agent_id="l_wild", input_data={}, sys_fn=empty_sys))
        assert t_wild[-1].status == "done"
        llm_body = next(e["args"]["body"] for e in llm_reqs if "messages" in e["args"]["body"])
        assert "tools" not in llm_body

        llm_reqs.clear()
        t_exp = list(run_kernel(conn, agent_id="l_exp", input_data={}, sys_fn=empty_sys))
        assert t_exp[-1].status == "failed"
        assert "does not expose bound tool: need" in t_exp[-1].tasks["t1"]["result"]["error"]
        assert not any("messages" in e["args"]["body"] for e in llm_reqs)


@pytest.mark.parametrize(
    ("pages", "expected_err"),
    [
        ([{"tools": [{"name": "a"}, {"name": "a"}]}], "duplicate tool name"),
        (
            [{"tools": [{"name": "a"}], "nextCursor": "c1"}, {"tools": [{"name": "a"}]}],
            "duplicate tool name",
        ),
        ([{"tools": ["bad"]}], "invalid tool entry"),
        ([{"tools": [{"name": "bad.name"}]}], "invalid tool entry"),
        ([{"tools": [{"name": "a", "inputSchema": "nope"}]}], "invalid tool entry"),
        ([{"tools": [{"name": "a"}], "nextCursor": 123}], "nextCursor must be a string"),
        (
            [
                {"tools": [{"name": "a"}], "nextCursor": "c1"},
                {"tools": [{"name": "b"}], "nextCursor": "c2"},
                {"tools": [{"name": "c"}], "nextCursor": "c1"},
            ],
            "cursor cycle",
        ),
        (
            [{"tools": [], "nextCursor": f"c{i}"} for i in range(105)],
            "exceeded 100 pages",
        ),
    ],
)
def test_mcp_tools_list_protocol_rejections(
    pages: list[dict[str, Any]], expected_err: str
) -> None:
    page_idx = 0

    def bad_list_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal page_idx
        out: dict[str, Any] = {}
        for e in effects:
            body = e["args"]["body"]
            if body.get("method") == "tools/list":
                res = pages[min(page_idx, len(pages) - 1)]
                page_idx += 1
                out[e["id"]] = _http_ok({"jsonrpc": "2.0", "id": body.get("id"), "result": res})
            else:
                out[e["id"]] = _make_mcp_router([])([e])[e["id"]]
        return out

    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c', 'call', '{\"server\":\"srv\",\"tool\":\"a\"}')"
        )
        ticks = list(run_kernel(conn, agent_id="c", input_data={}, sys_fn=bad_list_sys))
    assert ticks[-1].status == "failed"
    assert expected_err in ticks[-1].tasks["t1"]["result"]["error"]


def test_mcp_post_discovery_collisions_and_call_least_privilege() -> None:
    """Post-discovery catches cross-server duplicates, subagent collisions, and call bounds."""
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://h')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'shared')")
        for sid in ("m1", "m2"):
            conn.execute(
                "INSERT INTO tool_servers (id, kind, config) VALUES (?, 'mcp', ?)",
                (sid, json.dumps({"url": f"http://{sid}.local/mcp"})),
            )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, config) VALUES"
            " ('dup_mm', 'llm', 'm', '{}'),"
            " ('dup_pm', 'llm', 'm', '{}'),"
            " ('sub_col', 'llm', 'm', '{}'),"
            " ('helper', 'call', NULL, '{\"op\":\"io.emit\"}'),"
            " ('c_amb', 'call', NULL, '{\"tool\":\"shared\"}'),"
            " ('c_exp', 'call', NULL, '{\"tool\":\"forbidden\"}')"
        )
        conn.executemany(
            "INSERT INTO agent_tools VALUES (?, ?, ?)",
            [
                ("dup_mm", "m1", None),
                ("dup_mm", "m2", None),
                ("dup_pm", "py", "shared"),
                ("dup_pm", "m1", None),
                ("sub_col", "m1", None),
                ("c_amb", "m1", None),
                ("c_amb", "m2", None),
                ("c_exp", "m1", "allowed"),
            ],
        )
        conn.execute("INSERT INTO agent_subagents VALUES ('sub_col', 'helper')")

        tools = [{"name": "shared"}, {"name": "helper"}, {"name": "allowed"}, {"name": "forbidden"}]
        tool_calls = 0

        def sys_fn(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal tool_calls
            tool_calls += sum(1 for e in effects if e["args"]["body"].get("method") == "tools/call")
            return _make_mcp_router(tools)(effects)

        for aid, substr in (
            ("dup_mm", "duplicate tool name"),
            ("dup_pm", "duplicate tool name"),
            ("sub_col", "both a tool and a sub-agent"),
            ("c_amb", "Ambiguous tool"),
            ("c_exp", "Unknown tool: forbidden"),
        ):
            ticks = list(run_kernel(conn, agent_id=aid, input_data={}, sys_fn=sys_fn))
            assert ticks[-1].status == "failed"
            assert substr in ticks[-1].tasks["t1"]["result"]["error"]
        assert tool_calls == 0


@pytest.mark.parametrize(
    ("stage", "resp", "expect_ok", "err_substr"),
    [
        ("initialize", {"ok": False, "error": "HTTP 401: unauth"}, False, "HTTP 401"),
        ("initialize", _http_ok({"jsonrpc": "2.0", "id": 1, "error": "bad"}), False, "bad"),
        ("initialize", _http_ok(None, status=202), False, "Invalid JSON-RPC initialize"),
        (
            "initialize",
            _http_ok(
                {"jsonrpc": "2.0", "method": "notifications/log"},
                events=[{"jsonrpc": "2.0", "method": "notifications/log"}],
            ),
            False,
            "missing result",
        ),
        ("notifications/initialized", _http_ok(None, status=202), True, ""),
        ("notifications/initialized", _http_ok(None, status=204), True, ""),
        ("notifications/initialized", _http_ok(None, status=200), True, ""),
        (
            "notifications/initialized",
            _http_ok(
                {"jsonrpc": "2.0", "method": "notifications/log"},
                events=[{"jsonrpc": "2.0", "method": "notifications/log"}],
            ),
            True,
            "",
        ),
        (
            "notifications/initialized",
            _http_ok({"jsonrpc": "2.0", "error": {"code": -1, "message": "denied"}}),
            False,
            "denied",
        ),
        ("tools/list", {"ok": False, "error": "HTTP 500: boom"}, False, "HTTP 500"),
        ("tools/list", _http_ok(None, status=202), False, "Invalid JSON-RPC tools/list"),
        (
            "tools/list",
            _http_ok(
                {"jsonrpc": "2.0", "method": "notifications/log"},
                events=[{"jsonrpc": "2.0", "method": "notifications/log"}],
            ),
            False,
            "missing result.tools",
        ),
    ],
)
def test_mcp_handshake_stage_responses_and_errors(
    stage: str, resp: dict[str, Any], expect_ok: bool, err_substr: str
) -> None:
    def sys_fn(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for e in effects:
            if e["args"]["body"].get("method") == stage:
                out[e["id"]] = resp
            else:
                out[e["id"]] = _make_mcp_router(
                    [{"name": "op"}],
                    lambda _n, _a, _e: _http_ok(
                        {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": "ok"}}
                    ),
                )([e])[e["id"]]
        return out

    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c', 'call', '{\"server\":\"srv\",\"tool\":\"op\"}')"
        )
        ticks = list(run_kernel(conn, agent_id="c", input_data={}, sys_fn=sys_fn))
    if expect_ok:
        assert ticks[-1].status == "done"
    else:
        assert ticks[-1].status == "failed"
        assert err_substr in ticks[-1].tasks["t1"]["result"]["error"]


def test_mcp_sse_trailing_notifications_and_falsy_structured_content() -> None:
    """SSE selects the last result/error frame even with trailing notifications."""
    def sse_wrap(msg: dict[str, Any]) -> dict[str, Any]:
        return _http_ok(
            {"jsonrpc": "2.0", "method": "notifications/tail"},
            events=[
                {"jsonrpc": "2.0", "method": "notifications/progress"},
                msg,
                {"jsonrpc": "2.0", "method": "notifications/tail"},
            ],
        )

    def sse_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for e in effects:
            body = e["args"]["body"]
            method, rid = body.get("method"), body.get("id")
            if method == "initialize":
                out[e["id"]] = sse_wrap({"jsonrpc": "2.0", "id": rid, "result": {}})
            elif method == "notifications/initialized":
                out[e["id"]] = _http_ok(None, status=202)
            elif method == "tools/list":
                out[e["id"]] = sse_wrap(
                    {"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "op"}]}}
                )
            else:
                out[e["id"]] = sse_wrap(
                    {"jsonrpc": "2.0", "id": rid, "result": {"structuredContent": False}}
                )
        return out

    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c', 'call', '{\"server\":\"srv\",\"tool\":\"op\"}')"
        )
        assert list(run_kernel(conn, agent_id="c", input_data={}, sys_fn=sse_sys))[-1].tasks[
            "t1"
        ]["result"] is False

        for result_obj, expect_ok, expected in (
            ({"structuredContent": 0}, True, 0),
            ({"structuredContent": ""}, True, ""),
            ({"structuredContent": None, "content": [{"type": "text", "text": "fb"}]}, True, "fb"),
            ({"content": []}, True, []),
            (
                {
                    "isError": True,
                    "content": [{"type": "text", "text": "e1"}, {"type": "text", "text": "e2"}],
                },
                False,
                "e1\ne2",
            ),
        ):
            t = list(
                run_kernel(
                    conn,
                    agent_id="c",
                    input_data={},
                    sys_fn=_make_mcp_router(
                        [{"name": "op"}],
                        lambda _n, _a, _e, r=result_obj: _http_ok(
                            {"jsonrpc": "2.0", "id": 1, "result": r}
                        ),
                    ),
                )
            )
            assert t[-1].status == ("done" if expect_ok else "failed")
            if expect_ok:
                assert t[-1].tasks["t1"]["result"] == expected
            else:
                assert t[-1].tasks["t1"]["result"] == {"error": expected}


def test_mcp_discovery_respects_max_ticks_and_max_world_bytes() -> None:
    """max_ticks halts mid-handshake and max_world_bytes fails cleanly during pagination."""
    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config)"
            " VALUES ('srv', 'mcp', '{\"url\":\"http://srv.local/mcp\"}')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c', 'call', '{\"server\":\"srv\",\"tool\":\"t0\"}')"
        )
        conn.execute("INSERT OR REPLACE INTO settings VALUES ('max_ticks', '5')")
        t_lim = list(
            run_kernel(conn, agent_id="c", input_data={}, sys_fn=_make_mcp_router([{"name": "t0"}]))
        )
        assert t_lim[-1].status == "limit"
        assert t_lim[-1].tasks["t1"]["result"]["limit"] == "max_ticks"

        conn.execute("INSERT OR REPLACE INTO settings VALUES ('max_ticks', '500')")
        conn.execute("INSERT OR REPLACE INTO settings VALUES ('max_world_bytes', '2500')")
        big_tools = [{"name": f"t{i}", "description": "x" * 200} for i in range(25)]
        t_mem = list(
            run_kernel(
                conn,
                agent_id="c",
                input_data={},
                sys_fn=_make_mcp_router(big_tools, page_size=5),
            )
        )
        assert t_mem[-1].status == "failed"
        assert "World size limit exceeded" in t_mem[-1].tasks["t1"]["result"]["error"]
