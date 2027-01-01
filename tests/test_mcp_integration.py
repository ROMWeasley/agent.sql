"""End-to-end tests for pure-SQL Streamable HTTP MCP over loopback HTTP, views, and CLI."""

import json
import threading
import uuid
from collections.abc import Generator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from helpers import llm_http_ok

from agent_sql.handlers.http import HttpPostHandler
from agent_sql.host.cli import main as cli_main
from agent_sql.host.db import open_db
from agent_sql.host.runner import run_agent

_TOOLS = [
    {
        "name": "double",
        "description": "Double an integer",
        "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}},
    },
    {
        "name": "echo_sess",
        "description": "Return active session id and auth presence",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "maybe_fail",
        "description": "Fail when requested",
        "inputSchema": {"type": "object", "properties": {"fail": {"type": "boolean"}}},
    },
    {
        "name": "sse_ok",
        "description": "Reply via multi-frame SSE",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


@contextmanager
def _streamable_mcp_server(
    expected_token: str | None,
    *,
    require_session: bool = True,
    page_size: int | None = None,
    sse_all: bool = False,
    fail_status: int | None = None,
) -> Generator[tuple[str, list[str]], None, None]:
    sessions: set[str] = set()
    lock = threading.Lock()
    methods_seen: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def _send_sse(self, payload: dict[str, Any], extra: dict[str, str] | None = None) -> None:
            raw_msg = json.dumps(payload).encode("utf-8")
            sse = (
                b"id: p0\ndata:\n\n"
                b'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                b"data: " + raw_msg + b"\n\n"
                b'data: {"jsonrpc":"2.0","method":"notifications/tail"}\n\n'
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def _send_json(
            self, code: int, payload: dict[str, Any], extra: dict[str, str] | None = None
        ) -> None:
            if sse_all and code == 200:
                self._send_sse(payload, extra=extra)
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            if fail_status is not None:
                echo = expected_token or ""
                self._send_json(fail_status, {"error": f"denied {echo}"})
                return
            if expected_token is not None and (
                self.headers.get("Authorization") != f"Bearer {expected_token}"
            ):
                self._send_json(401, {"error": f"unauthorized {expected_token}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            msg = json.loads(self.rfile.read(length).decode("utf-8"))
            method, mid = msg.get("method"), msg.get("id")
            with lock:
                methods_seen.append(str(method))

            if method == "initialize":
                extra: dict[str, str] = {}
                if require_session:
                    sid = uuid.uuid4().hex
                    with lock:
                        sessions.add(sid)
                    extra["Mcp-Session-Id"] = sid
                self._send_json(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}},
                    },
                    extra=extra,
                )
                return

            sid = self.headers.get("Mcp-Session-Id")
            if require_session:
                with lock:
                    valid = sid is not None and sid in sessions
                if not valid:
                    self._send_json(400, {"error": "invalid session"})
                    return

            if method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if method == "tools/list":
                if page_size is None:
                    res: dict[str, Any] = {"tools": _TOOLS}
                else:
                    cursor = (msg.get("params") or {}).get("cursor")
                    start = int(cursor) if cursor is not None else 0
                    res = {"tools": _TOOLS[start : start + page_size]}
                    if start + page_size < len(_TOOLS):
                        res["nextCursor"] = str(start + page_size)
                self._send_json(200, {"jsonrpc": "2.0", "id": mid, "result": res})
                return
            if method == "tools/call":
                params = msg.get("params") or {}
                name, args = params.get("name"), params.get("arguments") or {}
                if name == "sse_ok":
                    self._send_sse(
                        {
                            "jsonrpc": "2.0",
                            "id": mid,
                            "result": {"structuredContent": {"sse": True}},
                        }
                    )
                    return
                if name == "double":
                    res = {"structuredContent": args["n"] * 2}
                elif name == "echo_sess":
                    res = {"structuredContent": {"sid": sid}}
                elif name == "maybe_fail" and args.get("fail"):
                    res = {"isError": True, "content": [{"type": "text", "text": "boom"}]}
                else:
                    res = {"content": [{"type": "text", "text": "recovered"}]}
                self._send_json(200, {"jsonrpc": "2.0", "id": mid, "result": res})
                return
            self._send_json(200, {"jsonrpc": "2.0", "id": mid, "error": {"message": "nope"}})

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp", methods_seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_run_agent_streamable_http_mcp_auth_sse_recovery_and_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "mcp-secret-placeholder-99"  # noqa: S105
    monkeypatch.setenv("TEST_MCP_TOKEN", secret)
    db_path = tmp_path / "mcp.db"

    with _streamable_mcp_server(secret) as (mcp_url, methods_seen):
        cfg = json.dumps({"url": mcp_url, "auth_env": "TEST_MCP_TOKEN", "timeout_s": 5})
        with closing(open_db(db_path)) as conn:
            conn.execute(
                "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'stub', 'http://local')"
            )
            conn.execute(
                "INSERT INTO tool_servers (id, kind, config) VALUES ('srv', 'mcp', ?)", (cfg,)
            )
            conn.execute("INSERT INTO agents (id, model_id) VALUES ('a_llm', 'm')")
            conn.execute("INSERT INTO agent_tools VALUES ('a_llm', 'srv', NULL)")
            conn.execute(
                "INSERT INTO agents (id, kind, config) VALUES ('a_call', 'call', ?)",
                (
                    json.dumps(
                        {"server": "srv", "tool": "double", "arguments": {"n": {"$ref": "$.n"}}}
                    ),
                ),
            )
            conn.commit()
            assert conn.execute("SELECT COUNT(*) FROM tools").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        # `call` step resolves $ref and runs against the live session-enforced MCP server.
        call_res = run_agent(db_path, agent_id="a_call", input_data={"n": 21})
        assert call_res.status == "done"
        assert call_res.result == 42

        # `llm` step runs parallel tools/call, SSE unwrapping, isError recovery, and session reuse.
        turn = 0
        observed_msgs: list[dict[str, Any]] = []

        def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal turn
            turn += 1
            observed_msgs.clear()
            observed_msgs.extend(args["body"]["messages"])
            if turn == 1:
                return llm_http_ok(
                    None,
                    tool_calls=[
                        {"id": "t1", "function": {"name": "echo_sess", "arguments": "{}"}},
                        {
                            "id": "t2",
                            "function": {"name": "maybe_fail", "arguments": '{"fail":true}'},
                        },
                        {"id": "t3", "function": {"name": "sse_ok", "arguments": "{}"}},
                    ],
                )
            if turn == 2:
                return llm_http_ok(
                    None,
                    tool_calls=[{"id": "t4", "function": {"name": "echo_sess", "arguments": "{}"}}],
                )
            return llm_http_ok("all good")

        live_http = HttpPostHandler()

        def route_http(args: dict[str, Any]) -> dict[str, Any]:
            if isinstance(args.get("body"), dict) and "messages" in args["body"]:
                return fake_llm(args)
            return live_http(args)

        llm_res = run_agent(db_path, agent_id="a_llm", handlers={"http.post": route_http})
        assert llm_res.status == "done"
        assert llm_res.result == "all good"

        tool_msgs = [m for m in observed_msgs if m["role"] == "tool"]
        sid1 = json.loads(tool_msgs[0]["content"])["sid"]
        err_payload = json.loads(tool_msgs[1]["content"])
        sse_payload = json.loads(tool_msgs[2]["content"])
        sid2 = json.loads(tool_msgs[3]["content"])["sid"]
        assert sid1 == sid2
        assert err_payload == {"error": "boom"}
        assert sse_payload == {"sse": True}
        assert methods_seen.count("initialize") == 2

    # Auth secret must never appear in `effects`, and views reflect MCP `http.post` calls.
    with closing(open_db(db_path)) as conn:
        for row in conn.execute("SELECT args, completion FROM effects").fetchall():
            assert secret not in row["args"]
            assert secret not in row["completion"]

    assert cli_main(["--db", str(db_path), "trace", str(llm_res.run_id), "--json"]) == 0
    trace_out = json.loads(capsys.readouterr().out)
    assert trace_out["summary"]["tool_calls"] == 4
    summaries = [r["effect_summary"] for r in trace_out["timeline"] if r["effect_summary"]]
    assert any("http.post(initialize) -> ok" in s for s in summaries)
    assert any("http.post(notifications/initialized) -> ok" in s for s in summaries)
    assert any("http.post(tools/list) -> ok" in s for s in summaries)
    assert any(
        "http.post(tools/call:echo_sess) -> ok" in s
        and "http.post(tools/call:maybe_fail) -> ok" in s
        and "http.post(tools/call:sse_ok) -> ok" in s
        for s in summaries
    )


def test_run_agent_rejects_invalid_mcp_and_duplicate_tool_name(tmp_path: Path) -> None:
    db_path = tmp_path / "invalid.db"
    with closing(open_db(db_path)) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'stub', 'http://localhost')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind, config) VALUES ('bad_mcp', 'mcp', '{}')")
        conn.execute(
            "INSERT INTO agents (id, kind, config)"
            " VALUES ('c_bad', 'call', '{\"server\":\"bad_mcp\",\"tool\":\"t\"}')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('p1', 'python')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('p2', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('p1', 'dup'), ('p2', 'dup')")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('l_dup', 'llm', 'm')")
        conn.execute(
            "INSERT INTO agent_tools VALUES ('l_dup', 'p1', 'dup'), ('l_dup', 'p2', 'dup')"
        )
        conn.commit()

    with pytest.raises(ValueError, match="mcp tool_server config.url"):
        run_agent(db_path, agent_id="c_bad")
    with pytest.raises(ValueError, match="duplicate tool name"):
        run_agent(db_path, agent_id="l_dup", handlers={"http.post": lambda _: llm_http_ok("ok")})


def test_streamable_http_stateless_paginated_sse_and_least_privilege(tmp_path: Path) -> None:
    """Stateless paginated SSE server handles priming/tail frames and blocks unbound tools."""
    db_path = tmp_path / "stateless.db"
    with _streamable_mcp_server(None, require_session=False, page_size=2, sse_all=True) as (
        mcp_url,
        methods_seen,
    ):
        with closing(open_db(db_path)) as conn:
            conn.execute(
                "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'stub', 'http://local')"
            )
            conn.execute(
                "INSERT INTO tool_servers (id, kind, config) VALUES ('srv', 'mcp', ?)",
                (json.dumps({"url": mcp_url, "timeout_s": 5}),),
            )
            conn.execute("INSERT INTO agents (id, model_id) VALUES ('a_llm', 'm')")
            # Explicit binding exposes only `double`, even though server paginates 4 tools.
            conn.execute("INSERT INTO agent_tools VALUES ('a_llm', 'srv', 'double')")
            conn.commit()

        turn = 0
        observed_tool_names: list[str] = []
        observed_msgs: list[dict[str, Any]] = []
        live_http = HttpPostHandler()

        def route_http(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal turn
            body = args.get("body")
            if isinstance(body, dict) and "messages" in body:
                turn += 1
                if turn == 1:
                    observed_tool_names.extend(t["function"]["name"] for t in body["tools"])
                    return llm_http_ok(
                        None,
                        tool_calls=[
                            {"id": "ok1", "function": {"name": "double", "arguments": '{"n":7}'}},
                            {"id": "no1", "function": {"name": "echo_sess", "arguments": "{}"}},
                        ],
                    )
                observed_msgs.extend(body["messages"])
                return llm_http_ok("done")
            return live_http(args)

        res = run_agent(db_path, agent_id="a_llm", handlers={"http.post": route_http})

    assert res.status == "done"
    assert observed_tool_names == ["double"]
    assert methods_seen.count("tools/list") == 2
    assert methods_seen.count("tools/call") == 1
    tool_msgs = {m["tool_call_id"]: m["content"] for m in observed_msgs if m["role"] == "tool"}
    assert tool_msgs["ok1"] == "14"
    assert "not bound" in json.loads(tool_msgs["no1"])["error"]


@pytest.mark.parametrize(
    ("mode", "expected_substr"),
    [
        ("http_401", "[REDACTED]"),
        ("missing_env", "Missing secret"),
        ("crlf_env", "control character"),
    ],
)
def test_streamable_http_secret_never_leaks_to_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, expected_substr: str
) -> None:
    """Secrets never appear in effects, trace, or run result across auth failure modes."""
    secret = "mcp-top-secret-42"  # noqa: S105
    env_name = "MCP_SEC_TEST_ENV"
    if mode == "http_401":
        monkeypatch.setenv(env_name, secret)
    elif mode == "missing_env":
        monkeypatch.delenv(env_name, raising=False)
    else:
        monkeypatch.setenv(env_name, f"{secret}\r\nX-Injected: 1")

    db_path = tmp_path / f"sec_{mode}.db"
    with _streamable_mcp_server(secret, fail_status=401 if mode == "http_401" else None) as (
        mcp_url,
        _methods,
    ):
        with closing(open_db(db_path)) as conn:
            conn.execute(
                "INSERT INTO tool_servers (id, kind, config) VALUES ('srv', 'mcp', ?)",
                (json.dumps({"url": mcp_url, "auth_env": env_name, "timeout_s": 5}),),
            )
            conn.execute(
                "INSERT INTO agents (id, kind, config)"
                " VALUES ('c', 'call', '{\"server\":\"srv\",\"tool\":\"double\"}')"
            )
            conn.commit()
        res = run_agent(db_path, agent_id="c")

    assert res.status == "failed"
    assert expected_substr in res.result["error"]
    assert secret not in json.dumps(res.result)

    with closing(open_db(db_path)) as conn:
        for table in ("effects", "trace", "runs"):
            for row in conn.execute(f"SELECT * FROM {table}").fetchall():  # noqa: S608
                assert secret not in json.dumps(dict(row))
