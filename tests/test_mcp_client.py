"""Unit tests for the minimal stdlib stdio MCP transport session."""

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import McpToolHandler, McpToolsListHandler
from agent_sql.handlers.mcp_stdio import (
    DEFAULT_MCP_TIMEOUT_S,
    McpProtocolError,
    StdioMcpSession,
    build_child_env,
    parse_mcp_config,
)

_FAKE_MCP_SERVER = r"""
import json, os, sys, time
for raw in sys.stdin:
    if not raw.strip(): continue
    m = json.loads(raw)
    meth, mid = m.get("method"), m.get("id")
    if meth == "notifications/initialized": continue
    if meth == "initialize":
        sys.stderr.write("boot\n"); sys.stderr.flush()
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26"}}
    elif meth == "tools/list":
        cursor = (m.get("params") or {}).get("cursor")
        if os.environ.get("BAD_NAME") == "1":
            tools = [{"name": "bad name!"}]
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": tools}}
        elif cursor is None:
            p1 = [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}]
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": p1, "nextCursor": "p2"}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "pid"}]}}
    elif meth == "tools/call":
        sys.stdout.write('{"jsonrpc":"2.0","method":"notifications/log"}\n'); sys.stdout.flush()
        p = m.get("params") or {}
        name, args = p.get("name"), p.get("arguments") or {}
        if name == "rpc_err":
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": "denied"}}
        elif name == "text":
            r = {"content": [{"type": "text", "text": args["msg"]}]}
            resp = {"jsonrpc": "2.0", "id": mid, "result": r}
        elif name == "multi_text":
            r = {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
            resp = {"jsonrpc": "2.0", "id": mid, "result": r}
        elif name == "structured":
            r = {"structuredContent": {"n": 7}, "content": [{"type": "text", "text": "skip"}]}
            resp = {"jsonrpc": "2.0", "id": mid, "result": r}
        elif name == "mixed":
            r = {"content": [{"type": "text", "text": "x"}, {"type": "image", "data": "AA=="}]}
            resp = {"jsonrpc": "2.0", "id": mid, "result": r}
        elif name == "is_err":
            r = {"isError": True, "content": [{"type": "text", "text": "boom"}]}
            resp = {"jsonrpc": "2.0", "id": mid, "result": r}
        elif name == "nan":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"structuredContent": {"x": 1e999}}}
        elif name == "env":
            vals = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "MCP_FLAG")}
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"structuredContent": vals}}
        elif name == "pid":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"structuredContent": os.getpid()}}
        elif name == "sleep":
            time.sleep(args.get("s", 1.0))
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"structuredContent": "late"}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"isError": True, "content": []}}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "nope"}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"""


@pytest.fixture
def mcp_cfg(tmp_path: Path) -> dict[str, Any]:
    script = tmp_path / "fake_mcp.py"
    script.write_text(_FAKE_MCP_SERVER, encoding="utf-8")
    return {"command": [sys.executable, str(script)]}


@pytest.mark.parametrize(
    "cfg",
    [
        None,
        {},
        {"command": []},
        {"command": [""]},
        {"command": ["python3", 1]},
        {"command": ["python3"], "cwd": ""},
        {"command": ["python3"], "env_vars": ["bad_lower"]},
        {"command": ["python3"], "timeout_s": 0},
        {"command": ["python3"], "timeout_s": True},
    ],
)
def test_parse_mcp_config_rejects_invalid(cfg: Any) -> None:
    with pytest.raises(ValueError):
        parse_mcp_config(cfg, DEFAULT_MCP_TIMEOUT_S)


def test_build_child_env_isolates_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-host-key")
    monkeypatch.setenv("MCP_FLAG", "allowed-value")
    env = build_child_env(["MCP_FLAG", "MISSING_KEY"])
    assert "GEMINI_API_KEY" not in env
    assert env["MCP_FLAG"] == "allowed-value"
    assert "MISSING_KEY" not in env


def test_stdio_session_protocol_errors_timeout_and_close(mcp_cfg: dict[str, Any]) -> None:
    command, cwd, env_vars, _ = parse_mcp_config(mcp_cfg, DEFAULT_MCP_TIMEOUT_S)
    session = StdioMcpSession(command, cwd, build_child_env(env_vars))
    try:
        deadline = time.monotonic() + 5.0
        session.ensure_initialized(deadline, ())
        assert session.is_alive()
        res = session.request("tools/call", {"name": "pid", "arguments": {}}, deadline, ())
        assert res == {"structuredContent": session.pid}

        with pytest.raises(McpProtocolError, match="denied"):
            session.request("tools/call", {"name": "rpc_err", "arguments": {}}, deadline, ())
        assert session.is_alive()

        with pytest.raises(TimeoutError, match="timeout"):
            session.request(
                "tools/call",
                {"name": "sleep", "arguments": {"s": 1.0}},
                time.monotonic() + 0.1,
                (),
            )
    finally:
        pid = session.pid
        session.close()

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_tools_list_pagination_and_bad_name(
    mcp_cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    res = McpToolsListHandler()({"server": "s", "config": mcp_cfg})
    assert res["ok"] is True
    assert [t["name"] for t in res["value"]] == ["echo", "pid"]
    assert res["value"][1]["inputSchema"] == {"type": "object", "properties": {}}

    monkeypatch.setenv("BAD_NAME", "1")
    bad = McpToolsListHandler()({"server": "s", "config": {**mcp_cfg, "env_vars": ["BAD_NAME"]}})
    assert bad["ok"] is False and "Invalid MCP tool name" in bad["error"]


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("text", {"msg": "hi"}, {"ok": True, "value": "hi"}),
        ("multi_text", {}, {"ok": True, "value": "a\nb"}),
        ("structured", {}, {"ok": True, "value": {"n": 7}}),
        (
            "mixed",
            {},
            {
                "ok": True,
                "value": [{"type": "text", "text": "x"}, {"type": "image", "data": "AA=="}],
            },
        ),
        ("is_err", {}, {"ok": False, "error": "boom"}),
        ("rpc_err", {}, {"ok": False, "error": "MCP error: denied"}),
        ("nan", {}, {"ok": False, "error": None}),
    ],
)
def test_mcp_call_result_shaping(
    mcp_cfg: dict[str, Any], name: str, arguments: dict[str, Any], expected: dict[str, Any]
) -> None:
    with McpToolHandler() as handler:
        got = handler({"server": "s", "name": name, "arguments": arguments, "config": mcp_cfg})
        if expected["ok"] is False and expected["error"] is None:
            assert got["ok"] is False and "Non-JSON" in got["error"]
        else:
            assert got == expected


def test_mcp_handler_pool_reuse_protocol_err_env_timeout_cancel(
    mcp_cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-host-key")
    monkeypatch.setenv("MCP_FLAG", "allowed-value")
    cfg = {**mcp_cfg, "env_vars": ["MCP_FLAG"]}

    with McpToolHandler() as handler:
        r1 = handler({"server": "s", "name": "pid", "config": cfg})
        err = handler({"server": "s", "name": "rpc_err", "config": cfg})
        r2 = handler({"server": "s", "name": "pid", "config": cfg})
        # Protocol errors must keep the pooled session alive (same PID before and after).
        assert r1["ok"] is True and r1["value"] == r2["value"]
        assert err == {"ok": False, "error": "MCP error: denied"}
        pid = r1["value"]
        env_res = handler({"server": "s", "name": "env", "config": cfg})
        assert env_res == {
            "ok": True,
            "value": {"GEMINI_API_KEY": None, "MCP_FLAG": "allowed-value"},
        }
        to = handler(
            {
                "server": "s",
                "name": "sleep",
                "arguments": {"s": 1.0},
                "config": {**cfg, "timeout_s": 0.1},
            }
        )
        assert to == {"ok": False, "error": "timeout"}

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)

    cancel = threading.Event()
    cancel.set()
    assert McpToolHandler(cancel_event=cancel)(
        {"server": "s", "name": "pid", "config": cfg}
    ) == {"ok": False, "error": "cancelled"}
