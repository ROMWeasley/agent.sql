"""Unit tests for the minimal stdlib stdio MCP transport session."""

import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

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
    elif meth == "tools/call":
        sys.stdout.write('{"jsonrpc":"2.0","method":"notifications/log"}\n'); sys.stdout.flush()
        p = m.get("params") or {}
        name, args = p.get("name"), p.get("arguments") or {}
        if name == "rpc_err":
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": "denied"}}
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
