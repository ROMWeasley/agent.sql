"""End-to-end tests for SQL MCP discovery, pooled runtime execution, CLI, and views."""

import json
import os
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.host.cli import main as cli_main
from agent_sql.host.db import open_db
from agent_sql.host.discover import discover_mcp_tools
from agent_sql.host.runner import run_agent

_MCP_SERVER_SCRIPT = r"""
import json, os, sys

TOOLS = [
    {
        "name": "get_pid",
        "description": "Return server PID",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "double",
        "description": "Double an integer",
        "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}},
    },
    {
        "name": "maybe_fail",
        "description": "Fail when requested",
        "inputSchema": {"type": "object", "properties": {"fail": {"type": "boolean"}}},
    },
]

for raw in sys.stdin:
    if not raw.strip():
        continue
    msg = json.loads(raw)
    meth, mid = msg.get("method"), msg.get("id")
    if meth == "notifications/initialized":
        continue
    if meth == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26"}}
    elif meth == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    elif meth == "tools/call":
        p = msg.get("params") or {}
        name, args = p.get("name"), p.get("arguments") or {}
        if name == "get_pid":
            res = {"structuredContent": {"pid": os.getpid()}}
        elif name == "double":
            res = {"structuredContent": args["n"] * 2}
        elif name == "maybe_fail" and args.get("fail"):
            res = {"isError": True, "content": [{"type": "text", "text": "boom"}]}
        elif name == "maybe_fail":
            res = {"content": [{"type": "text", "text": "recovered"}]}
        else:
            res = {"isError": True, "content": [{"type": "text", "text": f"unknown: {name}"}]}
        resp = {"jsonrpc": "2.0", "id": mid, "result": res}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "nope"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


@pytest.fixture
def mcp_db(tmp_path: Path) -> Path:
    script = tmp_path / "srv.py"
    script.write_text(_MCP_SERVER_SCRIPT, encoding="utf-8")
    db_path = tmp_path / "mcp.db"
    cfg = json.dumps({"command": [sys.executable, str(script)], "timeout_s": 5})
    with closing(open_db(db_path)) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'stub', 'http://localhost')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind, config) VALUES ('srv', 'mcp', ?)", (cfg,))
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a_llm', 'llm', 'm')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call', 'call', ?)",
            (json.dumps({"tool": "double", "arguments": {"n": {"$ref": "$.n"}}}),),
        )
        conn.commit()
    return db_path


def test_cli_discover_and_error_handling(
    mcp_db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(["--db", str(mcp_db), "discover", "srv", "--agent", "a_llm", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"] == {}
    assert [t["name"] for t in payload["discovered"]] == ["get_pid", "double", "maybe_fail"]

    # Re-discovering stays idempotent and binds remain unique.
    with closing(open_db(mcp_db)) as conn:
        res = discover_mcp_tools(conn, server_id="srv", agent_id="a_llm")
        conn.commit()
        assert len(res.discovered) == 3
        bound = conn.execute(
            "SELECT COUNT(*) FROM agent_tools WHERE agent_id = 'a_llm'"
        ).fetchone()[0]
        assert bound == 3
        assert cli_main(["--db", str(mcp_db), "check"]) == 0
        capsys.readouterr()

    # Unknown server fails cleanly with exit code 1.
    assert cli_main(["--db", str(mcp_db), "discover", "missing"]) == 1
    assert "Unknown tool server" in capsys.readouterr().err

    # Broken MCP server reports per-server error without crashing discovery.
    bad_cfg = json.dumps({"command": [sys.executable, "-c", "import sys; sys.exit(2)"]})
    with closing(open_db(mcp_db)) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('bad_srv', 'mcp', ?)", (bad_cfg,)
        )
        conn.commit()
    rc_bad = cli_main(["--db", str(mcp_db), "discover", "bad_srv", "--json"])
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 1
    assert out_bad["discovered"] == []
    assert "bad_srv" in out_bad["errors"]


def test_run_agent_mcp_pooling_parallel_recovery_and_trace(
    mcp_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["--db", str(mcp_db), "discover", "srv", "--agent", "a_llm"]) == 0
    capsys.readouterr()

    # `call` step resolves $ref and runs against the real MCP server.
    call_res = run_agent(mcp_db, agent_id="a_call", input_data={"n": 21})
    assert call_res.status == "done"
    assert call_res.result == 42

    # `llm` step runs parallel MCP calls + isError recovery across two turns on one pooled PID.
    turn = 0
    observed_msgs: list[dict[str, Any]] = []

    def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        turn += 1
        observed_msgs.clear()
        observed_msgs.extend(args["messages"])
        if turn == 1:
            return {
                "ok": True,
                "value": {
                    "content": None,
                    "tool_calls": [
                        {"id": "t1", "function": {"name": "get_pid", "arguments": "{}"}},
                        {
                            "id": "t2",
                            "function": {"name": "maybe_fail", "arguments": '{"fail":true}'},
                        },
                    ],
                },
            }
        if turn == 2:
            return {
                "ok": True,
                "value": {
                    "content": None,
                    "tool_calls": [
                        {"id": "t3", "function": {"name": "get_pid", "arguments": "{}"}},
                    ],
                },
            }
        return {"ok": True, "value": {"content": "all good"}}

    llm_res = run_agent(mcp_db, agent_id="a_llm", handlers={"llm.chat": fake_llm})
    assert llm_res.status == "done"
    assert llm_res.result == "all good"

    tool_msgs = [m for m in observed_msgs if m["role"] == "tool"]
    pid1 = json.loads(tool_msgs[0]["content"])["pid"]
    err_payload = json.loads(tool_msgs[1]["content"])
    pid2 = json.loads(tool_msgs[2]["content"])["pid"]
    assert pid1 == pid2
    assert err_payload == {"error": "boom"}

    # Pooled child process must be terminated once run_agent returns.
    with pytest.raises(ProcessLookupError):
        os.kill(pid1, 0)

    # Trace and summary reflect MCP calls cleanly.
    assert cli_main(["--db", str(mcp_db), "trace", str(llm_res.run_id), "--json"]) == 0
    trace_out = json.loads(capsys.readouterr().out)
    assert trace_out["summary"]["tool_calls"] == 3
    summaries = [r["effect_summary"] for r in trace_out["timeline"] if r["effect_summary"]]
    assert any(
        "mcp.call(get_pid) -> ok" in s and "mcp.call(maybe_fail) -> err" in s for s in summaries
    )


def test_run_agent_rejects_invalid_mcp_and_duplicate_tool_name(tmp_path: Path) -> None:
    db_path = tmp_path / "invalid.db"
    with closing(open_db(db_path)) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'stub', 'http://localhost')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind, config) VALUES ('bad_mcp', 'mcp', '{}')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('bad_mcp', 't')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('c_bad', 'call', '{\"tool\":\"t\"}')"
        )
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('p1', 'python')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('p2', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('p1', 'dup'), ('p2', 'dup')")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('l_dup', 'llm', 'm')")
        conn.execute(
            "INSERT INTO agent_tools VALUES ('l_dup', 'p1', 'dup'), ('l_dup', 'p2', 'dup')"
        )
        conn.commit()

    with pytest.raises(ValueError, match="mcp tool_server config.command"):
        run_agent(db_path, agent_id="c_bad")
    with pytest.raises(ValueError, match="duplicate tool name"):
        run_agent(db_path, agent_id="l_dup", handlers={"llm.chat": lambda _: {"ok": True}})
