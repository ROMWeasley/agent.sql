"""Kernel dispatch and validation view tests for MCP tool servers and BUG-15."""

import json
from contextlib import closing
from typing import Any

import pytest

from agent_sql.host.db import open_db
from agent_sql.host.runner import run_kernel


def test_kernel_llm_and_call_emit_mcp_effects_and_timeouts() -> None:
    mcp_cfg = {"command": ["python3", "srv.py"], "timeout_s": 12}
    seen_effects: list[dict[str, Any]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        seen_effects.extend(effects)
        out: dict[str, Any] = {}
        for eff in effects:
            if eff["op"] == "llm.chat":
                if len(seen_effects) == 1:
                    out[eff["id"]] = {
                        "ok": True,
                        "value": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": '{"n":3}'},
                                }
                            ],
                        },
                    }
                else:
                    out[eff["id"]] = {"ok": True, "value": {"content": "done"}}
            else:
                out[eff["id"]] = {"ok": True, "value": {"pong": True}}
        return out

    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://localhost')"
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('mcp1', 'mcp', ?)",
            (json.dumps(mcp_cfg),),
        )
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('mcp1', 'ping')")
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a_llm', 'llm', 'm')")
        conn.execute("INSERT INTO agent_tools VALUES ('a_llm', 'mcp1', 'ping')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call_srv', 'call', ?)",
            (json.dumps({"tool": "ping", "arguments": {"n": {"$ref": "$.x"}}}),),
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call_ovr', 'call', ?)",
            (json.dumps({"tool": "ping", "timeout_s": 4}),),
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call_def', 'call', ?)",
            (json.dumps({"tool": "ping"}),),
        )
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('mcp2', 'mcp', ?)",
            (json.dumps({"command": ["python3", "srv2.py"]}),),
        )
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('mcp2', 'bare')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('a_call_bare', 'call', ?)",
            (json.dumps({"tool": "bare"}),),
        )

        llm_ticks = list(run_kernel(conn, agent_id="a_llm", input_data={}, sys_fn=fake_sys))
        assert llm_ticks[-1].status == "done"
        mcp_eff = next(e for e in seen_effects if e["op"] == "mcp.call")
        assert mcp_eff["timeout_s"] == 12
        assert mcp_eff["args"] == {
            "server": "mcp1",
            "name": "ping",
            "config": mcp_cfg,
            "arguments": {"n": 3},
        }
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
            seen_effects.clear()
            ticks = list(run_kernel(conn, agent_id=agent_id, input_data=data, sys_fn=fake_sys))
            assert ticks[-1].status == "done"
            assert ticks[-1].tasks["t1"]["result"] == {"pong": True}
            assert seen_effects[0]["op"] == "mcp.call"
            assert seen_effects[0]["args"]["arguments"] == expected_args
            assert seen_effects[0].get("timeout_s") == expected_timeout


@pytest.mark.parametrize(
    "bad_cfg",
    [
        "{}",
        '{"command": []}',
        '{"command": [""]}',
        '{"command": ["python3", 1]}',
        '{"command": ["python3"], "cwd": ""}',
        '{"command": ["python3"], "cwd": 123}',
        '{"command": ["python3"], "env_vars": "FOO"}',
        '{"command": ["python3"], "env_vars": ["bad_lower"]}',
        '{"command": ["python3"], "env_vars": ["1BAD"]}',
        '{"command": ["python3"], "timeout_s": 0}',
        '{"command": ["python3"], "timeout_s": -1}',
        '{"command": ["python3"], "timeout_s": true}',
        '{"command": ["python3"], "timeout_s": "5"}',
    ],
)
def test_definition_errors_mcp_invalid_config(bad_cfg: str) -> None:
    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO tool_servers (id, kind, config) VALUES ('bad', 'mcp', ?)", (bad_cfg,)
        )
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('bad', 't')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('c', 'call', '{\"tool\":\"t\"}')"
        )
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


def test_definition_errors_llm_duplicate_tool_name() -> None:
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO models (id, model_name, base_url) VALUES ('m', 'x', 'http://h')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('s1', 'python')")
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('s2', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('s1', 'dup'), ('s2', 'dup')")
        for aid in ("dup_exp", "dup_wild", "dup_mix", "same_srv_ok"):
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
                ("same_srv_ok", "s1", "dup"),
                ("same_srv_ok", "s1", None),
            ],
        )
        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        for aid in ("dup_exp", "dup_wild", "dup_mix"):
            assert ("llm_duplicate_tool_name", aid) in found
        assert ("llm_duplicate_tool_name", "same_srv_ok") not in found
