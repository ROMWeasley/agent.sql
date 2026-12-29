"""Tests for `agent_subagents` (sub-agents exposed as callable LLM tools)."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import GEMINI_HYDROGEN_MODEL, register_google_model
from agent_sql.host.db import open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


def _add_agent(
    conn: sqlite3.Connection,
    agent_id: str,
    kind: str,
    *,
    model_id: str | None = "m",
    instruction: str = "",
    output_key: str | None = None,
    description: str | None = None,
    input_schema: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agents"
        " (id, kind, model_id, instruction, output_key, description, input_schema, config)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            agent_id,
            kind,
            model_id,
            instruction,
            output_key,
            description,
            json.dumps(input_schema) if input_schema is not None else None,
            json.dumps(config or {}),
        ),
    )


def _add_tool(
    conn: sqlite3.Connection, server_id: str, name: str, agent_id: str | None = None
) -> None:
    conn.execute("INSERT OR IGNORE INTO tool_servers (id, kind) VALUES (?, 'python')", (server_id,))
    conn.execute("INSERT INTO tools (server_id, name) VALUES (?, ?)", (server_id, name))
    if agent_id is not None:
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name) VALUES (?, ?, ?)",
            (agent_id, server_id, name),
        )


def _tc(call_id: str, name: str, args: Any) -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


def _llm_ok(
    content: str | None, *, tool_calls: list[dict[str, Any]] | None = None, tokens: int = 5
) -> dict[str, Any]:
    val: dict[str, Any] = {"content": content, "usage": {"total_tokens": tokens}}
    if tool_calls is not None:
        val["tool_calls"] = tool_calls
    return {"ok": True, "value": val}


def test_subagent_tool_schemas_and_coroutine_plan() -> None:
    """tools[] merges tools + sub-agents with kind-based defaults and keeps CO-ROUTINE."""
    seen_tools: list[dict[str, Any]] = []
    custom_schema = {
        "type": "object",
        "properties": {"topic": {"type": "string"}},
        "required": ["topic"],
    }

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        seen_tools.extend(effects[0]["args"]["tools"])
        return {effects[0]["id"]: _llm_ok("done")}

    with closing(open_db()) as conn:
        _add_agent(conn, "parent", "llm", instruction="Coordinate.")
        _add_agent(conn, "alpha_llm", "llm", description="LLM helper")
        _add_agent(
            conn,
            "beta_call",
            "call",
            model_id=None,
            description="Call helper",
            config={"op": "io.emit"},
        )
        _add_agent(conn, "gamma_custom", "llm", description="Custom", input_schema=custom_schema)
        _add_tool(conn, "py", "zebra_tool", agent_id="parent")
        conn.executemany(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', ?)",
            [("alpha_llm",), ("beta_call",), ("gamma_custom",)],
        )
        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "parent", "input": '{"prompt":"hi"}', "seed_messages": "[]"},
        ).fetchall()
        list(run_kernel(conn, agent_id="parent", input_data={"prompt": "hi"}, sys_fn=fake_sys))

    top_level = "\n".join(r["detail"] for r in plan if r["parent"] == 0)
    assert "CO-ROUTINE" in top_level
    assert "USE TEMP B-TREE" not in top_level
    assert "MATERIALIZE" not in top_level
    assert [t["function"]["name"] for t in seen_tools] == [
        "alpha_llm",
        "beta_call",
        "gamma_custom",
        "zebra_tool",
    ]
    by_name = {t["function"]["name"]: t["function"] for t in seen_tools}
    assert by_name["alpha_llm"]["parameters"] == {
        "type": "object",
        "properties": {"prompt": {"type": "string"}},
    }
    assert by_name["beta_call"]["parameters"] == {"type": "object", "properties": {}}
    assert by_name["gamma_custom"]["parameters"] == custom_schema


def test_parallel_mixed_dispatch_composite_pruning_and_tokens() -> None:
    """One turn dispatches LLM sub-agent, composite sub-agent, and tool in a single sys() batch."""
    batches: list[list[dict[str, Any]]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        batches.append(effects)
        out: dict[str, Any] = {}
        for eff in effects:
            if eff["op"] == "py.call":
                args = eff["args"]["arguments"]
                val: Any = f"py:{args['x']}" if "x" in args else {"seen": args["flag"]}
                out[eff["id"]] = {"ok": True, "value": val}
            elif eff["op"] == "llm.chat":
                msgs = eff["args"]["messages"]
                sys_text = msgs[0]["content"]
                if sys_text == "Parent.":
                    if len(batches) == 1:
                        out[eff["id"]] = _llm_ok(
                            None,
                            tool_calls=[
                                _tc("c1", "helper", {"prompt": "check"}),
                                _tc("c2", "pipe", {"flag": True, "n": None}),
                                _tc("c3", "calc", {"x": 7}),
                            ],
                            tokens=10,
                        )
                    else:
                        out[eff["id"]] = _llm_ok("all good", tokens=4)
                else:
                    out[eff["id"]] = _llm_ok(f"sub:{msgs[-1]['content']}", tokens=6)
        return out

    with closing(open_db()) as conn:
        _add_agent(conn, "parent", "llm", instruction="Parent.")
        _add_agent(conn, "helper", "llm", instruction="Helper.")
        _add_agent(conn, "pipe", "sequential", model_id=None)
        _add_agent(conn, "step_ok", "call", model_id=None, output_key="ok", config={"tool": "calc"})
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id)"
            " VALUES ('pipe', 0, 'step_ok')"
        )
        _add_tool(conn, "py", "calc", agent_id="parent")
        conn.executemany(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', ?)",
            [("helper",), ("pipe",)],
        )
        ticks = list(
            run_kernel(conn, agent_id="parent", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    # Batch 0: parent chat; Batch 1: helper llm + pipe->step_ok + calc; Batch 2: parent final.
    assert len(batches) == 3
    assert sorted(e["op"] for e in batches[1]) == ["llm.chat", "py.call", "py.call"]
    last = ticks[-1]
    assert last.status == "done"
    assert last.usage["tokens"] == 20
    assert list(last.contexts) == ["t1"]
    assert len(last.tasks) == 4
    tool_msgs = [m for m in last.contexts["t1"]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3"]
    assert tool_msgs[0]["content"] == "sub:check"
    pipe_out = json.loads(tool_msgs[1]["content"])
    assert pipe_out == {"flag": True, "n": None, "ok": {"seen": True}}
    assert pipe_out["flag"] is True
    assert pipe_out["n"] is None
    assert pipe_out["ok"]["seen"] is True
    assert tool_msgs[2]["content"] == "py:7"


def test_dynamic_subagent_failure_bad_args_and_runtime_collision() -> None:
    """Failed sub-agent returns tool error; bad args and collisions return errors."""
    turn = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal turn
        out: dict[str, Any] = {}
        for eff in effects:
            if eff["op"] == "llm.chat":
                sys_text = eff["args"]["messages"][0]["content"]
                if sys_text == "Parent.":
                    turn += 1
                    if turn == 1:
                        out[eff["id"]] = _llm_ok(
                            None,
                            tool_calls=[
                                _tc("c1", "flaky", {"prompt": "fail"}),
                                _tc("c2", "ok_sub", {"prompt": "hi"}),
                                _tc("c3", "ok_sub", "[1,2]"),
                                _tc("c4", "dup", {"prompt": "ambig"}),
                            ],
                        )
                    else:
                        out[eff["id"]] = _llm_ok("recovered")
                elif sys_text == "Flaky.":
                    out[eff["id"]] = {"ok": False, "error": "upstream down"}
                else:
                    out[eff["id"]] = _llm_ok("alive")
        return out

    with closing(open_db()) as conn:
        _add_agent(conn, "parent", "llm", instruction="Parent.")
        _add_agent(conn, "flaky", "llm", instruction="Flaky.")
        _add_agent(conn, "ok_sub", "llm", instruction="Ok.")
        _add_agent(conn, "dup", "llm", instruction="Dup.")
        _add_tool(conn, "py", "dup", agent_id="parent")
        conn.executemany(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', ?)",
            [("flaky",), ("ok_sub",), ("dup",)],
        )
        ticks = list(
            run_kernel(conn, agent_id="parent", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    last = ticks[-1]
    assert last.status == "done"
    assert list(last.contexts) == ["t1"]
    tool_msgs = [m for m in last.contexts["t1"]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3", "c4"]
    assert json.loads(tool_msgs[0]["content"]) == {"error": "upstream down"}
    assert tool_msgs[1]["content"] == "alive"
    assert "JSON object" in json.loads(tool_msgs[2]["content"])["error"]
    assert "Ambiguous tool name" in json.loads(tool_msgs[3]["content"])["error"]
    assert {info["agent"]: info["status"] for tid, info in last.tasks.items() if tid != "t1"} == {
        "flaky": "failed",
        "ok_sub": "done",
    }


def test_self_recursive_subagent_allowed_and_terminates() -> None:
    """Self-bound agent_subagents passes validation and finishes at the recursive base case."""

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        prompt = eff["args"]["messages"][-1]["content"]
        if prompt == "recurse":
            return {eff["id"]: _llm_ok(None, tool_calls=[_tc("c1", "self_a", {"prompt": "base"})])}
        return {eff["id"]: _llm_ok("leaf")}

    with closing(open_db()) as conn:
        register_google_model(conn, model_id="m", model_name=GEMINI_HYDROGEN_MODEL)
        _add_agent(conn, "self_a", "llm", instruction="Self.")
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('self_a', 'self_a')"
        )
        assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0
        ticks = list(
            run_kernel(conn, agent_id="self_a", input_data={"prompt": "recurse"}, sys_fn=fake_sys)
        )

    last = ticks[-1]
    assert last.status == "done"
    assert list(last.contexts) == ["t1"]
    assert any(
        m["role"] == "tool" and m["content"] == "leaf" for m in last.contexts["t1"]["messages"]
    )


def test_definition_errors_and_preflight_block_subagent_issues(tmp_path: Path) -> None:
    """definition_errors catches non-llm parents and explicit/wildcard tool/sub-agent collisions."""
    db_path = tmp_path / "sub_err.db"
    with closing(open_db(db_path)) as conn:
        register_google_model(conn, model_id="gemini", model_name=GEMINI_HYDROGEN_MODEL)
        _add_agent(conn, "seq_p", "sequential", model_id=None)
        _add_agent(conn, "llm_p", "llm", model_id="gemini")
        _add_agent(conn, "llm_w", "llm", model_id="gemini")
        _add_agent(conn, "worker", "llm", model_id="gemini")
        _add_agent(conn, "bad_sub", "llm", model_id="missing")
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('seq_p', 'worker')"
        )
        _add_tool(conn, "py", "worker", agent_id="llm_p")
        conn.execute(
            "INSERT INTO agent_tools (agent_id, server_id, tool_name) VALUES ('llm_w', 'py', NULL)"
        )
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('llm_p', 'worker')"
        )
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('llm_w', 'worker')"
        )
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('llm_p', 'bad_sub')"
        )
        conn.commit()
        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("subagent_non_llm_parent", "seq_p") in found
        assert ("tool_subagent_collision", "llm_p") in found
        assert ("tool_subagent_collision", "llm_w") in found
        assert ("agent_unknown_model", "bad_sub") in found

    with pytest.raises(ValueError, match="agent binds both a tool and a sub-agent named: worker"):
        run_agent(
            db_path,
            agent_id="llm_p",
            input_data={"prompt": "hi"},
            handlers={"llm.chat": lambda _a: _llm_ok("ok")},
            install_sigint=False,
        )
