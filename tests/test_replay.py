"""Tests for full reachable catalog snapshots (start.sql and snapshot.sql)."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers.py_tool import ToolRegistry, tool
from agent_sql.host.db import open_db
from agent_sql.host.replay import DefinitionDriftError, ReplayError, replay_run
from agent_sql.host.runner import Tick, load_sql, run_agent


def _seed_complex_catalog(conn: sqlite3.Connection) -> None:
    """Seed reachable composite/subagent/tool graphs alongside unrelated rows."""
    conn.executescript(
        """
        INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'm_default');

        INSERT INTO models (id, provider, model_name, base_url, api_key_env, config) VALUES
            ('m_default', 'openai', 'default-m', 'https://example.test/v1', NULL,
             '{"input_cost_per_1m":1.0}'),
            ('m_child', 'openai', 'child-m', 'https://example.test/v1', NULL,
             '{"timeout_s":15}'),
            ('m_unused', 'openai', 'unused-m', 'https://example.test/v1', NULL, '{}');

        INSERT INTO tool_servers (id, kind, config) VALUES
            ('py_srv', 'python', '{}'),
            ('sql_srv', 'sql', '{"max_rows":25}'),
            ('mcp_srv', 'mcp', '{"command":["python3","srv.py"]}'),
            ('unused_srv', 'python', '{}');

        INSERT INTO tools (server_id, name, description, input_schema, body) VALUES
            ('py_srv', 'greet', 'Greet user', '{"type":"object","properties":{}}', NULL),
            ('sql_srv', 'list_runs', 'List runs', '{"type":"object","properties":{}}',
             'SELECT id FROM runs'),
            ('mcp_srv', 'ping', 'Ping MCP', '{"type":"object","properties":{}}', NULL),
            ('unused_srv', 'noop', 'Unused tool', '{"type":"object","properties":{}}', NULL);

        INSERT INTO agents (id, kind, model_id, instruction, output_key, description, config) VALUES
            ('root', 'sequential', NULL, '', NULL, NULL, '{}'),
            ('par', 'parallel', NULL, '', 'par_out', NULL, '{}'),
            ('child_llm', 'llm', 'm_child', 'Child prompt', 'c1', NULL, '{}'),
            ('child_default', 'llm', NULL, 'Uses default model', 'c2', NULL, '{}'),
            ('child_call', 'call', NULL, '', 'c3', NULL, '{"tool":"list_runs"}'),
            ('router_node', 'router', NULL, '', 'r_out', NULL, '{}'),
            ('sub_a', 'llm', 'm_child', 'Sub A', NULL, 'Subagent A', '{}'),
            ('sub_b', 'llm', NULL, 'Sub B', NULL, 'Subagent B', '{}'),
            ('unused_agent', 'llm', 'm_unused', 'Unused', NULL, NULL, '{}');

        INSERT INTO agent_children (parent_id, position, child_id, condition) VALUES
            ('root', 0, 'par', NULL),
            ('root', 1, 'router_node', NULL),
            ('par', 0, 'child_llm', NULL),
            ('par', 1, 'child_default', NULL),
            ('par', 2, 'child_call', NULL),
            ('router_node', 0, 'sub_a', '{"path":"$.flag","op":"=","value":true}'),
            ('router_node', 1, 'child_default', NULL);

        -- Cyclic subagent graph (sub_a -> sub_b -> sub_a) must terminate cleanly via UNION.
        INSERT INTO agent_subagents (agent_id, subagent_id) VALUES
            ('child_llm', 'sub_a'),
            ('sub_a', 'sub_b'),
            ('sub_b', 'sub_a');

        INSERT INTO agent_tools (agent_id, server_id, tool_name) VALUES
            ('child_llm', 'py_srv', NULL),
            ('sub_b', 'mcp_srv', 'ping'),
            ('unused_agent', 'unused_srv', 'noop');
        """
    )
    conn.commit()


def test_start_sql_snapshots_full_reachable_catalog_and_excludes_unrelated(
    tmp_path: Path,
) -> None:
    """start.sql freezes all reachable agents, edges, models, servers, tools, and cycles."""
    db_path = tmp_path / "snap.db"
    with closing(open_db(db_path)) as conn:
        _seed_complex_catalog(conn)
        row = conn.execute(
            load_sql("start.sql"),
            {"agent_id": "root", "input": '{"flag":true}', "session_id": None},
        ).fetchone()
        assert row is not None
        defs = json.loads(
            conn.execute("SELECT definitions FROM runs WHERE id = ?", (row["id"],)).fetchone()[0]
        )

        # Legacy root convenience fields + snapshot metadata stay intact.
        assert defs["snapshot_version"] == 2
        assert defs["sqlite_version"] == sqlite3.sqlite_version
        assert defs["agent"]["id"] == "root"
        assert defs["model"] is None
        assert defs["settings"]["default_model"] == "m_default"
        assert defs["session_messages"] == []

        # Full reachable catalog captured, unreachable rows excluded.
        assert [a["id"] for a in defs["agents"]] == [
            "child_call",
            "child_default",
            "child_llm",
            "par",
            "root",
            "router_node",
            "sub_a",
            "sub_b",
        ]
        assert [(c["parent_id"], c["position"], c["child_id"]) for c in defs["agent_children"]] == [
            ("par", 0, "child_llm"),
            ("par", 1, "child_default"),
            ("par", 2, "child_call"),
            ("root", 0, "par"),
            ("root", 1, "router_node"),
            ("router_node", 0, "sub_a"),
            ("router_node", 1, "child_default"),
        ]
        assert defs["agent_children"][5]["condition"] == {
            "path": "$.flag",
            "op": "=",
            "value": True,
        }
        assert [(s["agent_id"], s["subagent_id"]) for s in defs["agent_subagents"]] == [
            ("child_llm", "sub_a"),
            ("sub_a", "sub_b"),
            ("sub_b", "sub_a"),
        ]
        assert [m["id"] for m in defs["models"]] == ["m_child", "m_default"]
        assert {s["id"]: (s["kind"], s["config"]) for s in defs["tool_servers"]} == {
            "mcp_srv": ("mcp", {"command": ["python3", "srv.py"]}),
            "py_srv": ("python", {}),
            "sql_srv": ("sql", {"max_rows": 25}),
        }
        assert [(t["server_id"], t["name"], bool(t["body"])) for t in defs["tools"]] == [
            ("mcp_srv", "ping", False),
            ("py_srv", "greet", False),
            ("sql_srv", "list_runs", True),
        ]
        assert [(b["agent_id"], b["server_id"], b["tool_name"]) for b in defs["agent_tools"]] == [
            ("child_llm", "py_srv", None),
            ("sub_b", "mcp_srv", "ping"),
        ]


def test_snapshot_sql_matches_start_sql_and_returns_empty_for_unknown_agent(
    tmp_path: Path,
) -> None:
    """snapshot.sql produces the exact same catalog JSON as start.sql (minus session_messages)."""
    db_path = tmp_path / "snap_match.db"
    with closing(open_db(db_path)) as conn:
        _seed_complex_catalog(conn)
        run_id = conn.execute(
            load_sql("start.sql"),
            {"agent_id": "root", "input": "{}", "session_id": None},
        ).fetchone()["id"]
        start_defs = json.loads(
            conn.execute("SELECT definitions FROM runs WHERE id = ?", (run_id,)).fetchone()[0]
        )
        start_defs.pop("session_messages")

        live_row = conn.execute(load_sql("snapshot.sql"), {"agent_id": "root"}).fetchone()
        assert live_row is not None
        assert json.loads(live_row["definitions"]) == start_defs

        assert conn.execute(load_sql("snapshot.sql"), {"agent_id": "missing"}).fetchone() is None


def _seed_runnable_graph(db_path: Path) -> ToolRegistry:
    """Seed a runnable sequential->parallel graph with llm, py.call, sql.query, and subagent."""
    registry = ToolRegistry()

    @tool
    def shout(text: str) -> str:
        """Uppercase text."""
        return text.upper()

    registry.register(shout)

    with closing(open_db(db_path)) as conn:
        registry.sync_to_db(conn)
        conn.executescript(
            """
            INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'm_def');
            INSERT INTO models (id, provider, model_name, base_url, api_key_env, config) VALUES
                ('m_main', 'openai', 'main-m', 'https://example.test/v1', NULL,
                 '{"input_cost_per_1m":1.0,"output_cost_per_1m":2.0}'),
                ('m_def', 'openai', 'def-m', 'https://example.test/v1', NULL, '{}'),
                ('m_unused', 'openai', 'unused-m', 'https://example.test/v1', NULL, '{}');
            INSERT INTO tool_servers (id, kind, config) VALUES
                ('sql_srv', 'sql', '{"max_rows":10}'),
                ('unused_srv', 'python', '{}');
            INSERT INTO tools (server_id, name, description, input_schema, body) VALUES
                ('sql_srv', 'count_runs', 'Count runs', '{"type":"object","properties":{}}',
                 'SELECT COUNT(*) AS n FROM runs'),
                ('unused_srv', 'extra', 'Unused', '{"type":"object","properties":{}}', NULL);
            INSERT INTO agents (id, kind, model_id, instruction, output_key, description, config)
            VALUES
                ('root', 'sequential', NULL, '', NULL, NULL, '{}'),
                ('par', 'parallel', NULL, '', 'par', NULL, '{}'),
                ('worker', 'llm', 'm_main', 'Work {topic}', 'w', NULL, '{}'),
                ('helper', 'llm', 'm_main', 'Help', NULL, 'Helper subagent', '{}'),
                ('sql_step', 'call', NULL, '', 'cnt', NULL, '{"tool":"count_runs"}'),
                ('unused', 'llm', 'm_unused', 'Unused', NULL, NULL, '{}');
            INSERT INTO agent_children (parent_id, position, child_id, condition) VALUES
                ('root', 0, 'par', NULL),
                ('par', 0, 'worker', NULL),
                ('par', 1, 'sql_step', NULL);
            INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('worker', 'helper');
            INSERT INTO agent_tools (agent_id, server_id, tool_name) VALUES
                ('worker', 'python', NULL),
                ('unused', 'unused_srv', 'extra');
            """
        )
        conn.commit()
    return registry


def _scripted_llm(args: dict[str, Any]) -> dict[str, Any]:
    msgs = args["messages"]
    if msgs[0]["content"] == "Help":
        return {"ok": True, "value": {"content": "helper-ok", "usage": {"total_tokens": 3}}}
    if len(msgs) == 2:
        return {
            "ok": True,
            "value": {
                "content": "",
                "usage": {"total_tokens": 5},
                "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "shout", "arguments": '{"text":"hi"}'}},
                {"id": "c2", "type": "function",
                 "function": {"name": "helper", "arguments": '{"prompt":"go"}'}},
            ],
            },
        }
    return {"ok": True, "value": {"content": "worker-done", "usage": {"total_tokens": 7}}}


def test_replay_run_verifies_readonly_db_composite_graph_and_trace(tmp_path: Path) -> None:
    """replay_run matches status, result, usage, effects, and checkpoints on a chmod 444 DB."""
    db_path = tmp_path / "ro_replay.db"
    registry = _seed_runnable_graph(db_path)
    recorded: list[Tick] = []
    outcome = run_agent(
        db_path,
        agent_id="root",
        input_data={"topic": "sql", "prompt": "run"},
        handlers={"llm.chat": _scripted_llm, "py.call": registry},
        on_tick=recorded.append,
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result["par"]["w"] == "worker-done"
    assert outcome.result["par"]["cnt"]["rows"] == [{"n": 1}]

    seen: list[Tick] = []
    os.chmod(db_path, 0o444)
    try:
        res = replay_run(db_path, run_id=outcome.run_id, on_tick=seen.append)
    finally:
        os.chmod(db_path, 0o644)

    assert res.matched is True and res.mismatches == () and res.warnings == ()
    assert (res.status, res.result, res.usage, res.ticks) == (
        outcome.status, outcome.result, outcome.usage, outcome.ticks,
    )
    assert res.effects_replayed == 5
    assert res.trace_ticks_checked == len(recorded) and res.trace_checkpoints_checked > 0
    assert seen == recorded


def test_replay_run_session_history_and_trace_off(tmp_path: Path) -> None:
    """replay_run freezes session_messages per run and works when trace_level='off'."""
    db_path = tmp_path / "session_replay.db"
    with closing(open_db(db_path)) as conn:
        conn.executescript(
            """
            INSERT OR REPLACE INTO settings (key, value) VALUES ('trace_level', 'off');
            INSERT INTO models (id, provider, model_name, base_url)
            VALUES ('m1', 'openai', 'm1', 'https://example.test/v1');
            INSERT INTO agents (id, kind, model_id, instruction)
            VALUES ('chat', 'llm', 'm1', 'Be brief.');
            """
        )
        conn.commit()

    def reply(args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "value": {"content": f"seen={len(args['messages'])}"}}

    run_agent(
        db_path, agent_id="chat", input_data={"prompt": "t1"}, session_id="s1",
        handlers={"llm.chat": reply}, install_sigint=False,
    )
    r2 = run_agent(
        db_path, agent_id="chat", input_data={"prompt": "t2"}, session_id="s1",
        handlers={"llm.chat": reply}, install_sigint=False,
    )
    # A third turn appends more session rows in DB; replaying r2 must still use frozen seed.
    run_agent(
        db_path, agent_id="chat", input_data={"prompt": "t3"}, session_id="s1",
        handlers={"llm.chat": reply}, install_sigint=False,
    )

    res = replay_run(db_path, run_id=r2.run_id)
    assert res.matched is True
    assert res.result == r2.result
    assert res.trace_ticks_checked == 0
    assert res.trace_checkpoints_checked == 0


@pytest.mark.parametrize("expected_status", ["failed", "limit", "stuck"])
def test_replay_run_supports_non_done_terminal_statuses(
    tmp_path: Path, expected_status: str
) -> None:
    """replay_run reproduces failed, limit, and stuck terminal outcomes."""
    db_path = tmp_path / f"{expected_status}.db"
    with closing(open_db(db_path)) as conn:
        conn.executescript(
            """
            INSERT INTO models (id, provider, model_name, base_url)
            VALUES ('m1', 'openai', 'm1', 'https://example.test/v1');
            INSERT INTO agents (id, kind, model_id, instruction)
            VALUES ('a', 'llm', 'm1', 'Hi');
            """
        )
        if expected_status == "limit":
            conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('max_ticks', '2')")
        conn.commit()

    if expected_status == "stuck":
        with closing(open_db(db_path)) as conn:
            run_id = conn.execute(
                load_sql("start.sql"),
                {"agent_id": "a", "input": '{"prompt":"hi"}', "session_id": None},
            ).fetchone()["id"]
            conn.execute(
                load_sql("finish.sql"),
                {
                    "run_id": run_id,
                    "status": "stuck",
                    "result": None,
                    "usage": json.dumps(
                        {
                            "tokens": 0, "input_tokens": 0, "output_tokens": 0,
                            "cost_usd": 0.0, "wall_ms": 0,
                        }
                    ),
                    "messages": None,
                },
            )
            conn.commit()
        res = replay_run(db_path, run_id=run_id)
        assert res.matched is False and any("status mismatch" in m for m in res.mismatches)
        return

    outcome = run_agent(
        db_path,
        agent_id="a",
        input_data={"prompt": "hi"},
        handlers={"llm.chat": lambda _a: {"ok": False, "error": "boom"}},
        install_sigint=False,
    )
    assert outcome.status == expected_status
    res = replay_run(db_path, run_id=outcome.run_id)
    assert res.matched is True and res.status == expected_status


@pytest.mark.parametrize(
    ("mutation_sql", "expected_fragment"),
    [
        ("UPDATE agents SET instruction = 'Changed' WHERE id = 'worker'", "agent 'worker'"),
        ("UPDATE agents SET description = 'Edited' WHERE id = 'helper'", "agent 'helper'"),
        (
            "UPDATE agent_children SET condition = '{\"path\":\"$.x\",\"op\":\"exists\"}' "
            "WHERE parent_id = 'par' AND position = 0",
            r"agent_children 'par'\[0\]",
        ),
        (
            "UPDATE agent_children SET position = 5 WHERE parent_id = 'par' AND position = 1",
            "agent_children 'par'",
        ),
        ("DELETE FROM agent_subagents WHERE agent_id = 'worker'", "agent_subagent"),
        ("UPDATE models SET config = '{\"input_cost_per_1m\":9.0}' WHERE id = 'm_main'", "m_main"),
        ("UPDATE tool_servers SET config = '{\"max_rows\":99}' WHERE id = 'sql_srv'", "sql_srv"),
        (
            "UPDATE tools SET body = 'SELECT 1 AS n' WHERE server_id = 'sql_srv'",
            "sql_srv.count_runs",
        ),
        (
            "UPDATE tools SET input_schema = '{\"type\":\"object\",\"properties\":{\"a\":{}}}' "
            "WHERE server_id = 'python' AND name = 'shout'",
            "python.shout",
        ),
        (
            "INSERT INTO tools (server_id, name) VALUES ('python', 'new_tool')",
            "python.new_tool",
        ),
        (
            "INSERT INTO tools (server_id, name, body) VALUES ('unused_srv', 'count_runs', NULL)",
            "unused_srv.count_runs",
        ),
        ("DELETE FROM agent_tools WHERE agent_id = 'worker'", "agent_tool"),
        ("INSERT OR REPLACE INTO settings (key, value) VALUES ('max_ticks', '99')", "max_ticks"),
        (
            "UPDATE agents SET model_id = NULL WHERE id = 'worker'",
            "agent 'worker'.model_id",
        ),
        (
            "DELETE FROM agent_children; DELETE FROM agent_subagents; "
            "DELETE FROM agent_tools; DELETE FROM agents WHERE id = 'root'",
            "no longer exists",
        ),
    ],
)
def test_replay_detects_reachable_definition_drift(
    tmp_path: Path, mutation_sql: str, expected_fragment: str
) -> None:
    """Any reachable catalog or kernel-setting edit fails replay with DefinitionDriftError."""
    db_path = tmp_path / "drift.db"
    registry = _seed_runnable_graph(db_path)
    outcome = run_agent(
        db_path,
        agent_id="root",
        input_data={"topic": "sql"},
        handlers={"llm.chat": _scripted_llm, "py.call": registry},
        install_sigint=False,
    )
    with closing(open_db(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.executescript(mutation_sql)
        conn.commit()

    with pytest.raises(DefinitionDriftError, match=expected_fragment):
        replay_run(db_path, run_id=outcome.run_id)


def test_replay_ignores_host_settings_unused_defaults_and_warns_on_sqlite_version(
    tmp_path: Path,
) -> None:
    """Host-only settings, unused rows/default_model are ignored; sqlite_version warns."""
    db_path = tmp_path / "nondrift.db"
    registry = _seed_runnable_graph(db_path)
    outcome = run_agent(
        db_path,
        agent_id="root",
        input_data={"topic": "sql"},
        handlers={"llm.chat": _scripted_llm, "py.call": registry},
        install_sigint=False,
    )
    with closing(open_db(db_path)) as conn:
        conn.executescript(
            """
            INSERT OR REPLACE INTO settings (key, value) VALUES
                ('trace_level', 'full'),
                ('effect_timeout_s', '5'),
                ('default_model', 'm_unused');
            UPDATE agents SET instruction = 'Other' WHERE id = 'unused';
            UPDATE models SET model_name = 'other' WHERE id = 'm_unused';
            UPDATE tools SET description = 'Other' WHERE server_id = 'unused_srv';
            """
        )
        conn.execute(
            "UPDATE runs SET definitions = json_set(definitions, '$.sqlite_version', '3.0.0')"
            " WHERE id = ?",
            (outcome.run_id,),
        )
        conn.commit()

    res = replay_run(db_path, run_id=outcome.run_id)
    assert res.matched is True
    assert len(res.warnings) == 1
    assert "3.0.0" in res.warnings[0]


@pytest.mark.parametrize(
    ("tamper_sql", "expected_error"),
    [
        ("DELETE FROM effects WHERE effect_id = 'e6'", "missing from journal"),
        (
            "UPDATE effects SET args = '{\"tampered\":true}' WHERE effect_id = 'e6'",
            "mismatch against journal",
        ),
        (
            "INSERT INTO effects (run_id, effect_id, op, args, completion)"
            " VALUES (1, 'e99', 'io.emit', '{}', '{\"ok\":true}')",
            "unused journal effect",
        ),
        ("UPDATE runs SET result = '\"wrong\"' WHERE id = 1", "result mismatch"),
        ("UPDATE runs SET usage = '{\"tokens\":999}' WHERE id = 1", "usage mismatch"),
        ("UPDATE runs SET messages = '[]' WHERE id = 1", "messages mismatch"),
        ("UPDATE trace SET tasks = '{}' WHERE run_id = 1 AND tick = 0", "checkpoint 'tasks'"),
    ],
)
def test_replay_reports_journal_and_trace_divergences(
    tmp_path: Path, tamper_sql: str, expected_error: str
) -> None:
    """Tampering with effects, runs, or trace rows returns matched=False with diagnostics."""
    db_path = tmp_path / "tamper.db"
    registry = _seed_runnable_graph(db_path)
    outcome = run_agent(
        db_path,
        agent_id="root",
        input_data={"topic": "sql", "prompt": "run"},
        handlers={"llm.chat": _scripted_llm, "py.call": registry},
        install_sigint=False,
    )
    assert outcome.run_id == 1
    with closing(open_db(db_path)) as conn:
        conn.execute(tamper_sql)
        conn.commit()

    res = replay_run(db_path, run_id=1)
    assert res.matched is False
    assert any(expected_error in m for m in res.mismatches), res.mismatches


def test_replay_rejects_invalid_targets_and_legacy_snapshots(tmp_path: Path) -> None:
    """replay_run rejects :memory:, empty DB, missing run, non-terminal, and legacy snapshots."""
    with pytest.raises(ValueError, match="file-backed"):
        replay_run(":memory:")

    db_path = tmp_path / "invalid.db"
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT INTO agents (id, kind) VALUES ('a', 'llm')")
        conn.commit()

    with pytest.raises(ValueError, match="No runs"):
        replay_run(db_path)
    with pytest.raises(ValueError, match="not found"):
        replay_run(db_path, run_id=99)

    with closing(open_db(db_path)) as conn:
        r_run = conn.execute(
            "INSERT INTO runs (agent_id, status) VALUES ('a', 'running') RETURNING id"
        ).fetchone()["id"]
        r_cancel = conn.execute(
            "INSERT INTO runs (agent_id, status) VALUES ('a', 'cancelled') RETURNING id"
        ).fetchone()["id"]
        r_legacy = conn.execute(
            "INSERT INTO runs (agent_id, status, definitions)"
            " VALUES ('a', 'done', '{}') RETURNING id"
        ).fetchone()["id"]
        conn.commit()

    for bad_id, pattern in (
        (r_run, "running"),
        (r_cancel, "cancelled"),
        (r_legacy, "legacy snapshot"),
    ):
        with pytest.raises(ReplayError, match=pattern):
            replay_run(db_path, run_id=bad_id)

