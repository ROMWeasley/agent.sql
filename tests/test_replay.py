"""Tests for full reachable catalog snapshots (start.sql and snapshot.sql)."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from agent_sql.host.db import open_db
from agent_sql.host.runner import load_sql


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

