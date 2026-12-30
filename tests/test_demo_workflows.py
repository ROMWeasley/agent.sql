"""End-to-end tests for showcase SQL workflows under `examples/`."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql import open_db, run_agent
from agent_sql.handlers.io import HumanAskHandler, IoEmitHandler
from agent_sql.handlers.py_tool import ToolRegistry, ToolSpec
from agent_sql.host.db import split_sql_statements
from agent_sql.host.discover import discover_mcp_tools
from agent_sql.host.replay import replay_run

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_mock_llm() -> Any:
    path = EXAMPLES_DIR / "mock_llm.py"
    spec = importlib.util.spec_from_file_location("agent_sql_example_mock_llm", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_sql_file(conn: sqlite3.Connection, path: Path) -> None:
    sql = path.read_text(encoding="utf-8")
    for stmt in split_sql_statements(sql):
        conn.execute(stmt)


mock_llm = _load_mock_llm()


def test_demo_01_draft_review_loop(tmp_path: Path) -> None:
    """01_draft_review_loop refines draft until APPROVED, emits via io.emit, and replays."""
    emitted: list[str] = []
    db_path = tmp_path / "demo01.db"

    with mock_llm.start_mock_server() as base_url:
        with closing(open_db(db_path)) as conn:
            _load_sql_file(conn, EXAMPLES_DIR / "models_mock.sql")
            conn.execute(
                "UPDATE models SET base_url = ? WHERE id IN ('default', 'strong')",
                (base_url,),
            )
            _load_sql_file(conn, EXAMPLES_DIR / "01_draft_review_loop" / "workflow.sql")
            conn.commit()
            assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        outcome = run_agent(
            db_path,
            agent_id="draft_review",
            input_data={
                "topic": "Dark mode support and keyboard shortcuts for a markdown note app"
            },
            handlers={"io.emit": IoEmitHandler(output_fn=emitted.append)},
        )

    assert outcome.status == "done"
    loop_out = outcome.result["loop_out"]
    assert loop_out["review"] == "APPROVED"
    assert "dark mode" in loop_out["draft"].lower()
    assert "keyboard shortcuts" in loop_out["draft"].lower()
    assert len(emitted) == 1
    assert "Final release note:" in emitted[0]
    assert loop_out["draft"] in emitted[0]

    replay = replay_run(db_path, run_id=outcome.run_id)
    assert replay.matched, replay.mismatches


def _load_tool_registry(path: Path) -> ToolRegistry:
    spec = importlib.util.spec_from_file_location(f"demo_tools_{path.parent.name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    registry = ToolRegistry()
    for attr in vars(module).values():
        if isinstance(getattr(attr, "__tool_spec__", None), ToolSpec):
            registry.register(attr)
    return registry


@pytest.mark.parametrize(
    ("prompt", "files", "expected_route", "expect_parallel"),
    [
        (
            "Migrate auth tokens to short-lived JWTs with security audit",
            ["auth.py", "middleware.py"],
            "complex",
            True,
        ),
        ("Fix typo in README", [], "simple", False),
    ],
)
def test_demo_02_triage_and_fanout(
    tmp_path: Path,
    prompt: str,
    files: list[str],
    expected_route: str,
    expect_parallel: bool,
) -> None:
    """02_triage_and_fanout routes complex requests to parallel+map and replays cleanly."""
    demo_dir = EXAMPLES_DIR / "02_triage_and_fanout"
    registry = _load_tool_registry(demo_dir / "tools.py")
    db_path = tmp_path / f"demo02_{expected_route}.db"

    with mock_llm.start_mock_server() as base_url:
        with closing(open_db(db_path)) as conn:
            _load_sql_file(conn, EXAMPLES_DIR / "models_mock.sql")
            conn.execute(
                "UPDATE models SET base_url = ? WHERE id IN ('default', 'strong')",
                (base_url,),
            )
            registry.sync_to_db(conn)
            _load_sql_file(conn, demo_dir / "workflow.sql")
            conn.commit()
            assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        outcome = run_agent(
            db_path,
            agent_id="triage_request",
            input_data={"prompt": prompt, "files": files},
            handlers={"py.call": registry},
        )

    assert outcome.status == "done"
    assert outcome.result["route"] == expected_route
    assert outcome.result["report"].startswith(f"[TRIAGE: {expected_route.upper()}]")
    if expect_parallel:
        deep = outcome.result["triage"]["deep"]
        assert {"security", "clarity", "effort"}.issubset(deep["checks"])
        assert len(deep["file_tags"]) == len(files)
        assert deep["summary"] in outcome.result["report"]
    else:
        assert "deep" not in outcome.result["triage"]
        assert outcome.result["triage"]["summary"] in outcome.result["report"]

    with closing(open_db(db_path)) as conn:
        models_used = {
            row[0]
            for row in conn.execute(
                "SELECT json_extract(args, '$.model.model') FROM effects"
                " WHERE run_id = ? AND op = 'llm.chat'",
                (outcome.run_id,),
            ).fetchall()
        }
    expected_models = {"mock-fast", "mock-strong"} if expect_parallel else {"mock-fast"}
    assert models_used == expected_models

    replay = replay_run(db_path, run_id=outcome.run_id)
    assert replay.matched, replay.mismatches


def test_demo_03_self_inspector_sql_tools_and_session(tmp_path: Path) -> None:
    """03_self_inspector executes read-only sql.query tools, persists session, and replays."""
    demo_dir = EXAMPLES_DIR / "03_self_inspector"
    db_path = tmp_path / "demo03.db"

    with mock_llm.start_mock_server() as base_url:
        with closing(open_db(db_path)) as conn:
            _load_sql_file(conn, EXAMPLES_DIR / "models_mock.sql")
            conn.execute(
                "UPDATE models SET base_url = ? WHERE id IN ('default', 'strong')",
                (base_url,),
            )
            _load_sql_file(conn, demo_dir / "workflow.sql")
            conn.execute(
                "INSERT INTO runs (agent_id, status, input, result, usage)"
                " VALUES ('inspector', 'done', '{}', '\"ok\"',"
                " '{\"tokens\":42,\"input_tokens\":30,\"output_tokens\":12,"
                "\"cost_usd\":0.0,\"wall_ms\":15}')"
            )
            conn.execute(
                "INSERT INTO effects (run_id, effect_id, op, args, completion)"
                " VALUES (1, 'e1', 'llm.chat', '{}',"
                " '{\"ok\":true,\"value\":{},\"meta\":{\"ms\":15}}')"
            )
            conn.commit()
            assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        turn1 = run_agent(
            db_path,
            agent_id="inspector",
            input_data={"prompt": "Which runs have happened so far?"},
            session_id="audit-1",
        )
        turn2 = run_agent(
            db_path,
            agent_id="inspector",
            input_data={"prompt": "Give a one-sentence takeaway."},
            session_id="audit-1",
        )

    assert turn1.status == "done"
    assert turn2.status == "done"
    with closing(open_db(db_path)) as conn:
        sql_effects = conn.execute(
            "SELECT completion FROM effects WHERE run_id = ? AND op = 'sql.query'",
            (turn1.run_id,),
        ).fetchall()
        defs_json = conn.execute(
            "SELECT definitions FROM runs WHERE id = ?",
            (turn2.run_id,),
        ).fetchone()[0]

    assert sql_effects and all(json.loads(r[0])["ok"] is True for r in sql_effects)
    assert json.loads(defs_json)["session_messages"]
    for run_id in (turn1.run_id, turn2.run_id):
        replay = replay_run(db_path, run_id=run_id)
        assert replay.matched, replay.mismatches


@pytest.mark.parametrize(("answer", "expect_restart"), [("yes", True), ("no", False)])
def test_demo_04_mcp_subagents_and_human(
    tmp_path: Path, answer: str, expect_restart: bool
) -> None:
    """04_mcp_and_subagents enforces the human approval gate before restart_service."""
    demo_dir = EXAMPLES_DIR / "04_mcp_and_subagents"
    db_path = tmp_path / f"demo04_{answer}.db"
    emitted: list[str] = []
    mcp_cfg = json.dumps({"command": [sys.executable, str(demo_dir / "mcp_server.py")]})

    with mock_llm.start_mock_server() as base_url:
        with closing(open_db(db_path)) as conn:
            _load_sql_file(conn, EXAMPLES_DIR / "models_mock.sql")
            conn.execute(
                "UPDATE models SET base_url = ? WHERE id IN ('default', 'strong')",
                (base_url,),
            )
            _load_sql_file(conn, demo_dir / "workflow.sql")
            conn.execute("UPDATE tool_servers SET config = ? WHERE id = 'ops_mcp'", (mcp_cfg,))
            discovered = discover_mcp_tools(conn, server_id="ops_mcp")
            conn.execute(
                "INSERT INTO agent_tools (agent_id, server_id, tool_name)"
                " VALUES ('triage_agent', 'ops_mcp', 'get_service_status')"
                " ON CONFLICT DO NOTHING"
            )
            conn.commit()
            assert not discovered.errors
            assert {name for _, name in discovered.discovered} == {
                "get_service_status",
                "restart_service",
            }
            assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        outcome = run_agent(
            db_path,
            agent_id="ops_assistant",
            input_data={"service": "checkout-api", "symptom": "Elevated 502 errors after deploy"},
            handlers={
                "human.ask": HumanAskHandler(input_fn=lambda _: answer),
                "io.emit": IoEmitHandler(output_fn=emitted.append),
            },
        )

    assert outcome.status == "done"
    assert outcome.result["approval"] == answer
    with closing(open_db(db_path)) as conn:
        mcp_calls = {
            name: ok
            for name, ok in conn.execute(
                "SELECT json_extract(args, '$.name'), json_extract(completion, '$.ok')"
                " FROM effects WHERE run_id = ? AND op = 'mcp.call'",
                (outcome.run_id,),
            ).fetchall()
        }
    assert mcp_calls.get("get_service_status") == 1
    if expect_restart:
        assert mcp_calls.get("restart_service") == 1
        assert outcome.result["action"]["restart_result"]["restarted"] is True
        assert emitted == []
    else:
        assert "restart_service" not in mcp_calls
        assert len(emitted) == 1 and "Cancelled by operator" in emitted[0]

    replay = replay_run(db_path, run_id=outcome.run_id)
    assert replay.matched, replay.mismatches
