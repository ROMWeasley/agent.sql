"""End-to-end tests for showcase SQL workflows under `examples/`."""

from __future__ import annotations

import importlib.util
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from agent_sql import open_db, run_agent
from agent_sql.handlers.io import IoEmitHandler
from agent_sql.host.db import split_sql_statements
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
            conn.execute("UPDATE models SET base_url = ? WHERE id = 'default'", (base_url,))
            _load_sql_file(conn, EXAMPLES_DIR / "01_draft_review_loop" / "workflow.sql")
            conn.commit()
            assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0

        outcome = run_agent(
            db_path,
            agent_id="draft_review",
            input_data={"topic": "SQLite recursive agent runtime v1"},
            handlers={"io.emit": IoEmitHandler(output_fn=emitted.append)},
        )

    assert outcome.status == "done"
    loop_out = outcome.result["loop_out"]
    assert loop_out["review"] == "APPROVED"
    assert "WITH RECURSIVE" in loop_out["draft"]
    assert "replay" in loop_out["draft"]
    assert len(emitted) == 1
    assert "Final release note:" in emitted[0]
    assert loop_out["draft"] in emitted[0]

    replay = replay_run(db_path, run_id=outcome.run_id)
    assert replay.matched, replay.mismatches
