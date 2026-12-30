"""Tests for shared demo model presets and the offline mock LLM server."""

from __future__ import annotations

import importlib.util
import json
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql import open_db, run_agent
from agent_sql.handlers.py_tool import ToolRegistry, tool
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


mock_llm = _load_mock_llm()


@pytest.mark.parametrize("filename", ["models.sql", "models_mock.sql"])
def test_model_presets_load_cleanly(tmp_path: Path, filename: str) -> None:
    """Both shared SQL presets register `default` with zero definition_errors."""
    db_path = tmp_path / "preset.db"
    sql = (EXAMPLES_DIR / filename).read_text(encoding="utf-8")
    with closing(open_db(db_path)) as conn:
        for stmt in split_sql_statements(sql):
            conn.execute(stmt)
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM definition_errors").fetchone()[0] == 0
        default_model = conn.execute(
            "SELECT value FROM settings WHERE key = 'default_model'"
        ).fetchone()[0]
        model_ids = {
            row[0] for row in conn.execute("SELECT id FROM models").fetchall()
        }
    assert default_model == "default"
    assert {"default", "strong"}.issubset(model_ids)


def test_mock_server_health_and_end_to_end_replay(tmp_path: Path) -> None:
    """Mock server serves /health, runs live HTTP llm.chat + tools, and replays cleanly."""
    with mock_llm.start_mock_server() as base_url:
        health_url = base_url.removesuffix("/v1") + "/health"
        with urllib.request.urlopen(health_url, timeout=5) as resp:  # noqa: S310
            assert resp.status == 200
            assert json.loads(resp.read()) == {"ok": True}

        @tool
        def ping(prompt: str) -> str:
            """Return a deterministic pong."""
            return f"pong:{prompt}"

        registry = ToolRegistry()
        registry.register(ping)

        db_path = tmp_path / "mock.db"
        with closing(open_db(db_path)) as conn:
            for stmt in split_sql_statements(
                (EXAMPLES_DIR / "models_mock.sql").read_text(encoding="utf-8")
            ):
                conn.execute(stmt)
            conn.execute("UPDATE models SET base_url = ? WHERE id = 'default'", (base_url,))
            conn.execute(
                "INSERT INTO agents (id, kind, model_id, instruction)"
                " VALUES ('bot', 'llm', 'default', 'Call the tool.')"
            )
            registry.sync_to_db(conn, agent_id="bot")
            conn.commit()

        outcome = run_agent(
            db_path,
            agent_id="bot",
            input_data={"prompt": "hi"},
            handlers={"py.call": registry},
        )
        assert outcome.status == "done"
        assert "pong:hi" in str(outcome.result)
        assert outcome.usage["tokens"] > 0

        replay = replay_run(db_path, run_id=outcome.run_id)
        assert replay.matched, replay.mismatches


@pytest.mark.parametrize(
    ("messages", "expected_substring"),
    [
        ([{"role": "system", "content": "Write a release note for: demo"}], "excited"),
        (
            [{"role": "system", "content": "Write a release note. Feedback: more concise."}],
            "keyboard shortcuts",
        ),
        (
            [
                {
                    "role": "system",
                    "content": (
                        "Reply with exactly APPROVED. Draft: dark mode and keyboard shortcuts."
                    ),
                }
            ],
            "APPROVED",
        ),
        (
            [
                {"role": "system", "content": "Classify the request."},
                {"role": "user", "content": "Need a security migration plan"},
            ],
            "complex",
        ),
    ],
)
def test_generate_reply_progression(
    messages: list[dict[str, Any]], expected_substring: str
) -> None:
    """Draft/review and triage prompts progress deterministically."""
    reply = mock_llm.generate_reply(messages)
    assert expected_substring in reply["content"]
