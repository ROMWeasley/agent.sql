"""CLI tests for `agent-sql replay`."""

import json
import os
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.host.cli import main
from agent_sql.host.db import open_db
from agent_sql.host.runner import run_agent


def _seed_and_run(db_path: Path) -> int:
    with closing(open_db(db_path)) as conn:
        conn.executescript(
            """
            INSERT INTO models (id, provider, model_name, base_url)
            VALUES ('m1', 'openai', 'm1', 'https://example.test/v1');
            INSERT INTO agents (id, kind, model_id, instruction)
            VALUES ('assistant', 'llm', 'm1', 'Be concise.');
            """
        )
        conn.commit()

    def fake_llm(_args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "value": {"content": "pong", "usage": {"total_tokens": 5}}}

    return run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "ping"},
        handlers={"llm.chat": fake_llm},
        install_sigint=False,
    ).run_id


def test_cli_replay_readonly_json_and_stream(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """agent-sql replay runs on chmod 444 DBs with latest, explicit id, --json, and --stream."""
    db_path = tmp_path / "cli_replay.db"
    run_id = _seed_and_run(db_path)

    os.chmod(db_path, 0o444)
    try:
        assert main(["--db", str(db_path), "--no-color", "replay", "--stream"]) == 0
        out, err = capsys.readouterr()
        assert out.startswith(f"ok  run #{run_id}  agent=assistant")
        assert "effect  llm.chat" in err

        assert main(["--db", str(db_path), "replay", str(run_id), "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["run_id"] == run_id
        assert data["matched"] is True
        assert data["effects_replayed"] == 1
        assert data["mismatches"] == []
        assert data["warnings"] == []
    finally:
        os.chmod(db_path, 0o644)


def test_cli_replay_drift_mismatch_warning_and_empty_db(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI reports SQLite version warnings as exit 0, and drift/mismatch/empty DB as exit 1."""
    empty_db = tmp_path / "empty.db"
    with closing(open_db(empty_db)):
        pass
    assert main(["--db", str(empty_db), "--no-color", "replay"]) == 1
    assert "No runs" in capsys.readouterr().err

    db_path = tmp_path / "cli_replay_errs.db"
    run_id = _seed_and_run(db_path)

    with closing(open_db(db_path)) as conn:
        conn.execute(
            "UPDATE runs SET definitions = json_set(definitions, '$.sqlite_version', '3.1.0')"
            " WHERE id = ?",
            (run_id,),
        )
        conn.commit()
    assert main(["--db", str(db_path), "--no-color", "replay", str(run_id)]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("ok ")
    assert "warning:" in err and "3.1.0" in err

    with closing(open_db(db_path)) as conn:
        conn.execute("UPDATE runs SET result = '\"tampered\"' WHERE id = ?", (run_id,))
        conn.commit()
    assert main(["--db", str(db_path), "--no-color", "replay", str(run_id)]) == 1
    assert "mismatch" in capsys.readouterr().err

    with closing(open_db(db_path)) as conn:
        conn.execute("UPDATE agents SET instruction = 'Drifted' WHERE id = 'assistant'")
        conn.commit()
    assert main(["--db", str(db_path), "--no-color", "replay", str(run_id)]) == 1
    assert "Definition drift" in capsys.readouterr().err
