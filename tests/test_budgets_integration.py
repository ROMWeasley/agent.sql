"""End-to-end integration tests for budgets, caps, truncation, windowing, and CLI output."""

import io
import json
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import make_py_call_handler, register_model, tool
from agent_sql.host.cli import main as cli_main
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import run_agent


def _setup_db(db_path: Path, *, settings: dict[str, str] | None = None) -> None:
    with closing(open_db(db_path)) as conn:
        register_model(
            conn,
            model_id="priced",
            model_name="m-1",
            base_url="http://127.0.0.1:9999/v1",
            api_key_env=None,
            config={"input_cost_per_1m": 2.0, "output_cost_per_1m": 10.0},
        )
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction)"
            " VALUES ('worker', 'llm', 'priced', 'Be concise.')"
        )
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('lp', 'loop', '{\"max_iterations\":5}')"
        )
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id) VALUES ('lp', 0, 'worker')"
        )
        for k, v in (settings or {}).items():
            conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (k, v))
        conn.commit()


@pytest.mark.parametrize(
    ("cap_key", "cap_val", "expected_status", "expected_marker"),
    [
        ("max_tokens", "100", "limit", "max_tokens"),
        ("max_cost_usd", "0.001", "limit", "max_cost_usd"),
        ("max_wall_ms", "50", "limit", "max_wall_ms"),
        ("max_world_bytes", "600", "failed", "World size limit exceeded"),
    ],
)
def test_run_agent_persists_cap_stops_and_summary_columns(
    tmp_path: Path,
    cap_key: str,
    cap_val: str,
    expected_status: str,
    expected_marker: str,
) -> None:
    """run_agent persists limit/world-size stops, usage breakdown, and view columns."""
    db_path = tmp_path / f"{cap_key}.db"
    _setup_db(db_path, settings={cap_key: cap_val})

    def stub_llm(_args: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "value": {
                "content": "step",
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            },
            "meta": {"ms": 60},
        }

    res = run_agent(
        db_path,
        agent_id="lp",
        input_data={"prompt": "go"},
        handlers={"llm.chat": stub_llm},
        install_sigint=False,
    )
    assert res.status == expected_status
    assert expected_marker in json.dumps(res.result)

    with closing(connect_db(db_path)) as conn:
        run_row = conn.execute(
            "SELECT status, result, usage FROM runs WHERE id = ?", (res.run_id,)
        ).fetchone()
        assert run_row["status"] == expected_status
        assert expected_marker in run_row["result"]
        summary = conn.execute(
            "SELECT * FROM run_summary WHERE run_id = ?", (res.run_id,)
        ).fetchone()
        if cap_key in ("max_tokens", "max_cost_usd"):
            assert summary["input_tokens"] == 1000
            assert summary["output_tokens"] == 100
            assert summary["cost_usd"] == pytest.approx(0.003)
            assert summary["wall_ms"] >= 0
            tl = conn.execute(
                "SELECT cost_usd, wall_ms FROM trace_timeline"
                " WHERE run_id = ? ORDER BY tick DESC LIMIT 1",
                (res.run_id,),
            ).fetchone()
            assert tl["cost_usd"] == pytest.approx(0.003)


def test_preflight_blocks_invalid_budget_and_window_settings(tmp_path: Path) -> None:
    """run_agent rejects invalid budget/pricing/window settings before creating a runs row."""
    db_path = tmp_path / "bad_cfg.db"
    _setup_db(db_path, settings={"max_tokens": "0"})
    with pytest.raises(ValueError, match="max_tokens"):
        run_agent(db_path, agent_id="worker", install_sigint=False)

    with closing(open_db(db_path)) as conn:
        conn.execute("DELETE FROM settings WHERE key = 'max_tokens'")
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('max_turns', '-2')")
        conn.commit()
    with pytest.raises(ValueError, match="max_turns"):
        run_agent(db_path, agent_id="worker", install_sigint=False)

    with closing(connect_db(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


def test_cli_stream_and_trace_display_cost_and_wall_ms(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI --stream and trace render non-zero cost_usd and wall_ms from usage."""
    db_path = tmp_path / "cli_cost.db"
    _setup_db(db_path)

    def stub_llm(_args: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "value": {
                "content": "done!",
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            },
            "meta": {"ms": 42},
        }

    res = run_agent(
        db_path,
        agent_id="worker",
        input_data={"prompt": "hi"},
        handlers={"llm.chat": stub_llm},
        on_tick=lambda t: None,
        install_sigint=False,
    )
    assert res.status == "done" and res.usage["cost_usd"] == pytest.approx(0.002)

    from agent_sql.host.format import Style, format_stream_tick
    from agent_sql.host.runner import Tick

    dummy = Tick(
        tick=3, seq=2, status="done", phase="halt", active_task=None,
        tasks={}, contexts={}, pending=[], completions={},
        usage={"tokens": 600, "cost_usd": 0.002, "wall_ms": 42},
    )
    stream_line = format_stream_tick(dummy, Style(io.StringIO(), no_color=True))
    assert stream_line is not None
    assert (
        "tokens=600" in stream_line
        and "cost=$0.002000" in stream_line
        and "wall=42ms" in stream_line
    )

    assert cli_main(["--db", str(db_path), "trace", str(res.run_id), "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "tokens=600" in out and "cost=$0.002000" in out


def test_combined_guards_keep_large_react_loop_under_world_cap(tmp_path: Path) -> None:
    """Truncation + windowing let a multi-step large-tool loop stay within max_world_bytes."""

    @tool
    def fetch_page(i: int) -> str:
        return f"p{i}:" + ("x" * 1200)

    registry = make_py_call_handler([fetch_page])

    def _run_loop(db_path: Path, guarded: bool) -> str:
        with closing(open_db(db_path)) as conn:
            register_model(
                conn, model_id="m", model_name="m-1",
                base_url="http://127.0.0.1:9999/v1", api_key_env=None,
            )
            cfg = '{"max_turns":1}' if guarded else "{}"
            conn.execute(
                "INSERT INTO agents (id, kind, model_id, config) VALUES ('a', 'llm', 'm', ?)",
                (cfg,),
            )
            registry.sync_to_db(conn, agent_id="a")
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES ('max_world_bytes', '2500')"
            )
            if guarded:
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value)"
                    " VALUES ('max_tool_output_chars', '80')"
                )
            conn.commit()

        turn = 0

        def stub_llm(_args: dict[str, Any]) -> dict[str, Any]:
            nonlocal turn
            turn += 1
            if turn <= 4:
                tc = {
                    "id": f"c{turn}",
                    "type": "function",
                    "function": {"name": "fetch_page", "arguments": json.dumps({"i": turn})},
                }
                return {"ok": True, "value": {"content": None, "tool_calls": [tc]}}
            return {"ok": True, "value": {"content": "all done"}}

        return run_agent(
            db_path,
            agent_id="a",
            input_data={"prompt": "scan"},
            handlers={"llm.chat": stub_llm, "py.call": registry},
            install_sigint=False,
        ).status

    assert _run_loop(tmp_path / "unguarded.db", guarded=False) == "failed"
    assert _run_loop(tmp_path / "guarded.db", guarded=True) == "done"
