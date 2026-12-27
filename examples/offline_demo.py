"""Standalone offline demo (`uv run python examples/offline_demo.py`)."""

import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

from agent_sql import connect_db, open_db, run_agent
from agent_sql.host.format import format_tick


def _demo_llm(args: dict[str, Any]) -> dict[str, Any]:
    """Stub llm.chat handler for the offline demo."""
    user_msg = args["messages"][-1]["content"] if args.get("messages") else "(no prompt)"
    return {
        "ok": True,
        "value": {
            "content": f"Canned reply to: {user_msg}",
            "usage": {"total_tokens": 12},
        },
    }


def main() -> None:
    """Run a self-contained offline demo against a temporary WAL database."""
    with tempfile.TemporaryDirectory(prefix="agent_sql_demo_") as tmp_dir:
        db_path = Path(tmp_dir) / "demo.db"
        with closing(open_db(db_path)) as conn:
            conn.execute(
                "INSERT INTO agents (id, kind, model_id, instruction) VALUES (?, 'llm', ?, ?)",
                ("assistant", "demo-model", "Be concise."),
            )
            conn.commit()

        outcome = run_agent(
            db_path,
            agent_id="assistant",
            input_data={"prompt": "Hello SQL!"},
            handlers={"llm.chat": _demo_llm},
            on_tick=lambda t: print(format_tick(t)),
        )
        with closing(connect_db(db_path)) as conn:
            run_row = conn.execute(
                "SELECT id, status, result, usage FROM runs WHERE id = ?",
                (outcome.run_id,),
            ).fetchone()
            effects_n = conn.execute(
                "SELECT count(*) FROM effects WHERE run_id = ?",
                (outcome.run_id,),
            ).fetchone()[0]
            trace_n = conn.execute(
                "SELECT count(*) FROM trace WHERE run_id = ?",
                (outcome.run_id,),
            ).fetchone()[0]

        print("run:", dict(run_row))
        print(f"persisted: effects={effects_n}, trace={trace_n}")


if __name__ == "__main__":
    main()
