"""Domain-neutral SQLite kernel runner, WAL run lifecycle, and sys() UDF bridge."""

import json
import signal
import sqlite3
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_sql.handlers.io import HumanAskHandler, IoEmitHandler
from agent_sql.handlers.llm import OpenAIChatHandler
from agent_sql.host.batch import AsyncBatchExecutor
from agent_sql.host.db import KERNEL_DIR, checkpoint_wal, connect_db, open_db
from agent_sql.host.sys import EffectHandler, SysDispatcher

# Maps a batch of pending effect dicts to {effect_id: completion_dict}.
type SysFn = Callable[[list[dict[str, Any]]], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Tick:
    """Parsed snapshot of a single row emitted by kernel.sql."""

    tick: int
    seq: int
    status: str
    phase: str
    active_task: str | None
    tasks: dict[str, Any]
    pending: list[dict[str, Any]]
    completions: dict[str, Any]
    usage: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RunResult:
    """Final outcome returned by run_agent after finish.sql commits."""

    run_id: int
    status: str
    result: Any
    usage: dict[str, Any]
    ticks: int


def load_sql(name: str) -> str:
    """Read a SQL statement file from the kernel/ directory."""
    return (KERNEL_DIR / name).read_text(encoding="utf-8")


def load_kernel_sql() -> str:
    """Read the main recursive CTE query (kernel.sql)."""
    return load_sql("kernel.sql")


def run_kernel(
    conn: sqlite3.Connection,
    *,
    agent_id: str,
    input_data: dict[str, Any] | None = None,
    sys_fn: SysFn,
    run_id: int = 1,
) -> Iterator[Tick]:
    """Low-level CTE streamer on one connection; writes no runs or trace rows.

    Validates `input_data` eagerly and wraps `sys_fn` so exceptions become error completions.
    """
    payload = {} if input_data is None else input_data
    if not isinstance(payload, dict):
        raise TypeError(f"input_data must be a dict, got {type(payload).__name__}")
    input_json = json.dumps(payload)

    def _stream() -> Iterator[Tick]:
        # An uncaught exception in a Python UDF aborts the SQLite query, so convert any
        # failure into per-effect error completions and let SQL handle task failure.
        def _sys(pending_json: str) -> str:
            effects: list[dict[str, Any]] = []
            try:
                effects = json.loads(pending_json)
                result = sys_fn(effects)
                if not isinstance(result, dict):
                    raise TypeError(f"sys_fn must return a dict, got {type(result).__name__}")
                return json.dumps(result)
            except Exception as exc:
                return json.dumps(
                    {
                        eff["id"]: {"ok": False, "error": str(exc)}
                        for eff in effects
                        if isinstance(eff, dict) and "id" in eff
                    }
                )

        conn.create_function("sys", 1, _sys)
        cursor = conn.execute(
            load_kernel_sql(),
            {"run_id": run_id, "agent_id": agent_id, "input": input_json},
        )
        yielded = False
        try:
            for row in cursor:
                yielded = True
                (
                    tick,
                    seq,
                    status,
                    phase,
                    active_task,
                    tasks,
                    pending,
                    completions,
                    usage,
                ) = tuple(row)
                yield Tick(
                    tick=tick,
                    seq=seq,
                    status=status,
                    phase=phase,
                    active_task=active_task,
                    tasks=json.loads(tasks),
                    pending=json.loads(pending),
                    completions=json.loads(completions),
                    usage=json.loads(usage),
                )
        finally:
            # Close promptly if the caller breaks early so the read snapshot isn't held open.
            cursor.close()

        # The anchor SELECT filters on `agents.id = :agent_id`, so 0 rows means unknown agent.
        if not yielded:
            raise ValueError(f"Unknown agent: {agent_id}")

    return _stream()


def _build_handlers(
    overrides: Mapping[str, EffectHandler] | None,
    *,
    timeout_s: float,
    cancel_event: threading.Event,
) -> dict[str, EffectHandler]:
    """Combine default live handlers (`llm.chat`, `io.emit`, `human.ask`) with caller overrides."""
    merged: dict[str, EffectHandler] = {
        "llm.chat": OpenAIChatHandler(timeout_s=timeout_s, cancel_event=cancel_event),
        "io.emit": IoEmitHandler(),
        "human.ask": HumanAskHandler(cancel_event=cancel_event),
    }
    if overrides is not None:
        merged.update(overrides)
    return merged


def run_agent(
    db_path: Path | str,
    *,
    agent_id: str,
    input_data: dict[str, Any] | None = None,
    handlers: Mapping[str, EffectHandler] | None = None,
    session_id: str | None = None,
    on_tick: Callable[[Tick], None] | None = None,
    install_sigint: bool = True,
) -> RunResult:
    """Execute one persisted agent run: start.sql -> kernel.sql -> finish.sql.

    Uses a 3-thread architecture matching Spike 0: main thread handles SIGINT, a dedicated
    SQLite worker thread owns both WAL connections (`writer` + `kernel_conn`), and an
    `AsyncBatchExecutor` runs effect batches concurrently on a background asyncio loop.
    """
    if str(db_path) == ":memory:":
        raise ValueError("run_agent requires a file-backed database (WAL cannot share :memory:)")

    payload = {} if input_data is None else input_data
    if not isinstance(payload, dict):
        raise TypeError(f"input_data must be a dict, got {type(payload).__name__}")
    input_json = json.dumps(payload)

    executor = AsyncBatchExecutor()
    kernel_conn_box: list[sqlite3.Connection | None] = [None]
    outcome_box: list[RunResult | None] = [None]
    error_box: list[BaseException | None] = [None]

    def _worker() -> None:
        writer = open_db(db_path)
        kernel_conn: sqlite3.Connection | None = None
        try:
            # 0. Fail fast on invalid definitions for this agent/settings before opening a run.
            # Unrelated broken rows in the DB must not block running a valid agent; skip model
            # checks when the caller overrides `llm.chat` directly.
            err_rows = writer.execute(
                """
                SELECT de.kind, de.entity_id, de.message
                FROM definition_errors AS de
                WHERE (
                    de.kind = 'invalid_setting'
                    AND (
                        de.entity_id != 'default_model'
                        OR EXISTS (
                            SELECT 1
                            FROM agents AS a
                            WHERE a.id = :agent_id
                              AND a.kind = 'llm'
                              AND a.model_id IS NULL
                        )
                    )
                )
                OR de.entity_id = :agent_id
                OR (
                    de.kind = 'empty_tool_server_binding'
                    AND SUBSTR(de.entity_id, 1, LENGTH(:agent_id) + 2) = (:agent_id || '->')
                )
                OR (
                    de.kind = 'sql_tool_missing_body'
                    AND EXISTS (
                        SELECT 1
                        FROM agent_tools AS at
                        JOIN tools AS t
                          ON t.server_id = at.server_id
                         AND (at.tool_name IS NULL OR at.tool_name = t.name)
                        WHERE at.agent_id = :agent_id
                          AND (t.server_id || '.' || t.name) = de.entity_id
                    )
                )
                """,
                {"agent_id": agent_id},
            ).fetchall()
            if handlers is not None and "llm.chat" in handlers:
                err_rows = [
                    r
                    for r in err_rows
                    if r["kind"] not in ("agent_missing_model", "agent_unknown_model")
                ]
            if err_rows:
                summary = "; ".join(f"{r['entity_id']}: {r['message']}" for r in err_rows)
                raise ValueError(f"Invalid definitions: {summary}")

            # 1. Start the run row and freeze agent/model/tool/settings definitions via start.sql.
            with closing(
                writer.execute(
                    load_sql("start.sql"),
                    {"agent_id": agent_id, "input": input_json, "session_id": session_id},
                )
            ) as cur:
                start_row = cur.fetchone()
            if start_row is None:
                writer.rollback()
                raise ValueError(f"Unknown agent: {agent_id}")
            run_id = int(start_row["id"])
            writer.commit()

            trace_row = writer.execute(
                "SELECT value FROM settings WHERE key = 'trace_level'"
            ).fetchone()
            trace_level = str(trace_row["value"]) if trace_row is not None else "steps"

            timeout_row = writer.execute(
                "SELECT value FROM settings WHERE key = 'effect_timeout_s'"
            ).fetchone()
            try:
                timeout_s = float(timeout_row["value"]) if timeout_row is not None else 60.0
            except (TypeError, ValueError):
                timeout_s = 60.0
            executor.default_timeout_s = timeout_s

            # 2. Open kernel_conn after committing start.sql so its snapshot sees the new run row.
            # kernel_conn only streams read-only SELECT rows; writer handles all writes.
            kernel_conn = connect_db(db_path)
            kernel_conn_box[0] = kernel_conn
            if executor.cancel_event.is_set():
                kernel_conn.interrupt()

            active_handlers = _build_handlers(
                handlers,
                timeout_s=timeout_s,
                cancel_event=executor.cancel_event,
            )
            dispatcher = SysDispatcher(
                active_handlers,
                writer=writer,
                run_id=run_id,
                executor=executor,
            )

            last_tick: Tick | None = None
            tick_count = 0
            try:
                with closing(
                    run_kernel(
                        kernel_conn,
                        agent_id=agent_id,
                        input_data=payload,
                        sys_fn=dispatcher,
                        run_id=run_id,
                    )
                ) as stream:
                    for tick in stream:
                        tick_count += 1
                        last_tick = tick
                        if trace_level != "off":
                            save_snapshot = trace_level == "full" or (
                                tick.tick == 0
                                or tick.phase in ("effect", "halt")
                                or tick.tick % 50 == 0
                            )
                            writer.execute(
                                """
                                INSERT INTO trace (
                                    run_id, tick, seq, status, phase, active_task,
                                    tasks, pending, completions, usage
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    run_id,
                                    tick.tick,
                                    tick.seq,
                                    tick.status,
                                    tick.phase,
                                    tick.active_task,
                                    json.dumps(tick.tasks) if save_snapshot else None,
                                    json.dumps(tick.pending) if save_snapshot else None,
                                    json.dumps(tick.completions) if save_snapshot else None,
                                    json.dumps(tick.usage),
                                ),
                            )
                            writer.commit()
                        if on_tick is not None:
                            on_tick(tick)
            except Exception as exc:
                kernel_conn_box[0] = None
                kernel_conn.close()
                kernel_conn = None
                writer.rollback()
                is_cancelled = executor.cancel_event.is_set()
                writer.execute(
                    load_sql("finish.sql"),
                    {
                        "run_id": run_id,
                        "status": "cancelled" if is_cancelled else "failed",
                        "result": json.dumps(
                            {"error": "cancelled" if is_cancelled else str(exc)}
                        ),
                        "usage": json.dumps(
                            last_tick.usage if last_tick is not None else {"tokens": 0}
                        ),
                    },
                )
                writer.commit()
                raise

            # 3. Close kernel_conn before finish/checkpoint so no reader blocks WAL truncation.
            kernel_conn_box[0] = None
            kernel_conn.close()
            kernel_conn = None
            if last_tick is None:
                raise RuntimeError(f"Kernel produced no ticks for run {run_id}")

            t1_result = last_tick.tasks.get("t1", {}).get("result")
            writer.execute(
                load_sql("finish.sql"),
                {
                    "run_id": run_id,
                    "status": last_tick.status,
                    "result": json.dumps(t1_result) if t1_result is not None else None,
                    "usage": json.dumps(last_tick.usage),
                },
            )
            writer.commit()

            outcome_box[0] = RunResult(
                run_id=run_id,
                status=last_tick.status,
                result=t1_result,
                usage=last_tick.usage,
                ticks=tick_count,
            )
        except BaseException as exc:
            error_box[0] = exc
        finally:
            kernel_conn_box[0] = None
            if kernel_conn is not None:
                kernel_conn.close()
            checkpoint_wal(writer)
            writer.close()

    def _on_sigint(_signum: int, _frame: object) -> None:
        executor.cancel()
        conn = kernel_conn_box[0]
        if conn is not None:
            conn.interrupt()

    manage_sigint = install_sigint and threading.current_thread() is threading.main_thread()
    prev_handler = signal.signal(signal.SIGINT, _on_sigint) if manage_sigint else None
    worker_thread = threading.Thread(target=_worker, name="agent_sql_worker", daemon=True)
    cancelled = False
    try:
        worker_thread.start()
        while worker_thread.is_alive():
            worker_thread.join(timeout=0.02)
    finally:
        cancelled = executor.cancel_event.is_set()
        if manage_sigint and prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)
        executor.close()

    if cancelled:
        raise KeyboardInterrupt("Agent run cancelled")
    if error_box[0] is not None:
        raise error_box[0]
    if outcome_box[0] is None:
        raise RuntimeError("Worker finished without producing a RunResult")
    return outcome_box[0]


def format_tick(t: Tick) -> str:
    """Format a single Tick as a compact one-line summary for terminal output."""
    pending_ids = [str(eff.get("id", "?")) for eff in t.pending]
    comp_keys = list(t.completions)
    return (
        f"tick={t.tick:<2d} phase={t.phase:<8s} status={t.status:<7s} "
        f"active={t.active_task or '-':<4s} pending={pending_ids} completions={comp_keys}"
    )


# Standalone offline demo (`PYTHONPATH=src uv run python -m agent_sql.host.runner`).
def _demo_llm(args: dict[str, Any]) -> dict[str, Any]:
    """Stub llm.chat handler for the offline runner demo."""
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
