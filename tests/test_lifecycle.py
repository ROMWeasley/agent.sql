"""Tests for SysDispatcher idempotency, run lifecycle, and WAL isolation."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import Tick, run_agent, run_kernel
from agent_sql.host.sys import SysDispatcher


def _seed_run(conn: sqlite3.Connection, agent_id: str = "assistant") -> int:
    """Insert a test agent and open a parent runs row, returning its run_id."""
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction)"
        " VALUES (?, 'llm', 'm1', 'Be concise.')",
        (agent_id,),
    )
    run_id = int(
        conn.execute(
            "INSERT INTO runs (agent_id) VALUES (?) RETURNING id",
            (agent_id,),
        ).fetchone()[0]
    )
    conn.commit()
    return run_id


def _seed_agent(
    db_path: Path,
    agent_id: str = "assistant",
    *,
    instruction: str = "Be concise.",
) -> None:
    """Initialize a file-backed DB with a single llm agent definition."""
    with closing(open_db(db_path)) as conn:
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction) VALUES (?, 'llm', ?, ?)",
            (agent_id, "demo-model", instruction),
        )
        conn.commit()


def test_dispatcher_journals_effect_and_adds_meta_ms(tmp_path: Path) -> None:
    """SysDispatcher executes the op handler, adds meta.ms, and commits a row to effects."""
    db_path = tmp_path / "sys.db"
    with closing(open_db(db_path)) as conn:
        run_id = _seed_run(conn)
        seen_args: list[dict[str, Any]] = []

        def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
            seen_args.append(args)
            return {"ok": True, "value": {"content": "hello"}}

        dispatcher = SysDispatcher({"llm.chat": fake_llm}, writer=conn, run_id=run_id)
        out = dispatcher([{"id": "e2", "op": "llm.chat", "args": {"model_id": "m1"}}])

        assert seen_args == [{"model_id": "m1"}]
        comp = out["e2"]
        assert comp["ok"] is True
        assert comp["value"] == {"content": "hello"}
        assert isinstance(comp["meta"]["ms"], int)
        assert comp["meta"]["ms"] >= 0

        row = conn.execute(
            "SELECT run_id, op, args, completion FROM effects"
            " WHERE run_id = ? AND effect_id = 'e2'",
            (run_id,),
        ).fetchone()
        assert row is not None
        assert row["run_id"] == run_id
        assert row["op"] == "llm.chat"
        assert json.loads(row["completion"]) == comp


def test_dispatcher_idempotency_hit_skips_handler_with_reordered_keys(tmp_path: Path) -> None:
    """Re-ordered dict keys under the same effect_id hit the effects cache without re-running."""
    db_path = tmp_path / "sys.db"
    with closing(open_db(db_path)) as conn:
        run_id = _seed_run(conn)
        calls = 0

        def fake_llm(_args: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {"ok": True, "value": {"content": "cached"}}

        dispatcher = SysDispatcher({"llm.chat": fake_llm}, writer=conn, run_id=run_id)
        first = dispatcher(
            [{"id": "e2", "op": "llm.chat", "args": {"a": 1, "b": {"x": 10, "y": 20}}}]
        )
        second = dispatcher(
            [{"id": "e2", "op": "llm.chat", "args": {"b": {"y": 20, "x": 10}, "a": 1}}]
        )

        assert calls == 1
        assert first == second


def test_dispatcher_idempotency_mismatch_returns_error_without_overwriting(
    tmp_path: Path,
) -> None:
    """Changed args or op for an existing effect_id returns an error without overwriting effects."""
    db_path = tmp_path / "sys.db"
    with closing(open_db(db_path)) as conn:
        run_id = _seed_run(conn)
        calls = 0

        def fake_llm(_args: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {"ok": True, "value": {"content": "original"}}

        dispatcher = SysDispatcher({"llm.chat": fake_llm}, writer=conn, run_id=run_id)
        original = dispatcher([{"id": "e2", "op": "llm.chat", "args": {"prompt": "one"}}])

        diff_args = dispatcher([{"id": "e2", "op": "llm.chat", "args": {"prompt": "two"}}])
        diff_op = dispatcher([{"id": "e2", "op": "py.call", "args": {"prompt": "one"}}])

        assert calls == 1
        assert diff_args["e2"]["ok"] is False
        assert "mismatch" in diff_args["e2"]["error"]
        assert diff_op["e2"]["ok"] is False
        assert "mismatch" in diff_op["e2"]["error"]

        stored = conn.execute(
            "SELECT op, completion FROM effects WHERE run_id = ? AND effect_id = 'e2'",
            (run_id,),
        ).fetchone()
        assert stored["op"] == "llm.chat"
        assert json.loads(stored["completion"]) == original["e2"]


def test_dispatcher_distinguishes_int_from_bool_in_args(tmp_path: Path) -> None:
    """Canonical JSON check separates 1 from True so Python bool==int never masks a mismatch."""
    db_path = tmp_path / "sys.db"
    with closing(open_db(db_path)) as conn:
        run_id = _seed_run(conn)
        dispatcher = SysDispatcher(
            {"llm.chat": lambda _a: {"ok": True, "value": {"content": "ok"}}},
            writer=conn,
            run_id=run_id,
        )
        dispatcher([{"id": "e2", "op": "llm.chat", "args": {"x": 1}}])
        mismatched = dispatcher([{"id": "e2", "op": "llm.chat", "args": {"x": True}}])

        assert mismatched["e2"]["ok"] is False
        assert "mismatch" in mismatched["e2"]["error"]


def test_dispatcher_unknown_op_and_raising_handler_become_error_completions(
    tmp_path: Path,
) -> None:
    """Unknown ops and handler exceptions become ok=false completions and still get journaled."""
    db_path = tmp_path / "sys.db"
    with closing(open_db(db_path)) as conn:
        run_id = _seed_run(conn)

        def boom(_args: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("network down")

        dispatcher = SysDispatcher({"llm.chat": boom}, writer=conn, run_id=run_id)
        out = dispatcher(
            [
                {"id": "e2", "op": "nope.op", "args": {}},
                {"id": "e3", "op": "llm.chat", "args": {}},
            ]
        )

        assert out["e2"] == {"ok": False, "error": "Unknown effect op: nope.op", "meta": {"ms": 0}}
        assert out["e3"]["ok"] is False
        assert out["e3"]["error"] == "network down"
        assert conn.execute("SELECT count(*) FROM effects").fetchone()[0] == 2


def test_journal_replay_with_empty_handlers_matches_original_ticks(tmp_path: Path) -> None:
    """A recorded run replays identically from the effects table with an empty handler map."""
    db_path = tmp_path / "replay.db"
    _seed_agent(db_path)

    recorded_ticks: list[Tick] = []
    outcome = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "ping"},
        handlers={
            "llm.chat": lambda _a: {
                "ok": True,
                "value": {"content": "pong", "usage": {"total_tokens": 7}},
            }
        },
        on_tick=recorded_ticks.append,
    )

    with closing(connect_db(db_path)) as conn:
        replay_sys = SysDispatcher({}, writer=conn, run_id=outcome.run_id)
        replayed_ticks = list(
            run_kernel(
                conn,
                agent_id="assistant",
                input_data={"prompt": "ping"},
                sys_fn=replay_sys,
            )
        )

    assert replayed_ticks == recorded_ticks


def test_effects_idempotency_is_scoped_per_run(tmp_path: Path) -> None:
    """Two runs in one DB both record run-local `e2` without colliding in `effects`."""
    db_path = tmp_path / "multi_run.db"
    _seed_agent(db_path)

    r1 = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "first"},
        handlers={"llm.chat": lambda _a: {"ok": True, "value": {"content": "one"}}},
    )
    r2 = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "second"},
        handlers={"llm.chat": lambda _a: {"ok": True, "value": {"content": "two"}}},
    )

    assert r1.result == "one"
    assert r2.result == "two"

    with closing(connect_db(db_path)) as conn:
        rows = conn.execute(
            "SELECT run_id, effect_id, completion FROM effects ORDER BY run_id, effect_id"
        ).fetchall()
        assert [(r["run_id"], r["effect_id"]) for r in rows] == [
            (r1.run_id, "e2"),
            (r2.run_id, "e2"),
        ]
        assert json.loads(rows[0]["completion"])["value"]["content"] == "one"
        assert json.loads(rows[1]["completion"])["value"]["content"] == "two"

        d1 = SysDispatcher({}, writer=conn, run_id=r1.run_id)
        d2 = SysDispatcher({}, writer=conn, run_id=r2.run_id)
        seen_args_1 = json.loads(
            conn.execute(
                "SELECT args FROM effects WHERE run_id = ? AND effect_id = 'e2'",
                (r1.run_id,),
            ).fetchone()[0]
        )
        seen_args_2 = json.loads(
            conn.execute(
                "SELECT args FROM effects WHERE run_id = ? AND effect_id = 'e2'",
                (r2.run_id,),
            ).fetchone()[0]
        )
        hit_1 = d1([{"id": "e2", "op": "llm.chat", "args": seen_args_1}])["e2"]
        hit_2 = d2([{"id": "e2", "op": "llm.chat", "args": seen_args_2}])["e2"]
        miss_1 = d1([{"id": "e2", "op": "llm.chat", "args": seen_args_2}])["e2"]
        assert hit_1["value"]["content"] == "one"
        assert hit_2["value"]["content"] == "two"
        assert miss_1["ok"] is False


def test_run_agent_persists_runs_effects_trace_and_truncates_wal(tmp_path: Path) -> None:
    """run_agent persists runs, effects, and all trace ticks, then truncates the WAL to 0 bytes."""
    db_path = tmp_path / "agent.db"
    _seed_agent(db_path)

    streamed: list[Tick] = []
    outcome = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "hello", "meta": 1},
        session_id="sess-42",
        handlers={
            "llm.chat": lambda _a: {
                "ok": True,
                "value": {"content": "hi there", "usage": {"total_tokens": 15}},
            }
        },
        on_tick=streamed.append,
    )

    assert outcome.status == "done"
    assert outcome.result == "hi there"
    assert outcome.usage["tokens"] == 15
    assert outcome.ticks == 8
    assert len(streamed) == 8

    wal_path = Path(f"{db_path}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    with closing(connect_db(db_path)) as conn:
        run_row = conn.execute("SELECT * FROM runs WHERE id = ?", (outcome.run_id,)).fetchone()
        assert run_row["agent_id"] == "assistant"
        assert run_row["session_id"] == "sess-42"
        assert run_row["status"] == "done"
        assert json.loads(run_row["input"]) == {"prompt": "hello", "meta": 1}
        assert json.loads(run_row["result"]) == "hi there"
        assert json.loads(run_row["usage"])["tokens"] == 15
        assert run_row["started_at"] is not None
        assert run_row["finished_at"] is not None

        defs = json.loads(run_row["definitions"])
        assert defs["agent"]["id"] == "assistant"
        assert defs["agent"]["instruction"] == "Be concise."
        assert defs["settings"]["trace_level"] == "steps"

        effects_rows = conn.execute(
            "SELECT * FROM effects WHERE run_id = ?", (outcome.run_id,)
        ).fetchall()
        assert len(effects_rows) == 1

        trace_rows = conn.execute(
            "SELECT tick, phase, status, tasks, contexts FROM trace WHERE run_id = ? ORDER BY tick",
            (outcome.run_id,),
        ).fetchall()
        assert len(trace_rows) == 8
        assert [r["phase"] for r in trace_rows] == [t.phase for t in streamed]
        checkpoint_rows = [r for r in trace_rows if r["tasks"] is not None]
        assert len(checkpoint_rows) == 3
        for r in checkpoint_rows:
            assert r["contexts"] is not None
            ctx_t1 = json.loads(r["contexts"])["t1"]
            assert ctx_t1["input"] == {"prompt": "hello", "meta": 1}
            assert isinstance(ctx_t1["messages"], list)
            tasks_t1 = json.loads(r["tasks"])["t1"]
            assert "input" not in tasks_t1
            assert "messages" not in tasks_t1


def test_run_agent_snapshot_isolation_and_live_observer_mid_run(tmp_path: Path) -> None:
    """mode=ro observer sees live trace/effects while kernel_conn ignores mid-run agent edits."""
    db_path = tmp_path / "wal.db"
    _seed_agent(db_path, instruction="v1")

    observed: list[tuple[int, int, int, str]] = []
    seen_system_prompts: list[str] = []

    def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
        seen_system_prompts.append(args["messages"][0]["content"])
        return {"ok": True, "value": {"content": "ok"}}

    def on_tick(tick: Tick) -> None:
        # Mutate the agent table mid-run from a separate writer connection.
        if tick.tick == 1:
            with closing(connect_db(db_path)) as editor:
                editor.execute(
                    "UPDATE agents SET instruction = 'v2_mutated' WHERE id = 'assistant'"
                )
                editor.commit()

        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as observer:
            observer.execute("PRAGMA busy_timeout = 5000")
            eff_n = observer.execute("SELECT count(*) FROM effects").fetchone()[0]
            tr_n = observer.execute("SELECT count(*) FROM trace").fetchone()[0]
            instr = observer.execute(
                "SELECT instruction FROM agents WHERE id = 'assistant'"
            ).fetchone()[0]
            observed.append((tick.tick, eff_n, tr_n, instr))

    outcome = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "hello"},
        handlers={"llm.chat": fake_llm},
        on_tick=on_tick,
    )

    assert seen_system_prompts == ["v1"]
    assert observed[0] == (0, 0, 1, "v1")
    # By tick 4 (post-effect sched), the effect row and tick-4 trace are committed live.
    assert observed[4] == (4, 1, 5, "v2_mutated")
    assert observed[-1] == (7, 1, 8, "v2_mutated")

    wal_path = Path(f"{db_path}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    with closing(connect_db(db_path)) as conn:
        raw_defs = conn.execute(
            "SELECT definitions FROM runs WHERE id = ?", (outcome.run_id,)
        ).fetchone()[0]
        defs = json.loads(raw_defs)
        assert defs["agent"]["instruction"] == "v1"


def test_run_agent_trace_level_off_skips_trace_rows(tmp_path: Path) -> None:
    """Setting trace_level='off' skips trace inserts while still persisting runs and effects."""
    db_path = tmp_path / "quiet.db"
    _seed_agent(db_path)
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('trace_level', 'off')")
        conn.commit()

    outcome = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "hi"},
        handlers={"llm.chat": lambda _a: {"ok": True, "value": {"content": "ok"}}},
    )
    assert outcome.status == "done"

    with closing(connect_db(db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM trace").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM effects").fetchone()[0] == 1
        status = conn.execute(
            "SELECT status FROM runs WHERE id = ?", (outcome.run_id,)
        ).fetchone()[0]
        assert status == "done"


def test_run_agent_handler_error_persists_failed_run(tmp_path: Path) -> None:
    """A handler returning ok=false finishes the run row with status='failed' and error result."""
    db_path = tmp_path / "fail.db"
    _seed_agent(db_path)

    outcome = run_agent(
        db_path,
        agent_id="assistant",
        input_data={"prompt": "hi"},
        handlers={"llm.chat": lambda _a: {"ok": False, "error": "upstream 502"}},
    )
    assert outcome.status == "failed"
    assert outcome.result == {"error": "upstream 502"}

    with closing(connect_db(db_path)) as conn:
        row = conn.execute(
            "SELECT status, result FROM runs WHERE id = ?", (outcome.run_id,)
        ).fetchone()
        assert row["status"] == "failed"
        assert json.loads(row["result"]) == {"error": "upstream 502"}


def test_run_agent_mid_run_exception_marks_run_failed_and_truncates_wal(tmp_path: Path) -> None:
    """An exception mid-stream finalizes runs as failed and still truncates the WAL file."""
    db_path = tmp_path / "crash.db"
    _seed_agent(db_path)

    def crashing_observer(tick: Tick) -> None:
        if tick.tick == 2:
            raise RuntimeError("observer aborted")

    with pytest.raises(RuntimeError, match="observer aborted"):
        run_agent(
            db_path,
            agent_id="assistant",
            input_data={"prompt": "hi"},
            handlers={"llm.chat": lambda _a: {"ok": True, "value": {"content": "ok"}}},
            on_tick=crashing_observer,
        )

    wal_path = Path(f"{db_path}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    with closing(connect_db(db_path)) as conn:
        row = conn.execute("SELECT status, result, finished_at FROM runs").fetchone()
        assert row["status"] == "failed"
        assert json.loads(row["result"]) == {"error": "observer aborted"}
        assert row["finished_at"] is not None


def test_run_agent_unknown_agent_leaves_no_run_row(tmp_path: Path) -> None:
    """Unknown agent_id fails before creating a runs row and raises ValueError."""
    db_path = tmp_path / "empty.db"
    with closing(open_db(db_path)):
        pass

    with pytest.raises(ValueError, match="Unknown agent: ghost"):
        run_agent(db_path, agent_id="ghost", handlers={})

    with closing(connect_db(db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM runs").fetchone()[0] == 0


def test_run_agent_rejects_memory_db() -> None:
    """run_agent rejects ':memory:' because two-connection WAL isolation requires a file DB."""
    with pytest.raises(ValueError, match="file-backed database"):
        run_agent(":memory:", agent_id="assistant", handlers={})


def test_sys_dispatcher_rejects_non_finite_floats_and_dedups_batch(tmp_path: Path) -> None:
    """SysDispatcher rejects NaN/Inf cleanly and deduplicates duplicate effect_ids in one batch."""
    from agent_sql.host.sys import BatchExecutor

    db_path = tmp_path / "sys_hardening.db"
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT INTO agents (id, kind) VALUES ('a', 'llm')")
        run_id = int(
            conn.execute("INSERT INTO runs (agent_id) VALUES ('a') RETURNING id").fetchone()[0]
        )
        conn.commit()
        calls = 0

        def handler(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if args.get("nan_out"):
                return {"ok": True, "value": float("nan")}
            return {"ok": True, "value": args["x"]}

        with BatchExecutor(default_timeout_s=5.0) as executor:
            dispatcher = SysDispatcher(
                {"op": handler}, writer=conn, run_id=run_id, executor=executor
            )
            bad = dispatcher(
                [
                    {"id": "e1", "op": "op", "args": {"x": float("nan")}},
                    {"id": "e2", "op": "op", "args": {"nan_out": True}},
                ]
            )
            assert bad["e1"]["ok"] is False and "CHECK" not in bad["e1"]["error"]
            assert bad["e2"]["ok"] is False and "Non-JSON" in bad["e2"]["error"]

            calls = 0
            same = dispatcher(
                [
                    {"id": "e3", "op": "op", "args": {"x": 7}},
                    {"id": "e3", "op": "op", "args": {"x": 7}},
                ]
            )
            assert calls == 1
            assert same["e3"]["ok"] is True and same["e3"]["value"] == 7

            mismatch = dispatcher(
                [
                    {"id": "e4", "op": "op", "args": {"x": 1}},
                    {"id": "e4", "op": "op", "args": {"x": 2}},
                ]
            )
            assert calls == 2
            assert mismatch["e4"]["ok"] is False
            assert "mismatch" in mismatch["e4"]["error"]

        # Without an explicit executor, duplicate effect_ids in one batch still deduplicate.
        default_dispatcher = SysDispatcher({"op": handler}, writer=conn, run_id=run_id)
        calls = 0
        dedup = default_dispatcher(
            [
                {"id": "e5", "op": "op", "args": {"x": 9}},
                {"id": "e5", "op": "op", "args": {"x": 9}},
            ]
        )
        assert calls == 1
        assert dedup["e5"]["ok"] is True and dedup["e5"]["value"] == 9
        default_mismatch = default_dispatcher(
            [
                {"id": "e6", "op": "op", "args": {"x": 1}},
                {"id": "e6", "op": "op", "args": {"x": 2}},
            ]
        )
        assert calls == 2
        assert default_mismatch["e6"]["ok"] is False
        assert "mismatch" in default_mismatch["e6"]["error"]


def test_run_agent_stubbed_llm_ignores_broken_default_model(tmp_path: Path) -> None:
    """Stubbed llm.chat runs succeed even when settings.default_model points nowhere."""
    db_path = tmp_path / "stub_model.db"
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('root', 'llm', NULL)")
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'missing_model')"
        )
        conn.commit()

    outcome = run_agent(
        db_path,
        agent_id="root",
        input_data={"prompt": "hi"},
        handlers={"llm.chat": lambda _a: {"ok": True, "value": {"content": "stub ok"}}},
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == "stub ok"
