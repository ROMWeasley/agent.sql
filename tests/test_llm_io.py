"""Tests for models, live http.post LLM loop, I/O handlers, batching, and SIGINT."""

import io
import json
import os
import signal
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from helpers import llm_http_ok, local_http_server, seed_model

from agent_sql.handlers import (
    HttpPostHandler,
    HumanAskHandler,
    IoEmitHandler,
    make_py_call_handler,
    tool,
)
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel
from agent_sql.host.sys import BatchExecutor, SysDispatcher


def test_models_schema_enforces_no_secrets_and_http_urls() -> None:
    """models stores env var names and schema rejects raw keys or non-http(s) URLs."""
    with closing(open_db()) as conn:
        seed_model(
            conn,
            model_id="fast",
            model_name="test-fast",
            provider="google",
            base_url="https://example.com/v1beta/openai",
            api_key_env="TEST_API_KEY",
            config={"reasoning_effort": "high"},
            set_default=True,
        )
        row = conn.execute("SELECT * FROM models WHERE id = 'fast'").fetchone()
        assert row["provider"] == "google"
        assert row["model_name"] == "test-fast"
        assert row["base_url"] == "https://example.com/v1beta/openai"
        assert row["api_key_env"] == "TEST_API_KEY"
        assert conn.execute(
            "SELECT value FROM settings WHERE key = 'default_model'"
        ).fetchone()[0] == "fast"

        # Local models without auth allow api_key_env=None.
        seed_model(
            conn,
            model_id="local",
            model_name="llama",
            provider="local",
            base_url="http://127.0.0.1:8080/v1",
            api_key_env=None,
        )

        # Reject raw secret keys or non-uppercase env var names.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO models (id, model_name, base_url, api_key_env)"
                " VALUES ('bad1', 'm', 'https://example.com', 'rawFakeKey')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO models (id, model_name, base_url, api_key_env)"
                " VALUES ('bad2', 'm', 'ftp://example.com', 'TEST_API_KEY')"
            )


def test_kernel_resolves_default_model_keeps_coroutine_and_preserves_thought_signature() -> None:
    """Kernel resolves default_model, builds http.post args, and echoes extra_content."""

    @tool
    def ping(x: str) -> str:
        return x

    registry = make_py_call_handler([ping])
    seen_llm_args: list[dict[str, Any]] = []
    turn = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal turn
        if effects[0]["op"] == "py.call":
            return {effects[0]["id"]: registry(effects[0]["args"])}

        seen_llm_args.append(effects[0]["args"])
        turn += 1
        if turn == 1:
            return {
                effects[0]["id"]: llm_http_ok(
                    None,
                    tool_calls=[
                        {
                            "id": "call_gem_1",
                            "type": "function",
                            "extra_content": {"google": {"thought_signature": "sig_abc_123"}},
                            "function": {"name": "ping", "arguments": '{"x":"hi"}'},
                        }
                    ],
                )
            }
        return {effects[0]["id"]: llm_http_ok("signed ok")}

    with closing(open_db()) as conn:
        seed_model(
            conn,
            model_id="primary",
            model_name="model-alpha",
            provider="google",
            base_url="https://example.com/v1beta/openai",
            api_key_env="TEST_API_KEY",
            config={"timeout_s": 12, "max_concurrency": 4, "transport_retries": 1},
            set_default=True,
        )
        # model_id is NULL -> resolves via settings.default_model.
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction) VALUES (?, 'llm', NULL, ?)",
            ("assistant", "Be brief."),
        )
        registry.sync_to_db(conn, agent_id="assistant")

        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "assistant", "input": '{"prompt":"hi"}', "session_id": None},
        ).fetchall()
        top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
        assert "CO-ROUTINE" in top_level
        assert "USE TEMP B-TREE" not in top_level
        assert "MATERIALIZE" not in top_level

        ticks = list(
            run_kernel(conn, agent_id="assistant", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    assert ticks[-1].status == "done"
    assert ticks[-1].tasks["t1"]["result"] == "signed ok"
    assert seen_llm_args[0]["url"] == "https://example.com/v1beta/openai/chat/completions"
    assert seen_llm_args[0]["body"]["model"] == "model-alpha"
    assert seen_llm_args[0]["auth_env"] == "TEST_API_KEY"
    assert seen_llm_args[0]["concurrency_key"] == "model:primary"
    assert seen_llm_args[0]["max_concurrency"] == 4
    assert seen_llm_args[0]["transport_retries"] == 1
    # Effect tick emitted per-model timeout_s from models.config.
    assert ticks[3].phase == "effect"
    assert ticks[3].pending[0]["timeout_s"] == 12

    # Turn 2 assistant message in history must still contain extra_content.google.thought_signature.
    turn2_assistant_msg = seen_llm_args[1]["body"]["messages"][2]
    assert turn2_assistant_msg["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig_abc_123"}
    }


def test_live_http_react_tool_loop_with_default_handler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_agent drives a real 2-turn HTTP ReAct loop via the built-in HttpPostHandler."""
    monkeypatch.setenv("TEST_API_KEY", "test-placeholder-not-in-db")

    @tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    registry = make_py_call_handler([add])

    def api_responder(
        path: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        assert path == "/v1beta/openai/chat/completions"
        assert headers["authorization"] == "Bearer test-placeholder-not-in-db"
        assert headers["user-agent"] == "agent.sql/0.0.1"
        assert payload["model"] == "model-alpha"
        assert payload["reasoning_effort"] == "high"

        if payload["messages"][-1]["role"] == "user":
            return (
                200,
                {},
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "extra_content": {
                                            "google": {"thought_signature": "opaque_sig_99"}
                                        },
                                        "function": {
                                            "name": "add",
                                            "arguments": {"a": 19, "b": 23},
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"total_tokens": 11},
                },
            )
        tool_msg = payload["messages"][-1]
        assert tool_msg["role"] == "tool"
        assert payload["messages"][2]["tool_calls"][0]["extra_content"] == {
            "google": {"thought_signature": "opaque_sig_99"}
        }
        return (
            200,
            {},
            {
                "choices": [
                    {"message": {"role": "assistant", "content": f"Sum is {tool_msg['content']}"}}
                ],
                "usage": {"total_tokens": 7},
            },
        )

    with local_http_server(api_responder) as (base_url, recorded_reqs):
        db_path = tmp_path / "live_http.db"
        with closing(open_db(db_path)) as conn:
            seed_model(
                conn,
                model_id="primary",
                model_name="model-alpha",
                provider="google",
                base_url=base_url,
                api_key_env="TEST_API_KEY",
                config={"reasoning_effort": "high"},
            )
            conn.execute(
                "INSERT INTO agents (id, kind, model_id, instruction)"
                " VALUES ('assistant', 'llm', 'primary', 'Compute carefully.')"
            )
            registry.sync_to_db(conn, agent_id="assistant")
            conn.commit()

        # Only supply py.call; built-in http.post handler runs automatically.
        outcome = run_agent(
            db_path,
            agent_id="assistant",
            input_data={"prompt": "Add 19 and 23"},
            handlers={"py.call": registry},
            install_sigint=False,
        )

    assert len(recorded_reqs) == 2
    assert outcome.status == "done"
    assert outcome.result == "Sum is 42"
    assert outcome.usage["tokens"] == 18

    with closing(connect_db(db_path)) as conn:
        model_name = conn.execute(
            "SELECT model_name FROM run_summary WHERE run_id = ?", (outcome.run_id,)
        ).fetchone()[0]
        assert model_name == "model-alpha"


def test_io_emit_and_human_ask_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    """IoEmitHandler writes output and HumanAskHandler handles answers, EOF, and cancel."""
    emitted: list[str] = []
    emit = IoEmitHandler(output_fn=emitted.append)
    assert emit({"text": "step 1 complete"}) == {"ok": True, "value": None}
    assert emit({"value": {"count": 3}}) == {"ok": True, "value": None}
    assert emitted == ["step 1 complete", '{"count": 3}']

    prompts: list[str] = []
    ask = HumanAskHandler(input_fn=lambda p: (prompts.append(p), "yes\n")[1])
    assert ask({"prompt": "Proceed? "}) == {"ok": True, "value": "yes"}
    assert prompts == ["Proceed? "]

    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    eof_ask = HumanAskHandler()
    eof_res = eof_ask({"prompt": ""})
    assert eof_res["ok"] is False
    assert "EOF" in eof_res["error"]

    # Pipe-backed stdin must abort quickly when cancel_event fires.
    r_fd, w_fd = os.pipe()
    try:
        pipe_reader = os.fdopen(r_fd, "r", encoding="utf-8")
        monkeypatch.setattr("sys.stdin", pipe_reader)
        cancel_ev = threading.Event()
        cancelling_ask = HumanAskHandler(output_fn=lambda _p: None, cancel_event=cancel_ev)
        threading.Timer(0.05, cancel_ev.set).start()
        t0 = time.perf_counter()
        res = cancelling_ask({"prompt": "Wait: "})
        elapsed = time.perf_counter() - t0
        assert res == {"ok": False, "error": "cancelled"}
        assert elapsed < 0.35
    finally:
        os.close(w_fd)


def test_batch_executor_parallelism_timeout_and_model_concurrency(tmp_path: Path) -> None:
    """Batch executor runs effects in parallel, enforces timeouts, and limits model concurrency."""
    db_path = tmp_path / "batch.db"
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT INTO agents (id, kind) VALUES ('a', 'llm')")
        run_id = int(
            conn.execute("INSERT INTO runs (agent_id) VALUES ('a') RETURNING id").fetchone()[0]
        )
        conn.commit()

        in_flight = 0
        max_seen = 0
        lock = threading.Lock()

        def timed_tool(args: dict[str, Any]) -> dict[str, Any]:
            time.sleep(float(args["sleep"]))
            return {"ok": True, "value": args["n"]}

        def capped_llm(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight, max_seen
            with lock:
                in_flight += 1
                max_seen = max(max_seen, in_flight)
            try:
                time.sleep(0.04)
                return {"ok": True, "value": {"content": str(args["n"])}}
            finally:
                with lock:
                    in_flight -= 1

        with BatchExecutor(default_timeout_s=1.0) as executor:
            dispatcher = SysDispatcher(
                {"py.call": timed_tool, "http.post": capped_llm},
                writer=conn,
                run_id=run_id,
                executor=executor,
            )

            # 3 parallel 0.08s calls + 1 timing-out 0.3s call (timeout_s=0.05) should finish fast.
            t0 = time.perf_counter()
            out = dispatcher(
                [
                    {"id": "e1", "op": "py.call", "args": {"n": 1, "sleep": 0.08}},
                    {"id": "e2", "op": "py.call", "args": {"n": 2, "sleep": 0.08}},
                    {"id": "e3", "op": "py.call", "args": {"n": 3, "sleep": 0.08}},
                    {
                        "id": "e4",
                        "op": "py.call",
                        "timeout_s": 0.05,
                        "args": {"n": 4, "sleep": 0.30},
                    },
                ]
            )
            elapsed = time.perf_counter() - t0

            assert elapsed < 0.22
            assert [out[f"e{i}"]["value"] for i in (1, 2, 3)] == [1, 2, 3]
            assert out["e4"]["ok"] is False
            assert out["e4"]["error"] == "timeout"

            # 5 http.post calls sharing max_concurrency=2 must cap concurrent executions at 2.
            http_out = dispatcher(
                [
                    {
                        "id": f"e{20 + i}",
                        "op": "http.post",
                        "args": {"concurrency_key": "model:gem", "max_concurrency": 2, "n": i},
                    }
                    for i in range(5)
                ]
            )
            assert max_seen == 2
            assert all(http_out[f"e{20 + i}"]["ok"] is True for i in range(5))


def test_sigint_aborts_run_agent_cleanly_and_truncates_wal(tmp_path: Path) -> None:
    """Real SIGINT cancels an active blocking batch, marks run cancelled, and truncates WAL."""

    @tool
    def slow_tool() -> str:
        time.sleep(5.0)
        return "too late"

    registry = make_py_call_handler([slow_tool])
    db_path = tmp_path / "sigint.db"
    with closing(open_db(db_path)) as conn:
        seed_model(conn, "demo")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction)"
            " VALUES ('assistant', 'llm', 'demo', 'Test cancel.')"
        )
        registry.sync_to_db(conn, agent_id="assistant")
        conn.commit()

    entered_slow = threading.Event()

    def slow_py_call(args: dict[str, Any]) -> dict[str, Any]:
        entered_slow.set()
        return registry(args)

    def fake_llm(_args: dict[str, Any]) -> dict[str, Any]:
        return llm_http_ok(
            None,
            tool_calls=[
                {
                    "id": "call_slow",
                    "type": "function",
                    "function": {"name": "slow_tool", "arguments": "{}"},
                }
            ],
        )

    def trigger_sigint() -> None:
        if entered_slow.wait(timeout=3.0):
            time.sleep(0.05)
            os.kill(os.getpid(), signal.SIGINT)

    sig_thread = threading.Thread(target=trigger_sigint, daemon=True)
    sig_thread.start()

    t0 = time.perf_counter()
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        run_agent(
            db_path,
            agent_id="assistant",
            input_data={"prompt": "wait"},
            handlers={"http.post": fake_llm, "py.call": slow_py_call},
        )
    abort_ms = (time.perf_counter() - t0) * 1000.0
    sig_thread.join(timeout=1.0)

    # Whole run including Turn 1 + cancel must wrap up well under 500ms (not wait 5s).
    assert abort_ms < 500.0

    wal_path = Path(f"{db_path}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    with closing(connect_db(db_path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        run_row = conn.execute("SELECT status, result FROM runs").fetchone()
        assert run_row["status"] == "cancelled"
        assert json.loads(run_row["result"]) == {"error": "cancelled"}
        # Turn 1 http.post completed and persisted; cancelled slow_tool was not journaled.
        effects = conn.execute("SELECT op FROM effects").fetchall()
        assert [r["op"] for r in effects] == ["http.post"]


@pytest.mark.parametrize("bad_timeout", [0, -5, True, "bad"])
def test_model_timeout_validation_and_non_positive_fallback(bad_timeout: Any) -> None:
    """definition_errors rejects invalid model timeout_s; executor ignores <= 0 timeouts."""
    with closing(open_db()) as conn:
        seed_model(conn, model_id="bad_m", config={"timeout_s": bad_timeout})
        conn.execute("INSERT INTO agents (id, kind, model_id) VALUES ('a', 'llm', 'bad_m')")
        errs = conn.execute(
            "SELECT kind, entity_id FROM definition_errors WHERE kind = 'model_invalid_config'"
        ).fetchall()
        assert [(r["kind"], r["entity_id"]) for r in errs] == [("model_invalid_config", "bad_m")]
        scoped = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = 'a'"
        ).fetchall()
        assert ("model_invalid_config", "bad_m") in {(r["kind"], r["entity_id"]) for r in scoped}

    def slow_handler(_args: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.25)
        return {"ok": True, "value": "should_timeout"}

    with BatchExecutor(default_timeout_s=0.05) as executor:
        res = executor.execute_batch(
            [("e1", "slow", "{}", {}, 0.0)],
            {"slow": slow_handler},
            lambda _i, _o, _a, c: c,
        )
    assert res["e1"]["ok"] is False and res["e1"]["error"] == "timeout"

    seen_timeouts: list[float] = []

    def ok_transport(_u: str, _h: dict[str, str], _b: bytes, t: float) -> Any:
        seen_timeouts.append(t)
        return (
            200,
            {"Content-Type": "application/json"},
            b'{"choices":[{"message":{"content":"ok"}}]}',
        )

    http = HttpPostHandler(timeout_s=1.5, transport=ok_transport)
    out = http({"url": "http://example.invalid/v1/chat/completions", "timeout_s": bad_timeout})
    assert out["ok"] is True
    assert 0.5 < seen_timeouts[0] <= 1.5


def test_batch_executor_streams_persistence_before_slow_sibling_finishes() -> None:
    """Fast effects invoke on_complete serially while slower siblings are still running."""
    slow_gate = threading.Event()
    persisted: list[str] = []

    def handler(args: dict[str, Any]) -> dict[str, Any]:
        if args["slow"]:
            slow_gate.wait(timeout=2.0)
        return {"ok": True, "value": args["id"]}

    def on_complete(
        eff_id: str, _op: str, _canonical: str, completion: dict[str, Any]
    ) -> dict[str, Any]:
        persisted.append(eff_id)
        if eff_id == "e_fast":
            slow_gate.set()
        return completion

    with BatchExecutor(default_timeout_s=2.0) as executor:
        out = executor.execute_batch(
            [
                (
                    "e_slow",
                    "op",
                    '{"id":"slow","slow":true}',
                    {"id": "slow", "slow": True},
                    None,
                ),
                (
                    "e_fast",
                    "op",
                    '{"id":"fast","slow":false}',
                    {"id": "fast", "slow": False},
                    None,
                ),
            ],
            {"op": handler},
            on_complete,
        )

    assert persisted == ["e_fast", "e_slow"]
    assert out["e_fast"]["ok"] is True and out["e_slow"]["ok"] is True


def test_batch_executor_cancels_semaphore_waiters_and_rejects_after_close() -> None:
    """Cancelling aborts semaphore waiters without invoking them; closed executor cancels all."""
    started = threading.Event()
    release_first = threading.Event()
    invoked: list[int] = []
    persisted: list[str] = []
    lock = threading.Lock()

    def gated_llm(args: dict[str, Any]) -> dict[str, Any]:
        idx = int(args["i"])
        with lock:
            invoked.append(idx)
        started.set()
        release_first.wait(timeout=2.0)
        return {"ok": True, "value": idx}

    model_cfg = {"concurrency_key": "pool:capped", "max_concurrency": 1}
    executor = BatchExecutor(default_timeout_s=5.0)
    try:
        def trigger_cancel() -> None:
            if started.wait(timeout=2.0):
                time.sleep(0.02)
                executor.cancel()

        cancel_thread = threading.Thread(target=trigger_cancel, daemon=True)
        cancel_thread.start()
        t0 = time.perf_counter()
        out = executor.execute_batch(
            [
                (f"e{i}", "http.post", "{}", {**model_cfg, "i": i}, None)
                for i in range(3)
            ],
            {"http.post": gated_llm},
            lambda eid, _op, _ca, comp: (persisted.append(eid), comp)[1],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cancel_thread.join(timeout=1.0)
    finally:
        release_first.set()
        executor.close()

    assert elapsed_ms < 250.0
    assert len(invoked) == 1
    assert persisted == []
    assert all(
        out[f"e{i}"]["ok"] is False and out[f"e{i}"]["error"] == "cancelled" for i in range(3)
    )

    after_close = executor.execute_batch(
        [("e9", "http.post", "{}", {**model_cfg, "i": 9}, None)],
        {"http.post": gated_llm},
        lambda eid, _op, _ca, comp: (persisted.append(eid), comp)[1],
    )
    assert after_close["e9"] == {"ok": False, "error": "cancelled", "meta": {"ms": 0}}
    assert persisted == []
