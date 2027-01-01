"""Tests for models, Gemini/OpenAI llm.chat, I/O handlers, async batching, and SIGINT."""

import io
import json
import os
import signal
import sqlite3
import threading
import time
from collections.abc import Generator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import (
    GEMINI_FLASH_MODEL,
    GEMINI_HYDROGEN_MODEL,
    GEMINI_OPENAI_BASE_URL,
    HumanAskHandler,
    IoEmitHandler,
    OpenAIChatHandler,
    make_py_call_handler,
    register_google_model,
    register_model,
    tool,
)
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel
from agent_sql.host.sys import BatchExecutor, SysDispatcher


@contextmanager
def _local_openai_server(
    handler_fn: Any,
) -> Generator[tuple[str, list[tuple[dict[str, str], dict[str, Any]]]], None, None]:
    """Run an in-process ThreadingHTTPServer capturing OpenAI-compatible POST requests."""
    requests_log: list[tuple[dict[str, str], dict[str, Any]]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            headers = {k.lower(): v for k, v in self.headers.items()}
            with lock:
                requests_log.append((headers, payload))
            status, resp_headers, body = handler_fn(self.path, headers, payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for k, v in resp_headers.items():
                self.send_header(k, v)
            encoded = json.dumps(body).encode("utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1beta/openai", requests_log
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_models_schema_and_google_registration_enforces_no_secrets() -> None:
    """register_google_model stores env var names and schema rejects raw keys or bad URLs."""
    with closing(open_db()) as conn:
        register_google_model(
            conn,
            model_id="fast",
            model_name=GEMINI_HYDROGEN_MODEL,
            config={"reasoning_effort": "high"},
            set_default=True,
        )
        register_google_model(
            conn,
            model_id="flash38",
            model_name=GEMINI_FLASH_MODEL,
        )
        row = conn.execute("SELECT * FROM models WHERE id = 'fast'").fetchone()
        assert row["provider"] == "google"
        assert row["model_name"] == "gemini-4-hydrogen"
        assert row["base_url"] == GEMINI_OPENAI_BASE_URL
        assert row["api_key_env"] == "GEMINI_API_KEY"
        assert conn.execute(
            "SELECT value FROM settings WHERE key = 'default_model'"
        ).fetchone()[0] == "fast"

        # Local models without auth allow api_key_env=None.
        register_model(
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
                " VALUES ('bad1', 'm', 'https://example.com', 'AIzaSyFakeKey')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO models (id, model_name, base_url, api_key_env)"
                " VALUES ('bad2', 'm', 'ftp://example.com', 'GEMINI_API_KEY')"
            )


def test_kernel_resolves_default_model_keeps_coroutine_and_preserves_thought_signature() -> None:
    """Kernel resolves default_model, keeps CO-ROUTINE plan, and echoes Gemini extra_content."""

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
                effects[0]["id"]: {
                    "ok": True,
                    "value": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_gem_1",
                                "type": "function",
                                "extra_content": {"google": {"thought_signature": "sig_abc_123"}},
                                "function": {"name": "ping", "arguments": '{"x":"hi"}'},
                            }
                        ],
                    },
                }
            }
        return {effects[0]["id"]: {"ok": True, "value": {"content": "signed ok"}}}

    with closing(open_db()) as conn:
        register_google_model(
            conn,
            model_id="gemini",
            model_name=GEMINI_HYDROGEN_MODEL,
            config={"timeout_s": 12, "max_concurrency": 4},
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
    assert seen_llm_args[0]["model"]["model"] == GEMINI_HYDROGEN_MODEL
    assert seen_llm_args[0]["model"]["api_key_env"] == "GEMINI_API_KEY"
    # Effect tick emitted per-model timeout_s from models.config.
    assert ticks[3].phase == "effect"
    assert ticks[3].pending[0]["timeout_s"] == 12

    # Turn 2 assistant message in history must still contain extra_content.google.thought_signature.
    turn2_assistant_msg = seen_llm_args[1]["messages"][2]
    assert turn2_assistant_msg["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig_abc_123"}
    }


def test_live_http_gemini_react_tool_loop_with_default_handler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_agent drives a real 2-turn HTTP ReAct loop via the built-in OpenAIChatHandler."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-not-in-db")

    @tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    registry = make_py_call_handler([add])

    def api_responder(
        path: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        assert path == "/v1beta/openai/chat/completions"
        assert headers["authorization"] == "Bearer test-secret-not-in-db"
        assert headers["user-agent"] == "agent.sql/0.0.1"
        assert payload["model"] == GEMINI_HYDROGEN_MODEL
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

    with _local_openai_server(api_responder) as (base_url, recorded_reqs):
        db_path = tmp_path / "live_http.db"
        with closing(open_db(db_path)) as conn:
            register_model(
                conn,
                model_id="gemini",
                model_name=GEMINI_HYDROGEN_MODEL,
                provider="google",
                base_url=base_url,
                api_key_env="GEMINI_API_KEY",
                config={"reasoning_effort": "high"},
            )
            conn.execute(
                "INSERT INTO agents (id, kind, model_id, instruction)"
                " VALUES ('assistant', 'llm', 'gemini', 'Compute carefully.')"
            )
            registry.sync_to_db(conn, agent_id="assistant")
            conn.commit()

        # Only supply py.call; built-in llm.chat handler runs automatically.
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
        assert model_name == GEMINI_HYDROGEN_MODEL


def test_openai_handler_retries_429_503_and_rejects_400_or_missing_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAIChatHandler retries 429/503 inside the handler and fails fast on 400 or missing env."""
    monkeypatch.delenv("MISSING_KEY_ENV", raising=False)
    handler = OpenAIChatHandler(max_retries=2, base_delay_s=0.01)

    missing = handler(
        {
            "model": {
                "model": GEMINI_FLASH_MODEL,
                "base_url": GEMINI_OPENAI_BASE_URL,
                "api_key_env": "MISSING_KEY_ENV",
            },
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert missing["ok"] is False
    assert "MISSING_KEY_ENV" in missing["error"]

    attempts = 0

    def flaky_transport(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 429, {"Retry-After": "0.01"}, b'{"error":{"message":"slow down"}}'
        if attempts == 2:
            return 503, {}, b'{"error":{"message":"unavailable"}}'
        return 200, {}, json.dumps(
            {"choices": [{"message": {"content": "recovered"}}]}
        ).encode("utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "ok")
    retried = OpenAIChatHandler(max_retries=2, base_delay_s=0.01, transport=flaky_transport)(
        {
            "model": {
                "model": GEMINI_FLASH_MODEL,
                "base_url": GEMINI_OPENAI_BASE_URL,
                "api_key_env": "GEMINI_API_KEY",
            },
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert attempts == 3
    assert retried == {"ok": True, "value": {"content": "recovered"}}

    bad_req_calls = 0

    def bad_transport(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal bad_req_calls
        bad_req_calls += 1
        return 400, {}, b'{"error":{"message":"invalid argument"}}'

    bad_res = OpenAIChatHandler(max_retries=2, base_delay_s=0.01, transport=bad_transport)(
        {
            "model": {
                "model": GEMINI_FLASH_MODEL,
                "base_url": GEMINI_OPENAI_BASE_URL,
                "api_key_env": "GEMINI_API_KEY",
            },
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert bad_req_calls == 1
    assert bad_res == {"ok": False, "error": "HTTP 400: invalid argument"}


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
                {"py.call": timed_tool, "llm.chat": capped_llm},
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

            # 5 llm.chat calls sharing max_concurrency=2 must cap concurrent executions at 2.
            model_cfg = {"id": "gem", "config": {"max_concurrency": 2}}
            llm_out = dispatcher(
                [
                    {
                        "id": f"e{10 + i}",
                        "op": "llm.chat",
                        "args": {"model": model_cfg, "n": i},
                    }
                    for i in range(5)
                ]
            )
            assert max_seen == 2
            assert all(llm_out[f"e{10 + i}"]["ok"] is True for i in range(5))

            # Generic (concurrency_key, max_concurrency) caps work for any op (e.g. http.post).
            max_seen = 0
            http_out = dispatcher(
                [
                    {
                        "id": f"e{20 + i}",
                        "op": "llm.chat",
                        "args": {"concurrency_key": "pool:demo", "max_concurrency": 2, "n": i},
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
        return {
            "ok": True,
            "value": {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_slow",
                        "type": "function",
                        "function": {"name": "slow_tool", "arguments": "{}"},
                    }
                ],
            },
        }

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
            handlers={"llm.chat": fake_llm, "py.call": slow_py_call},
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
        # Turn 1 llm.chat completed and persisted; cancelled slow_tool was not journaled.
        effects = conn.execute("SELECT op FROM effects").fetchall()
        assert [r["op"] for r in effects] == ["llm.chat"]


def test_llm_retry_respects_shared_deadline_and_batch_timeout() -> None:
    """OpenAIChatHandler stops retrying once total deadline or batch timeout elapses."""
    attempts: list[float] = []

    def slow_503(_url: str, _hdrs: dict[str, str], _body: bytes, timeout_s: float) -> Any:
        attempts.append(timeout_s)
        time.sleep(0.18)
        return 503, {}, b'{"error":"busy"}'

    handler = OpenAIChatHandler(
        timeout_s=0.12, max_retries=2, base_delay_s=0.02, transport=slow_503
    )
    args = {
        "messages": [{"role": "user", "content": "hi"}],
        "model": {
            "id": "m",
            "model": "test-model",
            "base_url": "http://example.invalid/v1",
            "config": {"transport_retries": 2},
        },
    }
    standalone = handler(args)
    assert standalone == {"ok": False, "error": "timeout"}
    assert len(attempts) == 1

    attempts.clear()
    with BatchExecutor(default_timeout_s=0.12) as executor:
        res = executor.execute_batch(
            [("e1", "llm.chat", "{}", args, 0.12)],
            {"llm.chat": handler},
            lambda _i, _o, _a, c: c,
        )
    # Give orphaned thread time to finish attempt 1; it must never start attempt 2.
    time.sleep(0.12)
    assert res["e1"]["ok"] is False and res["e1"]["error"] == "timeout"
    assert len(attempts) == 1


@pytest.mark.parametrize("bad_timeout", [0, -5, True, "bad"])
def test_model_timeout_validation_and_non_positive_fallback(bad_timeout: Any) -> None:
    """definition_errors rejects invalid model timeout_s; executor ignores <= 0 timeouts."""
    with closing(open_db()) as conn:
        register_google_model(
            conn,
            model_id="bad_m",
            model_name=GEMINI_HYDROGEN_MODEL,
            config={"timeout_s": bad_timeout},
        )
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
        return 200, {}, b'{"choices":[{"message":{"content":"ok"}}]}'

    llm = OpenAIChatHandler(timeout_s=1.5, transport=ok_transport)
    out = llm(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "model": {
                "id": "m",
                "model": "test",
                "base_url": "http://example.invalid/v1",
                "config": {"timeout_s": bad_timeout},
            },
        }
    )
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

    model_cfg = {"id": "capped", "config": {"max_concurrency": 1}}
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
                (f"e{i}", "llm.chat", "{}", {"model": model_cfg, "i": i}, None)
                for i in range(3)
            ],
            {"llm.chat": gated_llm},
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
        [("e9", "llm.chat", "{}", {"model": model_cfg, "i": 9}, None)],
        {"llm.chat": gated_llm},
        lambda eid, _op, _ca, comp: (persisted.append(eid), comp)[1],
    )
    assert after_close["e9"] == {"ok": False, "error": "cancelled", "meta": {"ms": 0}}
    assert persisted == []
