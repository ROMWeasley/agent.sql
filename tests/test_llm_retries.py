"""Tests for pure-SQL logical llm.chat retries and max_retries validation."""

import json
import sqlite3
import threading
from collections.abc import Generator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import (
    GEMINI_HYDROGEN_MODEL,
    make_py_call_handler,
    register_google_model,
    register_model,
    tool,
)
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


def _add_llm(
    conn: sqlite3.Connection,
    agent_id: str = "assistant",
    *,
    config: dict[str, Any] | None = None,
    model_id: str = "demo",
    instruction: str = "Be brief.",
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, config) VALUES (?, 'llm', ?, ?, ?)",
        (agent_id, model_id, instruction, json.dumps({} if config is None else config)),
    )


def _set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))


def _run(
    conn: sqlite3.Connection, agent_id: str, sys_fn: Any, prompt: str = "hi"
) -> list[Any]:
    return list(run_kernel(conn, agent_id=agent_id, input_data={"prompt": prompt}, sys_fn=sys_fn))


def _error_pairs(
    conn: sqlite3.Connection, root: str | None = None
) -> set[tuple[str, str]]:
    if root is None:
        rows = conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
    else:
        rows = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = ?",
            (root,),
        ).fetchall()
    return {(r["kind"], r["entity_id"]) for r in rows}


def test_llm_retry_recovers_with_fresh_effect_ids_and_clears_counter() -> None:
    """Two transient failures recover on attempt 3 with monotonic e<seq> and identical messages."""
    seen: list[dict[str, Any]] = []
    responses = [
        {"ok": False, "error": "transient 1"},
        {"ok": False, "error": "transient 2"},
        {"ok": True, "value": {"content": "recovered", "usage": {"total_tokens": 9}}},
    ]

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(effects[0])
        return {effects[0]["id"]: responses[len(seen) - 1]}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 2})
        ticks = _run(conn, "assistant", fake_sys)

    assert [e["id"] for e in seen] == ["e2", "e3", "e4"]
    assert seen[0]["args"]["messages"] == seen[1]["args"]["messages"] == seen[2]["args"]["messages"]
    assert [
        t.tasks["t1"].get("retries")
        for t in ticks
        if t.phase == "sched" and t.tasks["t1"]["status"] == "ready"
    ] == [None, 1, 2]
    last = ticks[-1]
    assert last.status == "done" and last.tasks["t1"]["result"] == "recovered"
    assert "retries" not in last.tasks["t1"] and last.completions == {}
    assert last.usage["tokens"] == 9


def test_llm_retry_exhaustion_fails_with_last_error() -> None:
    """Exceeding max_retries settles the task as failed and retains the final retry count."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": False, "error": f"err {calls}"}}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 2})
        ticks = _run(conn, "assistant", fake_sys)

    last = ticks[-1]
    assert calls == 3 and last.status == "failed"
    assert last.tasks["t1"]["result"] == {"error": "err 3"}
    assert last.tasks["t1"]["retries"] == 2 and last.completions == {}


@pytest.mark.parametrize(
    ("agent_cfg", "setting_val", "expected_calls", "expected_status"),
    [
        (None, None, 1, "failed"),
        (None, "2", 3, "done"),
        ({"max_retries": 2}, "0", 3, "done"),
        ({"max_retries": 0}, "2", 1, "failed"),
    ],
)
def test_llm_retry_precedence_and_defaults(
    agent_cfg: dict[str, Any] | None,
    setting_val: str | None,
    expected_calls: int,
    expected_status: str,
) -> None:
    """agents.config.max_retries overrides settings.llm_max_retries (incl. explicit 0)."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls < 3:
            return {effects[0]["id"]: {"ok": False, "error": f"fail {calls}"}}
        return {effects[0]["id"]: {"ok": True, "value": {"content": "ok"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, config=agent_cfg)
        if setting_val is not None:
            _set_setting(conn, "llm_max_retries", setting_val)
        ticks = _run(conn, "assistant", fake_sys, prompt="go")

    assert calls == expected_calls and ticks[-1].status == expected_status


def test_llm_retry_resets_per_turn_in_tool_loop() -> None:
    """Successful llm.chat turn resets retry counter before the next tool-loop turn."""

    @tool
    def inc(n: int) -> int:
        return n + 1

    registry = make_py_call_handler([inc])
    llm_calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal llm_calls
        eff = effects[0]
        if eff["op"] == "py.call":
            return {eff["id"]: registry(eff["args"])}
        llm_calls += 1
        if llm_calls in (1, 3):
            return {eff["id"]: {"ok": False, "error": f"blip {llm_calls}"}}
        if llm_calls == 2:
            tc = {
                "id": "c1",
                "type": "function",
                "function": {"name": "inc", "arguments": '{"n":41}'},
            }
            return {eff["id"]: {"ok": True, "value": {"content": None, "tool_calls": [tc]}}}
        return {eff["id"]: {"ok": True, "value": {"content": "42"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 1})
        registry.sync_to_db(conn, agent_id="assistant")
        ticks = _run(conn, "assistant", fake_sys, prompt="go")

    assert llm_calls == 4 and ticks[-1].status == "done"
    assert ticks[-1].tasks["t1"]["result"] == "42" and "retries" not in ticks[-1].tasks["t1"]


def test_llm_retry_skips_cancelled_error() -> None:
    """error='cancelled' never retries even when max_retries > 0."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": False, "error": "cancelled"}}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 3})
        ticks = _run(conn, "assistant", fake_sys, prompt="go")

    assert calls == 1 and ticks[-1].status == "failed"
    assert ticks[-1].tasks["t1"]["result"] == {"error": "cancelled"}


@pytest.mark.parametrize("bad_value", [-1, 1.5, "2", True, None])
def test_invalid_agent_max_retries_rejected_in_views_and_kernel(bad_value: Any) -> None:
    """Invalid agents.config.max_retries is flagged by views (incl. reachable) and fails cleanly."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": True, "value": {"content": "never"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, "parent")
        _add_llm(conn, "child", config={"max_retries": bad_value})
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', 'child')"
        )
        assert ("llm_invalid_config", "child") in _error_pairs(conn)
        assert ("llm_invalid_config", "child") in _error_pairs(conn, "parent")
        ticks = _run(conn, "child", fake_sys, prompt="go")

    assert calls == 0 and ticks[-1].status == "failed"
    assert "max_retries" in ticks[-1].tasks["t1"]["result"]["error"]


@pytest.mark.parametrize("bad_value", ["", "-1", "1.5", "abc"])
def test_invalid_setting_llm_max_retries_rejected_in_views(bad_value: str) -> None:
    """Invalid settings.llm_max_retries is reported by both validation views."""
    with closing(open_db()) as conn:
        _add_llm(conn)
        _set_setting(conn, "llm_max_retries", bad_value)
        assert ("invalid_setting", "llm_max_retries") in _error_pairs(conn)
        assert ("invalid_setting", "llm_max_retries") in _error_pairs(conn, "assistant")


def test_explain_query_plan_stays_streaming_with_retries() -> None:
    """EXPLAIN QUERY PLAN keeps CO-ROUTINE with no top-level temp B-tree or materialize."""
    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 2})
        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "assistant", "input": '{"prompt":"hi"}', "seed_messages": "[]"},
        ).fetchall()

    top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
    assert "CO-ROUTINE" in top_level
    assert "USE TEMP B-TREE" not in top_level
    assert "MATERIALIZE" not in top_level


@contextmanager
def _local_openai_server(handler_fn: Any) -> Generator[str, None, None]:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            status, body = handler_fn(payload)
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1beta/openai"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_run_agent_journal_views_and_preflight(tmp_path: Path) -> None:
    """run_agent persists retried effects/timeline rows and blocks invalid max_retries."""
    db_path = tmp_path / "retry_journal.db"
    with closing(open_db(db_path)) as conn:
        register_google_model(conn, model_id="gemini", model_name=GEMINI_HYDROGEN_MODEL)
        _add_llm(conn, "worker", model_id="gemini", config={"max_retries": 2})
        _add_llm(conn, "bad", model_id="gemini", config={"max_retries": -1})
        conn.commit()

    calls = 0

    def flaky_llm(_args: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls < 3:
            return {"ok": False, "error": f"err {calls}"}
        return {"ok": True, "value": {"content": "ok", "usage": {"total_tokens": 5}}}

    res = run_agent(
        db_path,
        agent_id="worker",
        input_data={"prompt": "go"},
        handlers={"llm.chat": flaky_llm},
        install_sigint=False,
    )
    assert res.status == "done" and res.result == "ok" and res.usage["tokens"] == 5

    with closing(connect_db(db_path)) as conn:
        eff_ids = [
            r["effect_id"]
            for r in conn.execute(
                "SELECT effect_id FROM effects WHERE run_id = ? ORDER BY effect_id", (res.run_id,)
            ).fetchall()
        ]
        assert eff_ids == ["e2", "e3", "e4"]
        summaries = [
            r["effect_summary"]
            for r in conn.execute(
                "SELECT effect_summary FROM trace_timeline"
                " WHERE run_id = ? AND phase = 'effect' ORDER BY tick",
                (res.run_id,),
            ).fetchall()
        ]
        assert summaries == ["e2 llm.chat -> err", "e3 llm.chat -> err", "e4 llm.chat -> ok"]
        row = conn.execute(
            "SELECT llm_calls FROM run_summary WHERE run_id = ?", (res.run_id,)
        ).fetchone()
        assert row["llm_calls"] == 3

    with pytest.raises(ValueError, match="max_retries"):
        run_agent(db_path, agent_id="bad", install_sigint=False)

    with closing(open_db(db_path)) as conn:
        _set_setting(conn, "llm_max_retries", "nope")
        conn.commit()
    with pytest.raises(ValueError, match="llm_max_retries"):
        run_agent(db_path, agent_id="worker", install_sigint=False)
    with closing(connect_db(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


@pytest.mark.parametrize(
    ("b_retries", "b_fails", "expected_status", "expected_calls"),
    [
        (1, 1, "done", {"a": 1, "b": 2}),
        (2, 0, "done", {"a": 1, "b": 1}),
    ],
)
def test_parallel_retry_recovers_without_fail_fast(
    b_retries: int, b_fails: int, expected_status: str, expected_calls: dict[str, int]
) -> None:
    """A retrying sibling recovers inside parallel without triggering fail-fast cancellation."""
    counts = {"a": 0, "b": 0}

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            tag = eff["args"]["messages"][0]["content"]
            counts[tag] += 1
            if tag == "b" and counts[tag] <= b_fails:
                out[eff["id"]] = {"ok": False, "error": "temp"}
            else:
                out[eff["id"]] = {"ok": True, "value": {"content": f"ok_{tag}"}}
        return out

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO agents (id, kind) VALUES ('par', 'parallel')")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction, output_key, config)"
            " VALUES ('a', 'llm', 'demo', 'a', 'out_a', '{}'),"
            " ('b', 'llm', 'demo', 'b', 'out_b', ?)",
            (json.dumps({"max_retries": b_retries}),),
        )
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id)"
            " VALUES ('par', 0, 'a'), ('par', 1, 'b')"
        )
        ticks = _run(conn, "par", fake_sys)

    assert ticks[-1].status == expected_status
    assert counts == expected_calls
    assert ticks[-1].tasks["t1"]["result"] == {"prompt": "hi", "out_a": "ok_a", "out_b": "ok_b"}


def test_parallel_fail_fast_cancels_retrying_sibling() -> None:
    """Permanent sibling failure cancels a retrying sibling before its retry effect runs."""
    counts = {"a": 0, "b": 0}

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            tag = eff["args"]["messages"][0]["content"]
            counts[tag] += 1
            out[eff["id"]] = {"ok": False, "error": f"{tag}_err"}
        return out

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO agents (id, kind) VALUES ('par', 'parallel')")
        conn.execute(
            "INSERT INTO agents (id, kind, model_id, instruction, output_key, config)"
            " VALUES ('a', 'llm', 'demo', 'a', 'out_a', '{\"max_retries\":0}'),"
            " ('b', 'llm', 'demo', 'b', 'out_b', '{\"max_retries\":2}')"
        )
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id)"
            " VALUES ('par', 0, 'a'), ('par', 1, 'b')"
        )
        ticks = _run(conn, "par", fake_sys)

    last = ticks[-1]
    assert last.status == "failed" and last.tasks["t1"]["result"] == {"error": "a_err"}
    assert counts == {"a": 1, "b": 1}
    b_task = next(v for v in last.tasks.values() if v["agent"] == "b")
    assert b_task["status"] == "cancelled"


@pytest.mark.parametrize(("fail_times", "expected_sub"), [(1, "sub_ok"), (2, '{"error":"boom"}')])
def test_subagent_retry_and_exhaustion(fail_times: int, expected_sub: str) -> None:
    """Dynamic sub-agent retries internally; exhausted errors return as a tool message."""
    sub_calls = 0
    parent_calls = 0
    seen_tool_content: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal sub_calls, parent_calls
        eff = effects[0]
        if eff["args"]["messages"][0]["content"] == "SUB":
            sub_calls += 1
            if sub_calls <= fail_times:
                return {eff["id"]: {"ok": False, "error": "boom"}}
            return {eff["id"]: {"ok": True, "value": {"content": "sub_ok"}}}
        parent_calls += 1
        if parent_calls == 1:
            tc = {
                "id": "call_sub",
                "type": "function",
                "function": {"name": "sub", "arguments": '{"prompt":"work"}'},
            }
            return {eff["id"]: {"ok": True, "value": {"content": None, "tool_calls": [tc]}}}
        seen_tool_content.append(eff["args"]["messages"][-1]["content"])
        return {eff["id"]: {"ok": True, "value": {"content": "parent_done"}}}

    with closing(open_db()) as conn:
        _add_llm(conn, "parent", instruction="PARENT")
        _add_llm(conn, "sub", instruction="SUB", config={"max_retries": 1})
        conn.execute("INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', 'sub')")
        ticks = _run(conn, "parent", fake_sys)

    assert ticks[-1].status == "done" and ticks[-1].tasks["t1"]["result"] == "parent_done"
    assert sub_calls == 2 and seen_tool_content == [expected_sub]


def test_llm_retry_respects_max_ticks_cap() -> None:
    """A retrying loop stops cleanly with status='limit' when max_ticks is reached."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {effects[0]["id"]: {"ok": False, "error": "always"}}

    with closing(open_db()) as conn:
        _add_llm(conn, config={"max_retries": 10})
        _set_setting(conn, "max_ticks", "8")
        ticks = _run(conn, "assistant", fake_sys)

    assert ticks[-1].status == "limit" and calls < 10


def test_live_http_sql_retry_after_transport_retries_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With transport_retries=0, HTTP 500 returns ok=false and SQL retries with a new effect_id."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    hits = 0

    def responder(_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        nonlocal hits
        hits += 1
        if hits == 1:
            return 500, {"error": {"message": "server oops"}}
        return 200, {"choices": [{"message": {"content": "http ok"}}], "usage": {"total_tokens": 4}}

    with _local_openai_server(responder) as base_url:
        db_path = tmp_path / "http_retry.db"
        with closing(open_db(db_path)) as conn:
            register_model(
                conn,
                model_id="gemini",
                model_name=GEMINI_HYDROGEN_MODEL,
                base_url=base_url,
                api_key_env="GEMINI_API_KEY",
                config={"transport_retries": 0},
            )
            _add_llm(conn, "assistant", model_id="gemini", config={"max_retries": 2})
            conn.commit()
        res = run_agent(
            db_path, agent_id="assistant", input_data={"prompt": "hi"}, install_sigint=False
        )

    assert hits == 2 and res.status == "done" and res.result == "http ok"
    with closing(connect_db(db_path)) as conn:
        effs = conn.execute(
            "SELECT effect_id FROM effects WHERE run_id = ? ORDER BY effect_id", (res.run_id,)
        ).fetchall()
        assert [r["effect_id"] for r in effs] == ["e2", "e3"]
