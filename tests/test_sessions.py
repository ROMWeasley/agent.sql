"""Unit and integration tests for SQL-seeded multi-turn sessions (`session_id`)."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from helpers import llm_http_err, llm_http_ok, local_http_server, seed_model

from agent_sql.handlers import make_py_call_handler, tool
from agent_sql.host.cli import main as cli_main
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


def _add_llm(
    conn: sqlite3.Connection,
    agent_id: str = "assistant",
    *,
    instruction: str = "SYS",
    config: dict[str, Any] | None = None,
) -> None:
    seed_model(conn, "demo")
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, config)"
        " VALUES (?, 'llm', 'demo', ?, ?)",
        (agent_id, instruction, json.dumps({} if config is None else config)),
    )


def _reply(text: str) -> dict[str, Any]:
    return llm_http_ok(text)


def _capture_llm(seen: list[list[dict[str, Any]]], replies: list[str]) -> Any:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        seen.append(args["body"]["messages"])
        return _reply(replies[len(seen) - 1])

    return _handler


def _pairs(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    return [(m["role"], m["content"]) for m in msgs]


_TOOL_CALL = {
    "id": "c1",
    "type": "function",
    "extra_content": {"google": {"thought_signature": "sig-1"}},
    "function": {"name": "ping", "arguments": "{}"},
}


def _seed_session_run(
    conn: sqlite3.Connection,
    session_id: str,
    messages: list[dict[str, Any]],
    *,
    agent_id: str = "assistant",
    status: str = "done",
) -> None:
    conn.execute(
        "INSERT INTO runs (agent_id, session_id, status, messages) VALUES (?, ?, ?, ?)",
        (agent_id, session_id, status, json.dumps(messages)),
    )


@pytest.mark.parametrize(
    ("instruction", "prior_messages", "input_data", "expected"),
    [
        (
            "Topic: {topic}",
            [
                {"role": "system", "content": "OLD"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "system", "content": "STALE"},
            ],
            {"topic": "SQL", "prompt": "Ask {topic}"},
            [
                {"role": "system", "content": "Topic: SQL"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "Ask {topic}"},
            ],
        ),
        ("", [{"role": "system", "content": "OLD"}, {"role": "user", "content": "u1"}], {}, [
            {"role": "user", "content": "u1"},
        ]),
        ("SYS", [], {"prompt": ""}, [{"role": "system", "content": "SYS"}]),
        (
            "SYS",
            [
                {"role": "assistant", "content": None, "tool_calls": [_TOOL_CALL]},
                {"role": "tool", "tool_call_id": "c1", "content": "pong"},
            ],
            {"prompt": "next"},
            [
                {"role": "system", "content": "SYS"},
                {"role": "assistant", "content": None, "tool_calls": [_TOOL_CALL]},
                {"role": "tool", "tool_call_id": "c1", "content": "pong"},
                {"role": "user", "content": "next"},
            ],
        ),
    ],
)
def test_kernel_session_messages_assembly(
    instruction: str,
    prior_messages: list[dict[str, Any]],
    input_data: dict[str, Any],
    expected: list[dict[str, Any]],
) -> None:
    """Anchor strips prior system messages, renders current instruction, and preserves tools."""
    seen: list[list[dict[str, Any]]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(effects[0]["args"]["body"]["messages"])
        return {effects[0]["id"]: _reply("ok")}

    with closing(open_db()) as conn:
        _add_llm(conn, instruction=instruction)
        if prior_messages:
            _seed_session_run(conn, "s1", prior_messages)
        ticks = list(
            run_kernel(
                conn,
                agent_id="assistant",
                input_data=input_data,
                session_id="s1",
                sys_fn=fake_sys,
            )
        )

    assert ticks[-1].status == "done" and seen == [expected]


def test_kernel_non_llm_ignores_session_id_and_validates_type() -> None:
    """Non-llm root agents ignore session_id; invalid session_id values raise ValueError."""
    with closing(open_db()) as conn:
        conn.execute(
            "INSERT INTO agents (id, kind, instruction, config)"
            " VALUES ('emitter', 'call', 'hi', '{\"op\":\"io.emit\"}')"
        )
        _seed_session_run(conn, "s1", [{"role": "user", "content": "ignored"}], agent_id="emitter")
        ticks = list(
            run_kernel(
                conn,
                agent_id="emitter",
                session_id="s1",
                sys_fn=lambda effs: {effs[0]["id"]: {"ok": True, "value": "emitted"}},
            )
        )
        assert ticks[-1].status == "done" and "messages" not in ticks[-1].contexts["t1"]
        for bad in ("", 123, ["s"]):
            with pytest.raises(ValueError, match="session_id"):
                run_kernel(conn, agent_id="emitter", session_id=bad, sys_fn=lambda _e: {})  # type: ignore[arg-type]


def test_session_query_plan_stays_streaming_and_jsonb() -> None:
    """EXPLAIN QUERY PLAN preserves CO-ROUTINE and contexts stays JSONB blob with session_id."""
    base_sql = load_kernel_sql()
    outer = (
        "SELECT tick, seq, status, phase, active_task, tasks,"
        " json(contexts) AS contexts, pending, completions, usage\nFROM world;"
    )
    probe = base_sql.replace(outer, "SELECT typeof(contexts) AS ctx_type, status FROM world;")
    params = {
        "agent_id": "assistant",
        "input": '{"prompt":"u2"}',
        "session_id": "s1",
    }

    with closing(open_db()) as conn:
        _add_llm(conn)
        _seed_session_run(
            conn,
            "s1",
            [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}],
        )
        conn.create_function(
            "sys", 1, lambda p: json.dumps({e["id"]: _reply("a2") for e in json.loads(p)})
        )
        plan = conn.execute("\n".join(("EXPLAIN QUERY PLAN", base_sql)), params).fetchall()
        top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
        assert "CO-ROUTINE" in top_level
        assert "USE TEMP B-TREE" not in top_level and "MATERIALIZE" not in top_level
        rows = conn.execute(probe, params).fetchall()
        assert all(r["ctx_type"] == "blob" for r in rows) and rows[-1]["status"] == "done"


@pytest.mark.parametrize("trace_level", ["steps", "off"])
def test_multiturn_session_persists_across_runs_and_trace_levels(
    tmp_path: Path, trace_level: str
) -> None:
    """Three runs under one session_id accumulate messages even when trace_level='off'."""
    db_path = tmp_path / f"sess_{trace_level}.db"
    with closing(open_db(db_path)) as conn:
        _add_llm(conn)
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('trace_level', ?)",
            (trace_level,),
        )
        conn.commit()

    seen: list[list[dict[str, Any]]] = []
    handler = _capture_llm(seen, ["a1", "a2", "a3"])
    for prompt in ("u1", "u2", "u3"):
        res = run_agent(
            db_path, agent_id="assistant", input_data={"prompt": prompt},
            session_id="chat-1", handlers={"http.post": handler}, install_sigint=False,
        )
        assert res.status == "done"

    assert _pairs(seen[-1]) == [
        ("system", "SYS"), ("user", "u1"), ("assistant", "a1"),
        ("user", "u2"), ("assistant", "a2"), ("user", "u3"),
    ]
    with closing(connect_db(db_path)) as conn:
        last = conn.execute("SELECT messages FROM runs ORDER BY id DESC").fetchone()
        assert _pairs(json.loads(last["messages"])) == [
            ("system", "SYS"), ("user", "u1"), ("assistant", "a1"),
            ("user", "u2"), ("assistant", "a2"), ("user", "u3"), ("assistant", "a3"),
        ]
        trace_count = conn.execute("SELECT COUNT(*) FROM trace").fetchone()[0]
        assert (trace_count == 0) is (trace_level == "off")


def test_multiturn_session_preserves_tool_turns(tmp_path: Path) -> None:
    """Turn 1 ReAct tool_calls and tool results carry cleanly into Turn 2."""

    @tool
    def double(n: int) -> int:
        return n * 2

    registry = make_py_call_handler([double])
    db_path = tmp_path / "sess_tools.db"
    with closing(open_db(db_path)) as conn:
        _add_llm(conn)
        registry.sync_to_db(conn, agent_id="assistant")
        conn.commit()

    seen: list[list[dict[str, Any]]] = []
    step = 0

    def fake_llm(args: dict[str, Any]) -> dict[str, Any]:
        nonlocal step
        seen.append(args["body"]["messages"])
        step += 1
        if step == 1:
            tc = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "double", "arguments": '{"n":7}'},
            }
            return llm_http_ok(None, tool_calls=[tc])
        return _reply("14" if step == 2 else "still 14")

    handlers = {"http.post": fake_llm, "py.call": registry}
    for prompt in ("double 7", "what was that?"):
        run_agent(
            db_path, agent_id="assistant", input_data={"prompt": prompt},
            session_id="t-sess", handlers=handlers, install_sigint=False,
        )

    assert [m["role"] for m in seen[-1]] == [
        "system", "user", "assistant", "tool", "assistant", "user"
    ]
    assert seen[-1][2]["tool_calls"][0]["function"]["name"] == "double"
    assert seen[-1][3]["content"] == "14"


@pytest.mark.parametrize(
    ("second_agent", "second_session"),
    [("assistant", "other-sess"), ("other_bot", "s1"), ("assistant", None)],
)
def test_session_scoping_and_isolation(
    tmp_path: Path, second_agent: str, second_session: str | None
) -> None:
    """Sessions are scoped to (session_id, agent_id) and None never inherits history."""
    db_path = tmp_path / "iso.db"
    with closing(open_db(db_path)) as conn:
        _add_llm(conn, "assistant")
        _add_llm(conn, "other_bot")
        conn.execute("INSERT INTO agents (id, kind) VALUES ('seq', 'sequential')")
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('leaf', 'call', '{\"op\":\"io.emit\"}')"
        )
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id) VALUES ('seq', 0, 'leaf')"
        )
        conn.commit()

    seen: list[list[dict[str, Any]]] = []
    handler = _capture_llm(seen, ["a1", "a2"])
    run_agent(
        db_path, agent_id="assistant", input_data={"prompt": "u1"},
        session_id="s1", handlers={"http.post": handler}, install_sigint=False,
    )
    run_agent(
        db_path, agent_id=second_agent, input_data={"prompt": "u2"},
        session_id=second_session, handlers={"http.post": handler}, install_sigint=False,
    )
    assert _pairs(seen[-1]) == [("system", "SYS"), ("user", "u2")]

    seq_res = run_agent(
        db_path, agent_id="seq", session_id="s1",
        handlers={"io.emit": lambda _a: {"ok": True, "value": "ok"}}, install_sigint=False,
    )
    assert seq_res.status == "done"
    with closing(connect_db(db_path)) as conn:
        msg_val = conn.execute(
            "SELECT messages FROM runs WHERE id = ?", (seq_res.run_id,)
        ).fetchone()[0]
        assert msg_val is None


def test_session_skips_failed_and_limit_runs_and_rejects_empty_id(tmp_path: Path) -> None:
    """Failed and limit runs do not poison the session; empty session_id fails before insert."""
    db_path = tmp_path / "recover.db"
    with closing(open_db(db_path)) as conn:
        _add_llm(conn)
        conn.commit()

    with pytest.raises(ValueError, match="non-empty"):
        run_agent(
            db_path, agent_id="assistant", input_data={"prompt": "bad"},
            session_id="", handlers={"http.post": lambda _a: _reply("no")}, install_sigint=False,
        )
    with closing(connect_db(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0

    r1 = run_agent(
        db_path, agent_id="assistant", input_data={"prompt": "u1"},
        session_id="s1", handlers={"http.post": lambda _a: _reply("a1")}, install_sigint=False,
    )
    r2 = run_agent(
        db_path, agent_id="assistant", input_data={"prompt": "fail"}, session_id="s1",
        handlers={"http.post": lambda _a: llm_http_err("boom")}, install_sigint=False,
    )
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('max_ticks', '2')")
        conn.commit()
    r3 = run_agent(
        db_path, agent_id="assistant", input_data={"prompt": "limit"},
        session_id="s1", handlers={"http.post": lambda _a: _reply("never")}, install_sigint=False,
    )
    with closing(open_db(db_path)) as conn:
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('max_ticks', '500')")
        conn.commit()

    seen: list[list[dict[str, Any]]] = []
    r4 = run_agent(
        db_path, agent_id="assistant", input_data={"prompt": "u4"},
        session_id="s1", handlers={"http.post": _capture_llm(seen, ["a4"])}, install_sigint=False,
    )
    assert (r1.status, r2.status, r3.status, r4.status) == ("done", "failed", "limit", "done")
    assert _pairs(seen[0]) == [
        ("system", "SYS"), ("user", "u1"), ("assistant", "a1"), ("user", "u4")
    ]


def test_session_composes_with_max_turns(tmp_path: Path) -> None:
    """max_turns bounds persisted runs.messages across multi-turn sessions."""
    db_path = tmp_path / "window_session.db"
    with closing(open_db(db_path)) as conn:
        _add_llm(conn, config={"max_turns": 2})
        conn.commit()

    seen: list[list[dict[str, Any]]] = []
    handler = _capture_llm(seen, ["a1", "a2", "a3", "a4"])
    run_ids: list[int] = []
    for idx in range(1, 5):
        res = run_agent(
            db_path, agent_id="assistant", input_data={"prompt": f"u{idx}"},
            session_id="w1", handlers={"http.post": handler},
            install_sigint=False,
        )
        run_ids.append(res.run_id)

    assert _pairs(seen[-1]) == [
        ("system", "SYS"), ("user", "u3"), ("assistant", "a3"), ("user", "u4")
    ]
    with closing(connect_db(db_path)) as conn:
        last_msgs = json.loads(
            conn.execute("SELECT messages FROM runs WHERE id = ?", (run_ids[-1],)).fetchone()[0]
        )
    assert _pairs(last_msgs) == [
        ("system", "SYS"), ("user", "u3"), ("assistant", "a3"), ("user", "u4"), ("assistant", "a4")
    ]


def test_cli_multiturn_session_and_sql_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --session persists turns, queries run_summary, and displays session in `trace`."""
    monkeypatch.setenv("TEST_API_KEY", "cli-session-placeholder")
    db_path = tmp_path / "cli_sess.db"
    seen_payloads: list[list[dict[str, Any]]] = []

    def api_responder(
        _path: str, _headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        seen_payloads.append(payload["messages"])
        reply = f"reply-{len(seen_payloads)}"
        return 200, {}, {"choices": [{"message": {"role": "assistant", "content": reply}}]}

    with local_http_server(api_responder) as (base_url, _log):
        with closing(open_db(db_path)) as conn:
            seed_model(
                conn,
                model_id="primary",
                model_name="test-model",
                base_url=base_url,
                api_key_env="TEST_API_KEY",
            )
            conn.execute(
                "INSERT INTO agents (id, kind, model_id, instruction)"
                " VALUES ('assistant', 'llm', 'primary', 'SYS')"
            )
            conn.commit()

        assert (
            cli_main(["--db", str(db_path), "run", "assistant", "turn 1", "--session", "chat-1"])
            == 0
        )
        assert (
            cli_main(["--db", str(db_path), "run", "assistant", "turn 2", "--session", "chat-1"])
            == 0
        )
        assert (
            cli_main(["--db", str(db_path), "run", "assistant", "solo", "--session", "other"]) == 0
        )
        assert cli_main(["--db", str(db_path), "run", "assistant", "hi", "--session", ""]) == 1
        capsys.readouterr()

    assert _pairs(seen_payloads[1]) == [
        ("system", "SYS"), ("user", "turn 1"), ("assistant", "reply-1"), ("user", "turn 2")
    ]
    assert _pairs(seen_payloads[2]) == [("system", "SYS"), ("user", "solo")]

    assert (
        cli_main(
            [
                "--db",
                str(db_path),
                "sql",
                "SELECT run_id, session_id FROM run_summary"
                " WHERE session_id = 'chat-1' ORDER BY run_id DESC",
                "--no-color",
            ]
        )
        == 0
    )
    runs_out = capsys.readouterr().out
    assert "session_id" in runs_out and "chat-1" in runs_out and "other" not in runs_out

    assert cli_main(["--db", str(db_path), "trace", "2", "--no-color"]) == 0
    trace_out = capsys.readouterr().out
    assert "session=chat-1" in trace_out
