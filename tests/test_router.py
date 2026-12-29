"""Tests for the `router` composite agent engine and pure-SQL condition evaluation."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from agent_sql.handlers import IoEmitHandler
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


def _add_agent(
    conn: sqlite3.Connection,
    agent_id: str,
    kind: str,
    *,
    instruction: str = "",
    output_key: str | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, instruction, output_key, config) VALUES (?, ?, ?, ?, ?)",
        (agent_id, kind, instruction, output_key, json.dumps(config or {})),
    )


def _add_child(
    conn: sqlite3.Connection,
    parent_id: str,
    position: int,
    child_id: str,
    condition: Any = None,
) -> None:
    conn.execute(
        "INSERT INTO agent_children (parent_id, position, child_id, condition)"
        " VALUES (?, ?, ?, ?)",
        (parent_id, position, child_id, json.dumps(condition) if condition is not None else None),
    )


@pytest.mark.parametrize(
    ("scope", "condition", "expected"),
    [
        (
            {"review": {"verdict": "approved"}},
            {"path": "$.review.verdict", "op": "=", "value": "approved"},
            True,
        ),
        ({"n": 1}, {"path": "$.n", "op": "=", "value": 1.0}, True),
        ({"b": True}, {"path": "$.b", "op": "=", "value": 1}, False),
        ({"x": None}, {"path": "$.x", "op": "=", "value": None}, True),
        ({}, {"path": "$.x", "op": "=", "value": None}, False),
        ({}, {"path": "$.x", "op": "!=", "value": None}, True),
        ({}, {"path": "$.x", "op": "!=", "value": "approved"}, True),
        ({"b": True}, {"path": "$.b", "op": "!=", "value": 1}, True),
        ({"items": [{"score": 7}]}, {"path": "$.items[0].score", "op": ">=", "value": 7}, True),
        ({"items": [{"score": 7}]}, {"path": "$.items[0].score", "op": ">", "value": 7}, False),
        ({"items": [{"score": 7}]}, {"path": "$.items[0].score", "op": "<", "value": 8.5}, True),
        ({"items": [{"score": 7}]}, {"path": "$.items[0].score", "op": "<=", "value": 6}, False),
        ({"s": "b"}, {"path": "$.s", "op": ">", "value": "a"}, True),
        ({"s": "5"}, {"path": "$.s", "op": "<", "value": 10}, False),
        (
            {"o": {"a": 1, "b": True}},
            {"path": "$.o", "op": "=", "value": {"a": 1, "b": True}},
            True,
        ),
        ({"a": [1, None, False]}, {"path": "$.a", "op": "=", "value": [1, None, False]}, True),
        ({"x": None}, {"path": "$.x", "op": "exists"}, True),
        ({}, {"path": "$.x", "op": "exists"}, False),
        ({}, {"path": "$.x", "op": "not_exists"}, True),
        ({"x": 0}, {"path": "$.x", "op": "not_exists"}, False),
        ({"t": "go"}, {"path": "$.t", "op": "in", "value": ["stop", "go"]}, True),
        ({"t": True}, {"path": "$.t", "op": "in", "value": [1, "true"]}, False),
        ({"t": 1}, {"path": "$.t", "op": "in", "value": [1.0, 2]}, True),
        ({}, {"path": "$.t", "op": "in", "value": [None, 1]}, False),
        ({"x": None}, {"path": "$.x", "op": "in", "value": [None, 1]}, True),
    ],
)
def test_router_condition_operators_and_strict_types(
    scope: dict[str, Any], condition: dict[str, Any], expected: bool
) -> None:
    """All 9 condition operators enforce strict JSON types and missing-path semantics."""
    with closing(open_db()) as conn:
        _add_agent(conn, "r", "router")
        _add_agent(
            conn, "hit", "call", config={"op": "io.emit"}, instruction="hit", output_key="branch"
        )
        _add_child(conn, "r", 10, "hit", condition)
        ticks = list(
            run_kernel(
                conn,
                agent_id="r",
                input_data=scope,
                sys_fn=lambda e: {e[0]["id"]: {"ok": True, "value": "hit"}},
            )
        )

    last = ticks[-1]
    assert last.status == "done"
    if expected:
        assert last.tasks["t1"]["result"] == {**scope, "branch": "hit"}
    else:
        assert last.tasks["t1"]["result"] == scope


def test_router_first_match_default_and_no_match_noop() -> None:
    """Router picks lowest matching position, honors trailing default, or no-ops on no match."""
    called: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        called.append(effects[0]["args"]["text"])
        return {effects[0]["id"]: {"ok": True, "value": effects[0]["args"]["text"]}}

    with closing(open_db()) as conn:
        _add_agent(conn, "r", "router")
        _add_agent(conn, "r_empty", "router")
        _add_agent(conn, "a", "call", config={"op": "io.emit"}, instruction="a", output_key="out")
        _add_agent(conn, "b", "call", config={"op": "io.emit"}, instruction="b", output_key="out")
        _add_agent(conn, "d", "call", config={"op": "io.emit"}, instruction="d", output_key="out")
        _add_child(conn, "r", 10, "a", {"path": "$.n", "op": ">", "value": 5})
        _add_child(conn, "r", 25, "b", {"path": "$.n", "op": ">", "value": 1})
        _add_child(conn, "r", 40, "d", None)
        _add_child(conn, "r_empty", 5, "a", {"path": "$.n", "op": "=", "value": 99})

        t_first = list(run_kernel(conn, agent_id="r", input_data={"n": 10}, sys_fn=fake_sys))
        t_default = list(run_kernel(conn, agent_id="r", input_data={"n": 0}, sys_fn=fake_sys))
        t_none = list(run_kernel(conn, agent_id="r_empty", input_data={"n": 1}, sys_fn=fake_sys))

    assert called == ["a", "d"]
    assert t_first[-1].tasks["t1"]["result"] == {"n": 10, "out": "a"}
    assert t_default[-1].tasks["t1"]["result"] == {"n": 0, "out": "d"}
    assert t_none[-1].status == "done"
    assert t_none[-1].tasks["t1"]["result"] == {"n": 1}


def test_router_nested_scope_pruning_and_fail_fast() -> None:
    """Router composes inside sequential, prunes child contexts, and propagates failures."""
    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('python', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('python', 'fail_me')")
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "r", "router", output_key="routed")
        _add_agent(
            conn, "ok_child", "call", config={"op": "io.emit"}, instruction="go", output_key="x"
        )
        _add_agent(conn, "bad_child", "call", config={"tool": "fail_me"}, output_key="x")
        _add_child(conn, "pipe", 0, "r")
        _add_child(conn, "r", 0, "ok_child", {"path": "$.ok", "op": "=", "value": True})
        _add_child(conn, "r", 1, "bad_child")

        ok_ticks = list(
            run_kernel(
                conn,
                agent_id="pipe",
                input_data={"ok": True},
                sys_fn=lambda e: {e[0]["id"]: {"ok": True, "value": "done_x"}},
            )
        )
        fail_ticks = list(
            run_kernel(
                conn,
                agent_id="pipe",
                input_data={"ok": False},
                sys_fn=lambda e: {e[0]["id"]: {"ok": False, "error": "boom"}},
            )
        )

    assert ok_ticks[-1].status == "done"
    assert ok_ticks[-1].tasks["t1"]["result"] == {"ok": True, "routed": {"ok": True, "x": "done_x"}}
    assert list(ok_ticks[-1].contexts) == ["t1"]
    assert fail_ticks[-1].status == "failed"
    assert fail_ticks[-1].tasks["t1"]["result"] == {"error": "boom"}
    assert list(fail_ticks[-1].contexts) == ["t1"]


@pytest.mark.parametrize(
    "bad_cond",
    [
        [],
        None,
        {},
        {"op": "=", "value": 1},
        {"path": "$.x"},
        {"op": "="},
        {"path": "$", "op": "exists"},
        {"path": "$.", "op": "exists"},
        {"path": "$.a[0", "op": "exists"},
        {"path": '$.a"b', "op": "exists"},
        {"path": "$.a]b", "op": "exists"},
        {"path": "$.a[-1]", "op": "exists"},
        {"path": "$.x", "op": "regex", "value": ".*"},
        {"path": "$.x", "op": "="},
        {"path": "$.x", "op": "<", "value": True},
        {"path": "$.x", "op": "in", "value": "abc"},
    ],
)
def test_router_invalid_conditions_caught_in_view_and_kernel(bad_cond: Any) -> None:
    """definition_errors and bypassed run_kernel both reject invalid router conditions."""
    sys_calls: list[Any] = []
    with closing(open_db()) as conn:
        _add_agent(conn, "r", "router")
        _add_agent(conn, "leaf", "call", config={"op": "io.emit"})
        raw = "null" if bad_cond is None else json.dumps(bad_cond)
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id, condition)"
            " VALUES ('r', 0, 'leaf', ?)",
            (raw,),
        )
        errs = conn.execute(
            "SELECT kind FROM definition_errors WHERE entity_id = 'r'"
        ).fetchall()
        assert [r["kind"] for r in errs] == ["invalid_child_condition"]

        ticks = list(
            run_kernel(
                conn,
                agent_id="r",
                input_data={},
                sys_fn=lambda e: (sys_calls.append(e), {})[1],
            )
        )

    assert sys_calls == []
    assert ticks[-1].status == "failed"


def test_router_structure_errors_coroutine_and_run_agent(tmp_path: Path) -> None:
    """Check no-child/non-last-default errors, CO-ROUTINE/JSONB plan, and run_agent."""
    with closing(open_db()) as conn:
        _add_agent(conn, "empty_r", "router")
        _add_agent(conn, "mid_def", "router")
        _add_agent(conn, "parent_seq", "sequential")
        _add_agent(conn, "leaf", "call", config={"op": "io.emit"}, instruction="hi", output_key="v")
        _add_child(conn, "mid_def", 0, "leaf", None)
        _add_child(conn, "mid_def", 1, "leaf", {"path": "$.x", "op": "exists"})
        _add_child(conn, "parent_seq", 0, "mid_def")

        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("router_no_children", "empty_r") in found
        assert ("router_non_last_default", "mid_def") in found
        scoped = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors"
            " WHERE root_agent_id = 'parent_seq'"
        ).fetchall()
        assert [(r["kind"], r["entity_id"]) for r in scoped] == [
            ("router_non_last_default", "mid_def")
        ]

        sys_calls: list[Any] = []
        for bad_id in ("empty_r", "mid_def"):
            res = list(
                run_kernel(
                    conn,
                    agent_id=bad_id,
                    input_data={},
                    sys_fn=lambda e: (sys_calls.append(e), {})[1],
                )
            )
            assert res[-1].status == "failed"
        assert sys_calls == []

    db_path = tmp_path / "router.db"
    emitted: list[str] = []
    with closing(open_db(db_path)) as conn:
        _add_agent(conn, "r", "router")
        _add_agent(
            conn, "yes", "call", config={"op": "io.emit"}, instruction="yes", output_key="ans"
        )
        _add_child(conn, "r", 0, "yes", {"path": "$.flag", "op": "=", "value": True})
        conn.commit()
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps({e["id"]: {"ok": True, "value": "ok"} for e in json.loads(p)}),
        )
        base_sql = load_kernel_sql()
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", base_sql)),
            {"agent_id": "r", "input": '{"flag":true}', "seed_messages": "[]"},
        ).fetchall()
        top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
        assert "CO-ROUTINE" in top_level
        assert "USE TEMP B-TREE" not in top_level
        assert "MATERIALIZE" not in top_level
        outer = (
            "SELECT tick, seq, status, phase, active_task, tasks,"
            " json(contexts) AS contexts, pending, completions, usage\nFROM world;"
        )
        probe = base_sql.replace(outer, "SELECT typeof(contexts) AS ctx_type FROM world;")
        assert all(
            r["ctx_type"] == "blob"
            for r in conn.execute(
                probe, {"agent_id": "r", "input": '{"flag":true}', "seed_messages": "[]"}
            ).fetchall()
        )

    outcome = run_agent(
        db_path,
        agent_id="r",
        input_data={"flag": True},
        handlers={"io.emit": IoEmitHandler(output_fn=emitted.append)},
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == {"flag": True, "ans": None}
    assert emitted == ["yes"]
    with closing(connect_db(db_path)) as conn:
        row = conn.execute(
            "SELECT status, effect_count FROM run_summary WHERE run_id = ?",
            (outcome.run_id,),
        ).fetchone()
        assert (row["status"], row["effect_count"]) == ("done", 1)
