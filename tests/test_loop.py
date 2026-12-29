"""Tests for the `loop` composite agent engine in `kernel.sql`."""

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
    condition: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agent_children (parent_id, position, child_id, condition)"
        " VALUES (?, ?, ?, ?)",
        (parent_id, position, child_id, json.dumps(condition) if condition is not None else None),
    )


def test_loop_post_check_multi_child_early_exit_and_pruning() -> None:
    """Loop runs full passes at non-contiguous positions, exits early on until, prunes contexts."""
    calls: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        step = eff["args"]["text"]
        calls.append(step)
        if step == "draft":
            count = calls.count("draft")
            return {eff["id"]: {"ok": True, "value": f"v{count}"}}
        verdict = "approved" if calls.count("review") == 2 else "revise"
        return {eff["id"]: {"ok": True, "value": {"verdict": verdict}}}

    with closing(open_db()) as conn:
        _add_agent(
            conn,
            "lp",
            "loop",
            config={
                "max_iterations": 5,
                "until": {"path": "$.review.verdict", "op": "=", "value": "approved"},
            },
        )
        _add_agent(
            conn, "draft", "call", config={"op": "io.emit"}, instruction="draft", output_key="draft"
        )
        _add_agent(
            conn,
            "review",
            "call",
            config={"op": "io.emit"},
            instruction="review",
            output_key="review",
        )
        _add_child(conn, "lp", 10, "draft")
        _add_child(conn, "lp", 25, "review")
        ticks = list(run_kernel(conn, agent_id="lp", input_data={"topic": "sql"}, sys_fn=fake_sys))

    assert calls == ["draft", "review", "draft", "review"]
    last = ticks[-1]
    assert last.status == "done"
    assert last.tasks["t1"]["iter"] == 2
    assert last.tasks["t1"]["result"] == {
        "topic": "sql",
        "draft": "v2",
        "review": {"verdict": "approved"},
    }
    assert list(last.contexts) == ["t1"]


def test_loop_post_check_runs_full_pass_even_when_until_true_on_entry() -> None:
    """do ... until completes all children in pass 1 before checking config.until."""
    calls: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        step = eff["args"]["text"]
        calls.append(step)
        return {eff["id"]: {"ok": True, "value": step == "first"}}

    with closing(open_db()) as conn:
        _add_agent(
            conn,
            "lp",
            "loop",
            config={"max_iterations": 3, "until": {"path": "$.flag", "op": "=", "value": True}},
        )
        _add_agent(
            conn, "c1", "call", config={"op": "io.emit"}, instruction="first", output_key="flag"
        )
        _add_agent(
            conn, "c2", "call", config={"op": "io.emit"}, instruction="second", output_key="after"
        )
        _add_child(conn, "lp", 0, "c1")
        _add_child(conn, "lp", 1, "c2")
        ticks = list(run_kernel(conn, agent_id="lp", input_data={"flag": True}, sys_fn=fake_sys))

    assert calls == ["first", "second"]
    assert ticks[-1].status == "done"
    assert ticks[-1].tasks["t1"]["result"] == {"flag": True, "after": False}


@pytest.mark.parametrize(
    ("until", "values", "expected_iters"),
    [
        ({"path": "$.x", "op": "!=", "value": "wait"}, ["wait", "go"], 2),
        ({"path": "$.n", "op": ">=", "value": 2}, [1, 2, 3], 2),
        ({"path": "$.opt", "op": "exists"}, [None], 1),
        ({"path": "$.missing", "op": "not_exists"}, [1], 1),
        ({"path": "$.items[0]", "op": "in", "value": ["ok", "done"]}, [["no"], ["ok"]], 2),
        ({"path": "$.missing", "op": "<", "value": 5}, [1, 2], 2),
        (None, [1, 2, 3], 3),
    ],
)
def test_loop_until_operators_and_max_iterations(
    until: dict[str, Any] | None, values: list[Any], expected_iters: int
) -> None:
    """Loop evaluates until operators strictly on next_scope and ends done at max_iterations."""
    key = "n" if until and until["path"] == "$.n" else (
        "items" if until and until["path"].startswith("$.items") else (
            "opt" if until and until["path"] == "$.opt" else "x"
        )
    )
    cfg: dict[str, Any] = {"max_iterations": 2 if until and until["op"] == "<" else 3}
    if until is not None:
        cfg["until"] = until
    idx = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal idx
        val = values[min(idx, len(values) - 1)]
        idx += 1
        return {effects[0]["id"]: {"ok": True, "value": val}}

    with closing(open_db()) as conn:
        _add_agent(conn, "lp", "loop", config=cfg)
        _add_agent(conn, "step", "call", config={"op": "io.emit"}, instruction="s", output_key=key)
        _add_child(conn, "lp", 0, "step")
        ticks = list(run_kernel(conn, agent_id="lp", input_data={}, sys_fn=fake_sys))

    assert idx == expected_iters
    assert ticks[-1].status == "done"
    assert ticks[-1].tasks["t1"]["iter"] == expected_iters


def test_loop_nested_composition_and_fail_fast() -> None:
    """Nested loop isolates scope via output_key and propagates child failure fail-fast."""
    calls: list[str] = []

    def ok_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        calls.append(effects[0]["args"]["text"])
        return {effects[0]["id"]: {"ok": True, "value": len(calls)}}

    def fail_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        calls.append(effects[0]["args"]["text"])
        if len(calls) == 2:
            return {effects[0]["id"]: {"ok": False, "error": "iter2 boom"}}
        return {effects[0]["id"]: {"ok": True, "value": "ok"}}

    with closing(open_db()) as conn:
        _add_agent(conn, "pipe", "sequential")
        _add_agent(
            conn,
            "lp",
            "loop",
            output_key="loop_out",
            config={"max_iterations": 4, "until": {"path": "$.r_out.step", "op": ">=", "value": 2}},
        )
        _add_agent(conn, "r", "router", output_key="r_out")
        _add_agent(
            conn, "emit", "call", config={"op": "io.emit"}, instruction="tick", output_key="step"
        )
        _add_agent(
            conn, "after", "call", config={"op": "io.emit"}, instruction="after", output_key="end"
        )
        _add_child(conn, "pipe", 0, "lp")
        _add_child(conn, "pipe", 1, "after")
        _add_child(conn, "lp", 0, "r")
        _add_child(conn, "r", 0, "emit", None)

        ok_ticks = list(run_kernel(conn, agent_id="pipe", input_data={"seed": 1}, sys_fn=ok_sys))
        assert ok_ticks[-1].status == "done"
        assert "r_out" not in ok_ticks[-1].tasks["t1"]["result"]
        assert "step" not in ok_ticks[-1].tasks["t1"]["result"]
        assert ok_ticks[-1].tasks["t1"]["result"] == {
            "seed": 1,
            "loop_out": {
                "seed": 1,
                "r_out": {"seed": 1, "r_out": {"seed": 1, "step": 1}, "step": 2},
            },
            "end": 3,
        }
        assert list(ok_ticks[-1].contexts) == ["t1"]

        calls.clear()
        fail_ticks = list(
            run_kernel(conn, agent_id="pipe", input_data={"seed": 1}, sys_fn=fail_sys)
        )

    assert calls == ["tick", "tick"]
    assert fail_ticks[-1].status == "failed"
    assert fail_ticks[-1].tasks["t1"]["result"] == {"error": "iter2 boom"}
    assert list(fail_ticks[-1].contexts) == ["t1"]


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {},
        {"max_iterations": 0},
        {"max_iterations": -2},
        {"max_iterations": 1.5},
        {"max_iterations": True},
        {"max_iterations": "2"},
        {"max_iterations": 2, "until": None},
        {"max_iterations": 2, "until": []},
        {"max_iterations": 2, "until": {"path": "$.a[0", "op": "exists"}},
        {"max_iterations": 2, "until": {"path": '$.a"b', "op": "exists"}},
        {"max_iterations": 2, "until": {"path": "$.x", "op": "nope"}},
        {"max_iterations": 2, "until": {"path": "$.x", "op": "in", "value": "abc"}},
    ],
)
def test_loop_invalid_config_caught_in_view_and_kernel(bad_cfg: dict[str, Any]) -> None:
    """definition_errors and bypassed run_kernel reject invalid max_iterations and until."""
    calls: list[Any] = []
    with closing(open_db()) as conn:
        _add_agent(conn, "lp", "loop", config=bad_cfg)
        _add_agent(conn, "leaf", "call", config={"op": "io.emit"})
        _add_child(conn, "lp", 0, "leaf")
        errs = conn.execute(
            "SELECT kind FROM definition_errors WHERE entity_id = 'lp'"
        ).fetchall()
        assert [r["kind"] for r in errs] == ["loop_invalid_config"]
        ticks = list(
            run_kernel(
                conn, agent_id="lp", input_data={}, sys_fn=lambda e: (calls.append(e), {})[1]
            )
        )

    assert calls == []
    assert ticks[-1].status == "failed"


def test_loop_structure_errors_coroutine_and_run_agent(tmp_path: Path) -> None:
    """Check no-child/condition errors, CO-ROUTINE/JSONB plan, and run_agent persistence."""
    calls: list[Any] = []
    with closing(open_db()) as conn:
        _add_agent(conn, "empty_l", "loop", config={"max_iterations": 1})
        _add_agent(conn, "cond_l", "loop", config={"max_iterations": 1})
        _add_agent(conn, "parent_seq", "sequential")
        _add_agent(conn, "leaf", "call", config={"op": "io.emit"}, instruction="hi", output_key="v")
        _add_child(conn, "cond_l", 0, "leaf", {"path": "$.x", "op": "exists"})
        _add_child(conn, "parent_seq", 0, "cond_l")

        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("loop_no_children", "empty_l") in found
        assert ("loop_child_condition", "cond_l") in found
        scoped = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors"
            " WHERE root_agent_id = 'parent_seq'"
        ).fetchall()
        assert [(r["kind"], r["entity_id"]) for r in scoped] == [("loop_child_condition", "cond_l")]

        for bad_id in ("empty_l", "cond_l"):
            res = list(
                run_kernel(
                    conn, agent_id=bad_id, input_data={}, sys_fn=lambda e: (calls.append(e), {})[1]
                )
            )
            assert res[-1].status == "failed"
        assert calls == []

    db_path = tmp_path / "loop.db"
    emitted: list[str] = []
    with closing(open_db(db_path)) as conn:
        _add_agent(conn, "lp", "loop", config={"max_iterations": 2})
        _add_agent(
            conn, "hi", "call", config={"op": "io.emit"}, instruction="hi", output_key="last"
        )
        _add_child(conn, "lp", 0, "hi")
        conn.commit()
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps({e["id"]: {"ok": True, "value": "ok"} for e in json.loads(p)}),
        )
        base_sql = load_kernel_sql()
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", base_sql)),
            {"agent_id": "lp", "input": "{}", "seed_messages": "[]"},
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
                probe, {"agent_id": "lp", "input": "{}", "seed_messages": "[]"}
            ).fetchall()
        )

    outcome = run_agent(
        db_path,
        agent_id="lp",
        input_data={},
        handlers={"io.emit": IoEmitHandler(output_fn=emitted.append)},
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == {"last": None}
    assert emitted == ["hi", "hi"]
    with closing(connect_db(db_path)) as conn:
        row = conn.execute(
            "SELECT status, effect_count FROM run_summary WHERE run_id = ?",
            (outcome.run_id,),
        ).fetchone()
        assert (row["status"], row["effect_count"]) == ("done", 2)
