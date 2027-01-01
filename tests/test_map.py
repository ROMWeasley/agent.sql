"""Tests for the `map` composite agent engine (`phase = 'fanout'`) in `kernel.sql`."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from helpers import llm_http_ok, seed_model

from agent_sql.handlers import IoEmitHandler
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


def _add_agent(
    conn: sqlite3.Connection,
    agent_id: str,
    kind: str,
    *,
    model_id: str | None = None,
    instruction: str = "",
    output_key: str | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    if kind == "llm" and model_id is None:
        seed_model(conn, "demo", set_default=True)
        model_id = "demo"
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, output_key, config)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (agent_id, kind, model_id, instruction, output_key, json.dumps(config or {})),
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


def test_map_single_batch_nested_paths_types_and_pruning() -> None:
    """Map batches items once, preserves strict JSON types on input/output, and prunes contexts."""
    batches: list[list[dict[str, Any]]] = []
    items = [True, None, "[1,2]", {"k": 1}, [2, 3]]

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        batches.append(effects)
        return {
            e["id"]: {"ok": True, "value": e["args"]["arguments"]["item"]}
            for e in effects
        }

    with closing(open_db()) as conn:
        _add_agent(conn, "m", "map", config={"over": "$.payload.matrix[1]"})
        _add_agent(conn, "worker", "call", config={"tool": "echo"})
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'echo')")
        _add_child(conn, "m", 5, "worker")

        ticks = list(
            run_kernel(
                conn,
                agent_id="m",
                input_data={"payload": {"matrix": [[0], items]}, "item": "old"},
                sys_fn=fake_sys,
            )
        )

    assert len(batches) == 1
    assert [e["args"]["arguments"]["item"] for e in batches[0]] == items
    last = ticks[-1]
    assert last.status == "done"
    assert last.tasks["t1"]["result"] == items
    assert last.tasks["t1"]["result"][0] is True
    assert list(last.contexts) == ["t1"]
    child_tasks = {tid: info for tid, info in last.tasks.items() if tid != "t1"}
    assert len(child_tasks) == len(items)
    assert {info["status"] for info in child_tasks.values()} == {"done"}
    assert all(info["result"] is None for info in child_tasks.values())


def test_map_custom_item_key_llm_and_nested_sequential() -> None:
    """Custom item_key='prompt' feeds LLM messages; nested map writes array to output_key."""
    batches: list[list[dict[str, Any]]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        batches.append(effects)
        out: dict[str, Any] = {}
        for eff in effects:
            if eff["op"] == "http.post":
                user_msg = eff["args"]["body"]["messages"][-1]["content"]
                out[eff["id"]] = llm_http_ok(f"reply:{user_msg}", usage={"total_tokens": 3})
            else:
                out[eff["id"]] = {"ok": True, "value": eff["args"]["text"]}
        return out

    with closing(open_db()) as conn:
        _add_agent(conn, "pipe", "sequential")
        _add_agent(
            conn,
            "mapper",
            "map",
            output_key="results",
            config={"over": "$.topics", "item_key": "prompt"},
        )
        _add_agent(conn, "ask", "llm", instruction="Be brief.")
        _add_agent(
            conn, "after", "call", config={"op": "io.emit"}, instruction="done", output_key="tail"
        )
        _add_child(conn, "pipe", 0, "mapper")
        _add_child(conn, "pipe", 1, "after")
        _add_child(conn, "mapper", 0, "ask")

        ticks = list(
            run_kernel(
                conn,
                agent_id="pipe",
                input_data={"topics": ["wal", "cte"], "ctx": "shared"},
                sys_fn=fake_sys,
            )
        )

    assert len(batches) == 2
    assert [e["op"] for e in batches[0]] == ["http.post", "http.post"]
    assert [e["args"]["body"]["messages"] for e in batches[0]] == [
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "wal"}],
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "cte"}],
    ]
    assert [e["args"]["text"] for e in batches[1]] == ["done"]
    last = ticks[-1]
    assert last.status == "done"
    assert last.usage["tokens"] == 6
    assert last.tasks["t1"]["result"] == {
        "topics": ["wal", "cte"],
        "ctx": "shared",
        "results": ["reply:wal", "reply:cte"],
        "tail": "done",
    }
    assert list(last.contexts) == ["t1"]


def test_map_empty_array_and_bad_runtime_over() -> None:
    """Empty array finishes with [] and 0 sys() calls; missing/non-array over fails cleanly."""
    calls: list[Any] = []

    def no_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        calls.append(effects)
        return {}

    with closing(open_db()) as conn:
        _add_agent(conn, "m", "map", config={"over": "$.items"})
        _add_agent(conn, "leaf", "call", config={"op": "io.emit"}, instruction="x")
        _add_child(conn, "m", 0, "leaf")

        empty_ticks = list(run_kernel(conn, agent_id="m", input_data={"items": []}, sys_fn=no_sys))
        assert empty_ticks[-1].status == "done"
        assert empty_ticks[-1].seq == 1
        assert empty_ticks[-1].tasks["t1"]["result"] == []
        assert list(empty_ticks[-1].contexts) == ["t1"]

        for bad_input in [
            {},
            {"items": {"a": 1}},
            {"items": "text"},
            {"items": 42},
            {"items": None},
        ]:
            ticks = list(run_kernel(conn, agent_id="m", input_data=bad_input, sys_fn=no_sys))
            assert ticks[-1].status == "failed"
            assert "JSON array" in ticks[-1].tasks["t1"]["result"]["error"]

    assert calls == []


def test_map_fail_fast_cancels_siblings_and_picks_first_failure() -> None:
    """Failure cancels sibling items and grandchildren; simultaneous errors pick lowest index."""
    seen: list[str] = []

    def one_fail_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            tag = eff["args"]["arguments"]["item"]
            seen.append(tag)
            if tag == "bad":
                out[eff["id"]] = {"ok": False, "error": "item failed"}
            else:
                out[eff["id"]] = {"ok": True, "value": f"ok:{tag}"}
        return out

    def both_fail_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            e["id"]: {"ok": False, "error": f"err:{e['args']['arguments']['item']}"}
            for e in effects
        }

    with closing(open_db()) as conn:
        conn.execute("INSERT INTO tool_servers (id, kind) VALUES ('py', 'python')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'step1')")
        conn.execute("INSERT INTO tools (server_id, name) VALUES ('py', 'step2')")
        _add_agent(conn, "m", "map", config={"over": "$.items"})
        _add_agent(conn, "branch", "sequential")
        _add_agent(conn, "s1", "call", config={"tool": "step1"}, output_key="r1")
        _add_agent(conn, "s2", "call", config={"tool": "step2"}, output_key="r2")
        _add_child(conn, "m", 0, "branch")
        _add_child(conn, "branch", 0, "s1")
        _add_child(conn, "branch", 1, "s2")

        ticks = list(
            run_kernel(
                conn,
                agent_id="m",
                input_data={"items": ["ok1", "bad", "ok2"]},
                sys_fn=one_fail_sys,
            )
        )
        assert seen == ["ok1", "bad", "ok2"]
        last = ticks[-1]
        assert last.status == "failed"
        assert last.tasks["t1"]["result"] == {"error": "item failed"}
        assert list(last.contexts) == ["t1"]
        statuses = [
            (info["agent"], info["status"])
            for tid, info in last.tasks.items()
            if tid != "t1"
        ]
        assert ("branch", "failed") in statuses
        assert statuses.count(("branch", "cancelled")) == 2
        assert ("s1", "done") in statuses
        assert ("s1", "failed") in statuses
        assert ("s1", "cancelled") in statuses
        # branch(ok1) has lower seq than s1(bad), so s2(ok1) is spawned ready and cancelled
        # before it can ever issue a sys() call (`seen` stays ["ok1", "bad", "ok2"]).
        assert ("s2", "cancelled") in statuses
        assert not any(agent == "s2" and st != "cancelled" for agent, st in statuses)

        _add_agent(conn, "m_flat", "map", config={"over": "$.items"})
        _add_child(conn, "m_flat", 0, "s1")
        both_ticks = list(
            run_kernel(
                conn,
                agent_id="m_flat",
                input_data={"items": ["first", "second"]},
                sys_fn=both_fail_sys,
            )
        )
        both_last = both_ticks[-1]
        assert both_last.status == "failed"
        assert both_last.tasks["t1"]["result"] == {"error": "err:first"}
        assert list(both_last.contexts) == ["t1"]
        child_statuses = [
            info["status"]
            for tid, info in sorted(
                both_last.tasks.items(), key=lambda kv: kv[1]["seq"]
            )
            if tid != "t1"
        ]
        assert child_statuses == ["failed", "cancelled"]


@pytest.mark.parametrize(
    ("bad_cfg", "expected_kind"),
    [
        ({}, "map_invalid_config"),
        ({"over": "items"}, "map_invalid_config"),
        ({"over": '$.a"b'}, "map_invalid_config"),
        ({"over": "$.a[0"}, "map_invalid_config"),
        ({"over": 123}, "map_invalid_config"),
        ({"over": "$.items", "item_key": ""}, "map_invalid_config"),
        ({"over": "$.items", "item_key": 7}, "map_invalid_config"),
        ({"over": "$.items", "item_key": "a.b"}, "map_invalid_config"),
        ({"over": "$.items", "item_key": "bad key"}, "map_invalid_config"),
    ],
)
def test_map_invalid_config_caught_in_view_and_kernel(
    bad_cfg: dict[str, Any], expected_kind: str
) -> None:
    """definition_errors and bypassed run_kernel reject invalid config.over and config.item_key."""
    calls: list[Any] = []
    with closing(open_db()) as conn:
        _add_agent(conn, "m", "map", config=bad_cfg)
        _add_agent(conn, "leaf", "call", config={"op": "io.emit"})
        _add_child(conn, "m", 0, "leaf")
        errs = conn.execute("SELECT kind FROM definition_errors WHERE entity_id = 'm'").fetchall()
        assert [r["kind"] for r in errs] == [expected_kind]
        ticks = list(
            run_kernel(
                conn,
                agent_id="m",
                input_data={"items": [1]},
                sys_fn=lambda e: (calls.append(e), {})[1],
            )
        )
    assert calls == []
    assert ticks[-1].status == "failed"


def test_map_structure_errors_query_plan_and_run_agent(tmp_path: Path) -> None:
    """Check child-count/condition errors, CO-ROUTINE/JSONB plan, and run_agent persistence."""
    calls: list[Any] = []
    with closing(open_db()) as conn:
        _add_agent(conn, "m0", "map", config={"over": "$.items"})
        _add_agent(conn, "m2", "map", config={"over": "$.items"})
        _add_agent(conn, "mc", "map", config={"over": "$.items"})
        _add_agent(conn, "root_seq", "sequential")
        _add_agent(conn, "leaf", "call", config={"op": "io.emit"}, instruction="hi")
        _add_child(conn, "m2", 0, "leaf")
        _add_child(conn, "m2", 1, "leaf")
        _add_child(conn, "mc", 0, "leaf", {"path": "$.x", "op": "exists"})
        _add_child(conn, "root_seq", 0, "m2")

        found = {
            (r["kind"], r["entity_id"])
            for r in conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
        }
        assert ("map_wrong_child_count", "m0") in found
        assert ("map_wrong_child_count", "m2") in found
        assert ("map_child_condition", "mc") in found
        scoped = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors"
            " WHERE root_agent_id = 'root_seq'"
        ).fetchall()
        assert [(r["kind"], r["entity_id"]) for r in scoped] == [("map_wrong_child_count", "m2")]

        for bad_id in ("m0", "m2", "mc"):
            res = list(
                run_kernel(
                    conn,
                    agent_id=bad_id,
                    input_data={"items": [1]},
                    sys_fn=lambda e: (calls.append(e), {})[1],
                )
            )
            assert res[-1].status == "failed"
        assert calls == []

    db_path = tmp_path / "map.db"
    emitted: list[str] = []
    with closing(open_db(db_path)) as conn:
        _add_agent(conn, "m", "map", config={"over": "$.items"})
        _add_agent(conn, "hi", "call", config={"op": "io.emit"}, instruction="hi")
        _add_child(conn, "m", 0, "hi")
        conn.commit()
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps(
                {e["id"]: {"ok": True, "value": e["args"]["text"]} for e in json.loads(p)}
            ),
        )
        base_sql = load_kernel_sql()
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", base_sql)),
            {
                "agent_id": "m",
                "input": json.dumps({"items": ["a", "b"]}),
                "session_id": None,
            },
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
        for inp in [{"items": []}, {"items": ["a", "b"]}]:
            assert all(
                r["ctx_type"] == "blob"
                for r in conn.execute(
                    probe, {"agent_id": "m", "input": json.dumps(inp), "session_id": None}
                ).fetchall()
            )

    outcome = run_agent(
        db_path,
        agent_id="m",
        input_data={"items": ["a", "b"]},
        handlers={"io.emit": IoEmitHandler(output_fn=emitted.append)},
        install_sigint=False,
    )
    assert outcome.status == "done"
    assert outcome.result == [None, None]
    assert emitted == ["hi", "hi"]
    with closing(connect_db(db_path)) as conn:
        row = conn.execute(
            "SELECT status, effect_count FROM run_summary WHERE run_id = ?",
            (outcome.run_id,),
        ).fetchone()
        assert (row["status"], row["effect_count"]) == ("done", 2)


def test_map_fanout_respects_max_ticks_and_prunes_child_results() -> None:
    """Fanout micro-steps stop cleanly at max_ticks, and completed maps clear child results."""
    with closing(open_db()) as conn:
        _add_agent(conn, "m", "map", config={"over": "$.items"})
        _add_agent(conn, "w", "call", config={"op": "io.emit"}, instruction="hi")
        _add_child(conn, "m", 0, "w")
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('max_ticks', '5')")
        ticks = list(
            run_kernel(
                conn,
                agent_id="m",
                input_data={"items": list(range(30))},
                sys_fn=lambda _e: {},
            )
        )
    assert ticks[-1].status == "limit"
    assert ticks[-1].tick <= 6

    big = "x" * 2000
    with closing(open_db()) as conn:
        _add_agent(conn, "m", "map", config={"over": "$.items"})
        _add_agent(conn, "w", "call", config={"op": "io.emit"}, instruction="hi")
        _add_child(conn, "m", 0, "w")
        ticks = list(
            run_kernel(
                conn,
                agent_id="m",
                input_data={"items": list(range(5))},
                sys_fn=lambda e: {eff["id"]: {"ok": True, "value": big} for eff in e},
            )
        )
    last = ticks[-1]
    assert last.status == "done"
    assert last.tasks["t1"]["result"] == [big] * 5
    assert all(info["result"] is None for tid, info in last.tasks.items() if tid != "t1")
    # Only root t1 holds the 5 * 2 KB array; children do not duplicate it in hot `tasks`.
    assert len(json.dumps(last.tasks)) < 12_000
