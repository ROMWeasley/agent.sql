"""Tests for pure-SQL usage accounting (tokens, cost, wall_ms) and run caps."""

import json
import sqlite3
from contextlib import closing
from typing import Any

import pytest

from agent_sql.handlers import register_model
from agent_sql.host.db import open_db
from agent_sql.host.runner import load_kernel_sql, run_kernel


def _add_llm(
    conn: sqlite3.Connection,
    agent_id: str = "assistant",
    *,
    model_id: str | None = "priced",
    config: dict[str, Any] | None = None,
    instruction: str = "",
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, config) VALUES (?, 'llm', ?, ?, ?)",
        (agent_id, model_id, instruction, json.dumps({} if config is None else config)),
    )


def _add_model(
    conn: sqlite3.Connection,
    model_id: str = "priced",
    *,
    config: dict[str, Any] | None = None,
    set_default: bool = False,
) -> None:
    register_model(
        conn,
        model_id=model_id,
        model_name="m-1",
        base_url="http://127.0.0.1:9999/v1",
        api_key_env=None,
        config=config,
        set_default=set_default,
    )


def _set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))


def _error_pairs(conn: sqlite3.Connection, root: str | None = None) -> set[tuple[str, str]]:
    if root is None:
        rows = conn.execute("SELECT kind, entity_id FROM definition_errors").fetchall()
    else:
        rows = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = ?",
            (root,),
        ).fetchall()
    return {(r["kind"], r["entity_id"]) for r in rows}


def _run(
    conn: sqlite3.Connection, agent_id: str, sys_fn: Any, data: dict[str, Any] | None = None
) -> list[Any]:
    payload = {"prompt": "go"} if data is None else data
    return list(run_kernel(conn, agent_id=agent_id, input_data=payload, sys_fn=sys_fn))


@pytest.mark.parametrize(
    ("pricing", "llm_usage", "use_default", "expected"),
    [
        (
            {"input_cost_per_1m": 2.0, "output_cost_per_1m": 10.0},
            {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            False,
            {"tokens": 1500, "input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.007},
        ),
        (
            {"input_cost_per_1m": 1.0, "output_cost_per_1m": 4.0},
            {"input_tokens": 200, "output_tokens": 50},
            True,
            {"tokens": 250, "input_tokens": 200, "output_tokens": 50, "cost_usd": 0.0004},
        ),
        (
            {"input_cost_per_1m": 0.0, "output_cost_per_1m": 0.0},
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            False,
            {"tokens": 120, "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0},
        ),
        (
            {},
            {"total_tokens": 77},
            False,
            {"tokens": 77, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
        ),
    ],
)
def test_token_and_cost_accounting(
    pricing: dict[str, Any], llm_usage: dict[str, Any], use_default: bool, expected: dict[str, Any]
) -> None:
    """llm_step accounts tokens (OpenAI/alt keys/total fallback) and pricing from models.config."""
    with closing(open_db()) as conn:
        _add_model(conn, "priced", config=pricing, set_default=use_default)
        _add_llm(conn, model_id=None if use_default else "priced")
        ticks = _run(
            conn,
            "assistant",
            lambda e: {
                e[0]["id"]: {
                    "ok": True,
                    "value": {"content": "ok", "usage": llm_usage},
                    "meta": {"ms": 12},
                }
            },
        )

    assert ticks[-1].status == "done"
    assert ticks[-1].usage == {**expected, "wall_ms": 12}


def test_failed_retry_excluded_from_tokens_and_cost_but_wall_ms_sums_batch_max() -> None:
    """Failed retries exclude token/cost usage while parallel wall_ms sums MAX(meta.ms)/batch."""
    calls = {"a": 0, "b": 0}

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            tag = eff["args"]["messages"][0]["content"]
            calls[tag] += 1
            if tag == "a" and calls["a"] == 1:
                out[eff["id"]] = {"ok": False, "error": "retry me", "meta": {"ms": 100}}
            elif tag == "b":
                val = {"content": "b_ok", "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
                out[eff["id"]] = {"ok": True, "value": val, "meta": {"ms": 40}}
            else:
                val = {"content": "a_ok", "usage": {"prompt_tokens": 200, "completion_tokens": 100}}
                out[eff["id"]] = {"ok": True, "value": val, "meta": {"ms": 25}}
        return out

    with closing(open_db()) as conn:
        _add_model(conn, config={"input_cost_per_1m": 1.0, "output_cost_per_1m": 2.0})
        conn.execute("INSERT INTO agents (id, kind) VALUES ('par', 'parallel')")
        _add_llm(conn, "a", config={"max_retries": 1}, instruction="a")
        _add_llm(conn, "b", instruction="b")
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id)"
            " VALUES ('par', 0, 'a'), ('par', 1, 'b')"
        )
        ticks = _run(conn, "par", fake_sys)

    # Batch 1: max(100, 40) = 100; Batch 2: max(25) = 25.
    assert ticks[-1].status == "done"
    assert ticks[-1].usage == {
        "tokens": 450,
        "input_tokens": 300,
        "output_tokens": 150,
        "cost_usd": 0.0006,
        "wall_ms": 125,
    }


@pytest.mark.parametrize(
    ("setting_key", "setting_val", "expected_limit"),
    [
        ("max_tokens", "100", "max_tokens"),
        ("max_cost_usd", "0.0005", "max_cost_usd"),
        ("max_wall_ms", "50", "max_wall_ms"),
    ],
)
def test_budget_caps_halt_with_limit_status_after_step(
    setting_key: str, setting_val: str, expected_limit: str
) -> None:
    """Budget caps stop multi-step loops with status='limit' and structured t1.result."""
    calls = 0

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        val = {
            "content": f"step-{calls}",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
        return {effects[0]["id"]: {"ok": True, "value": val, "meta": {"ms": 60}}}

    with closing(open_db()) as conn:
        _add_model(conn, config={"input_cost_per_1m": 4.0, "output_cost_per_1m": 4.0})
        conn.execute(
            "INSERT INTO agents (id, kind, config) VALUES ('lp', 'loop', '{\"max_iterations\":5}')"
        )
        _add_llm(conn, "worker")
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id) VALUES ('lp', 0, 'worker')"
        )
        _set_setting(conn, setting_key, setting_val)
        ticks = _run(conn, "lp", fake_sys)

    assert ticks[-1].status == "limit" and calls == 1
    assert ticks[-1].tasks["t1"]["result"]["limit"] == expected_limit


def test_done_wins_on_token_and_cost_boundary_while_wall_ms_stops_before_delivery() -> None:
    """Root status='done' beats token/cost caps; max_wall_ms stops on sched right after effect."""
    def reply(content: str, ms: int) -> Any:
        return lambda e: {
            e[0]["id"]: {
                "ok": True,
                "value": {
                    "content": content,
                    "usage": {"prompt_tokens": 500, "completion_tokens": 500},
                },
                "meta": {"ms": ms},
            }
        }

    with closing(open_db()) as conn:
        _add_model(conn, config={"input_cost_per_1m": 10.0, "output_cost_per_1m": 10.0})
        _add_llm(conn)
        _set_setting(conn, "max_tokens", "10")
        _set_setting(conn, "max_cost_usd", "0.0001")
        _set_setting(conn, "max_wall_ms", "1000")
        done_ticks = _run(conn, "assistant", reply("finished", 500))
        _set_setting(conn, "max_wall_ms", "100")
        wall_ticks = _run(conn, "assistant", reply("too late", 100))

    assert done_ticks[-1].status == "done" and done_ticks[-1].tasks["t1"]["result"] == "finished"
    assert wall_ticks[-1].status == "limit"
    assert wall_ticks[-1].tasks["t1"]["result"]["limit"] == "max_wall_ms"


@pytest.mark.parametrize("mode", ["input", "fanout", "final_result"])
def test_max_world_bytes_fails_cleanly(mode: str) -> None:
    """Exceeding max_world_bytes halts with status='failed' (including on tick 0 and fanout)."""
    with closing(open_db()) as conn:
        _add_model(conn)
        if mode == "input":
            _add_llm(conn)
            _set_setting(conn, "max_world_bytes", "500")
            ticks = _run(conn, "assistant", lambda _e: {}, {"prompt": "x" * 600})
        elif mode == "fanout":
            _add_llm(conn, "child")
            conn.execute(
                "INSERT INTO agents (id, kind, config)"
                " VALUES ('mp', 'map', '{\"over\":\"$.items\"}')"
            )
            conn.execute(
                "INSERT INTO agent_children (parent_id, position, child_id)"
                " VALUES ('mp', 0, 'child')"
            )
            _set_setting(conn, "max_world_bytes", "1500")
            ticks = _run(conn, "mp", lambda _e: {}, {"items": ["a" * 80 for _ in range(15)]})
        else:
            _add_llm(conn)
            _set_setting(conn, "max_world_bytes", "1000")
            ticks = _run(
                conn,
                "assistant",
                lambda e: {e[0]["id"]: {"ok": True, "value": {"content": "z" * 1200}}},
            )

    assert ticks[-1].status == "failed"
    assert "World size limit exceeded" in ticks[-1].tasks["t1"]["result"]["error"]


@pytest.mark.parametrize(
    ("key", "bad_val"),
    [
        ("max_tokens", "0"), ("max_tokens", "-5"), ("max_tokens", "1.5"), ("max_tokens", "abc"),
        ("max_cost_usd", "0"), ("max_cost_usd", "-0.1"), ("max_cost_usd", "1.2.3"),
        ("max_wall_ms", "0"), ("max_wall_ms", "bad"),
        ("max_world_bytes", "0"), ("max_world_bytes", "-10"),
    ],
)
def test_invalid_budget_settings_rejected(key: str, bad_val: str) -> None:
    """definition_errors and agent_definition_errors reject malformed budget/cap settings."""
    with closing(open_db()) as conn:
        _add_model(conn)
        _add_llm(conn)
        _set_setting(conn, key, bad_val)
        assert ("invalid_setting", key) in _error_pairs(conn)
        assert ("invalid_setting", key) in _error_pairs(conn, "assistant")


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("input_cost_per_1m", -1.0),
        ("input_cost_per_1m", "2"),
        ("input_cost_per_1m", True),
        ("output_cost_per_1m", -0.01),
        ("output_cost_per_1m", None),
    ],
)
def test_invalid_model_pricing_rejected(field: str, bad_val: Any) -> None:
    """definition_errors and agent_definition_errors reject invalid model pricing config."""
    with closing(open_db()) as conn:
        _add_model(conn, config={field: bad_val})
        _add_llm(conn)
        assert ("model_invalid_config", "priced") in _error_pairs(conn)
        assert ("model_invalid_config", "priced") in _error_pairs(conn, "assistant")


def test_explain_query_plan_stays_streaming_with_budgets() -> None:
    """EXPLAIN QUERY PLAN keeps CO-ROUTINE with no top-level temp B-tree or materialize."""
    with closing(open_db()) as conn:
        _add_model(conn, config={"input_cost_per_1m": 1.0, "output_cost_per_1m": 2.0})
        _add_llm(conn)
        _set_setting(conn, "max_tokens", "1000")
        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "assistant", "input": '{"prompt":"hi"}', "seed_messages": "[]"},
        ).fetchall()

    top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
    assert "CO-ROUTINE" in top_level
    assert "USE TEMP B-TREE" not in top_level
    assert "MATERIALIZE" not in top_level
