"""Tests for pure-SQL model failover (`agents.config.fallback_models`)."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from helpers import llm_http_err, llm_http_ok, local_http_server, seed_model

from agent_sql.handlers import make_py_call_handler, tool
from agent_sql.host.db import connect_db, open_db
from agent_sql.host.runner import load_kernel_sql, run_agent, run_kernel


def _seed_tier_models(conn: sqlite3.Connection) -> None:
    seed_model(
        conn,
        "primary",
        model_name="m-primary",
        config={"input_cost_per_1m": 100.0, "output_cost_per_1m": 100.0},
    )
    seed_model(
        conn,
        "backup_1",
        model_name="m-backup-1",
        config={"input_cost_per_1m": 10.0, "output_cost_per_1m": 10.0},
    )
    seed_model(
        conn,
        "backup_2",
        model_name="m-backup-2",
        config={"input_cost_per_1m": 1.0, "output_cost_per_1m": 2.0},
    )


def _add_llm(
    conn: sqlite3.Connection,
    agent_id: str = "assistant",
    *,
    model_id: str = "primary",
    instruction: str = "Be brief.",
    config: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agents (id, kind, model_id, instruction, config) VALUES (?, 'llm', ?, ?, ?)",
        (agent_id, model_id, instruction, json.dumps(config or {})),
    )


def test_immediate_failover_and_succeeding_model_cost() -> None:
    """With max_retries=0, primary failure falls over and cost_usd uses backup_1 pricing."""
    seen_models: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        model = eff["args"]["body"]["model"]
        seen_models.append(model)
        if model == "m-primary":
            return {eff["id"]: llm_http_err("primary down")}
        return {
            eff["id"]: llm_http_ok(
                "backup ok",
                usage={"prompt_tokens": 1000, "completion_tokens": 500},
            )
        }

    with closing(open_db()) as conn:
        _seed_tier_models(conn)
        _add_llm(conn, config={"fallback_models": ["backup_1"]})
        ticks = list(
            run_kernel(conn, agent_id="assistant", input_data={"prompt": "hi"}, sys_fn=fake_sys)
        )

    last = ticks[-1]
    assert seen_models == ["m-primary", "m-backup-1"]
    assert last.status == "done" and last.tasks["t1"]["result"] == "backup ok"
    assert "model_idx" not in last.tasks["t1"] and "retries" not in last.tasks["t1"]
    # 1500 tokens * $10/1M = $0.015 (not primary's $0.15).
    assert last.usage["cost_usd"] == pytest.approx(0.015)


def test_multihop_failover_resets_retry_budget_per_model() -> None:
    """Each fallback model gets a fresh max_retries budget and bills at the final model rate."""
    seen_models: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        model = eff["args"]["body"]["model"]
        seen_models.append(model)
        if model != "m-backup-2":
            return {eff["id"]: llm_http_err(f"{model} err")}
        return {
            eff["id"]: llm_http_ok(
                "tier 3 ok",
                usage={"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
            )
        }

    with closing(open_db()) as conn:
        _seed_tier_models(conn)
        _add_llm(conn, config={"max_retries": 1, "fallback_models": ["backup_1", "backup_2"]})
        ticks = list(
            run_kernel(conn, agent_id="assistant", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    assert seen_models == [
        "m-primary",
        "m-primary",
        "m-backup-1",
        "m-backup-1",
        "m-backup-2",
    ]
    last = ticks[-1]
    assert last.status == "done" and last.tasks["t1"]["result"] == "tier 3 ok"
    assert last.usage["cost_usd"] == pytest.approx(2.0)


def test_failover_resets_to_primary_on_next_tool_turn() -> None:
    """After turn 1 succeeds on backup_1, turn 2 starts back on primary."""

    @tool
    def ping() -> str:
        return "pong"

    registry = make_py_call_handler([ping])
    seen_models: list[str] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        if eff["op"] == "py.call":
            return {eff["id"]: registry(eff["args"])}
        model = eff["args"]["body"]["model"]
        seen_models.append(model)
        if len(seen_models) == 1:
            return {eff["id"]: llm_http_err("turn1 primary blip")}
        if len(seen_models) == 2:
            tc = {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
            return {eff["id"]: llm_http_ok(None, tool_calls=[tc])}
        return {eff["id"]: llm_http_ok("back on primary")}

    with closing(open_db()) as conn:
        _seed_tier_models(conn)
        _add_llm(conn, config={"fallback_models": ["backup_1"]})
        registry.sync_to_db(conn, agent_id="assistant")
        ticks = list(
            run_kernel(conn, agent_id="assistant", input_data={"prompt": "go"}, sys_fn=fake_sys)
        )

    assert seen_models == ["m-primary", "m-backup-1", "m-primary"]
    assert ticks[-1].status == "done" and ticks[-1].tasks["t1"]["result"] == "back on primary"


def test_failover_exhaustion_cancelled_and_malformed_body() -> None:
    """Exhaustion retains indices, cancelled skips failover, and bad 200 body triggers failover."""
    with closing(open_db()) as conn:
        _seed_tier_models(conn)
        _add_llm(
            conn,
            "exhaust",
            config={"max_retries": 1, "fallback_models": ["backup_1"]},
        )
        _add_llm(conn, "cancel_me", config={"max_retries": 2, "fallback_models": ["backup_1"]})
        _add_llm(conn, "malformed", config={"fallback_models": ["backup_1"]})

        ex_models: list[str] = []

        def ex_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            m = effects[0]["args"]["body"]["model"]
            ex_models.append(m)
            return {effects[0]["id"]: llm_http_err(f"fail:{len(ex_models)}")}

        ex_ticks = list(run_kernel(conn, agent_id="exhaust", input_data={}, sys_fn=ex_sys))
        assert ex_models == ["m-primary", "m-primary", "m-backup-1", "m-backup-1"]
        assert ex_ticks[-1].status == "failed"
        assert ex_ticks[-1].tasks["t1"]["result"] == {"error": "fail:4"}
        assert ex_ticks[-1].tasks["t1"]["model_idx"] == 1
        assert ex_ticks[-1].tasks["t1"]["retries"] == 1

        cancel_calls = 0

        def cancel_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal cancel_calls
            cancel_calls += 1
            return {effects[0]["id"]: llm_http_err("cancelled")}

        c_ticks = list(run_kernel(conn, agent_id="cancel_me", input_data={}, sys_fn=cancel_sys))
        assert cancel_calls == 1 and c_ticks[-1].status == "failed"

        mal_models: list[str] = []

        def mal_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            m = effects[0]["args"]["body"]["model"]
            mal_models.append(m)
            if m == "m-primary":
                return {
                    effects[0]["id"]: {
                        "ok": True,
                        "value": {"status": 200, "headers": {}, "body": {"no_choices": True}},
                    }
                }
            return {effects[0]["id"]: llm_http_ok("parsed ok")}

        m_ticks = list(run_kernel(conn, agent_id="malformed", input_data={}, sys_fn=mal_sys))
        assert mal_models == ["m-primary", "m-backup-1"]
        assert m_ticks[-1].status == "done" and m_ticks[-1].tasks["t1"]["result"] == "parsed ok"


def test_parallel_and_subagent_failover() -> None:
    """Parallel sibling failover avoids fail-fast; sub-agent exhaust returns tool error."""
    with closing(open_db()) as conn:
        _seed_tier_models(conn)
        conn.execute("INSERT INTO agents (id, kind) VALUES ('par', 'parallel')")
        _add_llm(conn, "a", instruction="A")
        conn.execute("UPDATE agents SET output_key = 'out_a' WHERE id = 'a'")
        _add_llm(conn, "b", instruction="B", config={"fallback_models": ["backup_1"]})
        conn.execute("UPDATE agents SET output_key = 'out_b' WHERE id = 'b'")
        conn.execute(
            "INSERT INTO agent_children (parent_id, position, child_id)"
            " VALUES ('par', 0, 'a'), ('par', 1, 'b')"
        )

        def par_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for eff in effects:
                m = eff["args"]["body"]["model"]
                tag = eff["args"]["body"]["messages"][0]["content"]
                if tag == "B" and m == "m-primary":
                    out[eff["id"]] = llm_http_err("b primary err")
                else:
                    out[eff["id"]] = llm_http_ok(f"{tag}:{m}")
            return out

        p_ticks = list(run_kernel(conn, agent_id="par", input_data={}, sys_fn=par_sys))
        assert p_ticks[-1].status == "done"
        assert p_ticks[-1].tasks["t1"]["result"] == {
            "out_a": "A:m-primary",
            "out_b": "B:m-backup-1",
        }

        _add_llm(conn, "parent", instruction="PARENT")
        _add_llm(conn, "sub", instruction="SUB", config={"fallback_models": ["backup_1"]})
        conn.execute("INSERT INTO agent_subagents (agent_id, subagent_id) VALUES ('parent', 'sub')")
        parent_turns = 0
        seen_tool: list[str] = []

        def sub_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal parent_turns
            eff = effects[0]
            if eff["args"]["body"]["messages"][0]["content"] == "SUB":
                return {eff["id"]: llm_http_err("sub dead")}
            parent_turns += 1
            if parent_turns == 1:
                tc = {
                    "id": "cs",
                    "type": "function",
                    "function": {"name": "sub", "arguments": '{"prompt":"go"}'},
                }
                return {eff["id"]: llm_http_ok(None, tool_calls=[tc])}
            seen_tool.append(eff["args"]["body"]["messages"][-1]["content"])
            return {eff["id"]: llm_http_ok("parent ok")}

        s_ticks = list(run_kernel(conn, agent_id="parent", input_data={}, sys_fn=sub_sys))
        assert s_ticks[-1].status == "done"
        assert seen_tool == ['{"error":"sub dead"}']


def test_live_http_cross_provider_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live HTTP failover switches URL, auth_env, model_name, and pricing across providers."""
    monkeypatch.setenv("PRIMARY_KEY", "pk-placeholder")
    monkeypatch.setenv("BACKUP_KEY", "bk-placeholder")

    def primary_srv(
        _path: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        assert headers["authorization"] == "Bearer pk-placeholder"
        assert payload["model"] == "prov-a-model"
        return 500, {}, {"error": {"message": "provider A outage"}}

    def backup_srv(
        _path: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        assert headers["authorization"] == "Bearer bk-placeholder"
        assert payload["model"] == "prov-b-model"
        return (
            200,
            {},
            {
                "choices": [{"message": {"role": "assistant", "content": "from B"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 100},
            },
        )

    db_path = tmp_path / "failover.db"
    with (
        local_http_server(primary_srv, path_suffix="/v1") as (url_a, log_a),
        local_http_server(backup_srv, path_suffix="/v1") as (url_b, log_b),
    ):
        with closing(open_db(db_path)) as conn:
            seed_model(
                conn,
                "prov_a",
                model_name="prov-a-model",
                base_url=url_a,
                api_key_env="PRIMARY_KEY",
                config={"transport_retries": 0, "input_cost_per_1m": 50.0},
            )
            seed_model(
                conn,
                "prov_b",
                model_name="prov-b-model",
                base_url=url_b,
                api_key_env="BACKUP_KEY",
                config={"input_cost_per_1m": 5.0, "output_cost_per_1m": 10.0},
            )
            _add_llm(
                conn,
                model_id="prov_a",
                config={"fallback_models": ["prov_b"]},
            )
            conn.commit()
        res = run_agent(
            db_path, agent_id="assistant", input_data={"prompt": "hi"}, install_sigint=False
        )

    assert len(log_a) == 1 and len(log_b) == 1
    assert res.status == "done" and res.result == "from B"
    assert res.usage["cost_usd"] == pytest.approx(0.002)
    with closing(connect_db(db_path)) as conn:
        summary = conn.execute(
            "SELECT model_name, llm_calls FROM run_summary WHERE run_id = ?", (res.run_id,)
        ).fetchone()
        assert summary["model_name"] == "prov-a-model, prov-b-model"
        assert summary["llm_calls"] == 2
        tl = [
            r["effect_summary"]
            for r in conn.execute(
                "SELECT effect_summary FROM trace_timeline"
                " WHERE run_id = ? AND phase = 'effect' ORDER BY tick",
                (res.run_id,),
            ).fetchall()
        ]
        assert tl == ["e2 http.post(prov-a-model) -> err", "e3 http.post(prov-b-model) -> ok"]


@pytest.mark.parametrize(
    ("bad_fallbacks", "expected_kind"),
    [
        ("backup_1", "llm_invalid_config"),
        ([123], "llm_invalid_config"),
        ([""], "llm_invalid_config"),
        (["missing_model"], "agent_unknown_model"),
    ],
)
def test_fallback_validation_and_empty_array_allowed(
    bad_fallbacks: Any, expected_kind: str
) -> None:
    """views.sql rejects invalid fallback_models and unknown models while allowing []."""
    with closing(open_db()) as conn:
        _seed_tier_models(conn)
        _add_llm(conn, "ok_empty", config={"fallback_models": []})
        _add_llm(conn, "bad", config={"fallback_models": bad_fallbacks})
        assert conn.execute(
            "SELECT COUNT(*) FROM agent_definition_errors WHERE root_agent_id = 'ok_empty'"
        ).fetchone()[0] == 0
        errs = {
            (r["kind"], r["entity_id"])
            for r in conn.execute(
                "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = 'bad'"
            ).fetchall()
        }
        assert (expected_kind, "bad") in errs


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [("transport_retries", -1), ("transport_retries", True), ("max_concurrency", 0)],
)
def test_fallback_only_model_invalid_config_blocks_preflight(
    tmp_path: Path, field: str, bad_val: Any
) -> None:
    """model_invalid_config on a fallback-only model is surfaced in agent_definition_errors."""
    db_path = tmp_path / "fb_cfg.db"
    with closing(open_db(db_path)) as conn:
        seed_model(conn, "primary", model_name="m-p")
        seed_model(conn, "bad_fb", model_name="m-fb", config={field: bad_val})
        _add_llm(conn, model_id="primary", config={"fallback_models": ["bad_fb"]})
        conn.commit()
    with pytest.raises(ValueError, match="bad_fb"):
        run_agent(db_path, agent_id="assistant", install_sigint=False)


def test_explain_query_plan_stays_streaming_with_failover() -> None:
    """EXPLAIN QUERY PLAN keeps CO-ROUTINE with no top-level temp B-tree or materialize."""
    with closing(open_db()) as conn:
        _seed_tier_models(conn)
        _add_llm(conn, config={"max_retries": 1, "fallback_models": ["backup_1"]})
        conn.create_function("sys", 1, lambda _p: "{}")
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", load_kernel_sql())),
            {"agent_id": "assistant", "input": '{"prompt":"hi"}', "session_id": None},
        ).fetchall()
    top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
    assert "CO-ROUTINE" in top_level
    assert "USE TEMP B-TREE" not in top_level
    assert "MATERIALIZE" not in top_level
