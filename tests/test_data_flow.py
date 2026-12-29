"""Tests for scoped data flow: render() templates and top-level $ref resolution."""

import json
import sqlite3
from contextlib import closing
from typing import Any

import pytest

from agent_sql.host.db import open_db
from agent_sql.host.render import render_template
from agent_sql.host.runner import load_kernel_sql, run_kernel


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
) -> None:
    conn.execute(
        "INSERT INTO agent_children (parent_id, position, child_id) VALUES (?, ?, ?)",
        (parent_id, position, child_id),
    )


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _add_tool(conn: sqlite3.Connection, name: str = "echo") -> None:
    conn.execute("INSERT OR IGNORE INTO tool_servers (id, kind) VALUES ('python', 'python')")
    conn.execute("INSERT OR IGNORE INTO tools (server_id, name) VALUES ('python', ?)", (name,))


@pytest.mark.parametrize(
    ("template", "scope", "expected"),
    [
        ("Hello {name}!", {"name": "Ada"}, "Hello Ada!"),
        ("{my-key_1}", {"my-key_1": "ok"}, "ok"),
        ("Note: {review.notes}", {"review": {"notes": "lgtm"}}, "Note: lgtm"),
        (
            "{items[0]}:{matrix[1][0].name}",
            {"items": ["x"], "matrix": [[], [{"name": "y"}]]},
            "x:y",
        ),
        ("n={n} t={t} f={f} z={z} r={r}", {"n": None, "t": True, "f": False, "z": 0, "r": 3.5},
         "n=null t=true f=false z=0 r=3.5"),
        ("obj={o} arr={a}", {"o": {"k": 1}, "a": [1, True]}, 'obj={"k":1} arr=[1,true]'),
        ("keep {missing} and {review.none}", {"review": {}}, "keep {missing} and {review.none}"),
        ("oob {items[2]} str {s[0]} dict {d[0]}", {"items": [1], "s": "ab", "d": {"0": "x"}},
         "oob {items[2]} str {s[0]} dict {d[0]}"),
        ('Return {"verdict": "approved"}', {"verdict": "no"}, 'Return {"verdict": "approved"}'),
        ('Nested {"outer": {"inner": 1}}', {"inner": 2}, 'Nested {"outer": {"inner": 1}}'),
        ('Mixed {"a": {x}}', {"x": 7}, 'Mixed {"a": 7}'),
        ("{{name}} {{absent}}", {"name": "Ada"}, "{name} {absent}"),
        ("{a}", {"a": "{b}", "b": "SECRET"}, "{b}"),
        ("plain text", {"a": 1}, "plain text"),
        (None, {"a": 1}, None),
    ],
)
def test_render_template_and_sqlite_udf(
    template: str | None,
    scope: dict[str, Any],
    expected: str | None,
) -> None:
    """render() matches in direct Python and SQLite deterministic UDF calls."""
    scope_json = json.dumps(scope)
    assert render_template(template, scope_json) == expected
    with closing(open_db()) as conn:
        row = conn.execute("SELECT render(?, ?)", (template, scope_json)).fetchone()
        assert row[0] == expected


@pytest.mark.parametrize("bad_scope", [None, "not-json", "[1,2]", "42", '"str"'])
def test_render_invalid_or_non_object_scope_leaves_placeholders(bad_scope: str | None) -> None:
    """Invalid or non-object scope_json never raises and leaves {path} untouched."""
    with closing(open_db()) as conn:
        assert conn.execute("SELECT render('hi {x}', ?)", (bad_scope,)).fetchone()[0] == "hi {x}"


def test_render_all_five_kernel_sites() -> None:
    """render() applies to root llm, subagent, sequential, map, human, and io.emit instructions."""
    seen: list[tuple[str, Any]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eff in effects:
            op = eff["op"]
            if op == "llm.chat":
                msgs = eff["args"]["messages"]
                seen.append(("llm", msgs))
                out[eff["id"]] = {"ok": True, "value": {"content": "ok"}}
            elif op == "human.ask":
                seen.append(("human", eff["args"]["prompt"]))
                out[eff["id"]] = {"ok": True, "value": "ans"}
            elif op == "io.emit":
                seen.append(("emit", eff["args"]["text"]))
                out[eff["id"]] = {"ok": True, "value": None}
        return out

    with closing(open_db()) as conn:
        # 1. Root llm: instruction rendered, input.prompt untouched; empty result omits system msg.
        _add_agent(conn, "root_llm", "llm", instruction="Topic: {topic} / {missing}")
        _add_agent(conn, "empty_llm", "llm", instruction="{empty}")
        list(
            run_kernel(
                conn,
                agent_id="root_llm",
                input_data={"topic": "SQL", "prompt": "Literal {topic}"},
                sys_fn=fake_sys,
            )
        )
        list(
            run_kernel(
                conn,
                agent_id="empty_llm",
                input_data={"empty": "", "prompt": "hi"},
                sys_fn=fake_sys,
            )
        )

        # 2. Dynamic llm sub-agent rendered from tool call arguments.
        _add_agent(conn, "parent_llm", "llm", instruction="Boss")
        _add_agent(conn, "worker_llm", "llm", instruction="Role: {role}")
        conn.execute(
            "INSERT INTO agent_subagents (agent_id, subagent_id)"
            " VALUES ('parent_llm', 'worker_llm')"
        )
        turn = 0

        def sub_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal turn
            eff = effects[0]
            turn += 1
            if turn == 1:
                return {
                    eff["id"]: {
                        "ok": True,
                        "value": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "worker_llm",
                                        "arguments": '{"role":"critic","prompt":"go"}',
                                    },
                                }
                            ],
                        },
                    }
                }
            seen.append(("sub_llm", eff["args"]["messages"]))
            return {eff["id"]: {"ok": True, "value": {"content": "done"}}}

        list(run_kernel(conn, agent_id="parent_llm", input_data={}, sys_fn=sub_sys))

        # 3 & 4 & 5. sequential -> llm, map -> llm, human (instruction & config.prompt), io.emit.
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "ask_i", "human", instruction="Ask about {topic}?", output_key="ans")
        _add_agent(
            conn,
            "ask_c",
            "human",
            config={"prompt": "Confirm {ans}?"},
            output_key="conf",
        )
        _add_agent(conn, "ask_u", "human", output_key="raw")
        _add_agent(conn, "step_llm", "llm", instruction="Summary of {ans}/{conf}", output_key="sum")
        _add_agent(conn, "mapper", "map", config={"over": "$.items"}, output_key="mapped")
        _add_agent(conn, "map_llm", "llm", instruction="Item={item} Shared={topic}")
        _add_agent(conn, "emit", "call", config={"op": "io.emit"}, instruction="Done: {sum}")
        _add_child(conn, "mapper", 0, "map_llm")
        for pos, cid in enumerate(("ask_i", "ask_c", "ask_u", "step_llm", "mapper", "emit")):
            _add_child(conn, "pipe", pos, cid)

        list(
            run_kernel(
                conn,
                agent_id="pipe",
                input_data={"topic": "CTE", "items": ["a", "b"], "prompt": "User {topic}"},
                sys_fn=fake_sys,
            )
        )

    assert ("llm", [{"role": "system", "content": "Topic: SQL / {missing}"},
                    {"role": "user", "content": "Literal {topic}"}]) in seen
    assert ("llm", [{"role": "user", "content": "hi"}]) in seen
    assert ("sub_llm", [{"role": "system", "content": "Role: critic"},
                        {"role": "user", "content": "go"}]) in seen
    assert ("human", "Ask about CTE?") in seen
    assert ("human", "Confirm ans?") in seen
    assert ("human", "User {topic}") in seen
    assert ("llm", [{"role": "system", "content": "Summary of ans/ans"},
                    {"role": "user", "content": "User {topic}"}]) in seen
    assert ("llm", [{"role": "system", "content": "Item=a Shared=CTE"},
                    {"role": "user", "content": "User {topic}"}]) in seen
    assert ("llm", [{"role": "system", "content": "Item=b Shared=CTE"},
                    {"role": "user", "content": "User {topic}"}]) in seen
    assert ("emit", "Done: ok") in seen


def test_render_keeps_coroutine_plan_and_jsonb_contexts() -> None:
    """EXPLAIN QUERY PLAN stays CO-ROUTINE and contexts stays JSONB blob with render()."""
    base_sql = load_kernel_sql()
    outer = (
        "SELECT tick, seq, status, phase, active_task, tasks,"
        " json(contexts) AS contexts, pending, completions, usage\nFROM world;"
    )
    probe = base_sql.replace(outer, "SELECT typeof(contexts) AS ctx_type, status FROM world;")

    with closing(open_db()) as conn:
        _add_agent(conn, "pipe", "sequential")
        _add_agent(conn, "s1", "llm", instruction="Hi {topic}", output_key="r1")
        _add_agent(conn, "s2", "call", config={"op": "io.emit"}, instruction="Out: {r1}")
        _add_child(conn, "pipe", 0, "s1")
        _add_child(conn, "pipe", 1, "s2")
        conn.create_function(
            "sys",
            1,
            lambda p: json.dumps(
                {e["id"]: {"ok": True, "value": {"content": "ok"}} for e in json.loads(p)}
            ),
        )
        plan = conn.execute(
            "\n".join(("EXPLAIN QUERY PLAN", base_sql)),
            {"agent_id": "pipe", "input": '{"topic":"sql"}'},
        ).fetchall()
        top_level = "\n".join(row["detail"] for row in plan if row["parent"] == 0)
        assert "CO-ROUTINE" in top_level
        assert "USE TEMP B-TREE" not in top_level
        assert "MATERIALIZE" not in top_level

        rows = conn.execute(probe, {"agent_id": "pipe", "input": '{"topic":"sql"}'}).fetchall()
        assert all(r["ctx_type"] == "blob" for r in rows)
        assert rows[-1]["status"] == "done"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        True,
        False,
        0,
        42,
        3.14,
        "hello",
        '{"a":1}',
        [1, None, True, False],
        {"k": None, "b": True, "f": False},
    ],
)
def test_call_ref_and_literal_preserve_strict_json_types(payload: Any) -> None:
    """Both $ref lookups and literal arguments preserve strict JSON types in call steps."""
    seen: list[dict[str, Any]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(effects[0]["args"]["arguments"])
        return {effects[0]["id"]: {"ok": True, "value": "ok"}}

    with closing(open_db()) as conn:
        _add_tool(conn, "echo")
        _add_agent(
            conn,
            "c",
            "call",
            config={"tool": "echo", "arguments": {"from_ref": {"$ref": "$.v"}, "lit": payload}},
        )
        ticks = list(run_kernel(conn, agent_id="c", input_data={"v": payload}, sys_fn=fake_sys))

    assert ticks[-1].status == "done"
    assert len(seen) == 1
    assert _strict_equal(seen[0]["from_ref"], payload)
    assert _strict_equal(seen[0]["lit"], payload)


def test_call_ref_nested_mix_defaults_missing_and_io_emit() -> None:
    """Top-level $ref supports nested paths, defaults, null override, io.emit, and fails missing."""
    seen: list[tuple[str, dict[str, Any]]] = []

    def fake_sys(effects: list[dict[str, Any]]) -> dict[str, Any]:
        eff = effects[0]
        body = eff["args"]["arguments"] if eff["op"] == "py.call" else eff["args"]
        seen.append((eff["op"], body))
        return {eff["id"]: {"ok": True, "value": "ok"}}

    with closing(open_db()) as conn:
        _add_tool(conn, "echo")
        _add_agent(
            conn,
            "mixed",
            "call",
            config={
                "tool": "echo",
                "arguments": {
                    "text": {"$ref": "$.payload.items[1].text"},
                    "present_null": {"$ref": "$.n", "default": "fallback"},
                    "def_null": {"$ref": "$.missing_a", "default": None},
                    "def_false": {"$ref": "$.missing_b", "default": False},
                    "def_obj": {"$ref": "$.missing_c", "default": {"k": 1}},
                    "lang": "en",
                    "nested": {"inner": {"$ref": "$.nope"}},
                },
            },
        )
        _add_agent(
            conn,
            "emit_ref",
            "call",
            config={"op": "io.emit", "arguments": {"text": {"$ref": "$.msg"}, "tag": "t"}},
        )
        _add_agent(conn, "empty_args", "call", config={"tool": "echo", "arguments": {}})
        _add_agent(
            conn,
            "missing_ref",
            "call",
            config={"tool": "echo", "arguments": {"x": {"$ref": "$.nope.here"}}},
        )

        data = {"payload": {"items": [{"text": "zero"}, {"text": "one"}]}, "n": None, "msg": "hi"}
        for aid in ("mixed", "emit_ref", "empty_args"):
            assert list(run_kernel(conn, agent_id=aid, input_data=data, sys_fn=fake_sys))[
                -1
            ].status == "done"

        miss_calls = 0

        def no_sys(_effects: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal miss_calls
            miss_calls += 1
            return {}

        miss = list(run_kernel(conn, agent_id="missing_ref", input_data=data, sys_fn=no_sys))

    assert seen[0] == (
        "py.call",
        {
            "text": "one",
            "present_null": None,
            "def_null": None,
            "def_false": False,
            "def_obj": {"k": 1},
            "lang": "en",
            "nested": {"inner": {"$ref": "$.nope"}},
        },
    )
    assert seen[0][1]["def_false"] is False
    assert seen[1] == ("io.emit", {"text": "hi", "tag": "t"})
    assert seen[2] == ("py.call", {})
    assert miss_calls == 0
    assert miss[-1].status == "failed"
    assert '"x"' in miss[-1].tasks["t1"]["result"]["error"]
    assert "$.nope.here" in miss[-1].tasks["t1"]["result"]["error"]


@pytest.mark.parametrize(
    "bad_arg",
    [
        {"$ref": None},
        {"$ref": 123},
        {"$ref": "draft"},
        {"$ref": '$.a"b'},
        {"$ref": "$.a\\b"},
        {"$ref": "$."},
        {"$ref": "$.a..b"},
        {"$ref": "$.a[0"},
        {"$ref": "$.a[]"},
        {"$ref": "$.a[x]"},
        {"$ref": "$.x", "extra": 1},
    ],
)
def test_call_invalid_ref_caught_in_view_and_kernel(bad_arg: dict[str, Any]) -> None:
    """definition_errors, agent_definition_errors, and bypassed run_kernel reject invalid $ref."""
    calls: list[Any] = []
    with closing(open_db()) as conn:
        _add_tool(conn, "echo")
        _add_agent(conn, "bad_call", "call", config={"tool": "echo", "arguments": {"a": bad_arg}})
        _add_agent(conn, "wrap", "sequential")
        _add_child(conn, "wrap", 0, "bad_call")

        errs = conn.execute(
            "SELECT kind, message FROM definition_errors WHERE entity_id = 'bad_call'"
        ).fetchall()
        assert [r["kind"] for r in errs] == ["call_invalid_config"]
        scoped = conn.execute(
            "SELECT kind, entity_id FROM agent_definition_errors WHERE root_agent_id = 'wrap'"
        ).fetchall()
        assert [(r["kind"], r["entity_id"]) for r in scoped] == [
            ("call_invalid_config", "bad_call")
        ]

        ticks = list(
            run_kernel(
                conn,
                agent_id="bad_call",
                input_data={"x": 1},
                sys_fn=lambda e: (calls.append(e), {})[1],
            )
        )
    assert calls == []
    assert ticks[-1].status == "failed"
    assert "$ref" in ticks[-1].tasks["t1"]["result"]["error"]
