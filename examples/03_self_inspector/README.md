# 03 - Self-Inspecting SQL Agent

A **100% pure-SQL** example (zero Python files in this folder) where an agent analyzes its own past runs using read-only SQL tools stored right inside the tools table. Each tool executes on an isolated read-only connection restricted by SQLite's authorizer, and follow-up questions continue cleanly across turns using `--session`.

```mermaid
flowchart LR
    u(["User prompt<br/>(--session audit-1)"]) --> ins["inspector (llm)<br/>model: default"]
    ins <--> t1["recent_runs<br/>(sql.query)"]
    ins <--> t2["effect_breakdown<br/>(sql.query)"]
    ins <--> t3["slowest_runs<br/>(sql.query)"]
    t1 & t2 & t3 --> db[("Read-only views:<br/>run_summary, effects")]
    ins --> out(["Answer + persisted<br/>session transcript"])
```

## Quick run (one command)

```bash
./examples/03_self_inspector/run.sh          # offline mock server (no API key needed)
./examples/03_self_inspector/run.sh --live   # real LLM from examples/models.sql
```

Set `MOCK_LLM_PORT` if port 8765 is already in use.

## Step-by-step CLI commands

Point `DB` at an existing database (like `demo02.db` or `demo01.db`) to inspect real past runs right away, or start fresh and seed one run first.

```bash
DB=demo02.db

# 1. Load the pure-SQL tool server, tools, and agent, then validate
uv run agent-sql --db "$DB" sql -f examples/03_self_inspector/workflow.sql
uv run agent-sql --db "$DB" check

# 2. Turn 1: inspect recorded runs and effect timings
uv run agent-sql --db "$DB" run inspector \
    "Which runs have happened so far, and what is the effect breakdown?" \
    --session audit-1 --stream

# 3. Turn 2: continue the same session (prior messages restored from runs.messages)
uv run agent-sql --db "$DB" run inspector \
    "Give a one-sentence takeaway from those numbers." \
    --session audit-1 --stream

# 4. Query session runs and inspect the trace
uv run agent-sql --db "$DB" sql \
    "SELECT run_id, agent_id, session_id, status, ticks, effect_count, tokens, wall_ms FROM run_summary WHERE session_id = 'audit-1' ORDER BY run_id DESC;"
uv run agent-sql --db "$DB" trace
```

<details>
<summary>Example output (run + sessions + trace)</summary>

```console
$ uv run agent-sql --db "$DB" check
ok (14 agents, 2 models, 4 tools)

$ uv run agent-sql --db "$DB" run inspector \
    "Which runs have happened so far, and what is the effect breakdown?" \
    --session audit-1 --stream
  tick 3   effect  http.post(gemini-4-helium)
  tick 9   effect  sql.query(recent_runs)
  tick 15  effect  http.post(gemini-4-helium)
  tick 21  effect  sql.query(effect_breakdown)
  tick 27  effect  http.post(gemini-4-helium)
  tick 31  done  tokens=1404  wall=1249ms
**Recent runs**

| Run ID | Agent ID        | Session ID | Status  | Tokens used | Wall time (ms) | Effects |
|--------|-----------------|------------|---------|-------------|----------------|---------|
| 2      | inspector       | audit-1    | running | 0           | 0              | 1 |
| 1      | triage_request  | –          | done    | 1 963       | 2 063          | 8 |

**Effect breakdown**

| Operation | Calls | Total time (ms) | Failures |
|-----------|-------|-----------------|----------|
| http.post | 9     | 4 015           | 0 |
| sql.query | 1     | 1               | 0 |
| py.call   | 1     | 0               | 0 |

These are all runs and effects recorded so far.

$ uv run agent-sql --db "$DB" run inspector \
    "Give a one-sentence takeaway from those numbers." \
    --session audit-1 --stream
  tick 3   effect  http.post(gemini-4-helium)
  tick 7   done  tokens=783  wall=562ms
The system has completed just one finished run (≈2 s, 1.9 k tokens) while executing nine LLM calls (≈4 s total) and only a handful of other lightweight operations, indicating minimal processing so far with no failures.

$ uv run agent-sql --db "$DB" sql \
    "SELECT run_id, agent_id, session_id, status, ticks, effect_count, tokens, wall_ms FROM run_summary WHERE session_id = 'audit-1' ORDER BY run_id DESC;"
run_id  agent_id   session_id  status  ticks  effect_count  tokens  wall_ms
───────────────────────────────────────────────────────────────────────────
3       inspector  audit-1     done    8      1             783     562
2       inspector  audit-1     done    32     5             1404    1249

$ uv run agent-sql --db "$DB" trace
run #3  agent=inspector  session=audit-1  model=openai/gpt-oss-120b  status=done  tokens=783  effects=1 (562ms)  wall=562ms
──────────────────────────────────────────────────────────────────────────────
  t0   sched
  t1   llm_step task=t1
  t3   effect   e2 http.post(gemini-4-helium) -> ok (562ms)
  t5   llm_step task=t1
  t7   halt     done
──────────────────────────────────────────────────────────────────────────────
result: The system has completed just one finished run (≈2 s, 1.9 k tokens) while executing nine LLM calls (≈4 s total) and only a handful of other lightweight operations, indicating minimal processing so far with no failures.
```

*In Turn 1, `recent_runs` reads its own `running` row (`run_id=2`) live over SQLite WAL while the kernel query is still open; Turn 2 answers in one LLM call with zero extra tool calls because `--session audit-1` restores the prior transcript.*

</details>

[workflow.sql](workflow.sql) holds the entire agent **and** all three tools; no Python files exist in this directory at all. Once loaded, `agent-sql run inspector ...` executes the tool loop and session restore inside the single recursive SQL query ([src/agent_sql/kernel/kernel.sql](../../src/agent_sql/kernel/kernel.sql)), while each `sql.query` effect runs on a separate read-only, authorizer-restricted connection with no access to `sys()` or non-observability tables.

<details>
<summary>View workflow.sql</summary>

```sql
-- 03_self_inspector: 100% pure SQL agent that inspects its own past runs.
-- Zero Python files in this folder — even the tools are read-only SQL queries.
-- Requires model 'default' (examples/models.sql or examples/models_mock.sql).

-- Empty config uses the default read-only allowlist:
-- runs, trace, effects, run_summary, and trace_timeline.
INSERT OR REPLACE INTO tool_servers (id, kind, config)
VALUES ('obs_sql', 'sql', '{}');

INSERT OR REPLACE INTO tools (server_id, name, description, input_schema, body)
VALUES (
    'obs_sql',
    'recent_runs',
    'List the most recent agent runs with status, token usage, and wall time.',
    '{"type": "object", "properties": {"limit": {"type": "integer", "description": "Max rows to return"}}, "required": ["limit"]}',
    'SELECT run_id, agent_id, session_id, status, tokens, wall_ms, effect_count FROM run_summary ORDER BY run_id DESC LIMIT :limit'
);

INSERT OR REPLACE INTO tools (server_id, name, description, input_schema, body)
VALUES (
    'obs_sql',
    'effect_breakdown',
    'Summarize executed effects by op with call counts, total duration (ms), and failures.',
    '{"type": "object", "properties": {}}',
    'SELECT op, COUNT(*) AS calls, COALESCE(SUM(CAST(json_extract(completion, ''$.meta.ms'') AS INTEGER)), 0) AS total_ms, SUM(CASE WHEN json_type(completion, ''$.ok'') != ''true'' THEN 1 ELSE 0 END) AS failures FROM effects GROUP BY op ORDER BY calls DESC'
);

INSERT OR REPLACE INTO tools (server_id, name, description, input_schema, body)
VALUES (
    'obs_sql',
    'slowest_runs',
    'Return the slowest recorded runs ordered by wall_ms descending.',
    '{"type": "object", "properties": {"limit": {"type": "integer", "description": "Max rows to return"}}, "required": ["limit"]}',
    'SELECT run_id, agent_id, status, tokens, llm_calls, tool_calls, wall_ms FROM run_summary ORDER BY wall_ms DESC LIMIT :limit'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'inspector',
    'llm',
    'default',
    'You are a database observability assistant. Use your read-only SQL tools to inspect past agent runs, token usage, and effect timings, then answer concisely with concrete numbers.',
    NULL,
    '{"max_turns": 6}'
);

-- Wildcard binding (tool_name = NULL) exposes every tool on obs_sql to inspector.
INSERT OR IGNORE INTO agent_tools (agent_id, server_id, tool_name)
VALUES ('inspector', 'obs_sql', NULL);
```

</details>

---
Previous: [02 - Triage, Parallel Review & Map Fan-out](../02_triage_and_fanout/README.md) | Next: [04 - MCP Approval Gate & Dynamic Sub-Agents](../04_mcp_and_subagents/README.md)
