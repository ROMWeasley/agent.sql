# agent.sql

An agent runtime built in native SQL (SQLite). Define agents, tools, and workflows declaratively with SQL, while the entire agent loop runs inside a kernel written as a single `WITH RECURSIVE` query.

Most "X in SQL" projects use SQL as a compute step driven by an outer Python or Bash `while` loop. Here, the entire kernel is written in pure SQL: the query *is* the loop, handling scheduling, routing, tool dispatch, sub-agents, retries, and stop conditions. Python is strictly a thin I/O shell for the things SQL physically cannot do: LLM HTTP calls, external tools, and user input.

## Why?

- **Why not?**
- Building yet another Python agent framework would be boring. So since SQLite's `WITH RECURSIVE` is Turing-complete, pushing an entire agent runtime into one query seems like a reasonable thing to do. Especially now that coding agents make it realistic to actually build, test, and maintain gnarly recursive SQL.

## How it works

The agent kernel is a deterministic state machine executed by one SQLite `WITH RECURSIVE` statement. Each row of the query is one **tick** carrying the run's state (tasks, pending I/O, completions, etc.), streamed back to the host as it runs:

- **One query per run:** The whole state machine runs inside `kernel.sql`.
- **One Python boundary:** Python injects a single `sys()` UDF that executes batched side effects concurrently and returns their results as JSON. Python only provides access to external I/O and tools; it is **not** involved in routing or the state machine itself.
- **Agents are rows:** Defining an agent, wiring sub-agents, or attaching tools is just an `INSERT` statement. The kernel query itself never changes.

Ticks alternate between pure-SQL **REDUCE** steps and batched **EFFECT** calls to `sys()`:

```text
SQLite (one WITH RECURSIVE query)                 Python host (thin I/O shell)
┌───────────────────────────────────────────┐
│  REDUCE (pure SQL: sched, llm_step,       │
│  call_step, step, fanout)                 │
│  pick runnable task, update state,        │
│  queue I/O requests into `pending`        │
└─────┬─────────────────────────────────────┘
      │ when tasks          ▲ next tick
      ▼ need I/O            │ (until halt)
┌───────────────────────────┴───────────────┐  batch  ┌───────────────────────────┐
│  EFFECT (1 UDF call: effect)              ├────────►│  sys(pending)             │
│  merge results into `completions`         │◄────────┤  LLM / tools / MCP / I/O  │
└───────────────────────────────────────────┘  JSON   └───────────────────────────┘
```

### Under the hood

At any point in a run, the entire state sits in a single relational row: the *world* $w_t$. Each row produced by the recursive CTE is one *tick*. The kernel (state machine) is a pure transition function

$$
\delta : (w_t,\ c_t) \mapsto (w_{t+1},\ e_{t+1})
$$

where $w_t$ is the state at tick $t$, $c_t$ are the I/O completions available at tick $t$, and $e_{t+1}$ are the effects requested next.

Since SQL cannot execute LLM calls, run external tools, or interact with the user on its own, the single Python function `sys()` acts as a black-box oracle $\mathcal{O}$ that turns requested effects into completions (I/O results, not to be confused with LLM text completions):

$$
\mathcal{O} : e \mapsto c
$$

Because $\delta$ is pure, recording $c$ in an `effects` table is enough to replay, recover, or test any run deterministically without calling an LLM.

In SQLite, this state machine is expressed as one compound `WITH RECURSIVE` query. Each `world` row carries a `phase` field (`sched`, `llm_step`, `call_step`, `step`, `fanout`, `effect`, or `halt`), and every `UNION ALL` branch filters on `WHERE phase = ...` so at most one branch fires per tick:

```sql
WITH RECURSIVE world(tick, phase, active_task, tasks, pending, completions, ...) AS (
    -- Tick 0 (anchor): seed initial world and root task from `agents`
    SELECT 0, 'sched', NULL, init_tasks, '[]', '{}', ...
    FROM agents WHERE id = :agent_id

    UNION ALL

    -- 1. REDUCE (sched): check stops/limits, pick next runnable task, or trigger I/O
    SELECT tick + 1, next_phase, picked_task, tasks, pending, completions, ...
    FROM world WHERE phase = 'sched'

    UNION ALL

    -- 2. REDUCE (llm_step): queue llm.chat/tools, spawn sub-agents, or consume results
    SELECT tick + 1, 'sched', NULL, updated_tasks, updated_pending, completions, ...
    FROM world WHERE phase = 'llm_step'

    UNION ALL

    -- 3. REDUCE (call_step): queue deterministic tool, io.emit, or human.ask calls
    SELECT tick + 1, 'sched', NULL, updated_tasks, updated_pending, completions, ...
    FROM world WHERE phase = 'call_step'

    UNION ALL

    -- 4. REDUCE (step): advance sequential, router, or loop children and collect scope
    SELECT tick + 1, 'sched', NULL, updated_tasks, pending, completions, ...
    FROM world WHERE phase = 'step'

    UNION ALL

    -- 5. REDUCE (fanout): spawn parallel/map children, cancel on error, or join results
    SELECT tick + 1, next_phase, next_active, updated_tasks, pending, completions, ...
    FROM world WHERE phase = 'fanout'

    UNION ALL

    -- 6. EFFECT (the only impure branch): run all queued effects in one sys() batch
    SELECT tick + 1, 'sched', NULL, tasks, '[]', merge(completions, sys(pending)), ...
    FROM world WHERE phase = 'effect'
)
SELECT * FROM world;
```

How the loop runs step by step:

1. **Anchor (`tick = 0`):** Seeds the initial `world` row from the `agents` table with `phase = 'sched'`.
2. **`sched`:** Evaluates stop conditions and picks the next runnable task. When nothing can advance in pure SQL and `pending` is non-empty, it switches to `phase = 'effect'`.
3. **`llm_step` / `call_step` / `step` / `fanout`:** Pure SQL updates task state, spawns or joins child tasks, queues new effect requests into `pending` (or consumes results from `completions`), and returns to `phase = 'sched'`.
4. **`effect`:** Calls `sys(pending)` once for the entire batch, merges the returned JSON results into `completions`, clears `pending`, and returns to `phase = 'sched'`.
5. **`halt`:** Once the root task finishes (or hits an error or limit), `sched` emits a row with `phase = 'halt'`. Because no `UNION ALL` branch matches `WHERE phase = 'halt'`, recursion stops automatically and the query ends.

With just this loop and `sys()`, almost everything else (parallel sub-agents, routing, retries, budgets, or tool permissions) can be built in pure SQL.

For the full design (task map, composite agents, WAL concurrency, replay, and SQLite details), see [docs/architecture.md](docs/architecture.md) and [docs/ideas.md](docs/ideas.md).

## Try it & Examples

Run a complete multi-agent workflow right away with the included offline mock server ([examples/mock_llm.py](examples/mock_llm.py)), or pass `--live` to use a real endpoint from [examples/models.sql](examples/models.sql):

```bash
./examples/01_draft_review_loop/run.sh          # offline mock (no API key needed)
./examples/01_draft_review_loop/run.sh --live   # live LLM (see examples/models.sql)
```

See [examples/README.md](examples/README.md) for all runnable workflows, Mermaid diagrams, collapsible `workflow.sql` definitions, and full live outputs:

| Example | What it shows |
|---|---|
| [01 - Draft & Review Loop](examples/01_draft_review_loop/README.md) | `sequential`, `loop` (`until` + `max_iterations`), `call`/`io.emit`, `{key}` templates, cost & turn caps, `replay` |
| [02 - Triage, Parallel Review & Map Fan-out](examples/02_triage_and_fanout/README.md) | `router`, `parallel` batching, `map`, multi-model routing (`default` vs `strong`), Python `@tool` with `$ref` |
| [03 - Self-Inspecting SQL Agent](examples/03_self_inspector/README.md) | Read-only `sql.query` tools defined in SQL over WAL + multi-turn `--session` |
| [04 - MCP Approval Gate & Dynamic Sub-Agents](examples/04_mcp_and_subagents/README.md) | Least-privilege stdio MCP (`discover` + `mcp.call`), `agent_subagents`, `human.ask`, deterministic approval `router` |

From [02 - Triage, Parallel Review & Map Fan-out](examples/02_triage_and_fanout/README.md), showing batched parallel `llm.chat` calls (`3319ms` of effect work finished in `2063ms` wall time) followed by read-only deterministic replay:

```console
$ uv run agent-sql --db "$DB" trace
run #1  agent=triage_request  model=-  status=done  tokens=1963  effects=8 (3319ms)  wall=2063ms
──────────────────────────────────────────────────────────────────────────────
  t5   effect   e3 llm.chat -> ok (272ms)
  ...
  t27  effect   e10 llm.chat -> ok, e11 llm.chat -> ok, e12 llm.chat -> ok (652ms)
  ...
  t48  effect   e16 llm.chat -> ok, e17 llm.chat -> ok (527ms)
  ...
  t62  effect   e19 llm.chat -> ok (612ms)
  t76  effect   e21 py.call(format_triage_report) -> ok (0ms)
  t82  halt     done

$ uv run agent-sql --db "$DB" replay
ok  run #1  agent=triage_request  status=done  ticks=83  effects=8  trace=83 (8 ckpt)
```

Minimal standalone CLI flow:

```bash
export GEMINI_API_KEY="your-key"
DB=agent.db

uv run agent-sql --db "$DB" sql -f examples/models.sql
uv run agent-sql --db "$DB" sql "
INSERT INTO agents (id, kind, model_id, instruction)
VALUES ('assistant', 'llm', 'default', 'Answer clearly and concisely.');
"
uv run agent-sql --db "$DB" check
uv run agent-sql --db "$DB" run assistant "Explain recursive CTEs in two sentences." --stream
uv run agent-sql --db "$DB" trace
uv run agent-sql --db "$DB" replay
```
