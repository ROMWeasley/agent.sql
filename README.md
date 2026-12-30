# agent.sql

An agent framework where the entire agent loop runs inside a single SQLite `WITH RECURSIVE` query.

Most "X in SQL" projects use SQL as a compute step driven by an outer Python or Bash `while` loop. Here, the query *is* the loop. Routing, tool calls, sub-agents, retries, and stop conditions all happen in SQL. Python only handles the things SQL physically cannot do: LLM requests, execution of external tools, and talking to the user.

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

    -- 1. REDUCE (sched): check stop/limit conditions, pick next runnable task, or trigger I/O
    SELECT tick + 1, next_phase, picked_task, tasks, pending, completions, ...
    FROM world WHERE phase = 'sched'

    UNION ALL

    -- 2. REDUCE (llm_step): advance LLM task, queue llm.chat / tool calls into `pending`
    --    or spawn bound sub-agent tasks, then consume results and prune sub-agent contexts
    SELECT tick + 1, 'sched', NULL, updated_tasks, updated_pending, completions, ...
    FROM world WHERE phase = 'llm_step'

    UNION ALL

    -- 3. REDUCE (call_step): validate and queue deterministic tool, io.emit, or human.ask calls,
    --    or consume finished results from `completions`
    SELECT tick + 1, 'sched', NULL, updated_tasks, updated_pending, completions, ...
    FROM world WHERE phase = 'call_step'

    UNION ALL

    -- 4. REDUCE (step): spawn the next child task for a composite agent (sequential,
    --    router, or loop), collect its result into the parent scope under output_key,
    --    and prune child contexts
    SELECT tick + 1, 'sched', NULL, updated_tasks, pending, completions, ...
    FROM world WHERE phase = 'step'

    UNION ALL

    -- 5. REDUCE (fanout): spawn parallel/map children one per tick, fail-fast cancel
    --    descendants on error, or ordered-join results into scope/array and prune contexts
    SELECT tick + 1, next_phase, next_active, updated_tasks, pending, completions, ...
    FROM world WHERE phase = 'fanout'

    UNION ALL

    -- 6. EFFECT (the only impure branch): execute all queued effects in one sys() batch
    SELECT tick + 1, 'sched', NULL, tasks, '[]', merge(completions, sys(pending)), ...
    FROM world WHERE phase = 'effect'
)
SELECT * FROM world;
```

How the loop runs step by step:

1. **Anchor (`tick = 0`):** Seeds the initial `world` row from the `agents` table with `phase = 'sched'`.
2. **`sched`:** Evaluates stop conditions (skipping tasks with `failed`/`cancelled` ancestors, and waking `parallel`/`map` parents immediately on any failed child) and picks the next runnable task (`phase = 'llm_step'`, `'call_step'`, `'step'`, or `'fanout'`). Once no task can advance in pure SQL and `pending` is non-empty, it switches to `phase = 'effect'`.
3. **`llm_step` / `call_step` / `step` / `fanout`:** Pure SQL updates task state/messages, spawns or joins child tasks for composite agents (propagating `output_key` into parent `scope`, collecting ordered arrays for `map`, and cancelling descendants fail-fast on `parallel`/`map` errors), appends new effect requests (`llm.chat`, `py.call`, `sql.query`, `mcp.call`, `io.emit`, `human.ask`, ...) to `pending` or consumes settled results from `completions`, and returns to `phase = 'sched'`.
4. **`effect`:** Calls `sys(pending)` once for the entire batch, merges the returned JSON results into `completions`, clears `pending`, and returns to `phase = 'sched'`.
5. **`halt`:** Once the root task finishes (or hits an error or `max_ticks`), `sched` emits a row with `phase = 'halt'`. Because no `UNION ALL` branch matches `WHERE phase = 'halt'`, recursion stops automatically and the query ends.

With just this loop and `sys()`, almost everything else (parallel sub-agents, routing, retries, budgets, or tool permissions) can be built in pure SQL.

For the full design (task map, composite agents, WAL concurrency, replay, and SQLite details), see [`docs/architecture.md`](docs/architecture.md).

## Usage (`v0`)

Define a model and an agent with SQL, attach Python `@tool` functions, and run the query:

```bash
export GEMINI_API_KEY="your-key"

uv run agent-sql sql "
INSERT INTO models (id, provider, model_name, base_url, api_key_env)
VALUES ('gemini', 'google', 'gemini-4-helium',
        'https://generativelanguage.googleapis.com/v1beta/openai', 'GEMINI_API_KEY');

INSERT INTO agents (id, kind, model_id, instruction)
VALUES ('assistant', 'llm', 'gemini', 'Answer clearly and use tools when needed.');
"

uv run agent-sql check
uv run agent-sql run assistant "Check 19 + 23" --tools tools.py --bind-tools --stream
uv run agent-sql run assistant "What was the result?" --session chat-1
uv run agent-sql runs --session chat-1
uv run agent-sql trace
uv run agent-sql replay
```

## Current stage

- [x] Core architecture baseline ([`docs/architecture.md`](docs/architecture.md))
- [x] **Spike 0:** verify SQLite assumptions (CTE streaming, nested JSON aggregates, WAL writer concurrency, Ctrl-C abort, JSON/JSONB limits)
- [x] **v0:** walking skeleton (`llm` ReAct loop, Python `@tool`s, live OpenAI-compatible/Gemini handler, async effect batching, SQL views, and CLI)
- [ ] **v1** *(in progress)*: all 8 agent kinds (`llm`, `call`, `human`, `sequential`, `router`, `loop`, `parallel`, and `map`, plus built-in `io.emit`, `agent_subagents` sub-agents as tools, pure-SQL condition evaluation, scoped `output_key` propagation, child context pruning, fail-fast cancellation, and `render()`/`$ref` scoped data flow), sandboxed read-only SQL tools (`sql.query`), pure-SQL `llm.chat` retries (`max_retries`), pure-SQL budgets/caps/truncation/message window (`max_tokens`, `max_cost_usd`, `max_wall_ms`, `max_world_bytes`, `max_tool_output_chars`, `max_turns`), multi-turn sessions (`session_id`, `runs.messages`, `user_version = 3`), minimal zero-dependency stdio MCP tools (`mcp.call`, `tools.list`, `agent-sql discover`), and read-only journal replay with full reachable catalog snapshots (`snapshot.sql`, `host/replay.py`, `agent-sql replay`) done; next: runnable SQL workflow examples and v1 polish
