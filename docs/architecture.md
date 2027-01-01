# Architecture

> Status: v1 baseline (Spike 0 verified)

## 1. The idea in one paragraph

The control flow of an agent run is a single SQL statement, namely one `WITH RECURSIVE` query on SQLite. Every decision the agent makes happens inside that query. The only things it hands off are the ones SQL cannot do:

- **I/O**: showing output to the user and asking questions, whatever the interface is
- **Tools that live outside SQL**: Python functions, MCP servers
- **LLM inference**

For those, Python registers exactly one impure function (UDF), `sys()`.
Agents, tools, models and policies are rows in tables. They are defined with `INSERT` statements; the kernel query itself never changes.

**Goal:** a small but usable SQL-first agent runtime: a handful of agents with real tools, a CLI, and runs you can inspect and recover.
**Non-goals:** hundreds of concurrent agents, high throughput, competing with production frameworks.

---

## 2. Execution model

### 2.1 State and transition

The whole run state is one value, the *world* $w$. Each row of the recursive CTE is one *tick*. The kernel is a pure function

$$
\delta : (w_t,\ c_t) \mapsto (w_{t+1},\ e_{t+1})
$$

where $w_t$ is the state at tick $t$, $c_t$ are the I/O completions (results of `sys()` calls) at tick $t$, and $e_{t+1}$ are the effects requested next. `sys()` acts as the oracle $\mathcal{O}$ that turns effects into completions:

$$
\mathcal{O} : e \mapsto c
$$

Since $\delta$ is pure, a run is fully determined by its initial world and the sequence of completions (not to be confused with LLM text completions) $c_1, \dots, c_n$. Recording those gives journaled crash recovery, deterministic LLM-free tests, and optional forking (under the conditions in §2.6).

Physically, $w$ is the current row of the recursive CTE, split across columns rather than one blob: scalars `tick`, `seq`, `status`, `phase`, `active_task` and structured columns `tasks` (hot scheduling metadata as JSON text), `contexts` (cold per-task payloads such as `input` and `messages` as `JSONB` inside the CTE, converted via `json(...)` in the outer `SELECT`), `pending`, `completions`, `usage`. Transitions only rewrite the columns they change (so `sched` and `effect` pass `contexts` through untouched), and the EFFECT tick calls `sys(pending)` and merges the results into `completions`.

### 2.2 Two kinds of ticks

A recursive CTE row is either a **REDUCE** tick or an **EFFECT** tick.

- **REDUCE** is pure SQL (no impure calls). It advances one runnable task by one step and appends whatever effects that step needs to `pending`. Runnable tasks are picked in a fixed order (lowest `seq`), so the schedule is deterministic.
- **EFFECT** happens once no task can move without I/O. It calls `sys(pending)` exactly once, with *all* pending effects as a batch, merges the returned map into `completions` and clears `pending` (merging rather than overwriting so unconsumed results for tasks still waiting on child agents aren't lost; avoid `json_patch`, since RFC 7396 strips `null` keys inside payloads). Subsequent REDUCE ticks hand each completion to its waiting task and remove consumed entries.

```
REDUCE  task A -> wants LLM call
REDUCE  task B -> wants tool call
REDUCE  nothing runnable
EFFECT  sys([llm(A), tool(B)])   -- Python runs both concurrently
REDUCE  deliver results to A and B ...
```

So the query is strictly single-threaded and deterministic, while the I/O runs in parallel. SQL owns the event loop and Python is just the I/O reactor. If no task is runnable, nothing is pending and the root task is not finished, the run ends with status `stuck` instead of spinning.

**Kernel structure.** SQLite allows the recursive table only once in the `FROM` of each recursive `SELECT`, and helper CTEs or views cannot reference it. To keep the query readable, the recursive part is a compound `UNION ALL` of several `SELECT`s (SQLite ≥ 3.34), one per transition. Rather than repeating complex `WHERE` guards on every branch (where an overlap forks rows exponentially and a gap stops the run early), a single `sched` branch (`WHERE phase = 'sched'`) checks limits and deadlocks, picks the next runnable task into `active_task`, and sets `phase` (`'effect'`, `'llm_step'`, `'call_step'`, `'step'`, `'fanout'`). Every other branch guards on a single scalar check (`WHERE phase = '...'`). Aggregates live in correlated scalar subqueries over `json_each(...)`. Multi-item work (spawning parallel children, consuming multiple completions) micro-steps one item per tick where practical so updates stay single-key `json_set`/`json_remove` calls. The outer `SELECT` stays plain (no `ORDER BY`, which buffers via a temp B-tree; filter `trace_level` in Python to avoid the 1-effect lag of an outer `WHERE`). The EFFECT branch binds `sys(pending)` once via `JOIN json_each(json_array(sys(pending)))` so multiple columns (`completions`, `usage`, `status`) reuse the single call.

### 2.3 Tasks instead of a call stack

A call stack can only express one thread of execution, but parallel sub-agents need more than that, so the world holds a map of tasks. One row, shown as JSON:

```json
{
  "tick": 41, "seq": 8, "status": "running", "phase": "sched", "active_task": null,
  "tasks": {
    "t1": {"seq": 1, "agent": "pipeline",   "status": "waiting", "waiting_on": ["t2"], "pc": 1},
    "t2": {"seq": 2, "agent": "researcher", "status": "waiting", "waiting_on": ["e7"],
           "parent": "t1", "result": null, "iter": 2}
  },
  "contexts": {
    "t1": {"scope": {"topic": "...", "research": null}},
    "t2": {"input": {"topic": "..."}, "messages": []}
  },
  "pending":     [],
  "completions": {},
  "usage":       {"tokens": 5123, "input_tokens": 4100, "output_tokens": 1023, "cost_usd": 0.012, "wall_ms": 1840}
}
```

A task is runnable when it is `ready`, or when it is `waiting` and everything in `waiting_on` has arrived (either finished child tasks or keys in `completions`). Task IDs (`t<n>`) and effect IDs (`e<n>`) use disjoint prefixes so entries in `waiting_on` never collide. A composite agent (sequential, parallel, ...) spawns child tasks and waits on their ids. Nesting, recursion and fan-out all fall out of this without mutual recursion between CTEs. `messages` holds previous turns, tool calls (preserving provider metadata like `extra_content`) and results in the OpenAI chat format.

**Data flow is scoped, not global.** Children never write shared state; each child writes only its own `result`. When a child finishes, its parent stores that result under the child's `output_key` in its own `scope` (for parallel children: on join, in child order). A child receives a snapshot when it is spawned: its `input` is the parent's `scope` patched with its explicit arguments, so a sequential child sees the results of earlier siblings. Because every composite task has its own scope, recursive or repeated sub-agents never overwrite each other's keys. The root task's scope is the run's state and becomes the run result; each composite task writes its final `scope` into `result` on completion so the host stays agent-agnostic. A run's entry input is a JSON object (default `{}`), so prompts are optional: `{"prompt": "..."}` seeds an initial user turn for chat-style agents, while autonomous or structured agents can run without one.

### 2.4 Why there is only one impure call

Python is called in exactly one place in the kernel: the `sys()` call in the EFFECT branch. This has the following consequences:

**Results can be reused.** Once an effect completes, its result stays in `completions` until consumed, so later ticks can read it as often as needed without re-calling `sys()`. When rebuilding JSON objects from `json_each(...)`, wrap nested objects, arrays and booleans via `CASE e.type` + `json(...)` rather than passing raw `e.value`, otherwise SQLite double-encodes objects as strings and turns booleans into `0`/`1`. When merging overlapping JSON maps (`scope` patching, `completions`), filter base keys with `WHERE json_type(patch, '$.' || b.key) IS NULL` before `UNION ALL`, otherwise duplicate keys cause `json_extract` to return the stale first entry. Keep variadic `json_object`/`json_set` calls small (≤ 63 pairs) for builds compiled with `MAX_FUNCTION_ARG=127`.

**Getting a fresh value** (time, random, a second LLM sample). Every effect carries a run-local id (`e<seq>`, scoped by `(run_id, effect_id)` in `effects` so `:run_id` stays out of `kernel.sql` and forks can copy prefix rows directly; v0 used `r<run>_e<seq>`), and `sys()` is idempotent per `(run_id, effect_id)`: same id returns the cached result, new id makes a new call. `sys()` also remembers `(op, args)` per id and returns an error completion if the same id reappears with different arguments (catching kernel non-determinism). Any key interpolated into SQLite JSON paths (`effect_id`, `task_id`, `agents.id`, `output_key`) must match `[a-zA-Z0-9_-]+`; untrusted strings from models or tools (like `tool_call.id`) are never used as JSON path keys.

**Zero helper UDFs.** `sys()` is literally the only UDF registered in SQLite. `{path}` template rendering runs in pure SQL via a single-pass correlated `WITH RECURSIVE scan(rest, out)` subquery inside `kernel.sql`, resolving nested safe paths matching `condition.path`/`$ref` rules, supporting `{{path}}` escaping, leaving unresolved placeholders and non-path braces untouched, and formatting non-string JSON values compactly.

### 2.5 Failures

- **Effect errors are data** (`"ok": false`). Tool errors go back to the model as a tool result so it can recover. Failed `http.post` LLM calls (including malformed 2xx bodies without `choices[0].message`, except `error = "cancelled"`) are retried in pure SQL with a new `e<seq>` effect id up to `max_retries` (configured via `agents.config.max_retries`, falling back to `settings.llm_max_retries`, default `0`; reset per turn on success). Once `max_retries` is exhausted, `agents.config.fallback_models` advances deterministically to the next model with a fresh retry budget (resetting to primary on the next turn after success, and billing `cost_usd` from the model that actually succeeded); if no fallback remains, the task fails. Generic `(concurrency_key, max_concurrency)` semaphores in `sys.py` and `Retry-After` backoff in `http.post` keep parallel sub-agents within rate limits (optional `min_interval_s` pacing is deferred, see [ideas.md](ideas.md)).
- **A failed task fails its parent** (fail-fast). Siblings and their descendants are cancelled (via ancestor status checks in `sched`, so grandchildren stop immediately). In-flight effects still finish and their completions are dropped.
- **Run-level stops** end the run with a status instead of an error: `stuck` (deadlock, see §2.2) and `limit` (`max_ticks` or a budget, see §8).
- **`sys()` never raises.** Anything unexpected becomes an error completion, because an exception escaping a UDF aborts the whole statement.

### 2.6 Journal and recovery

- **Journal.** Because $\delta$ is deterministic, the initial world plus the `effects` log (every completed `sys()` call) are enough to reconstruct a run. `trace` separately records ticks and periodic world checkpoints depending on `trace_level`. The `effects` journal and `sys()` idempotency remain for crash safety and deterministic tests (without a separate Python catalog-drift replay subsystem).
- **Crash recovery** restarts from the last checkpoint and feeds the journaled completions back in. Effects that were in flight during the crash run again (at-least-once), so tools with external side effects should be idempotent.
- **Fork** (post-v1, optional; see [ideas.md](ideas.md)) would start a new run from any checkpoint, for example with a different human answer, by seeding an optional `:seed_world` checkpoint into `kernel.sql`'s anchor and copying prefix rows in `effects`.

---

## 3. The syscall interface

`sys()` takes a JSON array of effects and returns completions keyed by id.

```json
[{"id": "e7", "op": "http.post", "args": {"url": "...", "body": {}, "auth_env": "GEMINI_API_KEY"}},
 {"id": "e8", "op": "py.call",   "args": {"server": "python", "name": "calculator", "arguments": {}}}]
```
```json
{"e7": {"ok": true,  "value": {}, "meta": {"ms": 812}},
 "e8": {"ok": false, "error": "timeout"}}
```

Rules:

- Handlers never raise. Transport retries (HTTP 429/503 with backoff) stay inside the handler; unrecovered errors come back as data, and SQL decides on logical retries, fallbacks or aborting.
- SQL resolves everything before emitting an effect (which tool server, which model, which arguments). Python only maps `op -> handler`, so there is no routing in Python.
- Every effect has a timeout (default in `settings`, overridable per effect). A timeout is an error completion.
- Version 1 waits for the whole batch, so parallel tasks advance in lockstep and one slow call holds back the others. Later, `sys()` may return only the completions that are already done, in an io_uring style, keeping unreturned ids in `pending` and journaling batch boundaries so replay stays deterministic.

Initial ops: `http.post` (stateless transport with socket-boundary `auth_env`, `429/502/503/504` retries + `Retry-After`, secret redaction, and `text/event-stream` SSE frame unwrapping), `py.call`, `mcp.call`, `sql.query`, `human.ask`, `io.emit`. Wall-time budgets read timestamps and durations from `meta`. Later: `embed`, `tools.list`.

Sync handlers run concurrently on a `ThreadPoolExecutor` (`BatchExecutor` in `host/sys.py`) with generic `(concurrency_key, max_concurrency)` `threading.Semaphore` caps and a `SimpleQueue` feeding serial WAL `effects` commits on the SQLite worker thread. `sys()` itself runs on the SQLite worker thread (alongside the serialized WAL writer) and blocks further SQL processing until the batch is done, keeping the main thread free to handle `SIGINT` immediately.

---

## 4. Data model

**Definitions** (the "program"):

| Table | Purpose |
|---|---|
| `settings` | key/value: `max_ticks`, `max_world_bytes`, `max_tool_output_chars`, `max_tokens`, `max_cost_usd`, `max_wall_ms`, `max_turns`, `trace_level`, default model, `effect_timeout_s`, `llm_max_retries` |
| `models` | provider, model name, base URL, `api_key_env` (the *name* of an env var; secrets never go into the DB), `config` (incl. `timeout_s`, `input_cost_per_1m`, `output_cost_per_1m`) |
| `tool_servers` | where tools come from: `python`, `mcp`, `sql` |
| `tools` | tool catalog, one row per tool: name, description, JSON schema, optional SQL body |
| `agents` | `id`, `kind`, `model_id`, `instruction`, `output_key`, `description`, `input_schema`, `config` (JSON) |
| `agent_children` | `(parent, position, child, condition)` for composite agents |
| `agent_tools` | `(agent, server, tool_name)` bindings, where `tool_name = NULL` means every tool of that server |
| `agent_subagents` | `(agent, subagent)` bindings exposing sub-agents as callable tools to an `llm` agent |

A `definition_errors` view catches invalid definitions (unknown primary/default/fallback models, invalid identifier characters, invalid `models.config.timeout_s` / `input_cost_per_1m` / `output_cost_per_1m` / `transport_retries` / `max_concurrency` (`model_invalid_config`), invalid `llm` `max_retries` / `max_turns` / `fallback_models` (`llm_invalid_config`), invalid budget/cap/window settings (`invalid_setting`), duplicate `output_key`s among parallel children, tool/sub-agent name collisions, duplicate `llm` tool names across servers (`llm_duplicate_tool_name`), invalid `sql` server configs (`sql_server_invalid_config`), invalid `mcp` server configs (`mcp_server_invalid_config`), and errors on children or fallback models reachable from the root agent), and runs refuse to start while it is non-empty. Read-only CLI inspection commands (`check`, `trace`) open existing databases in `mode=ro` via `connect_readonly_db()` without running DDL or creating missing files.

**Runtime:**

| Table | Purpose |
|---|---|
| `runs` | one row per run: agent, status, optional `session_id` (non-empty when set), input, result, usage, optional `messages` (persisted root `llm` transcript for multi-turn sessions) |
| `effects` | one row per executed effect (`PRIMARY KEY (run_id, effect_id)`, `op`, `args`, `completion`): durable journal written by `sys()` as each effect completes; powers idempotency and crash recovery |
| `trace` | one row per tick (`run_id`, `tick`, periodic world checkpoints per `trace_level`), written by the host cursor for observability and resume/fork |

Observability is a set of views over `trace`, `effects`, and `runs` (`trace_timeline` formatting `http.post(<model>)` and `http.post(<method>[:<name>])`, and `run_summary` deriving `model_name` and `llm_calls` from `effects` `http.post` LLM bodies with fallback to legacy `llm.chat` / `runs.definitions`). Whether tracing is on, and how much it records, is a row in `settings`.

**Connections.** Because the kernel holds a read transaction for the whole run, the DB uses WAL mode and all writes (`effects` and `trace`) go through a single serialized writer connection while the kernel cursor is open. That gives the kernel snapshot isolation against definition edits mid-run. The trade-off is that the WAL cannot checkpoint past an active reader, so it grows during a run and shrinks back to zero via `PRAGMA wal_checkpoint(TRUNCATE)` once the cursor closes (if long human waits make it large, the journal can move to a separate DB file). WAL requires a local filesystem; on WSL, keep databases on the Linux side rather than `/mnt/c`. Schema compatibility is tracked with `PRAGMA user_version` (currently `3`); pre-1.0 breaking changes bump `user_version` and fail fast on mismatch.

---

## 5. Agents, tools and data flow

### 5.1 Agent kinds

Agents are built from a small set of building blocks, borrowed from Google ADK:

| Kind | What it does |
|---|---|
| `llm` | ReAct loop: call the model, run the tool calls it asks for, repeat until it answers |
| `call` | **deterministic step**: call one tool with arguments taken from its input, store the result |
| `human` | ask the user, store the answer |
| `sequential` | run the children one after another |
| `parallel` | run all children at once and join |
| `loop` | repeat the children until a condition holds or `max_iterations` is reached |
| `router` | pick one child based on a condition over the scope |
| `map` | run one child per element of an array and collect the results |

Any agent can also be used as a tool by an `llm` agent (using its `description` and optional `input_schema`). The tool arguments become the child's input, and its result goes back to the model as the tool result. When the model calls three sub-agents in one turn, three tasks run in parallel. So 0, 1 or *n* sub-agents can come either from the model (dynamic) or from `parallel` / `map` (static). Internally, the 8 kinds lower to 4 kernel engines so `kernel.sql` stays compact: `llm`, `call` (also handles `human` via `human.ask` and deliberate outputs via the built-in `io.emit` op), `step` (`sequential`/`router`/`loop` via `pc`, `iter`, `condition`, `max_iterations` and all vs first-match), and `fanout` (`parallel`/`map` sharing one-by-one spawning and join).

**`llm` protocol, retry, failover, and window configuration (`agents.config.max_retries`, `fallback_models`, `max_turns`).** `kernel.sql` builds OpenAI-compatible `/chat/completions` request payloads and parses `choices[0].message` / `tool_calls` / `extra_content` / `usage` directly over stateless `http.post` (passing `auth_env`, `timeout_s`, `transport_retries`, and `concurrency_key`/`max_concurrency` metadata so secrets stay strictly at the socket boundary). Optional non-negative integer `max_retries` overrides `settings.llm_max_retries` (default `0`, including explicit `0`). On any `http.post` error completion or malformed 2xx body (except `error = "cancelled"`), if the task's `retries` count is below `max_retries`, `kernel.sql` increments `retries`, leaves `contexts` and `usage` untouched, and resets the task to `ready` so the next dispatch allocates a fresh `e<seq>` effect id. Once `max_retries` is exhausted, if `agents.config.fallback_models` lists remaining model IDs, `kernel.sql` increments `model_idx`, clears `retries`, and retries from the next model. A successful turn (either `done` or entering `tool_dispatch`) clears both `retries` and `model_idx` (so the next turn resets back to primary) and accumulates `tokens`, `input_tokens`, `output_tokens`, and `cost_usd` from the model that actually succeeded (`models.config.input_cost_per_1m` / `output_cost_per_1m`, rounded to 10 decimals). Optional positive integer `max_turns` overrides `settings.max_turns` (unset by default) to trim `contexts[task].messages` in place before each LLM dispatch. Invalid values are rejected by `definition_errors` (`llm_invalid_config` / `agent_unknown_model` / `model_invalid_config` / `invalid_setting`) and fail cleanly in `llm_step` with zero `sys()` calls.

**`call` and `human` configuration (`agents.config`).** Both lower to `phase = 'call_step'` and accept an optional positive numeric `timeout_s`:

- `call` requires **either** `tool` (plus optional `server` and JSON-object `arguments`; omitting `arguments` forwards the task's `input`, while `"arguments": {}` passes `{}`; top-level `{"$ref": "$.path"}` descriptors resolve against `input`, see §5.2) **or** `op: "io.emit"` (no `tools` row needed; args resolve from `config.arguments` with top-level `$ref` support, else `{"text": <rendered instruction>}` when non-empty via pure-SQL `{path}` template rendering, else `input`). Without `config.server`, tool resolution prefers exact `agent_tools`, then wildcard `agent_tools`, then unique catalog match, and fails on ambiguity. Tool arguments are validated against `tools.input_schema` in pure SQL inside `kernel.sql` before enqueueing any effect (`0` `sys()` calls on invalid arguments).
- `human` emits `human.ask` with `prompt` resolved in order: rendered `instruction` when non-empty, rendered `config.prompt` when text (both via pure-SQL `{path}` template rendering), raw text `input.prompt` (never rendered — untrusted user input), or `""`.

**`sequential`, `router`, and `loop` configuration and runtime (`phase = 'step'`).** All three require at least one row in `agent_children` (checked in `definition_errors` and `kernel.sql`), initialize `contexts[task].scope` from `:input` (root) or their parent's `scope` (nested), spawn each chosen child with a snapshot of the current `scope` as its `input` (or initial `scope` if nested), write the finished child's `result` into `scope[output_key]` with strict JSON types when `output_key IS NOT NULL`, prune finished child `contexts` and clear the consumed child `tasks[child].result` to `null` (retaining `tasks[child]` status for `trace`), propagate child failure fail-fast, and write their final `scope` into `result`:

- `sequential` rejects any non-`NULL` `agent_children.condition` and runs children in `position ASC` order via a 0-based ordinal `pc` (allowing gaps in `position`).
- `router` evaluates children in `position ASC` order and spawns the first matching branch (stopping after it finishes). A `condition IS NULL` row is an unconditional fallback allowed only on the last child (max `position`); if no branch matches, the router ends `done` with its unchanged `scope`.
- `loop` rejects any non-`NULL` `agent_children.condition`, requires a positive integer `config.max_iterations`, and accepts an optional condition object `config.until`. It runs full passes over children in `position ASC` order (`pc = 0..N-1`) with a 1-based `iter`, post-checking `config.until` against the updated `scope` after each pass (`do ... until`) and ending `done` with the current `scope` when `until` matches or `iter >= max_iterations`.

**`parallel` configuration and runtime (`phase = 'fanout'`).** Requires at least one row in `agent_children`, rejects any non-`NULL` `agent_children.condition`, and rejects duplicate non-`NULL` `output_key`s across its children (checked in both `definition_errors` and `kernel.sql`). It micro-steps spawning all children one per tick in `position ASC` order via `pc` (each receiving a snapshot of the parent's `scope`), waits for them to run concurrently inside shared `effect` batches, then joins their results into `scope` in child order with strict JSON types (dropping base keys overwritten by a child key, including `null`), writes the final `scope` to `result`, and prunes all descendant `contexts` and consumed child `tasks[child].result` payloads while retaining child `tasks` entries for `trace`. If any child fails, `sched` wakes the `parallel` parent immediately (and blocks scheduling any task with a `failed` or `cancelled` ancestor via a recursive ancestor check); `fanout` fails the parent with the first failed child's error in child order, marks all non-terminal descendants `status = 'cancelled'` with `waiting_on = []`, strips any effect IDs owned by cancelled descendants from `pending` and `completions`, clears descendant `tasks[d].result` payloads, and prunes all descendant `contexts`.

**`map` configuration and runtime (`phase = 'fanout'`).** Requires exactly one row in `agent_children` (with `condition IS NULL`), a required safe JSON path `config.over` (same `$.` syntax rules as conditions) resolving at runtime to a JSON array in `scope`, and an optional path-safe identifier `config.item_key` (default `"item"`). It micro-steps spawning one child task per array element via `pc` (patching `item_key -> element` into a snapshot of the parent's `scope` with strict JSON types; an empty array `[]` ends `done` immediately with `result = []` and zero `sys()` calls; missing or non-array runtime values fail cleanly). On completion, `fanout` collects the children's `result`s into an ordered JSON array `[r0, r1, ...]` with strict JSON types (stored under `map.output_key` by any enclosing composite), retains child `tasks` status entries for `trace`, clears consumed child `tasks[child].result` payloads, and prunes descendant `contexts`. Fail-fast cancellation works identically to `parallel`, picking the first failed child in array index order.

**`agent_subagents` configuration and runtime (`phase = 'llm_step'`).** Binding `(agent_id, subagent_id)` exposes the sub-agent as a callable tool to an `llm` parent in `tools[]`, sorted by name alongside `agent_tools` (using explicit `input_schema` when present, defaulting to `{"type":"object","properties":{"prompt":{"type":"string"}}}` for `llm` sub-agents and `{"type":"object","properties":{}}` for other kinds). During `tool_dispatch`, arguments for both tools (`python`, `sql`, `mcp`) and sub-agents are validated against `input_schema` in pure SQL inside `kernel.sql` (`WITH RECURSIVE chk`: `required`, `additionalProperties`, strict `type` including nullable type arrays and `boolean` vs `integer`/`number`, `enum`, `anyOf`, array `items`, and typed `additionalProperties`, matching object keys via `json_each` equality without interpolating untrusted keys into JSON paths); validation errors return directly as `role: "tool"` messages with `0` `sys()` calls and `0` spawned child tasks. Valid tool bindings enqueue `e<seq>` effects while valid sub-agent bindings spawn `t<seq>` child tasks sharing `waiting_on`, so tools and sub-agents execute concurrently inside batched `effect` ticks; self- and mutual recursion are allowed (bounded by `max_ticks`). Unlike static composites, a failed dynamically-called sub-agent does **not** fail-fast its parent: `tool_collect` returns `{"error": ...}` (without double-wrapping existing `{"error": ...}` objects) as the `role: "tool"` message so the model can recover, clears the child's consumed `tasks[child].result` to `null`, and prunes the child's cold `contexts` entry while keeping `tasks[child]` status for `trace`. `definition_errors` flags non-`llm` parents (`subagent_non_llm_parent`) and tool/sub-agent name collisions across explicit and wildcard bindings (`tool_subagent_collision`).

Free-form graphs (arbitrary nodes and edges, LangGraph style) are not in scope for now. They could later become another kind, `graph`, with its own edges table.

### 5.2 Passing data between steps

Each step's result is stored under its `output_key` in the enclosing composite's scope (§2.3); `map` collects its results into an array under that key. There are two ways to read it:

- **Instructions & prompts** use placeholders rendered in pure SQL inside `kernel.sql` via a single-pass `WITH RECURSIVE scan(rest, out)` subquery: `"Summarize this: {research}"` or nested `"{review.notes}"` / `"{items[0]}"`. Unresolved placeholders and non-path braces (such as JSON examples) stay literal, `{{path}}` escapes to `{path}`, substitution is single-pass (values containing `{other}` are never re-expanded), and non-string values render as compact JSON (`true`, `null`, etc.). Applied to `llm` `instruction` (root, composite child, and dynamic sub-agent), `human` `instruction`/`config.prompt`, and `call` `op = "io.emit"` `instruction`; untrusted `input.prompt` is never rendered.
- **Tool arguments** in `call` steps (both `py.call` and built-in `op = "io.emit"`) resolve top-level `{"$ref": "$.path"}` descriptors in pure SQL via `json_extract` against `contexts[task].input`: `{"text": {"$ref": "$.research"}, "lang": "en"}` (top-level only, so nested objects containing `"$ref"` pass through untouched). Allowed keys on a `$ref` object are `"$ref"` (safe JSON path starting with `$.`, matching `condition.path`/`map.config.over` rules) and optional `"default"` (any JSON value, including `null`); invalid syntax or extra keys are rejected in `definition_errors` and `kernel.sql`. Present paths (even when `null`) win over `"default"`, strict JSON types are preserved, and a missing path without `"default"` fails the task cleanly with zero `sys()` calls.

A typical deterministic chain: the LLM `drafter` writes `draft`, then the `call` step runs `spellcheck(text={"$ref": "$.draft"})` and writes `checked`, then the LLM `editor` reads `{checked}`. The tool can be plain Python. The user writes the function and adds two rows; the kernel is not touched.

Conditions (`router` and `loop` exit) are JSON objects `{"path": "$.review.verdict", "op": "=", "value": "approved"}` evaluated in pure SQL directly against `contexts[task].scope`. `path` must start with `$.` and contain only dot-separated `[a-zA-Z0-9_-]+` segments with optional `[0-9]+` array indices. Supported operators: `=`, `!=`, `<`, `<=`, `>`, `>=`, `exists`, `not_exists`, and `in`. Equality (`=`, `!=`, `in`) uses strict JSON types (`true != 1`, `null = null`, numeric `1 = 1.0`, canonical `json(...)` for objects/arrays), and missing paths evaluate `false` for `=`, `in`, and ordered comparisons and `true` for `!=` and `not_exists`. Ordered comparisons (`<`, `<=`, `>`, `>=`) require both sides to be numeric or both `'text'`; `in` requires an array `value`.

### 5.3 Where tools live

Tools are always *declared* in SQL (rows in `tools`). Their *implementation* can live in one of four places:

| Server kind | Implementation | Executed by |
|---|---|---|
| `python` | a function decorated with `@tool`; the schema comes from type hints | `py.call` |
| `mcp` | an external MCP server registered by command or URL | `mcp.call` (minimal stdlib stdio JSON-RPC client; zero runtime dependencies) |
| `sql` | an SQL query stored in `tools.body` | `sql.query` |
| agent | any row in `agents` | the kernel itself, as a child task |

`sql.query` exists because SQLite has no `eval`: the kernel cannot execute SQL text stored in a table. The handler runs that text on a **separate read-only connection** (`mode=ro`, `PRAGMA query_only`, pinned inside `BEGIN`). No impure UDFs are registered on that connection, `sys()` in particular. A `sqlite3.set_authorizer()` callback restricts it to allowlisted tables and views (never trusting the spoofable `source` parameter, so CTEs shadowing view names cannot bypass the check), permits columnless CTE scans such as `WITH RECURSIVE c ... SELECT COUNT(*) FROM c` only when the name is absent from the snapshot's schema tables/views and `PRAGMA module_list`, denies `ATTACH`, `PRAGMA`, writes, and `sqlite_*`/`pragma_*` tables, and enforces `set_progress_handler` timeout/cancellation plus `max_rows`/`max_bytes` caps. When `tool_servers.config.allowed_tables` is omitted, the default allowlist permits built-in observability tables/views only (`runs`, `trace`, `effects`, `run_summary`, `trace_timeline`, plus `json_each`/`json_tree`). Custom `allowed_tables` replaces that default and must list underlying tables when querying views. Optional `tool_servers.config` keys: `max_rows` (default `100`), `max_bytes` (default `65536`), and `timeout_s` (default `5.0`). Tool arguments are already schema-validated by `kernel.sql`; `sql.query` focuses strictly on read-only execution and named parameter binding (rejecting non-object payloads, non-finite floats, and missing `:param` bindings, JSON-serializing dict/list values) and returns `{"columns": [...], "rows": [{...}, ...], "row_count": N, "truncated": bool}`; hitting `max_rows` or `max_bytes` stops cleanly with `truncated: true` (erroring only if the first row alone exceeds `max_bytes`). This lets anyone write tools in SQL (including self-inspecting agents) without touching the kernel. It is *not* a way to run the kernel recursively.

MCP servers (`kind = 'mcp'`) use a minimal zero-dependency stdio JSON-RPC 2.0 client (`handlers/mcp_stdio.py` + `handlers/mcp.py`). Server config lives in `tool_servers.config` as `{"command": ["python3", "server.py"], "cwd": "...", "env_vars": ["..."], "timeout_s": 30}` (`command` required non-empty argv array with `shell=False`; optional `cwd`, uppercase `env_vars` allowlist, and positive `timeout_s`). Child processes receive only a safe baseline environment (`PATH`, `HOME`, `TMPDIR`, `TEMP`, `TMP`, `USER`, `LOGNAME`, `LANG`, `LC_*`, `VIRTUAL_ENV`, `PYTHONPATH`, `SSL_CERT_FILE`, `SSL_CERT_DIR`, `SYSTEMROOT`) plus allowlisted `env_vars`, so unrelated host secrets (such as `GEMINI_API_KEY`) never leak. `McpToolHandler` pools one initialized stdio session per `(server_id, config)` across a run and terminates all child processes when `run_agent()` exits; JSON-RPC protocol errors keep the session alive, while timeouts, crashes, and cancellation evict it. Successful `tools/call` responses unwrap `structuredContent` when present, else join all-text `content` blocks with `"\n"`, else return the `content` list; `isError: true` returns `{"ok": false, "error": ...}`.

MCP discovery runs outside the kernel loop via `kernel/discover.sql` (wrapped by `host/discover.py` and `agent-sql discover [server_id] [--agent AGENT] [--json]`), executing one batched `sys()` call to `tools.list` (closing each one-shot session immediately) and upserting returned tools into `tools`:

```sql
WITH req(batch) AS (
    SELECT COALESCE((
        SELECT json_group_array(
            json_object('id', 'discover_' || s.id, 'op', 'tools.list',
                        'args', json_object('server', s.id, 'config', json(s.config)))
            ORDER BY s.id ASC
        )
        FROM tool_servers AS s
        WHERE s.kind = 'mcp' AND (:server_id IS NULL OR s.id = :server_id)
    ), '[]')
),
batch_res(payload) AS MATERIALIZED (
    SELECT CASE WHEN json_array_length(req.batch) > 0 THEN sys(req.batch) ELSE '{}' END FROM req
)
INSERT INTO tools (server_id, name, description, input_schema)
SELECT s.id, t.value ->> '$.name', COALESCE(t.value ->> '$.description', ''),
       COALESCE(CASE WHEN json_type(t.value, '$.inputSchema') = 'object'
                     THEN json(t.value -> '$.inputSchema') END,
                '{"type":"object","properties":{}}')
FROM tool_servers AS s CROSS JOIN batch_res AS br
JOIN json_each(CASE WHEN json_type(br.payload, '$.discover_' || s.id || '.ok') = 'true'
                    THEN br.payload -> ('$.discover_' || s.id || '.value') ELSE '[]' END) AS t
WHERE s.kind = 'mcp' AND (:server_id IS NULL OR s.id = :server_id)
ON CONFLICT(server_id, name) DO UPDATE SET
    description = excluded.description,
    input_schema = excluded.input_schema
RETURNING server_id, name;
```

---

## 6. Outputs, humans and long waits

Passive progress (ticks, thinking notes, tool calls, final answers) is observed directly from the streamed `kernel.sql` cursor and `trace` table without extra `sys()` calls. Deliberate workflow outputs go through `io.emit` and questions through `human.ask`; both are awaited inside `sys()` so ordering (e.g. showing context before `human.ask`) and the `effects` journal stay truthful. Live token-by-token streaming, if added later, stays an ephemeral side-channel callback inside the transport handler while SQL still receives one deterministic completion. `sys()` writes each completion to `effects` as it arrives (crash recovery), while the host streams ticks from the cursor and writes `trace` rows on the same serialized writer connection (§4).

`human.ask` has two modes:

- **blocking** (v1, CLI): the handler waits for input.
- **suspending** (post-v1, for web or chat; see [ideas.md](ideas.md)): the handler returns `pending`, and the kernel finishes with `status = 'suspended'`. Resuming starts a new kernel statement (a new run segment), anchored on the last checkpoint plus the answer. A run can wait for days without holding a transaction open.

A run executes `kernel.sql` between two minimal inline SQL statements in `host/runner.py` (`INSERT INTO runs` before opening the read snapshot, and `UPDATE runs` after closing the cursor). Multi-turn sessions use `runs.session_id` (non-empty string, indexed on `(session_id, agent_id, id DESC) WHERE session_id IS NOT NULL`):

- `kernel.sql` accepts `:session_id` directly (keeping `:run_id` out of the kernel). In its tick-0 anchor, for root `llm` agents with a non-empty `:session_id`, it looks up the latest prior run matching `(session_id, agent_id)` with `status = 'done'` and `messages IS NOT NULL` (skipping running, failed, `limit`, and cancelled runs), strips any `role = 'system'` entries in SQL, and assembles `[rendered current instruction (if non-empty)] + [prior non-system messages] + [current user prompt (if non-empty)]`, preserving `tool_calls`, `tool` results, and `extra_content`.
- On completion, `host/runner.py` stores the final root `t1.messages` array into `runs.messages` (after any `max_turns` window trimming), so sessions continue cleanly even when `trace_level = 'off'` and stay bounded over long conversations. Non-`llm` root agents ignore `:session_id` and leave `runs.messages` as `NULL`.

---

## 7. Embeddings and retrieval (after v1)

Embedding is never part of the kernel's logic (and SQL embedding/RAG experiments may live in a separate sibling repo or optional module rather than core `agent.sql`; see [ideas.md](ideas.md)). From the kernel's point of view it is an effect (`embed`) like any other, and the backend behind it is chosen in `settings`:

| Backend | How | Speed |
|---|---|---|
| `openai` | API call | fast |
| `sql-static` | static token embeddings (Model2Vec style): tokenize, look up, mean-pool, normalize, all in SQL | fast enough for local use |
| `sql-transformer` | a small encoder (MiniLM class) whose forward pass is written in SQL; an experiment, see [ideas.md](ideas.md) | slow; offline only |

The `sql-*` backends are separate statements (`embed.sql`) that the `embed` handler runs on its own connection, so there is SQL behind the syscall too. They stay out of the kernel, because a forward pass inside a correlated subquery would make the kernel unreadable for no gain.

**Indexing** is a separate job (`agent-sql index`) that runs before any agent: load documents, chunk them, embed the chunks, store the vectors. Python only reads files (documents and safetensors weights) and inserts them as rows; all the math is SQL.
**Retrieval** at run time is an ordinary SQL tool. Cosine similarity over vectors stored as `(doc, dim, val)` rows is a join and a `SUM`, which is fine for up to a few thousand chunks (≤ 384 dims). Larger corpora use packed float32 BLOBs (`sqlite-vec` or a small dot-product UDF).

---

## 8. Performance and staying alive

The LLM dominates wall time: model calls take seconds, while a REDUCE tick takes milliseconds. Roughly, if a tick touches the world $k$ times, a tick costs $O(k\,|w|)$ and a run costs $O(T\,k\,|w|)$. With $|w| \approx 100$ KB, $k \approx 50$ and $T \approx 1000$ ticks, that is only a few seconds of CPU, and if profiling ever flags JSON parsing on large worlds, switching CTE columns to JSONB (SQLite ≥ 3.45) is a drop-in change. Long tool outputs are truncated in SQL before entering `messages` (limit in `settings`).

The main trap is large fan-out: with $n$ tasks, roughly $n$ ticks copy a world that grows with $n$, which is $O(n^2)$ total. Fine for 50 sub-agents (heavy per-task `contexts` are split from hot `tasks` as `JSONB`; `llm` sub-agent collection and `sequential`/`router`/`loop` prune finished child contexts on completion and `parallel`/`map` prune descendant contexts on join/fail-fast), bad for 5000. Large fan-out is a non-goal (§1); an escape hatch is sketched in [ideas.md](ideas.md).

Guards that keep the process from falling over:

- **Default safety caps** (seeded in `schema.sql`): `max_ticks` (`500`, ends `status = 'limit'`), `max_world_bytes` (`4194304`, ends `status = 'failed'` with `t1.result.error = 'World size limit exceeded (...)'`; checked in `sched` using O(1) `LENGTH(w.contexts)` on `JSONB` and guarding micro-steps in `tool_dispatch`, `tool_collect`, and `fanout`), and `max_tool_output_chars` (`16000`, truncates tool and sub-agent output in `tool_collect` with `... [truncated N chars]` before entering `messages`).
- **Opt-in budget caps** (unset by default in `settings`, all end `status = 'limit'` with a structured `t1.result.limit` object): `max_tokens`, `max_cost_usd` (computed from `models.config.input_cost_per_1m` / `output_cost_per_1m` using OpenAI `prompt_tokens`/`completion_tokens` or `input_tokens`/`output_tokens`), and `max_wall_ms` (deterministic `wall_ms` accumulated in `effect` as the sum of `MAX(meta.ms)` per parallel batch). On `sched`, priority is `t1 failed` → `world_bytes` → `t1 done` → `max_ticks` → `max_tokens` → `max_cost_usd` → `max_wall_ms`.
- **Turn-aligned message window** (opt-in via `agents.config.max_turns` overriding `settings.max_turns`): evaluated in pure SQL before each `http.post` LLM dispatch and applied in place to `contexts[task].messages`. Keeps leading `system` messages and the last `max_turns` atomic groups (`user`+`assistant` pairs and `assistant`+`tool*` bundles, never splitting tool calls from their replies), and pins the preceding `user` message whenever the cut lands on `assistant` to preserve the active prompt inside multi-step ReAct loops and avoid `system -> assistant` sequences.
- `PRAGMA temp_store = FILE`, so anything SQLite materializes spills to disk instead of RAM.
- `conn.interrupt()` on Ctrl-C, plus cancelling active `BatchExecutor` items and any blocking `human.ask` (since `conn.interrupt()` does not abort an in-flight Python UDF).

The recursive CTE itself is iterative, so there is no stack to blow. Since every tick produces exactly one row, its queue holds a single row at a time.

---

## 9. Architecture layers

```
src/agent_sql/
  host/      Python, knows nothing about agents:
             runner (inline runs lifecycle, streams rows into trace),
             sys dispatcher, db setup, CLI (with table/trace formatting)
  kernel/    the SQL: schema.sql, kernel.sql (incl. OpenAI chat protocol & failover),
             views.sql, discover.sql
  handlers/  http (stateless http.post w/ auth_env, retries, SSE),
             py_tool (@tool schema inference + py.call),
             mcp (stdio), sql_tool (read-only sql.query), io (human.ask, io.emit)
  embed/     (later) embed.sql backends, index job
```

Ways to extend the system, from most to least common:

| You want ... | You do ... |
|---|---|
| a new agent / workflow | `INSERT` rows |
| a new Python tool | write a function and add `@tool` |
| a new MCP server | `INSERT` into `tool_servers` |
| an SQL tool | `INSERT` into `tools` with a body |
| a new LLM provider | add a handler (or use an OpenAI-compatible endpoint) |
| a new kind of I/O | add an op and a handler |
| a new agent kind | add one transition branch to the kernel (framework work, not user work) |

**Testing.** Kernel transitions are tested without an LLM: seed the anchor with a fixture world, serve `sys()` from a scripted journal, and compare the resulting trace with a golden file.

**Visualization.** Every view (CLI now, TUI or web later) is a read-only consumer of `trace` and `runs`. Readers use WAL, so they never block a run. The CLI prints the `io.emit` stream live and can render a run's timeline afterwards.

---

## 10. Verified assumptions (Spike 0)

| Assumption | Spike 0 result |
|---|---|
| Rows of a compound (`UNION ALL`) recursive CTE stream to the cursor as they are produced | **Verified** (`CO-ROUTINE`). Never use outer `ORDER BY` (buffers via temp B-tree); filter `trace_level` in Python over a plain outer `SELECT` to avoid outer-`WHERE` lag. |
| `WHERE phase = 'effect'` prevents `sys()` from running on non-matching ticks, and `sys()` runs once per EFFECT row | **Verified** (`0` non-effect calls, 1×/row). Lateral `JOIN json_each(json_array(sys(...)))` reuses one call across multiple columns while keeping `CO-ROUTINE`. |
| Correlated scalar subqueries with aggregates (`json_group_object`, ...) work inside the recursive SELECT | **Verified** (`json_group_object`, ordered `json_group_array`, `SUM`, and doubly-correlated `NOT EXISTS` over `waiting_on`, all with `CO-ROUTINE`). |
| Compound recursive SELECTs (≥ 3.34) work with JSON columns | **Verified** (nested `WITH RECURSIVE` in scalar subqueries also works). |
| `json_each` rebuilds preserve nested objects/booleans/`null`s, and `json_set`/`json_extract` stay fast for 100 KB–few MB worlds | **Verified** with `CASE e.type` (for booleans) and `json_type(...) IS NULL` deduplication on merges. Text JSON stays sub-ms/tick up to 1 MB; JSONB works across CTE ticks (`~2–3.5×` faster) if ever needed. |
| A second connection can commit to `trace` while the kernel cursor is open (WAL) | **Verified** (concurrent `effects` + `trace` commits, kernel snapshot isolation, live `mode=ro` readers, `0 B` WAL after `PRAGMA wal_checkpoint(TRUNCATE)`). |
| Ctrl-C ends a run cleanly, even during a blocking batch | **Verified** (`< 1 ms` abort via main-thread `SIGINT` → cancel `BatchExecutor` queue/events + `conn.interrupt()` on worker thread; DB integrity intact). |
| SQLite ≥ 3.38 (compound recursive CTEs + `->`/`->>` JSON operators) is available on all targets (x86_64 and arm64 Linux, including WSL) | **Verified** (stdlib `sqlite3` covers all features incl. `ENABLE_MATH_FUNCTIONS`, `set_authorizer`, `set_progress_handler`, `threadsafety=3`; pin Python via `uv`). |

---

## 11. Staged delivery

**v0, walking skeleton.** It should be runnable from the first day: host, `sys()`, `llm.chat` (OpenAI-compatible), `py.call`, `io.emit` and a blocking `human.ask`, one kind (`llm`) with a tool loop, `trace`, and a CLI that runs an agent and prints what happens. The world already uses the task map, even with a single task, so the full version can grow from here instead of replacing it.

**v1, usable.** In this order: composite kinds and parallel batches, `call` steps and scoped data flow (`{path}` templates, `$ref`), read-only SQL tools (`sql.query`), pure-SQL LLM retries, budgets/caps and message window, multi-turn sessions (`session_id`), minimal stdlib MCP tools, lightweight replay, and runnable SQL workflow examples.

After that: checkpoint forking, suspending `human.ask`, embeddings/RAG (§7), and sibling "X in SQL" experiments. All deferred items live in [ideas.md](ideas.md) and are not commitments.

---

## 12. Prior art

- **Elm architecture / redux-loop**: `update` returns a new state plus commands; effects are data executed by the runtime. REDUCE/EFFECT is the same split.
- **Temporal, Restate**: durable execution through deterministic replay of a journal of side-effect results (§2.6).
- **LangGraph checkpointing**: resuming and forking runs from saved steps.
- **Google ADK**: the agent kinds, `instruction` templating and `output_key` (§5).
- **SQLite's own recursive CTE examples** (Mandelbrot, Sudoku solver): proof that the dialect carries real computation.
