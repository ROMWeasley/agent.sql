# 01 - Draft & Review Loop

A sequential workflow runs a draft-and-review loop up to 3 times until the reviewer replies APPROVED, then emits the final release note via `io.emit`. Showcases sequential, loop (until + max iterations), call / io.emit, `{key}` templates, cost and turn limits, and read-only replay, all defined in pure SQL.

```mermaid
flowchart LR
    in(["Input: topic"]) --> drafter["drafter (llm)<br/>output_key: draft"]
    drafter --> reviewer["reviewer (llm)<br/>output_key: review"]
    reviewer -- "review != 'APPROVED'<br/>(iter &lt; 3)" --> drafter
    reviewer -- "review == 'APPROVED'<br/>or iter == 3<br/>(output_key: loop_out)" --> announce["announce (call)<br/>op: io.emit ({loop_out.draft})"]
    announce --> out(["Done"])
```

## Quick run (one command)

```bash
./examples/01_draft_review_loop/run.sh          # offline mock server (no API key needed)
./examples/01_draft_review_loop/run.sh --live   # real LLM from examples/models.sql
```

Set `MOCK_LLM_PORT` if port 8765 is already in use.

## Step-by-step CLI commands

```bash
DB=demo01.db

# 1. Configure the default model (use examples/models_mock.sql for offline mock)
export GEMINI_API_KEY="your-key"
uv run agent-sql --db "$DB" sql -f examples/models.sql

# 2. Load the workflow SQL and validate definitions
uv run agent-sql --db "$DB" sql -f examples/01_draft_review_loop/workflow.sql
uv run agent-sql --db "$DB" check

# 3. Run the agent with live tick streaming
uv run agent-sql --db "$DB" run draft_review \
    '{"topic": "Dark mode support and keyboard shortcuts for a markdown note app"}' --stream

# 4. Inspect the execution timeline
uv run agent-sql --db "$DB" trace

# 5. Verify deterministic replay read-only (zero LLM calls)
uv run agent-sql --db "$DB" replay
```

<details>
<summary>Example output (run + trace + replay)</summary>

```console
$ uv run agent-sql --db "$DB" check
ok (5 agents, 1 models, 0 tools)

$ uv run agent-sql --db "$DB" run draft_review \
    '{"topic": "Dark mode support and keyboard shortcuts for a markdown note app"}' --stream
  tick 7   effect  llm.chat
  tick 17  effect  llm.chat
Final release note:
Introducing native Dark Mode for a comfortable, eye‑friendly writing experience, plus a suite of customizable keyboard shortcuts that speed up markdown formatting and navigation. Upgrade now to enjoy a sleek look and faster workflow in every note.
  tick 29  effect  io.emit
  tick 35  done  tokens=467  wall=1177ms
{"topic": "Dark mode support and keyboard shortcuts for a markdown note app", "loop_out": {"topic": "Dark mode support and keyboard shortcuts for a markdown note app", "draft": "Introducing native Dark Mode for a comfortable, eye\u2011friendly writing experience, plus a suite of customizable keyboard shortcuts that speed up markdown formatting and navigation. Upgrade now to enjoy a sleek look and faster workflow in every note.", "review": "APPROVED"}}

$ uv run agent-sql --db "$DB" trace
run #2  agent=draft_review  model=-  status=done  tokens=467  effects=3 (1177ms)  wall=1177ms
──────────────────────────────────────────────────────────────────────────────
  t0   sched
  t1   step     task=t1
  t3   step     task=t2
  t5   llm_step task=t3
  t7   effect   e4 llm.chat -> ok (641ms)
  t9   llm_step task=t3
  t11  step     task=t2
  t13  step     task=t2
  t15  llm_step task=t5
  t17  effect   e6 llm.chat -> ok (536ms)
  t19  llm_step task=t5
  t21  step     task=t2
  t23  step     task=t1
  t25  step     task=t1
  t27  call_step task=t7
  t29  effect   e8 io.emit -> ok (0ms)
  t31  call_step task=t7
  t33  step     task=t1
  t35  halt     done
──────────────────────────────────────────────────────────────────────────────
result: {"topic": "Dark mode support and keyboard shortcuts for a markdown note app", "loop_out": {"topic": "Dark mode support and keyboard shortcuts for a markdown note app", "draft": "Introducing native Dark Mode for a comfortable, eye\u2011friendly writing experience, plus a suite of customizable keyboard shortcuts that speed up markdown formatting and navigation. Upgrade now to enjoy a sleek look and faster workflow in every note.", "review": "APPROVED"}}

$ uv run agent-sql --db "$DB" replay
ok  run #2  agent=draft_review  status=done  ticks=36  effects=3  trace=36 (5 ckpt)
```

</details>

[workflow.sql](workflow.sql) hold the complete declarative definition of this workflow. There are no Python agent classes, graphs, or loop code anywhere, just SQL rows. Once those rows are loaded, step 3 (`agent-sql run draft_review ...`) executes the entire draft-review loop, exit check, and output handoff inside a single recursive SQL query ([src/agent_sql/kernel/kernel.sql](../../src/agent_sql/kernel/kernel.sql)). Python only steps in when the query asks for external I/O (LLM calls and emitting text).

## What to look for in trace

- The `loop` step spawns `drafter` (`t5`) and `reviewer` (`t15`) as child tasks and checks the `until` condition in pure SQL before continuing.
- `announce` emits the final note at `t29` (`io.emit`) by rendering `{loop_out.draft}` from the parent scope, and `replay` verifies the full 36-tick run with zero LLM calls.

<details>
<summary>View workflow.sql</summary>

```sql
-- 01_draft_review_loop: Draft -> Review loop with io.emit (pure SQL).
-- Requires a model row with id = 'default' (see examples/models.sql or models_mock.sql).

INSERT OR REPLACE INTO settings (key, value) VALUES ('max_cost_usd', '0.50');

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'drafter',
    'llm',
    'default',
    'Write a crisp 2-sentence release note for: {topic}. Previous reviewer feedback (if any): {review}',
    'draft',
    '{"max_turns": 4}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'reviewer',
    'llm',
    'default',
    'Review this release note:

{draft}

Reply with exactly APPROVED if it is clear, accurate, and concise. Otherwise give one short sentence of feedback.',
    'review',
    '{"max_turns": 4}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'announce',
    'call',
    NULL,
    'Final release note:
{loop_out.draft}',
    NULL,
    '{"op": "io.emit"}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'refine_loop',
    'loop',
    NULL,
    '',
    'loop_out',
    '{"max_iterations": 3, "until": {"path": "$.review", "op": "=", "value": "APPROVED"}}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'draft_review',
    'sequential',
    NULL,
    '',
    NULL,
    '{}'
);

-- Wire the loop: drafter -> reviewer (repeat up to 3x until review = "APPROVED").
DELETE FROM agent_children WHERE parent_id IN ('refine_loop', 'draft_review');

INSERT INTO agent_children (parent_id, position, child_id) VALUES
    ('refine_loop', 0, 'drafter'),
    ('refine_loop', 1, 'reviewer');

-- Wire the top-level sequence: refine_loop -> announce.
INSERT INTO agent_children (parent_id, position, child_id) VALUES
    ('draft_review', 0, 'refine_loop'),
    ('draft_review', 1, 'announce');
```

</details>

---
Next: [02 - Triage, Parallel Review & Map Fan-out](../02_triage_and_fanout/README.md)
