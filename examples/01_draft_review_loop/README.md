# 01 — Draft & Review Loop

A sequential workflow runs a draft-and-review loop up to 3 times until the reviewer replies APPROVED, then emits the final release note via `io.emit`. Showcases sequential, loop (until + max iterations), call / io.emit, `{key}` templates, cost and turn limits, and read-only replay — all defined in pure SQL.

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
    '{"topic": "SQLite agent runtime"}' --stream

# 4. Inspect the execution timeline
uv run agent-sql --db "$DB" trace

# 5. Verify deterministic replay read-only (zero LLM calls)
uv run agent-sql --db "$DB" replay
```

[workflow.sql](workflow.sql) hold the complete declarative definition of this workflow. There are no Python agent classes, graphs, or loop code anywhere, just SQL rows. Once those rows are loaded, step 3 (`agent-sql run draft_review ...`) executes the entire draft-review loop, exit check, and output handoff inside a single recursive SQL query ([src/agent_sql/kernel/kernel.sql](../../src/agent_sql/kernel/kernel.sql)). Python only steps in when the query asks for external I/O (LLM calls and emitting text).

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
