# 02 — Triage, Parallel Review & Map Fan-out

A classifier labels an incoming request as complex or simple, a router sends simple requests straight to a quick reply, and complex requests fan out to three parallel reviewers plus a map step over the file list before synthesizing a summary and calling a deterministic Python formatting tool via `$ref`. Showcases router conditions, parallel batching, map over an array, Python `@tool` calls with `$ref`, and read-only replay.

```mermaid
flowchart LR
    in(["Input: prompt + files"]) --> clf["classifier (llm)<br/>output_key: route"]
    clf --> rtr{"triage_router<br/>(router)"}
    rtr -- "route == 'complex'" --> par["parallel_checks<br/>(security, clarity, effort)"]
    par --> mp["tag_files (map)<br/>over $.files"]
    mp --> syn["synthesizer (llm)<br/>output_key: summary"]
    rtr -- "default" --> qr["quick_reply (llm)<br/>output_key: summary"]
    syn --> fmt["format_report (call)<br/>@tool via $ref"]
    qr --> fmt
    fmt --> out(["Done"])
```

## Quick run (one command)

```bash
./examples/02_triage_and_fanout/run.sh          # offline mock server (no API key needed)
./examples/02_triage_and_fanout/run.sh --live   # real LLM from examples/models.sql
```

Set `MOCK_LLM_PORT` if port 8765 is already in use.

## Step-by-step CLI commands

```bash
DB=demo02.db

# 1. Configure the default model (use examples/models_mock.sql for offline mock)
export GEMINI_API_KEY="your-key"
uv run agent-sql --db "$DB" sql -f examples/models.sql

# 2. Register the Python @tool and load the workflow SQL, then validate
uv run agent-sql --db "$DB" sql \
    --tools examples/02_triage_and_fanout/tools.py \
    -f examples/02_triage_and_fanout/workflow.sql
uv run agent-sql --db "$DB" check

# 3. Run the complex path (parallel checks + map over files + $ref formatting tool)
uv run agent-sql --db "$DB" run triage_request \
    --tools examples/02_triage_and_fanout/tools.py \
    '{"prompt": "Migrate auth tokens to short-lived JWTs with security audit", "files": ["auth.py", "middleware.py"]}' \
    --stream

# 4. Inspect the batched parallel effects in the timeline and replay read-only
uv run agent-sql --db "$DB" trace
uv run agent-sql --db "$DB" replay
```

[workflow.sql](workflow.sql) is the complete declarative definition of this workflow — routing rules, parallel fan-out, array mapping, and `$ref` tool wiring are all SQL rows (and [tools.py](tools.py) is a single 9-line formatting function). Once loaded, step 3 executes the entire graph and batches all concurrent LLM calls inside a single recursive SQL query ([src/agent_sql/kernel/kernel.sql](../../src/agent_sql/kernel/kernel.sql)).

<details>
<summary>View workflow.sql</summary>

```sql
-- 02_triage_and_fanout: router + parallel fan-out + map + Python @tool ($ref).
-- Requires model 'default' (examples/models*.sql) and tools.py synced via --tools.

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'classifier', 'llm', 'default',
    'Classify the incoming request as either complex (security, architecture, or migration) or simple. Reply with one word: complex or simple.',
    'route', '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'security_check', 'llm', 'default',
    'Check this request for security risks in one sentence.',
    'security', '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'clarity_check', 'llm', 'default',
    'Check this request for clarity and rollback readiness in one sentence.',
    'clarity', '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'effort_estimate', 'llm', 'default',
    'Estimate the implementation effort for this request in one sentence.',
    'effort', '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES ('parallel_checks', 'parallel', NULL, '', 'checks', '{}');

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'tag_file', 'llm', 'default',
    'Tag this file with its primary review focus in one short phrase: {file}',
    NULL, '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'tag_files', 'map', NULL, '', 'file_tags',
    '{"over": "$.files", "item_key": "file"}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'synthesizer', 'llm', 'default',
    'Synthesize a brief review from these notes — Security: {checks.security} | Clarity: {checks.clarity} | Effort: {checks.effort} | Files: {file_tags}',
    'summary', '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES ('deep_review', 'sequential', NULL, '', 'deep', '{}');

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'quick_reply', 'llm', 'default',
    'Give a concise direct response for this simple request.',
    'summary', '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES ('triage_router', 'router', NULL, '', 'triage', '{}');

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'format_report', 'call', NULL, '', 'report',
    '{"tool": "format_triage_report", "arguments": {"route": {"$ref": "$.route"}, "summary": {"$ref": "$.triage.summary", "default": ""}, "deep_summary": {"$ref": "$.triage.deep.summary", "default": ""}}}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES ('triage_request', 'sequential', NULL, '', NULL, '{}');

DELETE FROM agent_children
WHERE parent_id IN ('triage_request', 'triage_router', 'deep_review', 'parallel_checks', 'tag_files');

INSERT INTO agent_children (parent_id, position, child_id, condition) VALUES
    ('parallel_checks', 0, 'security_check', NULL),
    ('parallel_checks', 1, 'clarity_check', NULL),
    ('parallel_checks', 2, 'effort_estimate', NULL),
    ('tag_files', 0, 'tag_file', NULL),
    ('deep_review', 0, 'parallel_checks', NULL),
    ('deep_review', 1, 'tag_files', NULL),
    ('deep_review', 2, 'synthesizer', NULL),
    ('triage_router', 0, 'deep_review', '{"path": "$.route", "op": "=", "value": "complex"}'),
    ('triage_router', 1, 'quick_reply', NULL),
    ('triage_request', 0, 'classifier', NULL),
    ('triage_request', 1, 'triage_router', NULL),
    ('triage_request', 2, 'format_report', NULL);
```

</details>
