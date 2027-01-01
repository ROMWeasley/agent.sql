# 02 - Triage, Parallel Review & Map Fan-out

A classifier labels an incoming request as complex or simple, a router sends simple requests straight to a quick reply, and complex requests fan out to three parallel reviewers plus a map step over the file list before synthesizing a summary and calling a deterministic Python formatting tool via `$ref`. It also demonstrates **multi-model routing**: routine steps run on the fast `default` model, while security review and final synthesis escalate to the `strong` model.

```mermaid
flowchart LR
    in(["Input: prompt + files"]) --> clf["classifier (default)<br/>output_key: route"]
    clf --> rtr{"triage_router<br/>(router)"}
    rtr -- "route == 'complex'" --> par["parallel_checks<br/>security (strong), clarity (default), effort (default)"]
    par --> mp["tag_files (map, default)<br/>over $.files"]
    mp --> syn["synthesizer (strong)<br/>output_key: summary"]
    rtr -- "default" --> qr["quick_reply (default)<br/>output_key: summary"]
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

# 1. Configure the default and strong models (use examples/models_mock.sql for offline mock)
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

# 4. Inspect the batched parallel effects in the timeline
uv run agent-sql --db "$DB" trace
```

<details>
<summary>Example output (run + trace)</summary>

```console
$ uv run agent-sql --db "$DB" check
ok (13 agents, 2 models, 1 tools)

$ uv run agent-sql --db "$DB" run triage_request \
    --tools examples/02_triage_and_fanout/tools.py \
    '{"prompt": "Migrate auth tokens to short-lived JWTs with security audit", "files": ["auth.py", "middleware.py"]}' \
    --stream
  tick 5   effect  http.post(gemini-4-helium)
  tick 27  effect  http.post(gemini-4-helium), http.post(gemini-4-helium), http.post(gemini-4-helium)
  tick 48  effect  http.post(gemini-4-helium), http.post(gemini-4-helium)
  tick 62  effect  http.post(gemini-4-neon)
  tick 76  effect  py.call(format_triage_report)
  tick 82  done  tokens=1963  wall=2063ms
{"route": "complex", "report": "[TRIAGE: COMPLEX]\nFeasible and low-risk with proper signing/key management; clarify scope, milestones, and rollback plan before starting (~2-3 weeks).", ...}

$ uv run agent-sql --db "$DB" trace
run #1  agent=triage_request  model=-  status=done  tokens=1963  effects=8 (3319ms)  wall=2063ms
──────────────────────────────────────────────────────────────────────────────
  t0   sched
  t1   step     task=t1
  t3   llm_step task=t2
  t5   effect   e3 http.post(gemini-4-helium) -> ok (272ms)
  t7   llm_step task=t2
  t9   step     task=t1
  t11  step     task=t1
  t13  step     task=t4
  t15  step     task=t5
  t17  fanout   task=t6
  t18  fanout   task=t6
  t19  fanout   task=t6
  t21  llm_step task=t7
  t23  llm_step task=t8
  t25  llm_step task=t9
  t27  effect   e10 http.post(gemini-4-helium) -> ok, e11 http.post(gemini-4-helium) -> ok, e12 http.post(gemini-4-helium) -> ok (652ms)
  t29  llm_step task=t7
  t31  llm_step task=t8
  t33  llm_step task=t9
  t35  fanout   task=t6
  t37  step     task=t5
  t39  step     task=t5
  t41  fanout   task=t13
  t42  fanout   task=t13
  t44  llm_step task=t14
  t46  llm_step task=t15
  t48  effect   e16 http.post(gemini-4-helium) -> ok, e17 http.post(gemini-4-helium) -> ok (527ms)
  t50  llm_step task=t14
  t52  llm_step task=t15
  t54  fanout   task=t13
  t56  step     task=t5
  t58  step     task=t5
  t60  llm_step task=t18
  t62  effect   e19 http.post(gemini-4-neon) -> ok (612ms)
  t64  llm_step task=t18
  t66  step     task=t5
  t68  step     task=t4
  t70  step     task=t1
  t72  step     task=t1
  t74  call_step task=t20
  t76  effect   e21 py.call(format_triage_report) -> ok (0ms)
  t78  call_step task=t20
  t80  step     task=t1
  t82  halt     done
──────────────────────────────────────────────────────────────────────────────
result: {"route": "complex", "report": "[TRIAGE: COMPLEX]\nFeasible and low-risk with proper signing/key management; clarify scope, milestones, and rollback plan before starting (~2-3 weeks).", ...}
```

*(Full nested `triage.deep` JSON shortened for readability.)*

</details>

[workflow.sql](workflow.sql) is the complete declarative definition of this workflow: routing rules, model selection per step (`default` vs `strong`), parallel fan-out, array mapping, and `$ref` tool wiring are all SQL rows (and [tools.py](tools.py) is a single 9-line formatting function). Once loaded, step 3 executes the entire graph and batches all concurrent LLM calls inside a single recursive SQL query ([src/agent_sql/kernel/kernel.sql](../../src/agent_sql/kernel/kernel.sql)).

If your provider only gives you one model, point both `default` and `strong` to the same model name in your setup SQL.

## What to look for in trace

- `t27` batches all 3 parallel reviewer calls into one `sys()` call (`652ms`) and `t48` batches both `map` file-tagging calls (`527ms`), keeping total wall time (`2063ms`) well below total effect time (`3319ms`).
- `t76` invokes the Python formatting tool via `$ref` (`py.call(format_triage_report)`), passing resolved scope fields straight from SQL.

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
    'security_check', 'llm', 'strong',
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
    'synthesizer', 'llm', 'strong',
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

---
Previous: [01 - Draft & Review Loop](../01_draft_review_loop/README.md) | Next: [03 - Self-Inspecting SQL Agent](../03_self_inspector/README.md)
