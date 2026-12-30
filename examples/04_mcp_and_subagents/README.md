# 04 - MCP Approval Gate & Dynamic Sub-Agents

A least-privilege operations workflow built in pure SQL. `triage_agent` only has read-only access to `get_service_status` plus two specialist sub-agents (`diagnose_agent` on `default`, `rollback_agent` on `strong`). Before any write action runs, a deterministic `human` gate asks for `yes` / `no`, and a SQL `router` either calls `restart_service` with exact `$ref` parameters or cancels without touching the MCP server.

```mermaid
flowchart LR
    in(["Input: service + symptom"]) --> tr["triage_agent (default)<br/>output_key: plan"]
    tr <--> st["get_service_status<br/>(mcp read-only)"]
    tr <--> dg["diagnose_agent<br/>(sub-agent, default)"]
    tr <--> rb["rollback_agent<br/>(sub-agent, strong)"]
    tr --> app["approve (human.ask)<br/>output_key: approval"]
    app --> gt{"gate (router)"}
    gt -- "approval == 'yes'" --> rst["restart (call)<br/>mcp: restart_service($ref)"]
    gt -- "default" --> cnl["cancel (io.emit)<br/>no MCP write"]
    rst & cnl --> out(["Done"])
```

## Quick run (one command)

```bash
./examples/04_mcp_and_subagents/run.sh          # offline mock server (prompts yes/no)
./examples/04_mcp_and_subagents/run.sh --live   # real LLM from examples/models.sql
```

Set `MOCK_LLM_PORT` if port 8765 is already in use.

## Step-by-step CLI commands

```bash
DB=demo04.db

# 1. Configure the default and strong models (use examples/models_mock.sql for offline mock)
export GEMINI_API_KEY="your-key"
uv run agent-sql --db "$DB" sql -f examples/models.sql

# 2. Load the workflow SQL, discover MCP tools, grant only read access, and validate
uv run agent-sql --db "$DB" sql -f examples/04_mcp_and_subagents/workflow.sql
uv run agent-sql --db "$DB" discover ops_mcp
uv run agent-sql --db "$DB" sql \
    "INSERT INTO agent_tools (agent_id, server_id, tool_name) VALUES ('triage_agent', 'ops_mcp', 'get_service_status') ON CONFLICT DO NOTHING;"
uv run agent-sql --db "$DB" check

# 3. Run interactively (type "yes" to execute restart_service, or "no" to block it)
uv run agent-sql --db "$DB" run ops_assistant \
    '{"service": "checkout-api", "symptom": "Elevated 502 errors after deploy"}' --stream

# 4. Inspect the trace and replay deterministically (zero LLM or human prompts)
uv run agent-sql --db "$DB" trace
uv run agent-sql --db "$DB" replay
```

<details>
<summary>Example output (discover + run + trace + replay)</summary>

```console
$ uv run agent-sql --db "$DB" discover ops_mcp
server   tool
───────────────────────────
ops_mcp  get_service_status
ops_mcp  restart_service

$ uv run agent-sql --db "$DB" check
ok (8 agents, 2 models, 2 tools)

$ uv run agent-sql --db "$DB" run ops_assistant \
    '{"service": "checkout-api", "symptom": "Elevated 502 errors after deploy"}' --stream
  tick 5   effect  llm.chat
  tick 11  effect  mcp.call(get_service_status)
  tick 17  effect  llm.chat
  tick 25  effect  llm.chat
  tick 33  effect  llm.chat
Plan for checkout-api:
Plan: First roll back checkout-api to the prior stable version (v2.18.3) to restore healthy pods, then verify the error rate drops before considering any restart. Restarting the service alone isn't recommended because the underlying deployment break is likely causing the 502s.

Execute MCP call restart_service(service="checkout-api")? (yes / no): yes
  tick 43  effect  human.ask
  tick 55  effect  mcp.call(restart_service)
  tick 63  done  tokens=2019  wall=23971ms
{"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Plan: First roll back checkout-api to the prior stable version (v2.18.3) to restore healthy pods, then verify the error rate drops before considering any restart. Restarting the service alone isn't recommended because the underlying deployment break is likely causing the 502s.", "approval": "yes", "action": {"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Plan: First roll back checkout-api to the prior stable version (v2.18.3) to restore healthy pods, then verify the error rate drops before considering any restart. Restarting the service alone isn't recommended because the underlying deployment break is likely causing the 502s.", "approval": "yes", "restart_result": {"service": "checkout-api", "restarted": true, "healthy_pods": 3, "total_pods": 3, "status": "healthy"}}}

$ uv run agent-sql --db "$DB" trace
run #1  agent=ops_assistant  model=-  status=done  tokens=2019  effects=7 (23971ms)  wall=23971ms
──────────────────────────────────────────────────────────────────────────────
  t0   sched
  t1   step     task=t1
  t3   llm_step task=t2
  t5   effect   e3 llm.chat -> ok (337ms)
  t7   llm_step task=t2
  t9   llm_step task=t2
  t11  effect   e4 mcp.call(get_service_status) -> ok (16ms)
  t13  llm_step task=t2
  t15  llm_step task=t2
  t17  effect   e5 llm.chat -> ok (356ms)
  t19  llm_step task=t2
  t21  llm_step task=t2
  t23  llm_step task=t6
  t25  effect   e7 llm.chat -> ok (722ms)
  t27  llm_step task=t6
  t29  llm_step task=t2
  t31  llm_step task=t2
  t33  effect   e8 llm.chat -> ok (575ms)
  t35  llm_step task=t2
  t37  step     task=t1
  t39  step     task=t1
  t41  call_step task=t9
  t43  effect   e10 human.ask -> ok (21965ms)
  t45  call_step task=t9
  t47  step     task=t1
  t49  step     task=t1
  t51  step     task=t11
  t53  call_step task=t12
  t55  effect   e13 mcp.call(restart_service) -> ok (0ms)
  t57  call_step task=t12
  t59  step     task=t11
  t61  step     task=t1
  t63  halt     done
──────────────────────────────────────────────────────────────────────────────
result: {"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Plan: First roll back checkout-api to the prior stable version (v2.18.3) to restore healthy pods, then verify the error rate drops before considering any restart. Restarting the service alone isn't recommended because the underlying deployment break is likely causing the 502s.", "approval": "yes", "action": {"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Plan: First roll back checkout-api to the prior stable version (v2.18.3) to restore healthy pods, then verify the error rate drops before considering any restart. Restarting the service alone isn't recommended because the underlying deployment break is likely causing the 502s.", "approval": "yes", "restart_result": {"service": "checkout-api", "restarted": true, "healthy_pods": 3, "total_pods": 3, "status": "healthy"}}}

$ uv run agent-sql --db "$DB" replay
ok  run #1  agent=ops_assistant  status=done  ticks=64  effects=7  trace=64 (10 ckpt)
```

</details>

[workflow.sql](workflow.sql) defines the entire workflow, tool permissions, and approval gate as SQL rows; [mcp_server.py](mcp_server.py) is a minimal stdlib stdio JSON-RPC 2.0 server with zero external dependencies. Because `restart_service` is never bound to `triage_agent`, only the deterministic `restart` node behind `gate` can execute it, and no LLM sits between your `yes` and the MCP call.

## What to look for in trace

- `t11` calls read-only `mcp.call(get_service_status)` (`16ms`), and `t23` to `t27` (`task=t6`) runs a dynamic sub-agent spawned by `triage_agent`.
- `t43` pauses on `human.ask` (`21965ms`), and `gate` routes purely in SQL to `t55` `mcp.call(restart_service)` (`0ms`, reusing the pooled stdio MCP session). Typing `no` routes to `cancel` (`io.emit`) instead, and `replay` verifies all 64 ticks without prompting again.

<details>
<summary>View workflow.sql</summary>

```sql
-- 04_mcp_and_subagents: least-privilege MCP approval gate + dynamic sub-agents.
-- Requires models 'default' and 'strong' (examples/models*.sql), then:
--   agent-sql discover ops_mcp
--   INSERT INTO agent_tools (agent_id, server_id, tool_name)
--   VALUES ('triage_agent', 'ops_mcp', 'get_service_status') ON CONFLICT DO NOTHING;

INSERT OR REPLACE INTO tool_servers (id, kind, config)
VALUES (
    'ops_mcp',
    'mcp',
    '{"command": ["python3", "examples/04_mcp_and_subagents/mcp_server.py"], "timeout_s": 10}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES (
    'diagnose_agent', 'llm', 'default',
    'Analyze the service status and symptom, and state the most likely root cause in one concise sentence.',
    NULL,
    'Identify the likely root cause from service status and symptoms.',
    '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES (
    'rollback_agent', 'llm', 'strong',
    'Evaluate whether restarting the service is safe given the recent deploy and traffic impact. Reply in one concise sentence.',
    NULL,
    'Assess whether restarting the service is safe or if rollback is needed.',
    '{"max_turns": 2}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES (
    'triage_agent', 'llm', 'default',
    'Investigate service "{service}" reporting "{symptom}". Check live status with get_service_status, and consult diagnose_agent and rollback_agent as needed. Return a short 2-sentence plan stating whether restarting {service} is recommended.',
    'plan', NULL, '{"max_turns": 6}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES (
    'approve', 'human', NULL,
    'Plan for {service}:
{plan}

Execute MCP call restart_service(service="{service}")? (yes / no): ',
    'approval', NULL, '{}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES (
    'restart', 'call', NULL, '', 'restart_result', NULL,
    '{"server": "ops_mcp", "tool": "restart_service", "arguments": {"service": {"$ref": "$.service"}}}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES (
    'cancel', 'call', NULL,
    'Cancelled by operator. restart_service was not called.',
    NULL, NULL, '{"op": "io.emit"}'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES ('gate', 'router', NULL, '', 'action', NULL, '{}');

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, description, config)
VALUES ('ops_assistant', 'sequential', NULL, '', NULL, NULL, '{}');

-- Expose specialist sub-agents as callable tools to triage_agent.
INSERT OR IGNORE INTO agent_subagents (agent_id, subagent_id) VALUES
    ('triage_agent', 'diagnose_agent'),
    ('triage_agent', 'rollback_agent');

DELETE FROM agent_children WHERE parent_id IN ('gate', 'ops_assistant');
INSERT INTO agent_children (parent_id, position, child_id, condition) VALUES
    ('gate', 0, 'restart', '{"path": "$.approval", "op": "=", "value": "yes"}'),
    ('gate', 1, 'cancel', NULL),
    ('ops_assistant', 0, 'triage_agent', NULL),
    ('ops_assistant', 1, 'approve', NULL),
    ('ops_assistant', 2, 'gate', NULL);
```

</details>

---
Previous: [03 - Self-Inspecting SQL Agent](../03_self_inspector/README.md)
