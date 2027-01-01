# 04 - MCP Approval Gate & Dynamic Sub-Agents

A least-privilege operations workflow built in pure SQL. `triage_agent` only has read-only access to `get_service_status` plus two specialist sub-agents (`diagnose_agent` on `default`, `rollback_agent` on `strong`). Tool schemas are discovered lazily inside `kernel.sql` over Streamable HTTP (`http.post`) — no pre-populated `tools` rows or `discover` command needed. Before any write action runs, a deterministic `human` gate asks for `yes` / `no`, and a SQL `router` either calls `restart_service` with exact `$ref` parameters or cancels without touching the MCP server.

```mermaid
flowchart LR
    in(["Input: service + symptom"]) --> tr["triage_agent (default)<br/>output_key: plan"]
    tr <--> st["get_service_status<br/>(HTTP MCP read-only)"]
    tr <--> dg["diagnose_agent<br/>(sub-agent, default)"]
    tr <--> rb["rollback_agent<br/>(sub-agent, strong)"]
    tr --> app["approve (human.ask)<br/>output_key: approval"]
    app --> gt{"gate (router)"}
    gt -- "approval == 'yes'" --> rst["restart (call)<br/>MCP: restart_service($ref)"]
    gt -- "default" --> cnl["cancel (io.emit)<br/>no MCP write"]
    rst & cnl --> out(["Done"])
```

## Quick run (one command)

```bash
./examples/04_mcp_and_subagents/run.sh          # offline mock server (prompts yes/no)
./examples/04_mcp_and_subagents/run.sh --live   # real LLM from examples/models.sql
```

Set `MOCK_LLM_PORT` (default `8765`) or `MCP_PORT` (default `8766`) if those ports are already in use.

## Step-by-step CLI commands

```bash
DB=demo04.db

# 1. Start the demo Streamable HTTP MCP server in another terminal
uv run python examples/04_mcp_and_subagents/mcp_server.py --port 8766

# 2. Configure the default and strong models (use examples/models_mock.sql for offline mock)
export GEMINI_API_KEY="your-key"
uv run agent-sql --db "$DB" sql -f examples/models.sql

# 3. Load the workflow SQL (includes explicit read-only binding) and validate
uv run agent-sql --db "$DB" sql -f examples/04_mcp_and_subagents/workflow.sql
uv run agent-sql --db "$DB" check

# 4. Run interactively (type "yes" to execute restart_service, or "no" to block it)
uv run agent-sql --db "$DB" run ops_assistant \
    '{"service": "checkout-api", "symptom": "Elevated 502 errors after deploy"}' --stream

# 5. Inspect the trace
uv run agent-sql --db "$DB" trace
```

<details>
<summary>Example output (offline mock: check + run + trace)</summary>

```console
$ uv run agent-sql --db "$DB" check
ok (8 agents, 2 models, 0 tools)

$ uv run agent-sql --db "$DB" run ops_assistant \
    '{"service": "checkout-api", "symptom": "Elevated 502 errors after deploy"}' --stream
  tick 5   effect  http.post(initialize)
  tick 9   effect  http.post(notifications/initialized)
  tick 13  effect  http.post(tools/list)
  tick 21  effect  http.post(mock-fast)
  tick 30  effect  http.post(tools/call:get_service_status), http.post(mock-fast)
  tick 39  effect  http.post(mock-fast)
Plan for checkout-api:
Summary from tool results: [mock] Summarize the current state. | {"service":"example","status":"degraded","error_rate":"14.2%","healthy_pods":1,"total_pods":3,"last_deploy":"v2.18.4 (12m ago)"}

Execute MCP call restart_service(service="checkout-api")? (yes / no): yes
  tick 49  effect  human.ask
  tick 61  effect  http.post(tools/call:restart_service)
  tick 69  done  tokens=520  cost=$0.000201  wall=22ms
{"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Summary from tool results: [mock] Summarize the current state. | {\"service\":\"example\",\"status\":\"degraded\",\"error_rate\":\"14.2%\",\"healthy_pods\":1,\"total_pods\":3,\"last_deploy\":\"v2.18.4 (12m ago)\"}", "approval": "yes", "action": {"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Summary from tool results: [mock] Summarize the current state. | {\"service\":\"example\",\"status\":\"degraded\",\"error_rate\":\"14.2%\",\"healthy_pods\":1,\"total_pods\":3,\"last_deploy\":\"v2.18.4 (12m ago)\"}", "approval": "yes", "restart_result": {"service": "checkout-api", "restarted": true, "healthy_pods": 3, "total_pods": 3, "status": "healthy"}}}

$ uv run agent-sql --db "$DB" trace
run #1  agent=ops_assistant  model=mock-fast  status=done  tokens=520  cost=$0.000201  effects=9 (23ms)  wall=22ms
──────────────────────────────────────────────────────────────────────────────
  t0   sched
  t1   step     task=t1
  t3   llm_step task=t2
  t5   effect   e3 http.post(initialize) -> ok (16ms)
  t7   mcp_step task=m_ops_mcp
  t9   effect   e4 http.post(notifications/initialized) -> ok (2ms)
  t11  mcp_step task=m_ops_mcp
  t13  effect   e5 http.post(tools/list) -> ok (0ms)
  t15  mcp_step task=m_ops_mcp
  t17  mcp_step task=t2
  t19  llm_step task=t2
  t21  effect   e6 http.post(mock-fast) -> ok (1ms)
  t23  llm_step task=t2
  t25  llm_step task=t2
  t26  llm_step task=t2
  t28  llm_step task=t7
  t30  effect   e8 http.post(tools/call:get_service_status) -> ok, e9 http.post(mock-fast) -> ok (1ms)
  t32  llm_step task=t7
  t34  llm_step task=t2
  t35  llm_step task=t2
  t37  llm_step task=t2
  t39  effect   e10 http.post(mock-fast) -> ok (1ms)
  t41  llm_step task=t2
  t43  step     task=t1
  t45  step     task=t1
  t47  call_step task=t11
  t49  effect   e12 human.ask -> ok (0ms)
  t51  call_step task=t11
  t53  step     task=t1
  t55  step     task=t1
  t57  step     task=t13
  t59  call_step task=t14
  t61  effect   e15 http.post(tools/call:restart_service) -> ok (1ms)
  t63  call_step task=t14
  t65  step     task=t13
  t67  step     task=t1
  t69  halt     done
──────────────────────────────────────────────────────────────────────────────
result: {"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Summary from tool results: [mock] Summarize the current state. | {\"service\":\"example\",\"status\":\"degraded\",\"error_rate\":\"14.2%\",\"healthy_pods\":1,\"total_pods\":3,\"last_deploy\":\"v2.18.4 (12m ago)\"}", "approval": "yes", "action": {"service": "checkout-api", "symptom": "Elevated 502 errors after deploy", "plan": "Summary from tool results: [mock] Summarize the current state. | {\"service\":\"example\",\"status\":\"degraded\",\"error_rate\":\"14.2%\",\"healthy_pods\":1,\"total_pods\":3,\"last_deploy\":\"v2.18.4 (12m ago)\"}", "approval": "yes", "restart_result": {"service": "checkout-api", "restarted": true, "healthy_pods": 3, "total_pods": 3, "status": "healthy"}}}
```

</details>

[workflow.sql](workflow.sql) defines the entire workflow, tool permissions, and approval gate as SQL rows; [mcp_server.py](mcp_server.py) is a minimal stdlib Streamable HTTP (`ThreadingHTTPServer`) JSON-RPC 2.0 server with zero external dependencies. Because `restart_service` is never bound to `triage_agent`, only the deterministic `restart` node behind `gate` can execute it, and no LLM sits between your `yes` and the MCP call.

## What to look for in trace

- `t5` to `t17` run the pure-SQL MCP handshake (`initialize`, `notifications/initialized`, `tools/list`) once over `http.post`, caching the session id and discovered tool schemas in `world.contexts._mcp` with `0` rows in `tools`.
- `t30` batches read-only `http.post(tools/call:get_service_status)` alongside the dynamic `diagnose_agent` sub-agent (`task=t7`).
- `t49` pauses on `human.ask`, and `gate` routes purely in SQL to `t61` `http.post(tools/call:restart_service)` reusing the same `Mcp-Session-Id` without re-initializing. Typing `no` routes to `cancel` (`io.emit`) instead.

<details>
<summary>View workflow.sql</summary>

```sql
-- 04_mcp_and_subagents: least-privilege MCP approval gate + dynamic sub-agents.
-- Requires models 'default' and 'strong' (examples/models*.sql) and mcp_server.py running.
-- Tool schemas are discovered lazily inside kernel.sql over Streamable HTTP (no tools rows needed).

INSERT OR REPLACE INTO tool_servers (id, kind, config)
VALUES (
    'ops_mcp',
    'mcp',
    '{"url": "http://127.0.0.1:8766/mcp", "timeout_s": 10}'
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

-- Grant triage_agent read-only access to get_service_status only (restart_service stays behind gate).
INSERT OR IGNORE INTO agent_tools (agent_id, server_id, tool_name) VALUES
    ('triage_agent', 'ops_mcp', 'get_service_status');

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
