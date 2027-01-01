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
