-- 03_self_inspector: 100% pure SQL agent that inspects its own past runs.
-- Zero Python files in this folder — even the tools are read-only SQL queries.
-- Requires model 'default' (examples/models.sql or examples/models_mock.sql).

-- Empty config uses the default read-only allowlist:
-- runs, trace, effects, run_summary, and trace_timeline.
INSERT OR REPLACE INTO tool_servers (id, kind, config)
VALUES ('obs_sql', 'sql', '{}');

INSERT OR REPLACE INTO tools (server_id, name, description, input_schema, body)
VALUES (
    'obs_sql',
    'recent_runs',
    'List the most recent agent runs with status, token usage, and wall time.',
    '{"type": "object", "properties": {"limit": {"type": "integer", "description": "Max rows to return"}}, "required": ["limit"]}',
    'SELECT run_id, agent_id, session_id, status, tokens, wall_ms, effect_count FROM run_summary ORDER BY run_id DESC LIMIT :limit'
);

INSERT OR REPLACE INTO tools (server_id, name, description, input_schema, body)
VALUES (
    'obs_sql',
    'effect_breakdown',
    'Summarize executed effects by op with call counts, total duration (ms), and failures.',
    '{"type": "object", "properties": {}}',
    'SELECT op, COUNT(*) AS calls, COALESCE(SUM(CAST(json_extract(completion, ''$.meta.ms'') AS INTEGER)), 0) AS total_ms, SUM(CASE WHEN json_type(completion, ''$.ok'') != ''true'' THEN 1 ELSE 0 END) AS failures FROM effects GROUP BY op ORDER BY calls DESC'
);

INSERT OR REPLACE INTO tools (server_id, name, description, input_schema, body)
VALUES (
    'obs_sql',
    'slowest_runs',
    'Return the slowest recorded runs ordered by wall_ms descending.',
    '{"type": "object", "properties": {"limit": {"type": "integer", "description": "Max rows to return"}}, "required": ["limit"]}',
    'SELECT run_id, agent_id, status, tokens, llm_calls, tool_calls, wall_ms FROM run_summary ORDER BY wall_ms DESC LIMIT :limit'
);

INSERT OR REPLACE INTO agents (id, kind, model_id, instruction, output_key, config)
VALUES (
    'inspector',
    'llm',
    'default',
    'You are a database observability assistant. Use your read-only SQL tools to inspect past agent runs, token usage, and effect timings, then answer concisely with concrete numbers.',
    NULL,
    '{"max_turns": 6}'
);

-- Wildcard binding (tool_name = NULL) exposes every tool on obs_sql to inspector.
INSERT OR IGNORE INTO agent_tools (agent_id, server_id, tool_name)
VALUES ('inspector', 'obs_sql', NULL);
