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
