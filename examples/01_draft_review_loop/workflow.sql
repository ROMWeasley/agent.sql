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
