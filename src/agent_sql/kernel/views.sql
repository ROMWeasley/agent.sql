-- Validation and observability views (applied idempotently on every open_db() call).

CREATE VIEW IF NOT EXISTS definition_errors AS
SELECT
    'agent_unsupported_kind' AS kind,
    a.id AS entity_id,
    'agent kind is not implemented in v0: ' || a.kind AS message
FROM agents AS a
WHERE a.kind != 'llm'

UNION ALL

SELECT
    'agent_missing_model' AS kind,
    a.id AS entity_id,
    'llm agent has no model_id and settings.default_model is unset' AS message
FROM agents AS a
WHERE a.kind = 'llm'
  AND COALESCE(a.model_id, (SELECT s.value FROM settings AS s WHERE s.key = 'default_model')) IS NULL

UNION ALL

SELECT
    'agent_unknown_model' AS kind,
    a.id AS entity_id,
    'llm agent references unknown model: '
        || COALESCE(a.model_id, (SELECT s.value FROM settings AS s WHERE s.key = 'default_model')) AS message
FROM agents AS a
WHERE a.kind = 'llm'
  AND COALESCE(a.model_id, (SELECT s.value FROM settings AS s WHERE s.key = 'default_model')) IS NOT NULL
  AND NOT EXISTS (
      SELECT 1
      FROM models AS m
      WHERE m.id = COALESCE(a.model_id, (SELECT s.value FROM settings AS s WHERE s.key = 'default_model'))
  )

UNION ALL

SELECT
    'agent_invalid_input_schema' AS kind,
    a.id AS entity_id,
    'agent input_schema must be a JSON object' AS message
FROM agents AS a
WHERE a.input_schema IS NOT NULL
  AND json_type(a.input_schema) != 'object'

UNION ALL

SELECT
    'agent_invalid_config' AS kind,
    a.id AS entity_id,
    'agent config must be a JSON object' AS message
FROM agents AS a
WHERE json_type(a.config) != 'object'

UNION ALL

SELECT
    'sql_tool_missing_body' AS kind,
    t.server_id || '.' || t.name AS entity_id,
    'sql tool requires a non-empty SQL body' AS message
FROM tools AS t
JOIN tool_servers AS ts ON ts.id = t.server_id
WHERE ts.kind = 'sql'
  AND (t.body IS NULL OR TRIM(t.body) = '')

UNION ALL

SELECT
    'empty_tool_server_binding' AS kind,
    at.agent_id || '->' || at.server_id AS entity_id,
    'wildcard binding references a tool server with no registered tools' AS message
FROM agent_tools AS at
WHERE at.tool_name IS NULL
  AND NOT EXISTS (
      SELECT 1 FROM tools AS t WHERE t.server_id = at.server_id
  )

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.trace_level must be off, steps, or full' AS message
FROM settings AS s
WHERE s.key = 'trace_level'
  AND s.value NOT IN ('off', 'steps', 'full')

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.max_ticks must be a positive integer' AS message
FROM settings AS s
WHERE s.key = 'max_ticks'
  AND (
      s.value = ''
      OR s.value GLOB '*[^0-9]*'
      OR CAST(s.value AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.effect_timeout_s must be a positive number' AS message
FROM settings AS s
WHERE s.key = 'effect_timeout_s'
  AND (
      s.value = ''
      OR s.value GLOB '*[^0-9.]*'
      OR s.value LIKE '%.%.%'
      OR NOT (CAST(s.value AS REAL) > 0.0)
  )

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.default_model references unknown model: ' || s.value AS message
FROM settings AS s
WHERE s.key = 'default_model'
  AND NOT EXISTS (
      SELECT 1 FROM models AS m WHERE m.id = s.value
  );

CREATE VIEW IF NOT EXISTS agent_definition_errors AS
WITH RECURSIVE reachable(root_agent_id, agent_id) AS (
    SELECT a.id, a.id
    FROM agents AS a
    UNION
    SELECT r.root_agent_id, ac.child_id
    FROM reachable AS r
    JOIN agent_children AS ac ON ac.parent_id = r.agent_id
    UNION
    SELECT r.root_agent_id, asub.subagent_id
    FROM reachable AS r
    JOIN agent_subagents AS asub ON asub.agent_id = r.agent_id
)
SELECT
    root.id AS root_agent_id,
    de.kind,
    de.entity_id,
    de.message
FROM agents AS root
JOIN definition_errors AS de
  ON (
      de.kind = 'invalid_setting'
      AND (
          de.entity_id != 'default_model'
          OR EXISTS (
              SELECT 1
              FROM reachable AS r
              JOIN agents AS a ON a.id = r.agent_id
              WHERE r.root_agent_id = root.id
                AND a.kind = 'llm'
                AND a.model_id IS NULL
          )
      )
  )
  OR (
      de.kind != 'invalid_setting'
      AND EXISTS (
          SELECT 1
          FROM reachable AS r
          WHERE r.root_agent_id = root.id
            AND r.agent_id = de.entity_id
      )
  )
  OR (
      de.kind = 'empty_tool_server_binding'
      AND EXISTS (
          SELECT 1
          FROM reachable AS r
          WHERE r.root_agent_id = root.id
            AND SUBSTR(de.entity_id, 1, LENGTH(r.agent_id) + 2) = (r.agent_id || '->')
      )
  )
  OR (
      de.kind = 'sql_tool_missing_body'
      AND EXISTS (
          SELECT 1
          FROM reachable AS r
          JOIN agent_tools AS at ON at.agent_id = r.agent_id
          JOIN tools AS t
            ON t.server_id = at.server_id
           AND (at.tool_name IS NULL OR at.tool_name = t.name)
          WHERE r.root_agent_id = root.id
            AND (t.server_id || '.' || t.name) = de.entity_id
      )
  );

CREATE VIEW IF NOT EXISTS trace_timeline AS
SELECT
    tr.run_id,
    tr.tick,
    tr.seq,
    tr.phase,
    tr.status,
    tr.active_task,
    CASE WHEN tr.pending IS NOT NULL THEN json_array_length(tr.pending) END AS pending_count,
    CASE
        WHEN tr.phase = 'effect' AND tr.pending IS NOT NULL THEN (
            SELECT group_concat(
                (p.value ->> '$.id')
                || ' '
                || (p.value ->> '$.op')
                || CASE
                    WHEN (p.value ->> '$.op') = 'py.call'
                         AND (p.value ->> '$.args.name') IS NOT NULL
                        THEN '(' || (p.value ->> '$.args.name') || ')'
                    ELSE ''
                END
                || ' -> '
                || CASE
                    WHEN e.effect_id IS NULL THEN 'cancelled'
                    WHEN json_type(e.completion, '$.ok') = 'true' THEN 'ok'
                    ELSE 'err'
                END,
                ', '
                ORDER BY p.key ASC
            )
            FROM json_each(tr.pending) AS p
            LEFT JOIN effects AS e ON e.run_id = tr.run_id AND e.effect_id = (p.value ->> '$.id')
        )
    END AS effect_summary,
    CASE
        WHEN tr.phase = 'effect' AND tr.pending IS NOT NULL THEN (
            SELECT MAX(CAST(e.completion ->> '$.meta.ms' AS INTEGER))
            FROM json_each(tr.pending) AS p
            JOIN effects AS e ON e.run_id = tr.run_id AND e.effect_id = (p.value ->> '$.id')
        )
    END AS batch_ms,
    COALESCE(CAST(tr.usage ->> '$.tokens' AS INTEGER), 0) AS tokens,
    CASE WHEN tr.tasks IS NOT NULL AND tr.contexts IS NOT NULL THEN 1 ELSE 0 END AS has_checkpoint,
    tr.created_at
FROM trace AS tr;

CREATE VIEW IF NOT EXISTS run_summary AS
SELECT
    r.id AS run_id,
    r.agent_id,
    r.session_id,
    r.status,
    COALESCE(
        r.definitions ->> '$.model.model_name',
        r.definitions ->> '$.agent.model_id'
    ) AS model_name,
    (SELECT COUNT(*) FROM trace AS tr WHERE tr.run_id = r.id) AS ticks,
    (SELECT COUNT(*) FROM effects AS e WHERE e.run_id = r.id) AS effect_count,
    (SELECT COUNT(*) FROM effects AS e WHERE e.run_id = r.id AND e.op = 'llm.chat') AS llm_calls,
    (
        SELECT COUNT(*)
        FROM effects AS e
        WHERE e.run_id = r.id
          AND e.op IN ('py.call', 'mcp.call', 'sql.query')
    ) AS tool_calls,
    COALESCE(CAST(r.usage ->> '$.tokens' AS INTEGER), 0) AS tokens,
    COALESCE(
        (
            SELECT SUM(CAST(e.completion ->> '$.meta.ms' AS INTEGER))
            FROM effects AS e
            WHERE e.run_id = r.id
        ),
        0
    ) AS effect_ms,
    r.result,
    r.started_at,
    r.finished_at
FROM runs AS r;
