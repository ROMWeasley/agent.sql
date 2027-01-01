-- Validation and observability views (applied idempotently on every open_db() call).
-- Drop and recreate views so existing v2 databases pick up updated view definitions.

DROP VIEW IF EXISTS agent_definition_errors;
DROP VIEW IF EXISTS definition_errors;
DROP VIEW IF EXISTS trace_timeline;
DROP VIEW IF EXISTS run_summary;

CREATE VIEW definition_errors AS
SELECT
    'agent_unsupported_kind' AS kind,
    a.id AS entity_id,
    'agent kind is not implemented yet: ' || a.kind AS message
FROM agents AS a
WHERE a.kind NOT IN ('llm', 'call', 'human', 'sequential', 'router', 'loop', 'parallel', 'map')

UNION ALL

SELECT
    'sequential_no_children' AS kind,
    a.id AS entity_id,
    'sequential agent requires at least one child in agent_children' AS message
FROM agents AS a
WHERE a.kind = 'sequential'
  AND NOT EXISTS (
      SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id
  )

UNION ALL

SELECT
    'sequential_child_condition' AS kind,
    a.id AS entity_id,
    'sequential child at position ' || ac.position || ' cannot have a condition' AS message
FROM agents AS a
JOIN agent_children AS ac ON ac.parent_id = a.id
WHERE a.kind = 'sequential'
  AND ac.condition IS NOT NULL

UNION ALL

SELECT
    'router_no_children' AS kind,
    a.id AS entity_id,
    'router agent requires at least one child in agent_children' AS message
FROM agents AS a
WHERE a.kind = 'router'
  AND NOT EXISTS (
      SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id
  )

UNION ALL

SELECT
    'router_non_last_default' AS kind,
    a.id AS entity_id,
    'router default branch (condition IS NULL) at position ' || ac.position || ' must be the last child' AS message
FROM agents AS a
JOIN agent_children AS ac ON ac.parent_id = a.id
WHERE a.kind = 'router'
  AND ac.condition IS NULL
  AND EXISTS (
      SELECT 1
      FROM agent_children AS ac2
      WHERE ac2.parent_id = ac.parent_id
        AND ac2.position > ac.position
  )

UNION ALL

SELECT
    'parallel_no_children' AS kind,
    a.id AS entity_id,
    'parallel agent requires at least one child in agent_children' AS message
FROM agents AS a
WHERE a.kind = 'parallel'
  AND NOT EXISTS (
      SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id
  )

UNION ALL

SELECT
    'parallel_child_condition' AS kind,
    a.id AS entity_id,
    'parallel child at position ' || ac.position || ' cannot have a condition' AS message
FROM agents AS a
JOIN agent_children AS ac ON ac.parent_id = a.id
WHERE a.kind = 'parallel'
  AND ac.condition IS NOT NULL

UNION ALL

SELECT
    'parallel_duplicate_output_key' AS kind,
    a.id AS entity_id,
    'parallel children share duplicate output_key: ' || c.output_key AS message
FROM agents AS a
JOIN agent_children AS ac ON ac.parent_id = a.id
JOIN agents AS c ON c.id = ac.child_id
WHERE a.kind = 'parallel'
  AND c.output_key IS NOT NULL
GROUP BY a.id, c.output_key
HAVING COUNT(*) > 1

UNION ALL

SELECT
    'map_wrong_child_count' AS kind,
    a.id AS entity_id,
    'map agent requires exactly one child in agent_children' AS message
FROM agents AS a
WHERE a.kind = 'map'
  AND (SELECT COUNT(*) FROM agent_children AS ac WHERE ac.parent_id = a.id) != 1

UNION ALL

SELECT
    'map_child_condition' AS kind,
    a.id AS entity_id,
    'map child at position ' || ac.position || ' cannot have a condition' AS message
FROM agents AS a
JOIN agent_children AS ac ON ac.parent_id = a.id
WHERE a.kind = 'map'
  AND ac.condition IS NOT NULL

UNION ALL

SELECT
    'map_invalid_config' AS kind,
    a.id AS entity_id,
    'map config.over must be a safe JSON path starting with $.' AS message
FROM agents AS a
WHERE a.kind = 'map'
  AND json_type(a.config) = 'object'
  AND CASE
      -- Separate WHEN short-circuits quotes/backslashes before json_each split.
      WHEN COALESCE(json_type(a.config, '$.over'), '') != 'text'
        OR (a.config ->> '$.over') NOT GLOB '$.*'
        OR SUBSTR(a.config ->> '$.over', 3) = ''
        OR SUBSTR(a.config ->> '$.over', 3) GLOB '*[^]a-zA-Z0-9_.[-]*'
          THEN 1
      WHEN EXISTS (
          SELECT 1
          FROM json_each('["' || REPLACE(SUBSTR(a.config ->> '$.over', 3), '.', '","') || '"]') AS seg
          WHERE seg.value = ''
             OR EXISTS (
                 SELECT 1
                 FROM json_each('["' || REPLACE(seg.value, '[', '","') || '"]') AS part
                 WHERE (part.key = 0 AND (part.value = '' OR INSTR(part.value, ']') > 0))
                    OR (part.key > 0 AND (
                        LENGTH(part.value) < 2
                        OR SUBSTR(part.value, -1) != ']'
                        OR SUBSTR(part.value, 1, LENGTH(part.value) - 1) GLOB '*[^0-9]*'
                    ))
             )
      )
          THEN 1
      ELSE 0
  END = 1

UNION ALL

SELECT
    'map_invalid_config' AS kind,
    a.id AS entity_id,
    'map config.item_key must be a non-empty identifier ([a-zA-Z0-9_-]+)' AS message
FROM agents AS a
WHERE a.kind = 'map'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.item_key') IS NOT NULL
  AND (
      json_type(a.config, '$.item_key') != 'text'
      OR (a.config ->> '$.item_key') = ''
      OR (a.config ->> '$.item_key') GLOB '*[^a-zA-Z0-9_-]*'
  )

UNION ALL

SELECT
    'loop_no_children' AS kind,
    a.id AS entity_id,
    'loop agent requires at least one child in agent_children' AS message
FROM agents AS a
WHERE a.kind = 'loop'
  AND NOT EXISTS (
      SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id
  )

UNION ALL

SELECT
    'loop_child_condition' AS kind,
    a.id AS entity_id,
    'loop child at position ' || ac.position || ' cannot have a condition' AS message
FROM agents AS a
JOIN agent_children AS ac ON ac.parent_id = a.id
WHERE a.kind = 'loop'
  AND ac.condition IS NOT NULL

UNION ALL

SELECT
    'loop_invalid_config' AS kind,
    a.id AS entity_id,
    'loop config.max_iterations must be a positive integer' AS message
FROM agents AS a
WHERE a.kind = 'loop'
  AND json_type(a.config) = 'object'
  AND (
      COALESCE(json_type(a.config, '$.max_iterations'), '') != 'integer'
      OR CAST(a.config ->> '$.max_iterations' AS INTEGER) <= 0
  )

UNION ALL

SELECT
    checked.err_kind AS kind,
    checked.parent_id AS entity_id,
    checked.prefix || checked.err AS message
FROM (
    SELECT
        src.err_kind,
        src.parent_id,
        src.prefix,
        CASE
            WHEN json_type(src.cond) != 'object'
                THEN 'condition must be a JSON object'
            -- Separate WHEN short-circuits quotes/backslashes before json_each split.
            WHEN COALESCE(json_type(src.cond, '$.path'), '') != 'text'
              OR (src.cond ->> '$.path') NOT GLOB '$.*'
              OR SUBSTR(src.cond ->> '$.path', 3) = ''
              OR SUBSTR(src.cond ->> '$.path', 3) GLOB '*[^]a-zA-Z0-9_.[-]*'
                THEN 'condition.path must be a safe JSON path starting with $.'
            WHEN EXISTS (
                SELECT 1
                FROM json_each('["' || REPLACE(SUBSTR(src.cond ->> '$.path', 3), '.', '","') || '"]') AS seg
                WHERE seg.value = ''
                   OR EXISTS (
                       SELECT 1
                       FROM json_each('["' || REPLACE(seg.value, '[', '","') || '"]') AS part
                       WHERE (part.key = 0 AND (part.value = '' OR INSTR(part.value, ']') > 0))
                          OR (part.key > 0 AND (
                              LENGTH(part.value) < 2
                              OR SUBSTR(part.value, -1) != ']'
                              OR SUBSTR(part.value, 1, LENGTH(part.value) - 1) GLOB '*[^0-9]*'
                          ))
                   )
            )
                THEN 'condition.path must be a safe JSON path starting with $.'
            WHEN COALESCE(json_type(src.cond, '$.op'), '') != 'text'
              OR (src.cond ->> '$.op') NOT IN ('=', '!=', '<', '<=', '>', '>=', 'exists', 'not_exists', 'in')
                THEN 'unsupported condition.op: ' || COALESCE(src.cond ->> '$.op', '')
            WHEN (src.cond ->> '$.op') IN ('=', '!=')
             AND json_type(src.cond, '$.value') IS NULL
                THEN 'condition.value is required for ' || (src.cond ->> '$.op')
            WHEN (src.cond ->> '$.op') IN ('<', '<=', '>', '>=')
             AND COALESCE(json_type(src.cond, '$.value'), '') NOT IN ('integer', 'real', 'text')
                THEN 'condition.value must be a number or string for ' || (src.cond ->> '$.op')
            WHEN (src.cond ->> '$.op') = 'in'
             AND COALESCE(json_type(src.cond, '$.value'), '') != 'array'
                THEN 'condition.value must be an array for in'
        END AS err
    FROM (
        SELECT
            'invalid_child_condition' AS err_kind,
            ac.parent_id,
            'router child at position ' || ac.position || ': ' AS prefix,
            ac.condition AS cond
        FROM agents AS a
        JOIN agent_children AS ac ON ac.parent_id = a.id
        WHERE a.kind = 'router'
          AND ac.condition IS NOT NULL
        UNION ALL
        SELECT
            'loop_invalid_config' AS err_kind,
            a.id AS parent_id,
            'loop config.until: ' AS prefix,
            a.config -> '$.until' AS cond
        FROM agents AS a
        WHERE a.kind = 'loop'
          AND json_type(a.config) = 'object'
          AND json_type(a.config, '$.until') IS NOT NULL
    ) AS src
) AS checked
WHERE checked.err IS NOT NULL

UNION ALL

SELECT
    'human_invalid_config' AS kind,
    a.id AS entity_id,
    'human config.prompt must be a string' AS message
FROM agents AS a
WHERE a.kind = 'human'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.prompt') IS NOT NULL
  AND json_type(a.config, '$.prompt') != 'text'

UNION ALL

SELECT
    'human_invalid_config' AS kind,
    a.id AS entity_id,
    'human config.timeout_s must be a positive number' AS message
FROM agents AS a
WHERE a.kind = 'human'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.timeout_s') IS NOT NULL
  AND (
      json_type(a.config, '$.timeout_s') NOT IN ('integer', 'real')
      OR CAST(a.config ->> '$.timeout_s' AS REAL) <= 0.0
  )

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    a.id AS entity_id,
    'call config.timeout_s must be a positive number' AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.timeout_s') IS NOT NULL
  AND (
      json_type(a.config, '$.timeout_s') NOT IN ('integer', 'real')
      OR CAST(a.config ->> '$.timeout_s' AS REAL) <= 0.0
  )

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    a.id AS entity_id,
    'call agent cannot specify both config.op and config.tool' AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.op') IS NOT NULL
  AND json_type(a.config, '$.tool') IS NOT NULL

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    a.id AS entity_id,
    'call agent requires config.tool or config.op = "io.emit"' AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.op') IS NULL
  AND json_type(a.config, '$.tool') IS NULL

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    a.id AS entity_id,
    'call config.arguments must be a JSON object' AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.arguments') IS NOT NULL
  AND json_type(a.config, '$.arguments') != 'object'

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    checked.agent_id AS entity_id,
    checked.err AS message
FROM (
    SELECT
        a.id AS agent_id,
        CASE
            WHEN EXISTS (
                SELECT 1
                FROM json_each(arg.value) AS rk
                WHERE rk.key NOT IN ('$ref', 'default')
            )
                THEN 'call config.arguments.' || arg.key || ' $ref object only allows "$ref" and optional "default" keys'
            -- Separate WHEN short-circuits quotes/backslashes before json_each split.
            WHEN COALESCE(json_type(arg.value, '$."$ref"'), '') != 'text'
              OR (arg.value ->> '$."$ref"') NOT GLOB '$.*'
              OR SUBSTR(arg.value ->> '$."$ref"', 3) = ''
              OR SUBSTR(arg.value ->> '$."$ref"', 3) GLOB '*[^]a-zA-Z0-9_.[-]*'
                THEN 'call config.arguments.' || arg.key || ' $ref must be a safe JSON path starting with $.'
            WHEN EXISTS (
                SELECT 1
                FROM json_each('["' || REPLACE(SUBSTR(arg.value ->> '$."$ref"', 3), '.', '","') || '"]') AS seg
                WHERE seg.value = ''
                   OR EXISTS (
                       SELECT 1
                       FROM json_each('["' || REPLACE(seg.value, '[', '","') || '"]') AS part
                       WHERE (part.key = 0 AND (part.value = '' OR INSTR(part.value, ']') > 0))
                          OR (part.key > 0 AND (
                              LENGTH(part.value) < 2
                              OR SUBSTR(part.value, -1) != ']'
                              OR SUBSTR(part.value, 1, LENGTH(part.value) - 1) GLOB '*[^0-9]*'
                          ))
                   )
            )
                THEN 'call config.arguments.' || arg.key || ' $ref must be a safe JSON path starting with $.'
        END AS err
    FROM agents AS a
    JOIN json_each(
        CASE
            WHEN a.kind = 'call'
             AND json_type(a.config) = 'object'
             AND json_type(a.config, '$.arguments') = 'object'
                THEN a.config -> '$.arguments'
        END
    ) AS arg
    WHERE arg.type = 'object'
      AND json_type(arg.value, '$."$ref"') IS NOT NULL
) AS checked
WHERE checked.err IS NOT NULL

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    a.id AS entity_id,
    'unsupported call op: ' || COALESCE(a.config ->> '$.op', '') AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.op') IS NOT NULL
  AND (
      json_type(a.config, '$.op') != 'text'
      OR (a.config ->> '$.op') != 'io.emit'
  )

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    a.id AS entity_id,
    'call config.tool must be a non-empty string' AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.tool') IS NOT NULL
  AND (
      json_type(a.config, '$.tool') != 'text'
      OR (a.config ->> '$.tool') = ''
  )

UNION ALL

SELECT
    'call_invalid_config' AS kind,
    a.id AS entity_id,
    'call config.server must be a non-empty string' AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.tool') IS NOT NULL
  AND json_type(a.config, '$.server') IS NOT NULL
  AND (
      json_type(a.config, '$.server') != 'text'
      OR (a.config ->> '$.server') = ''
  )

UNION ALL

SELECT
    'call_unknown_tool' AS kind,
    a.id AS entity_id,
    'call agent references unknown tool: ' || (a.config ->> '$.tool') AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.op') IS NULL
  AND json_type(a.config, '$.tool') = 'text'
  AND (a.config ->> '$.tool') != ''
  AND (
      json_type(a.config, '$.server') IS NULL
      OR (json_type(a.config, '$.server') = 'text' AND (a.config ->> '$.server') != '')
  )
  AND NOT EXISTS (
      SELECT 1
      FROM tools AS t
      JOIN tool_servers AS ts ON ts.id = t.server_id
      WHERE ts.kind != 'mcp'
        AND t.name = (a.config ->> '$.tool')
        AND (
            json_type(a.config, '$.server') IS NULL
            OR t.server_id = (a.config ->> '$.server')
        )
  )
  AND NOT (
      json_type(a.config, '$.server') = 'text'
      AND EXISTS (
          SELECT 1
          FROM tool_servers AS ts
          WHERE ts.id = (a.config ->> '$.server')
            AND ts.kind = 'mcp'
      )
  )
  AND NOT (
      json_type(a.config, '$.server') IS NULL
      AND EXISTS (
          SELECT 1
          FROM agent_tools AS at_mcp
          JOIN tool_servers AS ts_mcp ON ts_mcp.id = at_mcp.server_id
          WHERE at_mcp.agent_id = a.id
            AND ts_mcp.kind = 'mcp'
            AND (at_mcp.tool_name IS NULL OR at_mcp.tool_name = (a.config ->> '$.tool'))
      )
  )

UNION ALL

SELECT
    'call_ambiguous_tool' AS kind,
    a.id AS entity_id,
    'call agent references ambiguous tool (specify config.server): ' || (a.config ->> '$.tool') AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.op') IS NULL
  AND json_type(a.config, '$.tool') = 'text'
  AND (a.config ->> '$.tool') != ''
  AND json_type(a.config, '$.server') IS NULL
  AND (
      (
          SELECT COUNT(DISTINCT m.server_id)
          FROM (
              SELECT at_m.server_id
              FROM agent_tools AS at_m
              JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
              JOIN tools AS t_m
                ON t_m.server_id = at_m.server_id
               AND (at_m.tool_name IS NULL OR at_m.tool_name = t_m.name)
              WHERE at_m.agent_id = a.id
                AND ts_m.kind != 'mcp'
                AND t_m.name = (a.config ->> '$.tool')
              UNION ALL
              SELECT at_m.server_id
              FROM agent_tools AS at_m
              JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
              WHERE at_m.agent_id = a.id
                AND ts_m.kind = 'mcp'
                AND at_m.tool_name = (a.config ->> '$.tool')
          ) AS m
      ) > 1
      OR (
          NOT EXISTS (
              SELECT 1
              FROM agent_tools AS at_m
              JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
              WHERE at_m.agent_id = a.id
                AND (
                    (
                        ts_m.kind != 'mcp'
                        AND EXISTS (
                            SELECT 1
                            FROM tools AS t_m
                            WHERE t_m.server_id = at_m.server_id
                              AND (at_m.tool_name IS NULL OR at_m.tool_name = t_m.name)
                              AND t_m.name = (a.config ->> '$.tool')
                        )
                    )
                    OR (
                        ts_m.kind = 'mcp'
                        AND (at_m.tool_name IS NULL OR at_m.tool_name = (a.config ->> '$.tool'))
                    )
                )
          )
          AND (
              SELECT COUNT(*)
              FROM tools AS t2
              JOIN tool_servers AS ts2 ON ts2.id = t2.server_id
              WHERE ts2.kind != 'mcp'
                AND t2.name = (a.config ->> '$.tool')
          ) > 1
      )
  )

UNION ALL

SELECT
    'call_unsupported_tool_server' AS kind,
    a.id AS entity_id,
    'call agent references unsupported tool server kind: ' || (
        SELECT ts.kind
        FROM tools AS t
        JOIN tool_servers AS ts ON ts.id = t.server_id
        LEFT JOIN agent_tools AS at_exact
          ON at_exact.agent_id = a.id
         AND at_exact.server_id = t.server_id
         AND at_exact.tool_name = t.name
        LEFT JOIN agent_tools AS at_wild
          ON at_wild.agent_id = a.id
         AND at_wild.server_id = t.server_id
         AND at_wild.tool_name IS NULL
        WHERE ts.kind != 'mcp'
          AND t.name = (a.config ->> '$.tool')
          AND (
              json_type(a.config, '$.server') IS NULL
              OR ts.id = (a.config ->> '$.server')
          )
        ORDER BY
            CASE
                WHEN at_exact.server_id IS NOT NULL THEN 0
                WHEN at_wild.server_id IS NOT NULL THEN 1
                ELSE 2
            END,
            ts.id ASC
        LIMIT 1
    ) AS message
FROM agents AS a
WHERE a.kind = 'call'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.op') IS NULL
  AND json_type(a.config, '$.tool') = 'text'
  AND (a.config ->> '$.tool') != ''
  AND (
      json_type(a.config, '$.server') IS NULL
      OR (json_type(a.config, '$.server') = 'text' AND (a.config ->> '$.server') != '')
  )
  AND EXISTS (
      SELECT 1
      FROM tools AS t
      JOIN tool_servers AS ts ON ts.id = t.server_id
      WHERE ts.kind != 'mcp'
        AND t.name = (a.config ->> '$.tool')
        AND (
            json_type(a.config, '$.server') IS NULL
            OR t.server_id = (a.config ->> '$.server')
        )
  )
  AND (
      json_type(a.config, '$.server') IS NOT NULL
      OR NOT (
          (
              SELECT COUNT(DISTINCT at_m.server_id)
              FROM agent_tools AS at_m
              JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
              JOIN tools AS t_m
                ON t_m.server_id = at_m.server_id
               AND (at_m.tool_name IS NULL OR at_m.tool_name = t_m.name)
              WHERE at_m.agent_id = a.id
                AND ts_m.kind != 'mcp'
                AND t_m.name = (a.config ->> '$.tool')
          ) > 1
          OR (
              NOT EXISTS (
                  SELECT 1
                  FROM agent_tools AS at_m
                  JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
                  JOIN tools AS t_m
                    ON t_m.server_id = at_m.server_id
                   AND (at_m.tool_name IS NULL OR at_m.tool_name = t_m.name)
                  WHERE at_m.agent_id = a.id
                    AND ts_m.kind != 'mcp'
                    AND t_m.name = (a.config ->> '$.tool')
              )
              AND (
                  SELECT COUNT(*)
                  FROM tools AS t2
                  JOIN tool_servers AS ts2 ON ts2.id = t2.server_id
                  WHERE ts2.kind != 'mcp'
                    AND t2.name = (a.config ->> '$.tool')
              ) > 1
          )
      )
  )
  AND (
      SELECT ts.kind
      FROM tools AS t
      JOIN tool_servers AS ts ON ts.id = t.server_id
      LEFT JOIN agent_tools AS at_exact
        ON at_exact.agent_id = a.id
       AND at_exact.server_id = t.server_id
       AND at_exact.tool_name = t.name
      LEFT JOIN agent_tools AS at_wild
        ON at_wild.agent_id = a.id
       AND at_wild.server_id = t.server_id
       AND at_wild.tool_name IS NULL
      WHERE ts.kind != 'mcp'
        AND t.name = (a.config ->> '$.tool')
        AND (
            json_type(a.config, '$.server') IS NULL
            OR ts.id = (a.config ->> '$.server')
        )
      ORDER BY
          CASE
              WHEN at_exact.server_id IS NOT NULL THEN 0
              WHEN at_wild.server_id IS NOT NULL THEN 1
              ELSE 2
          END,
          ts.id ASC
      LIMIT 1
  ) NOT IN ('python', 'sql', 'mcp')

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
    'llm_invalid_config' AS kind,
    a.id AS entity_id,
    'llm config.max_retries must be a non-negative integer' AS message
FROM agents AS a
WHERE a.kind = 'llm'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.max_retries') IS NOT NULL
  AND (
      json_type(a.config, '$.max_retries') != 'integer'
      OR CAST(a.config ->> '$.max_retries' AS INTEGER) < 0
  )

UNION ALL

SELECT
    'llm_invalid_config' AS kind,
    a.id AS entity_id,
    'llm config.max_turns must be a positive integer' AS message
FROM agents AS a
WHERE a.kind = 'llm'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.max_turns') IS NOT NULL
  AND (
      json_type(a.config, '$.max_turns') != 'integer'
      OR CAST(a.config ->> '$.max_turns' AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'llm_invalid_config' AS kind,
    a.id AS entity_id,
    'llm config.fallback_models must be an array of non-empty strings' AS message
FROM agents AS a
WHERE a.kind = 'llm'
  AND json_type(a.config) = 'object'
  AND json_type(a.config, '$.fallback_models') IS NOT NULL
  AND (
      json_type(a.config, '$.fallback_models') != 'array'
      OR EXISTS (
          SELECT 1
          FROM json_each(
              CASE
                  WHEN json_type(a.config, '$.fallback_models') = 'array'
                      THEN a.config -> '$.fallback_models'
                  ELSE '[]'
              END
          ) AS fm
          WHERE fm.type != 'text' OR fm.value = ''
      )
  )

UNION ALL

SELECT DISTINCT
    'agent_unknown_model' AS kind,
    a.id AS entity_id,
    'llm agent references unknown fallback model: ' || fm.value AS message
FROM agents AS a
JOIN json_each(
    CASE
        WHEN a.kind = 'llm'
         AND json_type(a.config) = 'object'
         AND json_type(a.config, '$.fallback_models') = 'array'
            THEN a.config -> '$.fallback_models'
        ELSE '[]'
    END
) AS fm
WHERE fm.type = 'text'
  AND fm.value != ''
  AND NOT EXISTS (
      SELECT 1 FROM models AS m WHERE m.id = fm.value
  )

UNION ALL

SELECT
    'model_invalid_config' AS kind,
    m.id AS entity_id,
    'model config.timeout_s must be a positive number' AS message
FROM models AS m
WHERE json_type(m.config) = 'object'
  AND json_type(m.config, '$.timeout_s') IS NOT NULL
  AND (
      json_type(m.config, '$.timeout_s') NOT IN ('integer', 'real')
      OR CAST(m.config ->> '$.timeout_s' AS REAL) <= 0.0
  )

UNION ALL

SELECT
    'model_invalid_config' AS kind,
    m.id AS entity_id,
    'model config.input_cost_per_1m must be a non-negative number' AS message
FROM models AS m
WHERE json_type(m.config) = 'object'
  AND json_type(m.config, '$.input_cost_per_1m') IS NOT NULL
  AND (
      json_type(m.config, '$.input_cost_per_1m') NOT IN ('integer', 'real')
      OR NOT (CAST(m.config ->> '$.input_cost_per_1m' AS REAL) >= 0.0)
  )

UNION ALL

SELECT
    'model_invalid_config' AS kind,
    m.id AS entity_id,
    'model config.output_cost_per_1m must be a non-negative number' AS message
FROM models AS m
WHERE json_type(m.config) = 'object'
  AND json_type(m.config, '$.output_cost_per_1m') IS NOT NULL
  AND (
      json_type(m.config, '$.output_cost_per_1m') NOT IN ('integer', 'real')
      OR NOT (CAST(m.config ->> '$.output_cost_per_1m' AS REAL) >= 0.0)
  )

UNION ALL

SELECT
    'model_invalid_config' AS kind,
    m.id AS entity_id,
    'model config.transport_retries must be a non-negative integer' AS message
FROM models AS m
WHERE json_type(m.config) = 'object'
  AND json_type(m.config, '$.transport_retries') IS NOT NULL
  AND (
      json_type(m.config, '$.transport_retries') != 'integer'
      OR CAST(m.config ->> '$.transport_retries' AS INTEGER) < 0
  )

UNION ALL

SELECT
    'model_invalid_config' AS kind,
    m.id AS entity_id,
    'model config.max_concurrency must be a positive integer' AS message
FROM models AS m
WHERE json_type(m.config) = 'object'
  AND json_type(m.config, '$.max_concurrency') IS NOT NULL
  AND (
      json_type(m.config, '$.max_concurrency') != 'integer'
      OR CAST(m.config ->> '$.max_concurrency' AS INTEGER) <= 0
  )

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
    'sql_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'sql tool_server config.allowed_tables must be an array of safe non-sqlite_ identifiers' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'sql'
  AND json_type(ts.config) = 'object'
  AND json_type(ts.config, '$.allowed_tables') IS NOT NULL
  AND (
      json_type(ts.config, '$.allowed_tables') != 'array'
      OR EXISTS (
          SELECT 1
          FROM json_each(
              CASE
                  WHEN json_type(ts.config, '$.allowed_tables') = 'array'
                      THEN ts.config -> '$.allowed_tables'
                  ELSE '[]'
              END
          ) AS elem
          WHERE elem.type != 'text'
             OR elem.value = ''
             OR elem.value GLOB '*[^a-zA-Z0-9_-]*'
             OR LOWER(elem.value) GLOB 'sqlite_*'
      )
  )

UNION ALL

SELECT
    'sql_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'sql tool_server config.max_rows must be a positive integer' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'sql'
  AND json_type(ts.config) = 'object'
  AND json_type(ts.config, '$.max_rows') IS NOT NULL
  AND (
      json_type(ts.config, '$.max_rows') != 'integer'
      OR CAST(ts.config ->> '$.max_rows' AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'sql_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'sql tool_server config.max_bytes must be a positive integer' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'sql'
  AND json_type(ts.config) = 'object'
  AND json_type(ts.config, '$.max_bytes') IS NOT NULL
  AND (
      json_type(ts.config, '$.max_bytes') != 'integer'
      OR CAST(ts.config ->> '$.max_bytes' AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'sql_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'sql tool_server config.timeout_s must be a positive number' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'sql'
  AND json_type(ts.config) = 'object'
  AND json_type(ts.config, '$.timeout_s') IS NOT NULL
  AND (
      json_type(ts.config, '$.timeout_s') NOT IN ('integer', 'real')
      OR CAST(ts.config ->> '$.timeout_s' AS REAL) <= 0.0
  )

UNION ALL

SELECT
    'mcp_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'mcp tool_server config.url must be a valid http(s) URL without whitespace' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'mcp'
  AND (
      json_type(ts.config) != 'object'
      OR COALESCE(json_type(ts.config, '$.url'), '') != 'text'
      OR NOT (
          (ts.config ->> '$.url') GLOB 'http://?*'
          OR (ts.config ->> '$.url') GLOB 'https://?*'
      )
      OR (ts.config ->> '$.url') GLOB 'http://[/?#:@]*'
      OR (ts.config ->> '$.url') GLOB 'https://[/?#:@]*'
      OR (ts.config ->> '$.url') GLOB '*[' || CHAR(1) || '-' || CHAR(32) || ']*'
      OR INSTR(ts.config ->> '$.url', CHAR(0)) > 0
      OR INSTR(ts.config ->> '$.url', CHAR(127)) > 0
  )

UNION ALL

SELECT
    'mcp_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'mcp tool_server config.auth_env must be an uppercase env var name' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'mcp'
  AND json_type(ts.config) = 'object'
  AND json_type(ts.config, '$.auth_env') IS NOT NULL
  AND (
      json_type(ts.config, '$.auth_env') != 'text'
      OR (ts.config ->> '$.auth_env') = ''
      OR (ts.config ->> '$.auth_env') NOT GLOB '[A-Z_]*'
      OR (ts.config ->> '$.auth_env') GLOB '*[^A-Z0-9_]*'
  )

UNION ALL

SELECT
    'mcp_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'mcp tool_server config.headers must map valid header names (no Authorization or control chars) to strings' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'mcp'
  AND json_type(ts.config) = 'object'
  AND json_type(ts.config, '$.headers') IS NOT NULL
  AND (
      json_type(ts.config, '$.headers') != 'object'
      OR EXISTS (
          SELECT 1
          FROM json_each(
              CASE WHEN json_type(ts.config, '$.headers') = 'object' THEN ts.config -> '$.headers' ELSE '{}' END
          ) AS h
          WHERE h.key = ''
             OR h.type != 'text'
             OR LOWER(h.key) = 'authorization'
             OR h.key GLOB '*[^!#$%&''*+.^_`|~0-9a-zA-Z-]*'
             OR INSTR(h.key, CHAR(0)) > 0
             OR h.value GLOB '*[' || CHAR(1) || '-' || CHAR(8) || CHAR(10) || '-' || CHAR(31) || ']*'
             OR INSTR(h.value, CHAR(0)) > 0
             OR INSTR(h.value, CHAR(127)) > 0
      )
  )

UNION ALL

SELECT
    'mcp_server_invalid_config' AS kind,
    ts.id AS entity_id,
    'mcp tool_server config.timeout_s must be a positive number' AS message
FROM tool_servers AS ts
WHERE ts.kind = 'mcp'
  AND json_type(ts.config) = 'object'
  AND json_type(ts.config, '$.timeout_s') IS NOT NULL
  AND (
      json_type(ts.config, '$.timeout_s') NOT IN ('integer', 'real')
      OR NOT (
          CAST(ts.config ->> '$.timeout_s' AS REAL) > 0.0
          AND CAST(ts.config ->> '$.timeout_s' AS REAL) < 1e999
      )
  )

UNION ALL

SELECT
    'llm_duplicate_tool_name' AS kind,
    dup.agent_id AS entity_id,
    'llm agent binds duplicate tool name across multiple servers: ' || dup.tool_name AS message
FROM (
    SELECT a.id AS agent_id, t.name AS tool_name, at.server_id AS server_id
    FROM agents AS a
    JOIN agent_tools AS at ON at.agent_id = a.id
    JOIN tool_servers AS ts ON ts.id = at.server_id
    JOIN tools AS t
      ON t.server_id = at.server_id
     AND (at.tool_name IS NULL OR at.tool_name = t.name)
    WHERE a.kind = 'llm'
      AND ts.kind != 'mcp'
    UNION ALL
    SELECT a.id AS agent_id, at.tool_name AS tool_name, at.server_id AS server_id
    FROM agents AS a
    JOIN agent_tools AS at ON at.agent_id = a.id
    JOIN tool_servers AS ts ON ts.id = at.server_id
    WHERE a.kind = 'llm'
      AND ts.kind = 'mcp'
      AND at.tool_name IS NOT NULL
) AS dup
GROUP BY dup.agent_id, dup.tool_name
HAVING COUNT(DISTINCT dup.server_id) > 1

UNION ALL

SELECT
    'agent_unknown_tool' AS kind,
    at.agent_id AS entity_id,
    'agent binds unknown tool on ' || ts.kind || ' server ' || at.server_id || ': ' || at.tool_name AS message
FROM agent_tools AS at
JOIN tool_servers AS ts ON ts.id = at.server_id
WHERE ts.kind != 'mcp'
  AND at.tool_name IS NOT NULL
  AND NOT EXISTS (
      SELECT 1
      FROM tools AS t
      WHERE t.server_id = at.server_id
        AND t.name = at.tool_name
  )

UNION ALL

SELECT
    'empty_tool_server_binding' AS kind,
    at.agent_id || '->' || at.server_id AS entity_id,
    'wildcard binding references a tool server with no registered tools' AS message
FROM agent_tools AS at
JOIN tool_servers AS ts ON ts.id = at.server_id
WHERE ts.kind != 'mcp'
  AND at.tool_name IS NULL
  AND NOT EXISTS (
      SELECT 1 FROM tools AS t WHERE t.server_id = at.server_id
  )

UNION ALL

SELECT
    'subagent_non_llm_parent' AS kind,
    a.id AS entity_id,
    'agent_subagents is only supported on llm agents' AS message
FROM agents AS a
WHERE a.kind != 'llm'
  AND EXISTS (
      SELECT 1 FROM agent_subagents AS asub WHERE asub.agent_id = a.id
  )

UNION ALL

SELECT
    'tool_subagent_collision' AS kind,
    a.id AS entity_id,
    'agent binds both a tool and a sub-agent named: ' || asub.subagent_id AS message
FROM agents AS a
JOIN agent_subagents AS asub ON asub.agent_id = a.id
WHERE EXISTS (
    SELECT 1
    FROM agent_tools AS at
    JOIN tool_servers AS ts ON ts.id = at.server_id
    LEFT JOIN tools AS t
      ON ts.kind != 'mcp'
     AND t.server_id = at.server_id
     AND (at.tool_name IS NULL OR at.tool_name = t.name)
    WHERE at.agent_id = a.id
      AND (
          (ts.kind != 'mcp' AND t.name = asub.subagent_id)
          OR (ts.kind = 'mcp' AND at.tool_name = asub.subagent_id)
      )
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
    'settings.max_tokens must be a positive integer' AS message
FROM settings AS s
WHERE s.key = 'max_tokens'
  AND (
      s.value = ''
      OR s.value GLOB '*[^0-9]*'
      OR CAST(s.value AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.max_cost_usd must be a positive number' AS message
FROM settings AS s
WHERE s.key = 'max_cost_usd'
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
    'settings.max_wall_ms must be a positive integer' AS message
FROM settings AS s
WHERE s.key = 'max_wall_ms'
  AND (
      s.value = ''
      OR s.value GLOB '*[^0-9]*'
      OR CAST(s.value AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.max_world_bytes must be a positive integer' AS message
FROM settings AS s
WHERE s.key = 'max_world_bytes'
  AND (
      s.value = ''
      OR s.value GLOB '*[^0-9]*'
      OR CAST(s.value AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.max_tool_output_chars must be a positive integer' AS message
FROM settings AS s
WHERE s.key = 'max_tool_output_chars'
  AND (
      s.value = ''
      OR s.value GLOB '*[^0-9]*'
      OR CAST(s.value AS INTEGER) <= 0
  )

UNION ALL

SELECT
    'invalid_setting' AS kind,
    s.key AS entity_id,
    'settings.max_turns must be a positive integer' AS message
FROM settings AS s
WHERE s.key = 'max_turns'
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
    'settings.llm_max_retries must be a non-negative integer' AS message
FROM settings AS s
WHERE s.key = 'llm_max_retries'
  AND (
      s.value = ''
      OR s.value GLOB '*[^0-9]*'
      OR CAST(s.value AS INTEGER) < 0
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

CREATE VIEW agent_definition_errors AS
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
      de.kind NOT IN (
          'invalid_setting',
          'empty_tool_server_binding',
          'sql_tool_missing_body',
          'sql_server_invalid_config',
          'mcp_server_invalid_config',
          'model_invalid_config'
      )
      AND EXISTS (
          SELECT 1
          FROM reachable AS r
          WHERE r.root_agent_id = root.id
            AND r.agent_id = de.entity_id
      )
  )
  OR (
      de.kind = 'model_invalid_config'
      AND EXISTS (
          SELECT 1
          FROM reachable AS r
          JOIN agents AS a ON a.id = r.agent_id
          WHERE r.root_agent_id = root.id
            AND a.kind = 'llm'
            AND (
                COALESCE(
                    a.model_id,
                    (SELECT s.value FROM settings AS s WHERE s.key = 'default_model')
                ) = de.entity_id
                OR (
                    json_type(a.config) = 'object'
                    AND json_type(a.config, '$.fallback_models') = 'array'
                    AND EXISTS (
                        SELECT 1
                        FROM json_each(a.config -> '$.fallback_models') AS fm
                        WHERE fm.type = 'text' AND fm.value = de.entity_id
                    )
                )
            )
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
      AND (
          EXISTS (
              SELECT 1
              FROM reachable AS r
              JOIN agent_tools AS at ON at.agent_id = r.agent_id
              JOIN tools AS t
                ON t.server_id = at.server_id
               AND (at.tool_name IS NULL OR at.tool_name = t.name)
              WHERE r.root_agent_id = root.id
                AND (t.server_id || '.' || t.name) = de.entity_id
          )
          OR EXISTS (
              SELECT 1
              FROM reachable AS r
              JOIN agents AS a ON a.id = r.agent_id
              JOIN tools AS t
                ON a.kind = 'call'
               AND json_type(a.config) = 'object'
               AND json_type(a.config, '$.op') IS NULL
               AND json_type(a.config, '$.tool') = 'text'
               AND t.name = (a.config ->> '$.tool')
               AND (
                   json_type(a.config, '$.server') IS NULL
                   OR t.server_id = (a.config ->> '$.server')
               )
              WHERE r.root_agent_id = root.id
                AND (t.server_id || '.' || t.name) = de.entity_id
          )
      )
  )
  OR (
      de.kind IN ('sql_server_invalid_config', 'mcp_server_invalid_config')
      AND (
          EXISTS (
              SELECT 1
              FROM reachable AS r
              JOIN agent_tools AS at ON at.agent_id = r.agent_id
              WHERE r.root_agent_id = root.id
                AND at.server_id = de.entity_id
          )
          OR EXISTS (
              SELECT 1
              FROM reachable AS r
              JOIN agents AS a ON a.id = r.agent_id
              WHERE r.root_agent_id = root.id
                AND a.kind = 'call'
                AND json_type(a.config) = 'object'
                AND json_type(a.config, '$.op') IS NULL
                AND json_type(a.config, '$.tool') = 'text'
                AND (
                    (
                        json_type(a.config, '$.server') = 'text'
                        AND (a.config ->> '$.server') = de.entity_id
                    )
                    OR (
                        de.kind = 'sql_server_invalid_config'
                        AND EXISTS (
                            SELECT 1
                            FROM tools AS t
                            WHERE t.server_id = de.entity_id
                              AND t.name = (a.config ->> '$.tool')
                              AND (
                                  json_type(a.config, '$.server') IS NULL
                                  OR t.server_id = (a.config ->> '$.server')
                              )
                        )
                    )
                )
          )
      )
  );

CREATE VIEW trace_timeline AS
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
                    WHEN (p.value ->> '$.op') IN ('py.call', 'sql.query')
                         AND (p.value ->> '$.args.name') IS NOT NULL
                        THEN '(' || (p.value ->> '$.args.name') || ')'
                    WHEN (p.value ->> '$.op') = 'http.post'
                     AND json_type(p.value, '$.args.body.model') = 'text'
                     AND json_type(p.value, '$.args.body.messages') = 'array'
                        THEN '(' || (p.value ->> '$.args.body.model') || ')'
                    WHEN (p.value ->> '$.op') = 'http.post'
                     AND json_type(p.value, '$.args.body.method') = 'text'
                        THEN '(' || (p.value ->> '$.args.body.method')
                             || CASE
                                 WHEN json_type(p.value, '$.args.body.params.name') = 'text'
                                     THEN ':' || (p.value ->> '$.args.body.params.name')
                                 ELSE ''
                             END || ')'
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
    COALESCE(CAST(tr.usage ->> '$.cost_usd' AS REAL), 0.0) AS cost_usd,
    COALESCE(CAST(tr.usage ->> '$.wall_ms' AS INTEGER), 0) AS wall_ms,
    CASE WHEN tr.tasks IS NOT NULL AND tr.contexts IS NOT NULL THEN 1 ELSE 0 END AS has_checkpoint,
    tr.created_at
FROM trace AS tr;

CREATE VIEW run_summary AS
SELECT
    r.id AS run_id,
    r.agent_id,
    r.session_id,
    r.status,
    COALESCE(
        REPLACE(
            (
                SELECT group_concat(
                    DISTINCT CASE
                        WHEN e.op = 'http.post'
                         AND json_type(e.args, '$.body.model') = 'text'
                         AND json_type(e.args, '$.body.messages') = 'array'
                            THEN e.args ->> '$.body.model'
                        WHEN e.op = 'llm.chat'
                            THEN COALESCE(e.args ->> '$.model.model', e.args ->> '$.model_id')
                    END
                    ORDER BY CASE
                        WHEN e.op = 'http.post'
                         AND json_type(e.args, '$.body.model') = 'text'
                         AND json_type(e.args, '$.body.messages') = 'array'
                            THEN e.args ->> '$.body.model'
                        WHEN e.op = 'llm.chat'
                            THEN COALESCE(e.args ->> '$.model.model', e.args ->> '$.model_id')
                    END ASC
                )
                FROM effects AS e
                WHERE e.run_id = r.id
                  AND (
                      (
                          e.op = 'http.post'
                          AND json_type(e.args, '$.body.model') = 'text'
                          AND json_type(e.args, '$.body.messages') = 'array'
                      )
                      OR e.op = 'llm.chat'
                  )
            ),
            ',',
            ', '
        ),
        r.definitions ->> '$.model.model_name',
        r.definitions ->> '$.agent.model_id'
    ) AS model_name,
    (SELECT COUNT(*) FROM trace AS tr WHERE tr.run_id = r.id) AS ticks,
    (SELECT COUNT(*) FROM effects AS e WHERE e.run_id = r.id) AS effect_count,
    (
        SELECT COUNT(*)
        FROM effects AS e
        WHERE e.run_id = r.id
          AND (
              (
                  e.op = 'http.post'
                  AND json_type(e.args, '$.body.model') = 'text'
                  AND json_type(e.args, '$.body.messages') = 'array'
              )
              OR e.op = 'llm.chat'
          )
    ) AS llm_calls,
    (
        SELECT COUNT(*)
        FROM effects AS e
        WHERE e.run_id = r.id
          AND (
              e.op IN ('py.call', 'sql.query')
              OR (
                  e.op = 'http.post'
                  AND json_type(e.args, '$.body.method') = 'text'
                  AND (e.args ->> '$.body.method') = 'tools/call'
              )
          )
    ) AS tool_calls,
    COALESCE(CAST(r.usage ->> '$.tokens' AS INTEGER), 0) AS tokens,
    COALESCE(CAST(r.usage ->> '$.input_tokens' AS INTEGER), 0) AS input_tokens,
    COALESCE(CAST(r.usage ->> '$.output_tokens' AS INTEGER), 0) AS output_tokens,
    COALESCE(CAST(r.usage ->> '$.cost_usd' AS REAL), 0.0) AS cost_usd,
    COALESCE(CAST(r.usage ->> '$.wall_ms' AS INTEGER), 0) AS wall_ms,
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
