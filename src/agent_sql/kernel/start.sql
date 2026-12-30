-- Create a run row and snapshot the full reachable definition catalog used by the run.
-- Inserts and returns 0 rows when :agent_id does not exist.
-- Bound parameters: :agent_id (text), :input (JSON object text), :session_id (text or NULL).
WITH RECURSIVE reachable(agent_id) AS (
    SELECT a.id
    FROM agents AS a
    WHERE a.id = :agent_id
    UNION
    SELECT ac.child_id
    FROM reachable AS r
    JOIN agent_children AS ac ON ac.parent_id = r.agent_id
    UNION
    SELECT asub.subagent_id
    FROM reachable AS r
    JOIN agent_subagents AS asub ON asub.agent_id = r.agent_id
),
reachable_tools(server_id, name, description, input_schema, body) AS (
    SELECT t.server_id, t.name, t.description, t.input_schema, t.body
    FROM tools AS t
    WHERE EXISTS (
        SELECT 1
        FROM reachable AS r
        JOIN agent_tools AS at ON at.agent_id = r.agent_id
        WHERE at.server_id = t.server_id
          AND (at.tool_name IS NULL OR at.tool_name = t.name)
    )
    OR EXISTS (
        SELECT 1
        FROM reachable AS r
        JOIN agents AS a ON a.id = r.agent_id
        WHERE a.kind = 'call'
          AND json_type(a.config) = 'object'
          AND json_type(a.config, '$.op') IS NULL
          AND json_type(a.config, '$.tool') = 'text'
          AND t.name = (a.config ->> '$.tool')
          AND (
              json_type(a.config, '$.server') IS NULL
              OR t.server_id = (a.config ->> '$.server')
          )
    )
)
INSERT INTO runs (agent_id, session_id, status, input, definitions)
SELECT
    a.id,
    :session_id,
    'running',
    json(:input),
    json_object(
        'snapshot_version', 2,
        'sqlite_version', sqlite_version(),
        'agent', json_object(
            'id', a.id,
            'kind', a.kind,
            'model_id', a.model_id,
            'instruction', a.instruction,
            'output_key', a.output_key,
            'description', a.description,
            'input_schema', CASE
                WHEN a.input_schema IS NOT NULL THEN json(a.input_schema)
            END,
            'config', json(a.config)
        ),
        'model', CASE
            WHEN m.id IS NOT NULL THEN json_object(
                'id', m.id,
                'provider', m.provider,
                'model_name', m.model_name,
                'base_url', m.base_url,
                'api_key_env', m.api_key_env,
                'config', json(m.config)
            )
        END,
        -- Re-wrap COALESCE in json() because COALESCE drops the JSON subtype.
        'settings', json(COALESCE((SELECT json_group_object(s.key, s.value) FROM settings AS s), '{}')),
        'agents', json(COALESCE((
            SELECT json_group_array(
                json_object(
                    'id', ra.id,
                    'kind', ra.kind,
                    'model_id', ra.model_id,
                    'instruction', ra.instruction,
                    'output_key', ra.output_key,
                    'description', ra.description,
                    'input_schema', CASE
                        WHEN ra.input_schema IS NOT NULL THEN json(ra.input_schema)
                    END,
                    'config', json(ra.config)
                )
                ORDER BY ra.id ASC
            )
            FROM reachable AS r
            JOIN agents AS ra ON ra.id = r.agent_id
        ), '[]')),
        'agent_children', json(COALESCE((
            SELECT json_group_array(
                json_object(
                    'parent_id', ac.parent_id,
                    'position', ac.position,
                    'child_id', ac.child_id,
                    'condition', CASE
                        WHEN ac.condition IS NOT NULL THEN json(ac.condition)
                    END
                )
                ORDER BY ac.parent_id ASC, ac.position ASC
            )
            FROM agent_children AS ac
            WHERE ac.parent_id IN (SELECT agent_id FROM reachable)
        ), '[]')),
        'agent_subagents', json(COALESCE((
            SELECT json_group_array(
                json_object(
                    'agent_id', asub.agent_id,
                    'subagent_id', asub.subagent_id
                )
                ORDER BY asub.agent_id ASC, asub.subagent_id ASC
            )
            FROM agent_subagents AS asub
            WHERE asub.agent_id IN (SELECT agent_id FROM reachable)
        ), '[]')),
        'models', json(COALESCE((
            SELECT json_group_array(
                json_object(
                    'id', rm.id,
                    'provider', rm.provider,
                    'model_name', rm.model_name,
                    'base_url', rm.base_url,
                    'api_key_env', rm.api_key_env,
                    'config', json(rm.config)
                )
                ORDER BY rm.id ASC
            )
            FROM models AS rm
            WHERE rm.id IN (
                SELECT COALESCE(
                    ra.model_id,
                    (SELECT s.value FROM settings AS s WHERE s.key = 'default_model')
                )
                FROM reachable AS r
                JOIN agents AS ra ON ra.id = r.agent_id
                WHERE ra.kind = 'llm'
                  AND COALESCE(
                      ra.model_id,
                      (SELECT s.value FROM settings AS s WHERE s.key = 'default_model')
                  ) IS NOT NULL
            )
        ), '[]')),
        'tool_servers', json(COALESCE((
            SELECT json_group_array(
                json_object(
                    'id', ts.id,
                    'kind', ts.kind,
                    'config', json(ts.config)
                )
                ORDER BY ts.id ASC
            )
            FROM tool_servers AS ts
            WHERE ts.id IN (
                SELECT at.server_id
                FROM reachable AS r
                JOIN agent_tools AS at ON at.agent_id = r.agent_id
                UNION
                SELECT rt.server_id
                FROM reachable_tools AS rt
            )
        ), '[]')),
        'tools', json(COALESCE((
            SELECT json_group_array(
                json_object(
                    'server_id', rt.server_id,
                    'name', rt.name,
                    'description', rt.description,
                    'input_schema', json(rt.input_schema),
                    'body', rt.body
                )
                ORDER BY rt.server_id ASC, rt.name ASC
            )
            FROM reachable_tools AS rt
        ), '[]')),
        'agent_tools', json(COALESCE((
            SELECT json_group_array(
                json_object(
                    'agent_id', at.agent_id,
                    'server_id', at.server_id,
                    'tool_name', at.tool_name
                )
                ORDER BY at.agent_id ASC, at.server_id ASC, COALESCE(at.tool_name, '') ASC
            )
            FROM agent_tools AS at
            WHERE at.agent_id IN (SELECT agent_id FROM reachable)
        ), '[]')),
        'session_messages', json(prior.value)
    )
FROM agents AS a
LEFT JOIN models AS m
  ON a.kind = 'llm'
 AND m.id = COALESCE(a.model_id, (SELECT value FROM settings WHERE key = 'default_model'))
JOIN json_each(json_array(
    CASE
        WHEN :session_id IS NOT NULL AND a.kind = 'llm' THEN COALESCE((
            SELECT COALESCE((
                SELECT json_group_array(json(e.value) ORDER BY CAST(e.key AS INTEGER) ASC)
                FROM json_each(prev.messages) AS e
                WHERE e.type = 'object'
                  AND COALESCE(e.value ->> '$.role', '') != 'system'
            ), '[]')
            FROM runs AS prev
            WHERE prev.session_id = :session_id
              AND prev.agent_id = a.id
              AND prev.status = 'done'
              AND prev.messages IS NOT NULL
            ORDER BY prev.id DESC
            LIMIT 1
        ), '[]')
        ELSE '[]'
    END
)) AS prior
WHERE a.id = :agent_id
RETURNING id, json(definitions -> '$.session_messages') AS session_messages;
