-- Discover tools from registered MCP servers via one batched `sys()` call to `tools.list`.
-- Upserts discovered tools into `tools` and returns `(server_id, name)` for every upsert.
-- Bound parameter: :server_id (TEXT or NULL to discover all MCP servers).
WITH req(batch) AS (
    SELECT COALESCE((
        SELECT json_group_array(
            json_object(
                'id', 'discover_' || s.id,
                'op', 'tools.list',
                'args', json_object(
                    'server', s.id,
                    'config', json(s.config)
                )
            )
            ORDER BY s.id ASC
        )
        FROM tool_servers AS s
        WHERE s.kind = 'mcp'
          AND (:server_id IS NULL OR s.id = :server_id)
    ), '[]')
),
batch_res(payload) AS MATERIALIZED (
    SELECT CASE
        WHEN json_array_length(req.batch) > 0 THEN sys(req.batch)
        ELSE '{}'
    END
    FROM req
)
INSERT INTO tools (server_id, name, description, input_schema)
SELECT
    s.id,
    t.value ->> '$.name',
    COALESCE(t.value ->> '$.description', ''),
    COALESCE(
        CASE
            WHEN json_type(t.value, '$.inputSchema') = 'object'
                THEN json(t.value -> '$.inputSchema')
        END,
        '{"type":"object","properties":{}}'
    )
FROM tool_servers AS s
CROSS JOIN batch_res AS br
JOIN json_each(
    CASE
        WHEN json_type(br.payload, '$.discover_' || s.id || '.ok') = 'true'
         AND json_type(br.payload, '$.discover_' || s.id || '.value') = 'array'
            THEN br.payload -> ('$.discover_' || s.id || '.value')
        ELSE '[]'
    END
) AS t
WHERE s.kind = 'mcp'
  AND (:server_id IS NULL OR s.id = :server_id)
ON CONFLICT(server_id, name) DO UPDATE SET
    description = excluded.description,
    input_schema = excluded.input_schema
RETURNING server_id, name;
