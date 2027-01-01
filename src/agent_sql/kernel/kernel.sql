-- Single-query agent loop (llm ReAct + subagents + call/human/io.emit + sequential/router/loop/parallel/map + Streamable HTTP MCP): every tick is one row in `world`.
--
-- Pure read-only SELECT: `kernel.sql` never mutates tables itself; the host streams rows
-- and writes `runs`, `effects`, and `trace` on a separate writer connection.
-- Hot scheduling state (`tasks`, JSON text) is split from cold payloads (`contexts`, JSONB
-- inside the CTE and converted to JSON text in the outer SELECT) so `sched` and `effect`
-- ticks pass `contexts` through untouched.
-- Execution alternates between pure REDUCE ticks (`sched`, `llm_step`, `call_step`, `step`, `fanout`, `mcp_step`) and batched
-- impure EFFECT ticks (`effect`, the sole place `sys()` is invoked). Each recursive
-- `UNION ALL` branch guards on a disjoint `(phase, mode, status)` so at most one branch
-- fires per tick, and transitioning to `phase = 'halt'` terminates the CTE cleanly.
--
-- Bound parameters: :agent_id (text), :input (JSON object text), :session_id (text or NULL).
WITH RECURSIVE world(tick, seq, status, phase, active_task, tasks, contexts, pending, completions, usage) AS (
    -- Tick 0: recursion anchor. Seed root task t1 from structured :input (prompt is optional).
    SELECT
        0,
        1,
        'running',
        'sched',
        NULL,
        CASE
            WHEN a.kind = 'loop' THEN json_object(
                't1', json_object(
                    'seq', 1,
                    'agent', a.id,
                    'status', 'ready',
                    'waiting_on', json('[]'),
                    'pc', 0,
                    'iter', 1,
                    'result', NULL
                )
            )
            WHEN a.kind IN ('sequential', 'parallel', 'map') THEN json_object(
                't1', json_object(
                    'seq', 1,
                    'agent', a.id,
                    'status', 'ready',
                    'waiting_on', json('[]'),
                    'pc', 0,
                    'result', NULL
                )
            )
            ELSE json_object(
                't1', json_object(
                    'seq', 1,
                    'agent', a.id,
                    'status', 'ready',
                    'waiting_on', json('[]'),
                    'result', NULL
                )
            )
        END,
        CASE
            WHEN a.kind = 'llm' THEN jsonb_object(
                't1', jsonb_object(
                    'input', jsonb(:input),
                    'messages', jsonb(init_msgs.value)
                )
            )
            WHEN a.kind IN ('sequential', 'router', 'loop', 'parallel', 'map') THEN jsonb_object(
                't1', jsonb_object(
                    'scope', jsonb(:input)
                )
            )
            ELSE jsonb_object(
                't1', jsonb_object(
                    'input', jsonb(:input)
                )
            )
        END,
        '[]',
        '{}',
        '{"tokens":0,"input_tokens":0,"output_tokens":0,"cost_usd":0.0,"wall_ms":0}'
    FROM agents AS a
    JOIN json_each(json_array(
        CASE
            WHEN a.kind = 'llm' AND a.instruction != '' THEN
                CASE
                    WHEN INSTR(a.instruction, '{') = 0 THEN a.instruction
                    ELSE (
                        WITH RECURSIVE scan(rest, out) AS (
                            SELECT a.instruction, ''
                            UNION ALL
                            SELECT
                                CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN ''
                                    WHEN esc.value = 1 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 2)
                                    WHEN esc.value = 0 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 1)
                                    ELSE tl.value
                                END,
                                scan.out || CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN scan.rest
                                    WHEN esc.value = 1 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || '{' || cand.value || '}'
                                    WHEN esc.value = 0 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || CASE
                                            WHEN json_valid(:input) AND json_type(:input) = 'object'
                                             AND json_type(:input, '$.' || cand.value) IS NOT NULL THEN
                                                CASE json_type(:input, '$.' || cand.value)
                                                    WHEN 'text' THEN :input ->> ('$.' || cand.value)
                                                    ELSE :input -> ('$.' || cand.value)
                                                END
                                            ELSE '{' || cand.value || '}'
                                        END
                                    ELSE SUBSTR(scan.rest, 1, op.value)
                                END
                            FROM scan
                            JOIN json_each(json_array(INSTR(scan.rest, '{'))) AS op
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN SUBSTR(scan.rest, op.value + 1) ELSE '' END)) AS tl
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN INSTR(tl.value, '}') ELSE 0 END)) AS cl
                            JOIN json_each(json_array(CASE
                                WHEN op.value > 0 AND cl.value > 0
                                 AND SUBSTR(scan.rest, op.value, 2) = '{{'
                                 AND SUBSTR(tl.value, cl.value, 2) = '}}'
                                    THEN 1
                                ELSE 0
                            END)) AS esc
                            JOIN json_each(json_array(CASE
                                WHEN op.value = 0 OR cl.value = 0 THEN ''
                                WHEN esc.value = 1 THEN SUBSTR(tl.value, 2, cl.value - 2)
                                ELSE SUBSTR(tl.value, 1, cl.value - 1)
                            END)) AS cand
                            JOIN json_each(json_array(CASE
                                -- Separate WHEN short-circuits quotes/backslashes before json_each split.
                                WHEN op.value = 0 OR cl.value = 0
                                  OR cand.value = ''
                                  OR cand.value GLOB '*[^]a-zA-Z0-9_.[-]*'
                                    THEN 0
                                WHEN EXISTS (
                                    SELECT 1
                                    FROM json_each('["' || REPLACE(cand.value, '.', '","') || '"]') AS seg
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
                                    THEN 0
                                ELSE 1
                            END)) AS ok
                            WHERE scan.rest != ''
                        )
                        SELECT out FROM scan WHERE rest = ''
                    )
                END
            ELSE ''
        END
    )) AS instr
    JOIN json_each(json_array(
        CASE
            WHEN a.kind = 'llm' THEN COALESCE((
                SELECT json_group_array(json(m.msg) ORDER BY m.grp ASC, m.ord ASC)
                FROM (
                    SELECT 0 AS grp, 0 AS ord, json_object('role', 'system', 'content', instr.value) AS msg
                    WHERE instr.value != ''
                    UNION ALL
                    SELECT 1 AS grp, CAST(e.key AS INTEGER) AS ord, e.value AS msg
                    FROM json_each(
                        CASE
                            WHEN :session_id IS NOT NULL
                             AND :session_id != '' THEN COALESCE((
                                SELECT prev.messages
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
                    ) AS e
                    WHERE e.type = 'object'
                      AND COALESCE(e.value ->> '$.role', '') != 'system'
                    UNION ALL
                    SELECT 2 AS grp, 0 AS ord, json_object('role', 'user', 'content', :input ->> '$.prompt') AS msg
                    WHERE json_type(:input, '$.prompt') = 'text'
                      AND (:input ->> '$.prompt') != ''
                ) AS m
            ), '[]')
            ELSE '[]'
        END
    )) AS init_msgs
    WHERE a.id = :agent_id

    UNION ALL

    -- REDUCE (sched): evaluate stop conditions first, then dispatch lowest-seq runnable task.
    -- Priority: root failed -> world_bytes -> root done -> max_ticks -> max_tokens ->
    -- max_cost_usd -> max_wall_ms -> runnable task -> flush pending -> stuck.
    SELECT
        w.tick + 1,
        w.seq,
        decision.value ->> '$.status',
        decision.value ->> '$.phase',
        decision.value ->> '$.active',
        CASE
            WHEN json_type(decision.value, '$.world_err') = 'text' THEN
                json_set(
                    w.tasks,
                    '$.t1.status', 'failed',
                    '$.t1.waiting_on', json('[]'),
                    '$.t1.result', json_object('error', decision.value ->> '$.world_err')
                )
            WHEN json_type(decision.value, '$.limit_result') = 'object' THEN
                json_set(w.tasks, '$.t1.result', json(decision.value -> '$.limit_result'))
            ELSE w.tasks
        END,
        w.contexts,
        w.pending,
        w.completions,
        w.usage
    FROM world AS w
    -- SQLite forbids correlated subqueries in FROM, so wrap the scalar pick in json_array()
    -- and unwrap via json_each() to bind `pick.value` once across all SELECT expressions
    -- (json_array(NULL) still yields one row with pick.value IS NULL when nothing is runnable).
    -- Runnable = status is 'ready', or 'waiting' with every waiting_on dep settled.
    JOIN json_each(json_array((
        SELECT t.key
        FROM json_each(w.tasks) AS t
        LEFT JOIN agents AS ta ON ta.id = (t.value ->> '$.agent')
        WHERE (
               (t.value ->> '$.status') = 'ready'
               OR (
                   (t.value ->> '$.status') = 'waiting'
                   AND (
                       NOT EXISTS (
                           SELECT 1
                           FROM json_each(t.value -> '$.waiting_on') AS dep
                           WHERE json_type(w.completions, '$.' || dep.value) IS NULL
                             AND COALESCE(w.tasks ->> ('$.' || dep.value || '.status'), '') NOT IN ('done', 'failed')
                             AND NOT (
                                 dep.value GLOB 'm_*'
                                 AND COALESCE(w.contexts ->> ('$._mcp.' || SUBSTR(dep.value, 3) || '.status'), '') IN ('ready', 'failed')
                             )
                       )
                       OR (
                           ta.kind IN ('parallel', 'map')
                           AND EXISTS (
                               SELECT 1
                               FROM json_each(t.value -> '$.waiting_on') AS dep
                               WHERE COALESCE(w.tasks ->> ('$.' || dep.value || '.status'), '') = 'failed'
                           )
                       )
                   )
               )
           )
          -- Never schedule a descendant whose ancestor has already failed or been cancelled.
          AND NOT EXISTS (
              WITH RECURSIVE anc(tid) AS (
                  SELECT t.value ->> '$.parent'
                  UNION ALL
                  SELECT w.tasks ->> ('$.' || anc.tid || '.parent')
                  FROM anc
                  WHERE anc.tid IS NOT NULL
                    AND (w.tasks ->> ('$.' || anc.tid || '.parent')) IS NOT NULL
              )
              SELECT 1
              FROM anc
              WHERE anc.tid IS NOT NULL
                AND COALESCE(w.tasks ->> ('$.' || anc.tid || '.status'), '') IN ('failed', 'cancelled')
          )
        ORDER BY CAST(t.value ->> '$.seq' AS INTEGER) ASC
        LIMIT 1
    ))) AS pick
    LEFT JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || pick.value || '.agent'))
    JOIN json_each(json_array((
        SELECT srv.key
        FROM json_each(
            CASE
                WHEN json_type(w.contexts, '$._mcp') = 'object'
                    THEN w.contexts -> '$._mcp'
                ELSE '{}'
            END
        ) AS srv
        WHERE (srv.value ->> '$.status') IN ('init_sent', 'initialized_sent', 'list_sent')
          AND json_type(w.completions, '$.' || (srv.value ->> '$.effect_id')) IS NOT NULL
        ORDER BY srv.key ASC
        LIMIT 1
    ))) AS mcp_ready_srv
    JOIN json_each(json_array(json_object(
        'world_bytes',
        LENGTH(CAST(w.tasks AS BLOB))
        + LENGTH(w.contexts)
        + LENGTH(CAST(w.pending AS BLOB))
        + LENGTH(CAST(w.completions AS BLOB))
        + LENGTH(CAST(w.usage AS BLOB)),
        'max_ticks', COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_ticks'), 500),
        'max_world_bytes', COALESCE((
            SELECT CAST(value AS INTEGER)
            FROM settings
            WHERE key = 'max_world_bytes'
              AND value != ''
              AND value NOT GLOB '*[^0-9]*'
              AND CAST(value AS INTEGER) > 0
        ), 4194304),
        'max_tokens', (
            SELECT CAST(value AS INTEGER)
            FROM settings
            WHERE key = 'max_tokens'
              AND value != ''
              AND value NOT GLOB '*[^0-9]*'
              AND CAST(value AS INTEGER) > 0
        ),
        'max_cost_usd', (
            SELECT CAST(value AS REAL)
            FROM settings
            WHERE key = 'max_cost_usd'
              AND value != ''
              AND value NOT GLOB '*[^0-9.]*'
              AND value NOT LIKE '%.%.%'
              AND CAST(value AS REAL) > 0.0
        ),
        'max_wall_ms', (
            SELECT CAST(value AS INTEGER)
            FROM settings
            WHERE key = 'max_wall_ms'
              AND value != ''
              AND value NOT GLOB '*[^0-9]*'
              AND CAST(value AS INTEGER) > 0
        )
    ))) AS caps
    JOIN json_each(json_array(
        CASE
            WHEN (w.tasks ->> '$.t1.status') = 'failed'
                THEN json_object('status', 'failed', 'phase', 'halt', 'active', NULL)
            WHEN CAST(caps.value ->> '$.world_bytes' AS INTEGER) > CAST(caps.value ->> '$.max_world_bytes' AS INTEGER)
                THEN json_object(
                    'status', 'failed',
                    'phase', 'halt',
                    'active', NULL,
                    'world_err', 'World size limit exceeded ('
                        || (caps.value ->> '$.world_bytes') || ' > '
                        || (caps.value ->> '$.max_world_bytes') || ' bytes)'
                )
            WHEN (w.tasks ->> '$.t1.status') = 'done'
                THEN json_object('status', 'done', 'phase', 'halt', 'active', NULL)
            WHEN w.tick >= CAST(caps.value ->> '$.max_ticks' AS INTEGER)
                THEN json_object(
                    'status', 'limit',
                    'phase', 'halt',
                    'active', NULL,
                    'limit_result', json_object(
                        'limit', 'max_ticks',
                        'ticks', w.tick,
                        'max_ticks', CAST(caps.value ->> '$.max_ticks' AS INTEGER)
                    )
                )
            WHEN json_type(caps.value, '$.max_tokens') = 'integer'
             AND COALESCE(CAST(w.usage ->> '$.tokens' AS INTEGER), 0) >= CAST(caps.value ->> '$.max_tokens' AS INTEGER)
                THEN json_object(
                    'status', 'limit',
                    'phase', 'halt',
                    'active', NULL,
                    'limit_result', json_object(
                        'limit', 'max_tokens',
                        'tokens', COALESCE(CAST(w.usage ->> '$.tokens' AS INTEGER), 0),
                        'max_tokens', CAST(caps.value ->> '$.max_tokens' AS INTEGER)
                    )
                )
            WHEN json_type(caps.value, '$.max_cost_usd') IN ('integer', 'real')
             AND COALESCE(CAST(w.usage ->> '$.cost_usd' AS REAL), 0.0) >= CAST(caps.value ->> '$.max_cost_usd' AS REAL)
                THEN json_object(
                    'status', 'limit',
                    'phase', 'halt',
                    'active', NULL,
                    'limit_result', json_object(
                        'limit', 'max_cost_usd',
                        'cost_usd', COALESCE(CAST(w.usage ->> '$.cost_usd' AS REAL), 0.0),
                        'max_cost_usd', CAST(caps.value ->> '$.max_cost_usd' AS REAL)
                    )
                )
            WHEN json_type(caps.value, '$.max_wall_ms') = 'integer'
             AND COALESCE(CAST(w.usage ->> '$.wall_ms' AS INTEGER), 0) >= CAST(caps.value ->> '$.max_wall_ms' AS INTEGER)
                THEN json_object(
                    'status', 'limit',
                    'phase', 'halt',
                    'active', NULL,
                    'limit_result', json_object(
                        'limit', 'max_wall_ms',
                        'wall_ms', COALESCE(CAST(w.usage ->> '$.wall_ms' AS INTEGER), 0),
                        'max_wall_ms', CAST(caps.value ->> '$.max_wall_ms' AS INTEGER)
                    )
                )
            WHEN mcp_ready_srv.value IS NOT NULL
                THEN json_object('status', 'running', 'phase', 'mcp_step', 'active', 'm_' || mcp_ready_srv.value)
            WHEN pick.value IS NOT NULL
             AND COALESCE(w.tasks ->> ('$.' || pick.value || '.mode'), '') = 'mcp_wait'
                THEN json_object('status', 'running', 'phase', 'mcp_step', 'active', pick.value)
            WHEN pick.value IS NOT NULL AND a.kind = 'llm'
                THEN json_object('status', 'running', 'phase', 'llm_step', 'active', pick.value)
            WHEN pick.value IS NOT NULL AND a.kind IN ('call', 'human')
                THEN json_object('status', 'running', 'phase', 'call_step', 'active', pick.value)
            WHEN pick.value IS NOT NULL AND a.kind IN ('sequential', 'router', 'loop')
                THEN json_object('status', 'running', 'phase', 'step', 'active', pick.value)
            WHEN pick.value IS NOT NULL AND a.kind IN ('parallel', 'map')
                THEN json_object('status', 'running', 'phase', 'fanout', 'active', pick.value)
            WHEN pick.value IS NOT NULL
                THEN json_object('status', 'failed', 'phase', 'halt', 'active', NULL)
            WHEN json_array_length(w.pending) > 0
                THEN json_object('status', 'running', 'phase', 'effect', 'active', NULL)
            ELSE json_object('status', 'stuck', 'phase', 'halt', 'active', NULL)
        END
    )) AS decision
    WHERE w.status = 'running' AND w.phase = 'sched'

    UNION ALL

    -- REDUCE (llm_step, chat ready): lazily initialize bound Streamable HTTP MCP servers
    -- into world.contexts._mcp, else assign monotonic run-local e<seq> and enqueue http.post.
    -- Builds the OpenAI-compatible /chat/completions payload in pure SQL; includes `tools` only
    -- when the agent has at least one bound tool, and passes `auth_env` (never secrets).
    SELECT
        w.tick + 1,
        CASE
            WHEN early_err.value IS NOT NULL THEN w.seq
            WHEN uninit_mcp.value IS NOT NULL THEN w.seq + 1
            WHEN json_array_length(waiting_mcp_ids.value) > 0 THEN w.seq
            WHEN post_mcp_err.value IS NOT NULL THEN w.seq
            ELSE w.seq + 1
        END,
        'running',
        'sched',
        NULL,
        CASE
            WHEN early_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', early_err.value)
                )
            WHEN uninit_mcp.value IS NOT NULL AND more_uninit_mcp.value = 1 THEN
                w.tasks
            WHEN uninit_mcp.value IS NOT NULL OR json_array_length(waiting_mcp_ids.value) > 0 THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'waiting',
                    '$.' || w.active_task || '.mode', 'mcp_wait',
                    '$.' || w.active_task || '.waiting_on', json(waiting_mcp_ids.value)
                )
            WHEN post_mcp_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', post_mcp_err.value)
                )
            ELSE
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'waiting',
                    '$.' || w.active_task || '.waiting_on', json_array('e' || (w.seq + 1))
                )
        END,
        CASE
            WHEN early_err.value IS NULL AND uninit_mcp.value IS NOT NULL THEN
                CASE
                    WHEN json_type(w.contexts, '$._mcp') = 'object' THEN
                        jsonb_set(
                            w.contexts,
                            '$._mcp.' || (uninit_mcp.value ->> '$.id'),
                            jsonb_object(
                                'status', 'init_sent',
                                'effect_id', 'e' || (w.seq + 1),
                                'session_id', NULL,
                                'tools', jsonb('[]')
                            )
                        )
                    ELSE
                        jsonb_set(
                            w.contexts,
                            '$._mcp',
                            jsonb_object(
                                uninit_mcp.value ->> '$.id',
                                jsonb_object(
                                    'status', 'init_sent',
                                    'effect_id', 'e' || (w.seq + 1),
                                    'session_id', NULL,
                                    'tools', jsonb('[]')
                                )
                            )
                        )
                END
            WHEN early_err.value IS NULL
             AND uninit_mcp.value IS NULL
             AND json_array_length(waiting_mcp_ids.value) = 0
             AND post_mcp_err.value IS NULL
             AND max_turns.value IS NOT NULL THEN
                jsonb_set(
                    w.contexts,
                    '$.' || w.active_task || '.messages',
                    jsonb(windowed_msgs.value)
                )
            ELSE w.contexts
        END,
        CASE
            WHEN early_err.value IS NULL AND uninit_mcp.value IS NOT NULL THEN
                json_insert(
                    w.pending,
                    '$[#]',
                    CASE
                        WHEN json_type(uninit_mcp.value, '$.config.timeout_s') IN ('integer', 'real')
                         AND CAST(uninit_mcp.value ->> '$.config.timeout_s' AS REAL) > 0.0 THEN json_object(
                            'id', 'e' || (w.seq + 1),
                            'op', 'http.post',
                            'timeout_s', json(uninit_mcp.value -> '$.config.timeout_s'),
                            'args', json(mcp_init_args.value)
                        )
                        ELSE json_object(
                            'id', 'e' || (w.seq + 1),
                            'op', 'http.post',
                            'args', json(mcp_init_args.value)
                        )
                    END
                )
            WHEN early_err.value IS NULL
             AND uninit_mcp.value IS NULL
             AND json_array_length(waiting_mcp_ids.value) = 0
             AND post_mcp_err.value IS NULL THEN
                json_insert(
                    w.pending,
                    '$[#]',
                    CASE
                        WHEN m.id IS NOT NULL
                         AND json_type(m.config, '$.timeout_s') IN ('integer', 'real')
                         AND CAST(m.config ->> '$.timeout_s' AS REAL) > 0.0 THEN json_object(
                            'id', 'e' || (w.seq + 1),
                            'op', 'http.post',
                            'timeout_s', json(m.config -> '$.timeout_s'),
                            'args', json(http_args.value)
                        )
                        ELSE json_object(
                            'id', 'e' || (w.seq + 1),
                            'op', 'http.post',
                            'args', json(http_args.value)
                        )
                    END
                )
            ELSE w.pending
        END,
        w.completions,
        w.usage
    FROM world AS w
    JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
    JOIN json_each(json_array(
        CASE
            WHEN COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.model_idx') AS INTEGER), 0) = 0
                THEN COALESCE(a.model_id, (SELECT value FROM settings WHERE key = 'default_model'))
            WHEN json_type(a.config) = 'object'
             AND json_type(a.config, '$.fallback_models') = 'array'
                THEN a.config ->> (
                    '$.fallback_models['
                    || (CAST(w.tasks ->> ('$.' || w.active_task || '.model_idx') AS INTEGER) - 1)
                    || ']'
                )
        END
    )) AS active_model_id
    LEFT JOIN models AS m
      ON m.id = active_model_id.value
    JOIN json_each(json_array(
        CASE
            WHEN json_type(a.config) != 'object'
                THEN 'agent config must be a JSON object'
            WHEN json_type(a.config, '$.max_retries') IS NOT NULL
             AND (
                 json_type(a.config, '$.max_retries') != 'integer'
                 OR CAST(a.config ->> '$.max_retries' AS INTEGER) < 0
             )
                THEN 'llm config.max_retries must be a non-negative integer'
            WHEN json_type(a.config, '$.max_turns') IS NOT NULL
             AND (
                 json_type(a.config, '$.max_turns') != 'integer'
                 OR CAST(a.config ->> '$.max_turns' AS INTEGER) <= 0
             )
                THEN 'llm config.max_turns must be a positive integer'
            WHEN json_type(a.config, '$.fallback_models') IS NOT NULL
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
                THEN 'llm config.fallback_models must be an array of non-empty strings'
            WHEN active_model_id.value IS NULL
                THEN 'llm agent has no model_id and settings.default_model is unset'
            WHEN m.id IS NULL
                THEN 'Model ' || active_model_id.value || ' is not registered in models'
        END
    )) AS cfg_err
    JOIN json_each(json_array(
        CASE
            WHEN cfg_err.value IS NULL THEN (
                SELECT CASE
                        WHEN json_type(ts.config) != 'object'
                          OR COALESCE(json_type(ts.config, '$.url'), '') != 'text'
                          OR NOT (
                              (ts.config ->> '$.url') GLOB 'http://?*'
                              OR (ts.config ->> '$.url') GLOB 'https://?*'
                          )
                          OR (ts.config ->> '$.url') GLOB 'http:///*'
                          OR (ts.config ->> '$.url') GLOB 'https:///*'
                          OR INSTR(ts.config ->> '$.url', ' ') > 0
                          OR INSTR(ts.config ->> '$.url', CHAR(9)) > 0
                          OR INSTR(ts.config ->> '$.url', CHAR(10)) > 0
                          OR INSTR(ts.config ->> '$.url', CHAR(13)) > 0
                            THEN 'mcp tool_server ' || ts.id || ' config.url must be a valid http(s) URL without whitespace'
                        WHEN json_type(ts.config, '$.auth_env') IS NOT NULL
                         AND (
                             json_type(ts.config, '$.auth_env') != 'text'
                             OR (ts.config ->> '$.auth_env') = ''
                             OR (ts.config ->> '$.auth_env') NOT GLOB '[A-Z_]*'
                             OR (ts.config ->> '$.auth_env') GLOB '*[^A-Z0-9_]*'
                         )
                            THEN 'mcp tool_server ' || ts.id || ' config.auth_env must be an uppercase env var name'
                        WHEN json_type(ts.config, '$.headers') IS NOT NULL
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
                                    OR INSTR(h.key, CHAR(10)) > 0
                                    OR INSTR(h.key, CHAR(13)) > 0
                                    OR INSTR(h.value, CHAR(10)) > 0
                                    OR INSTR(h.value, CHAR(13)) > 0
                             )
                         )
                            THEN 'mcp tool_server ' || ts.id || ' config.headers must map non-empty strings (no Authorization or CR/LF) to strings'
                        WHEN json_type(ts.config, '$.timeout_s') IS NOT NULL
                         AND (
                             json_type(ts.config, '$.timeout_s') NOT IN ('integer', 'real')
                             OR CAST(ts.config ->> '$.timeout_s' AS REAL) <= 0.0
                         )
                            THEN 'mcp tool_server ' || ts.id || ' config.timeout_s must be a positive number'
                        WHEN COALESCE(w.contexts ->> ('$._mcp.' || ts.id || '.status'), '') = 'failed'
                            THEN COALESCE(w.contexts ->> ('$._mcp.' || ts.id || '.error'), 'MCP server failed: ' || ts.id)
                    END
                FROM (
                    SELECT DISTINCT ts_inner.id, ts_inner.config
                    FROM agent_tools AS at_inner
                    JOIN tool_servers AS ts_inner ON ts_inner.id = at_inner.server_id
                    WHERE at_inner.agent_id = a.id
                      AND ts_inner.kind = 'mcp'
                ) AS ts
                WHERE json_type(ts.config) != 'object'
                   OR COALESCE(json_type(ts.config, '$.url'), '') != 'text'
                   OR NOT ((ts.config ->> '$.url') GLOB 'http://?*' OR (ts.config ->> '$.url') GLOB 'https://?*')
                   OR (ts.config ->> '$.url') GLOB 'http:///*'
                   OR (ts.config ->> '$.url') GLOB 'https:///*'
                   OR INSTR(ts.config ->> '$.url', ' ') > 0
                   OR INSTR(ts.config ->> '$.url', CHAR(9)) > 0
                   OR INSTR(ts.config ->> '$.url', CHAR(10)) > 0
                   OR INSTR(ts.config ->> '$.url', CHAR(13)) > 0
                   OR (
                       json_type(ts.config, '$.auth_env') IS NOT NULL
                       AND (
                           json_type(ts.config, '$.auth_env') != 'text'
                           OR (ts.config ->> '$.auth_env') = ''
                           OR (ts.config ->> '$.auth_env') NOT GLOB '[A-Z_]*'
                           OR (ts.config ->> '$.auth_env') GLOB '*[^A-Z0-9_]*'
                       )
                   )
                   OR (
                       json_type(ts.config, '$.headers') IS NOT NULL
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
                                  OR INSTR(h.key, CHAR(10)) > 0
                                  OR INSTR(h.key, CHAR(13)) > 0
                                  OR INSTR(h.value, CHAR(10)) > 0
                                  OR INSTR(h.value, CHAR(13)) > 0
                           )
                       )
                   )
                   OR (
                       json_type(ts.config, '$.timeout_s') IS NOT NULL
                       AND (
                           json_type(ts.config, '$.timeout_s') NOT IN ('integer', 'real')
                           OR CAST(ts.config ->> '$.timeout_s' AS REAL) <= 0.0
                       )
                   )
                   OR COALESCE(w.contexts ->> ('$._mcp.' || ts.id || '.status'), '') = 'failed'
                ORDER BY ts.id ASC
                LIMIT 1
            )
        END
    )) AS mcp_err
    JOIN json_each(json_array(COALESCE(cfg_err.value, mcp_err.value))) AS early_err
    JOIN json_each(json_array(
        CASE
            WHEN early_err.value IS NULL THEN (
                SELECT json_object('id', ts.id, 'config', json(ts.config))
                FROM (
                    SELECT DISTINCT ts_inner.id, ts_inner.config
                    FROM agent_tools AS at_inner
                    JOIN tool_servers AS ts_inner ON ts_inner.id = at_inner.server_id
                    WHERE at_inner.agent_id = a.id
                      AND ts_inner.kind = 'mcp'
                ) AS ts
                WHERE COALESCE(json_type(w.contexts, '$._mcp.' || ts.id), '') = ''
                ORDER BY ts.id ASC
                LIMIT 1
            )
        END
    )) AS uninit_mcp
    JOIN json_each(json_array(
        CASE
            WHEN early_err.value IS NULL AND uninit_mcp.value IS NOT NULL THEN EXISTS (
                SELECT 1
                FROM agent_tools AS at_inner
                JOIN tool_servers AS ts_inner ON ts_inner.id = at_inner.server_id
                WHERE at_inner.agent_id = a.id
                  AND ts_inner.kind = 'mcp'
                  AND ts_inner.id != (uninit_mcp.value ->> '$.id')
                  AND COALESCE(json_type(w.contexts, '$._mcp.' || ts_inner.id), '') = ''
            )
            ELSE 0
        END
    )) AS more_uninit_mcp
    JOIN json_each(json_array(
        CASE
            WHEN early_err.value IS NULL THEN COALESCE((
                SELECT json_group_array('m_' || sub.id ORDER BY sub.id ASC)
                FROM (
                    SELECT DISTINCT ts_inner.id
                    FROM agent_tools AS at_inner
                    JOIN tool_servers AS ts_inner ON ts_inner.id = at_inner.server_id
                    WHERE at_inner.agent_id = a.id
                      AND ts_inner.kind = 'mcp'
                      AND COALESCE(w.contexts ->> ('$._mcp.' || ts_inner.id || '.status'), '') != 'ready'
                ) AS sub
            ), '[]')
            ELSE '[]'
        END
    )) AS waiting_mcp_ids
    JOIN json_each(json_array(
        CASE
            WHEN early_err.value IS NULL AND uninit_mcp.value IS NOT NULL THEN (
                SELECT json_group_object(
                    kv.k,
                    CASE kv.t
                        WHEN 'object'  THEN json(kv.v)
                        WHEN 'array'   THEN json(kv.v)
                        WHEN 'integer' THEN CAST(kv.v AS INTEGER)
                        WHEN 'real'    THEN CAST(kv.v AS REAL)
                        WHEN 'true'    THEN json('true')
                        WHEN 'false'   THEN json('false')
                        WHEN 'null'    THEN NULL
                        ELSE kv.v
                    END
                )
                FROM (
                    SELECT 'url' AS k, 'text' AS t, uninit_mcp.value ->> '$.config.url' AS v
                    UNION ALL
                    SELECT 'headers', 'object', (
                        SELECT json_group_object(hk.k, hk.v)
                        FROM (
                            SELECT h.key AS k, h.value AS v
                            FROM json_each(
                                CASE WHEN json_type(uninit_mcp.value, '$.config.headers') = 'object'
                                     THEN uninit_mcp.value -> '$.config.headers' ELSE '{}' END
                            ) AS h
                            WHERE h.type = 'text'
                            UNION ALL
                            SELECT 'Accept', 'application/json, text/event-stream'
                            WHERE NOT EXISTS (
                                SELECT 1
                                FROM json_each(
                                    CASE WHEN json_type(uninit_mcp.value, '$.config.headers') = 'object'
                                         THEN uninit_mcp.value -> '$.config.headers' ELSE '{}' END
                                ) AS h
                                WHERE LOWER(h.key) = 'accept'
                            )
                        ) AS hk
                    )
                    UNION ALL
                    SELECT 'body', 'object', json_object(
                        'jsonrpc', '2.0',
                        'id', w.seq + 1,
                        'method', 'initialize',
                        'params', json_object(
                            'protocolVersion', '2025-03-26',
                            'capabilities', json_object(),
                            'clientInfo', json_object('name', 'agent.sql', 'version', '0.0.1')
                        )
                    )
                    UNION ALL
                    SELECT 'auth_env', 'text', uninit_mcp.value ->> '$.config.auth_env'
                    WHERE json_type(uninit_mcp.value, '$.config.auth_env') = 'text'
                    UNION ALL
                    SELECT 'timeout_s', json_type(uninit_mcp.value, '$.config.timeout_s'), uninit_mcp.value ->> '$.config.timeout_s'
                    WHERE json_type(uninit_mcp.value, '$.config.timeout_s') IN ('integer', 'real')
                      AND CAST(uninit_mcp.value ->> '$.config.timeout_s' AS REAL) > 0.0
                ) AS kv
            )
        END
    )) AS mcp_init_args
    JOIN json_each(json_array(
        CASE
            WHEN early_err.value IS NULL
             AND uninit_mcp.value IS NULL
             AND json_array_length(waiting_mcp_ids.value) = 0 THEN
                COALESCE(
                    (
                        SELECT 'MCP server ' || at_m.server_id || ' does not expose bound tool: ' || at_m.tool_name
                        FROM agent_tools AS at_m
                        JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
                        WHERE at_m.agent_id = a.id
                          AND ts_m.kind = 'mcp'
                          AND at_m.tool_name IS NOT NULL
                          AND NOT EXISTS (
                              SELECT 1
                              FROM json_each(
                                  CASE WHEN json_type(w.contexts, '$._mcp.' || at_m.server_id || '.tools') = 'array'
                                       THEN w.contexts -> ('$._mcp.' || at_m.server_id || '.tools') ELSE '[]' END
                              ) AS mt
                              WHERE (mt.value ->> '$.name') = at_m.tool_name
                          )
                        ORDER BY at_m.server_id ASC, at_m.tool_name ASC
                        LIMIT 1
                    ),
                    (
                        SELECT 'llm agent binds duplicate tool name across multiple servers: ' || d.name
                        FROM (
                            SELECT t.name AS name, at_d.server_id AS server_id, 0 AS is_mcp
                            FROM agent_tools AS at_d
                            JOIN tool_servers AS ts_d ON ts_d.id = at_d.server_id
                            JOIN tools AS t
                              ON t.server_id = at_d.server_id
                             AND (at_d.tool_name IS NULL OR at_d.tool_name = t.name)
                            WHERE at_d.agent_id = a.id
                              AND ts_d.kind != 'mcp'
                            UNION ALL
                            SELECT mt.value ->> '$.name' AS name, at_d.server_id AS server_id, 1 AS is_mcp
                            FROM agent_tools AS at_d
                            JOIN tool_servers AS ts_d ON ts_d.id = at_d.server_id
                            JOIN json_each(
                                CASE WHEN json_type(w.contexts, '$._mcp.' || at_d.server_id || '.tools') = 'array'
                                     THEN w.contexts -> ('$._mcp.' || at_d.server_id || '.tools') ELSE '[]' END
                            ) AS mt
                            WHERE at_d.agent_id = a.id
                              AND ts_d.kind = 'mcp'
                              AND (at_d.tool_name IS NULL OR at_d.tool_name = (mt.value ->> '$.name'))
                        ) AS d
                        GROUP BY d.name
                        HAVING COUNT(DISTINCT d.server_id) > 1
                           AND MAX(d.is_mcp) = 1
                        ORDER BY d.name ASC
                        LIMIT 1
                    ),
                    (
                        SELECT 'agent binds both a tool and a sub-agent named: ' || asub_c.subagent_id
                        FROM agent_subagents AS asub_c
                        WHERE asub_c.agent_id = a.id
                          AND EXISTS (
                              SELECT 1
                              FROM agent_tools AS at_c
                              JOIN tool_servers AS ts_c ON ts_c.id = at_c.server_id
                              JOIN json_each(
                                  CASE WHEN json_type(w.contexts, '$._mcp.' || at_c.server_id || '.tools') = 'array'
                                       THEN w.contexts -> ('$._mcp.' || at_c.server_id || '.tools') ELSE '[]' END
                              ) AS mt_c
                              WHERE at_c.agent_id = a.id
                                AND ts_c.kind = 'mcp'
                                AND (at_c.tool_name IS NULL OR at_c.tool_name = (mt_c.value ->> '$.name'))
                                AND (mt_c.value ->> '$.name') = asub_c.subagent_id
                          )
                        ORDER BY asub_c.subagent_id ASC
                        LIMIT 1
                    )
                )
        END
    )) AS post_mcp_err
    JOIN json_each(json_array(
        COALESCE(
            CASE
                WHEN json_type(a.config) = 'object'
                 AND json_type(a.config, '$.max_turns') = 'integer'
                 AND CAST(a.config ->> '$.max_turns' AS INTEGER) > 0
                    THEN CAST(a.config ->> '$.max_turns' AS INTEGER)
            END,
            (
                SELECT CAST(s.value AS INTEGER)
                FROM settings AS s
                WHERE s.key = 'max_turns'
                  AND s.value != ''
                  AND s.value NOT GLOB '*[^0-9]*'
                  AND CAST(s.value AS INTEGER) > 0
            )
        )
    )) AS max_turns
    -- Turn-aligned window: keep leading system messages, last max_turns atomic groups
    -- (user+assistant pairs and assistant+tool* bundles), and pin the preceding user
    -- message whenever the cut lands on assistant to avoid system->assistant sequences.
    JOIN json_each(json_array(
        CASE
            WHEN early_err.value IS NOT NULL
              OR uninit_mcp.value IS NOT NULL
              OR json_array_length(waiting_mcp_ids.value) > 0
              OR post_mcp_err.value IS NOT NULL
              OR max_turns.value IS NULL
                THEN json(w.contexts -> ('$.' || w.active_task || '.messages'))
            ELSE COALESCE((
                SELECT json_group_array(json(elem_val) ORDER BY idx ASC)
                FROM (
                    SELECT
                        idx, elem_val, first_non_sys, grp, max_grp,
                        CASE
                            WHEN first_kept_role = 'assistant'
                                THEN MAX(CASE WHEN role = 'user' AND idx < first_kept_idx THEN idx END) OVER ()
                        END AS pinned_user_idx
                    FROM (
                        SELECT
                            idx, elem_val, role, first_non_sys, grp, max_grp,
                            MIN(CASE WHEN idx >= first_non_sys AND grp > max_grp - CAST(max_turns.value AS INTEGER) THEN idx END) OVER () AS first_kept_idx,
                            FIRST_VALUE(role) OVER (
                                ORDER BY CASE WHEN idx >= first_non_sys AND grp > max_grp - CAST(max_turns.value AS INTEGER) THEN 0 ELSE 1 END, idx
                            ) AS first_kept_role
                        FROM (
                            SELECT
                                idx, elem_val, role, first_non_sys, grp,
                                MAX(CASE WHEN idx >= first_non_sys THEN grp END) OVER () AS max_grp
                            FROM (
                                SELECT
                                    idx, elem_val, role, first_non_sys,
                                    SUM(starts_turn) OVER (ORDER BY idx) AS grp
                                FROM (
                                    SELECT
                                        CAST(e.key AS INTEGER) AS idx,
                                        e.value AS elem_val,
                                        e.value ->> '$.role' AS role,
                                        MIN(CASE WHEN (e.value ->> '$.role') != 'system' THEN CAST(e.key AS INTEGER) END) OVER () AS first_non_sys,
                                        CASE
                                            WHEN (e.value ->> '$.role') = 'tool' THEN 0
                                            WHEN (e.value ->> '$.role') = 'assistant'
                                             AND LAG(e.value ->> '$.role') OVER (ORDER BY CAST(e.key AS INTEGER)) = 'user' THEN 0
                                            ELSE 1
                                        END AS starts_turn
                                    FROM json_each(w.contexts -> ('$.' || w.active_task || '.messages')) AS e
                                )
                            )
                        )
                    )
                )
                WHERE (first_non_sys IS NULL OR idx < first_non_sys)
                   OR grp > max_grp - CAST(max_turns.value AS INTEGER)
                   OR (pinned_user_idx IS NOT NULL AND idx = pinned_user_idx)
            ), '[]')
        END
    )) AS windowed_msgs
    -- Build http.post args (url, OpenAI body, auth_env, timeout/retry/concurrency metadata).
    -- Re-type every UNION ALL value explicitly so SQLite column affinity never coerces JSON types.
    JOIN json_each(json_array(COALESCE((
        SELECT json_group_array(
            json_object(
                'type', 'function',
                'function', json_object(
                    'name', bt.name,
                    'description', bt.description,
                    'parameters', json(bt.input_schema)
                )
            )
            ORDER BY bt.name ASC
        )
        FROM (
            SELECT
                cand.name,
                cand.description,
                cand.input_schema,
                ROW_NUMBER() OVER (
                    PARTITION BY cand.name
                    ORDER BY cand.priority ASC, cand.tie_key ASC
                ) AS rn
            FROM (
                SELECT
                    t.name AS name,
                    t.description AS description,
                    t.input_schema AS input_schema,
                    CASE WHEN at.tool_name IS NOT NULL THEN 0 ELSE 1 END AS priority,
                    t.server_id AS tie_key
                FROM agent_tools AS at
                JOIN tool_servers AS ts ON ts.id = at.server_id
                JOIN tools AS t
                  ON t.server_id = at.server_id
                 AND (at.tool_name IS NULL OR at.tool_name = t.name)
                WHERE at.agent_id = a.id
                  AND ts.kind != 'mcp'
                UNION ALL
                SELECT
                    mt.value ->> '$.name' AS name,
                    COALESCE(mt.value ->> '$.description', '') AS description,
                    CASE
                        WHEN json_type(mt.value, '$.input_schema') = 'object'
                            THEN mt.value -> '$.input_schema'
                        ELSE '{"type":"object","properties":{}}'
                    END AS input_schema,
                    CASE WHEN at.tool_name IS NOT NULL THEN 0 ELSE 1 END AS priority,
                    at.server_id AS tie_key
                FROM agent_tools AS at
                JOIN tool_servers AS ts ON ts.id = at.server_id
                JOIN json_each(
                    CASE
                        WHEN json_type(w.contexts, '$._mcp.' || at.server_id || '.tools') = 'array'
                            THEN w.contexts -> ('$._mcp.' || at.server_id || '.tools')
                        ELSE '[]'
                    END
                ) AS mt
                WHERE at.agent_id = a.id
                  AND ts.kind = 'mcp'
                  AND COALESCE(w.contexts ->> ('$._mcp.' || at.server_id || '.status'), '') = 'ready'
                  AND (at.tool_name IS NULL OR at.tool_name = (mt.value ->> '$.name'))
                UNION ALL
                SELECT
                    sub.id AS name,
                    COALESCE(sub.description, '') AS description,
                    CASE
                        WHEN sub.input_schema IS NOT NULL AND json_type(sub.input_schema) = 'object'
                            THEN sub.input_schema
                        WHEN sub.kind = 'llm'
                            THEN '{"type":"object","properties":{"prompt":{"type":"string"}}}'
                        ELSE '{"type":"object","properties":{}}'
                    END AS input_schema,
                    2 AS priority,
                    sub.id AS tie_key
                FROM agent_subagents AS asub
                JOIN agents AS sub ON sub.id = asub.subagent_id
                WHERE asub.agent_id = a.id
            ) AS cand
        ) AS bt
        WHERE bt.rn = 1
    ), '[]'))) AS bound_tools
    JOIN json_each(json_array(
        CASE
            WHEN early_err.value IS NULL
             AND uninit_mcp.value IS NULL
             AND json_array_length(waiting_mcp_ids.value) = 0
             AND post_mcp_err.value IS NULL
             AND m.id IS NOT NULL THEN (
                SELECT json_group_object(
                    kv.k,
                    CASE kv.t
                        WHEN 'object'  THEN json(kv.v)
                        WHEN 'array'   THEN json(kv.v)
                        WHEN 'integer' THEN CAST(kv.v AS INTEGER)
                        WHEN 'real'    THEN CAST(kv.v AS REAL)
                        WHEN 'true'    THEN json('true')
                        WHEN 'false'   THEN json('false')
                        WHEN 'null'    THEN NULL
                        ELSE kv.v
                    END
                )
                FROM (
                    SELECT
                        'url' AS k,
                        'text' AS t,
                        CASE
                            WHEN RTRIM(m.base_url, '/') GLOB '*/chat/completions'
                                THEN RTRIM(m.base_url, '/')
                            ELSE RTRIM(m.base_url, '/') || '/chat/completions'
                        END AS v
                    UNION ALL
                    SELECT
                        'body',
                        'object',
                        (
                            SELECT json_group_object(
                                bk.k,
                                CASE bk.t
                                    WHEN 'object'  THEN json(bk.v)
                                    WHEN 'array'   THEN json(bk.v)
                                    WHEN 'integer' THEN CAST(bk.v AS INTEGER)
                                    WHEN 'real'    THEN CAST(bk.v AS REAL)
                                    WHEN 'true'    THEN json('true')
                                    WHEN 'false'   THEN json('false')
                                    WHEN 'null'    THEN NULL
                                    ELSE bk.v
                                END
                            )
                            FROM (
                                SELECT 'model' AS k, 'text' AS t, m.model_name AS v
                                UNION ALL
                                SELECT 'messages', 'array', windowed_msgs.value
                                UNION ALL
                                SELECT 'tools', 'array', bound_tools.value
                                WHERE json_array_length(bound_tools.value) > 0
                                UNION ALL
                                SELECT g.key, g.type, g.value
                                FROM json_each(m.config) AS g
                                WHERE g.key IN (
                                    'temperature',
                                    'max_tokens',
                                    'max_completion_tokens',
                                    'top_p',
                                    'reasoning_effort',
                                    'stop'
                                )
                            ) AS bk
                        )
                    UNION ALL
                    SELECT 'auth_env', 'text', m.api_key_env
                    WHERE m.api_key_env IS NOT NULL
                    UNION ALL
                    SELECT
                        'timeout_s',
                        json_type(m.config, '$.timeout_s'),
                        m.config ->> '$.timeout_s'
                    WHERE json_type(m.config, '$.timeout_s') IN ('integer', 'real')
                      AND CAST(m.config ->> '$.timeout_s' AS REAL) > 0.0
                    UNION ALL
                    SELECT
                        'transport_retries',
                        'integer',
                        m.config ->> '$.transport_retries'
                    WHERE json_type(m.config, '$.transport_retries') = 'integer'
                      AND CAST(m.config ->> '$.transport_retries' AS INTEGER) >= 0
                    UNION ALL
                    SELECT 'concurrency_key', 'text', 'model:' || m.id
                    WHERE json_type(m.config, '$.max_concurrency') = 'integer'
                      AND CAST(m.config ->> '$.max_concurrency' AS INTEGER) > 0
                    UNION ALL
                    SELECT
                        'max_concurrency',
                        'integer',
                        m.config ->> '$.max_concurrency'
                    WHERE json_type(m.config, '$.max_concurrency') = 'integer'
                      AND CAST(m.config ->> '$.max_concurrency' AS INTEGER) > 0
                ) AS kv
            )
        END
    )) AS http_args
    WHERE w.status = 'running'
      AND w.phase = 'llm_step'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'ready'
      AND COALESCE(w.tasks ->> ('$.' || w.active_task || '.mode'), 'chat') = 'chat'

    UNION ALL

    -- REDUCE (llm_step, chat waiting): parse OpenAI http.post response.
    -- Non-cancelled errors retry with a fresh e<seq> up to max_retries, then advance
    -- `model_idx` through `config.fallback_models`; success resets both counters.
    SELECT
        w.tick + 1,
        w.seq,
        'running',
        'sched',
        NULL,
        CASE
            WHEN should_retry.value = 1 THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'ready',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.retries',
                    COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.retries') AS INTEGER), 0) + 1
                )
            WHEN should_failover.value = 1 THEN
                json_remove(
                    json_set(
                        w.tasks,
                        '$.' || w.active_task || '.status', 'ready',
                        '$.' || w.active_task || '.waiting_on', json('[]'),
                        '$.' || w.active_task || '.model_idx',
                        COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.model_idx') AS INTEGER), 0) + 1
                    ),
                    '$.' || w.active_task || '.retries'
                )
            WHEN call_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', call_err.value)
                )
            WHEN json_array_length(norm_calls.value) > 0 THEN
                json_remove(
                    json_set(
                        w.tasks,
                        '$.' || w.active_task || '.status', 'ready',
                        '$.' || w.active_task || '.mode', 'tool_dispatch',
                        '$.' || w.active_task || '.waiting_on', json('[]')
                    ),
                    '$.' || w.active_task || '.retries',
                    '$.' || w.active_task || '.model_idx'
                )
            ELSE
                json_remove(
                    json_set(
                        w.tasks,
                        '$.' || w.active_task || '.status', 'done',
                        '$.' || w.active_task || '.waiting_on', json('[]'),
                        '$.' || w.active_task || '.result',
                        w.completions ->> ('$.' || eff.value || '.value.body.choices[0].message.content')
                    ),
                    '$.' || w.active_task || '.retries',
                    '$.' || w.active_task || '.model_idx'
                )
        END,
        CASE
            WHEN call_err.value IS NOT NULL THEN
                w.contexts
            WHEN json_array_length(norm_calls.value) > 0 THEN
                jsonb_set(
                    jsonb_insert(
                        w.contexts,
                        '$.' || w.active_task || '.messages[#]',
                        jsonb_object(
                            'role', 'assistant',
                            'content', w.completions ->> ('$.' || eff.value || '.value.body.choices[0].message.content'),
                            'tool_calls', jsonb(norm_calls.value)
                        )
                    ),
                    '$.' || w.active_task || '.tool_queue', jsonb(norm_calls.value),
                    '$.' || w.active_task || '.inflight_calls', jsonb('[]')
                )
            ELSE
                jsonb_insert(
                    w.contexts,
                    '$.' || w.active_task || '.messages[#]',
                    jsonb_object(
                        'role', 'assistant',
                        'content', w.completions ->> ('$.' || eff.value || '.value.body.choices[0].message.content')
                    )
                )
        END,
        w.pending,
        -- Drop the consumed completion so `completions` stays bounded across turns.
        json_remove(w.completions, '$.' || eff.value),
        CASE
            WHEN tok.value IS NOT NULL THEN
                json_set(
                    w.usage,
                    '$.tokens',
                    COALESCE(CAST(w.usage ->> '$.tokens' AS INTEGER), 0)
                    + COALESCE(
                        CAST(tok.value ->> '$.total' AS INTEGER),
                        CAST(tok.value ->> '$.in' AS INTEGER) + CAST(tok.value ->> '$.out' AS INTEGER)
                    ),
                    '$.input_tokens',
                    COALESCE(CAST(w.usage ->> '$.input_tokens' AS INTEGER), 0)
                    + CAST(tok.value ->> '$.in' AS INTEGER),
                    '$.output_tokens',
                    COALESCE(CAST(w.usage ->> '$.output_tokens' AS INTEGER), 0)
                    + CAST(tok.value ->> '$.out' AS INTEGER),
                    '$.cost_usd',
                    ROUND(
                        COALESCE(CAST(w.usage ->> '$.cost_usd' AS REAL), 0.0)
                        + (
                            CAST(tok.value ->> '$.in' AS INTEGER) * CAST(tok.value ->> '$.in_rate' AS REAL)
                            + CAST(tok.value ->> '$.out' AS INTEGER) * CAST(tok.value ->> '$.out_rate' AS REAL)
                        ) / 1000000.0,
                        10
                    )
                )
            ELSE w.usage
        END
    FROM world AS w
    JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
    LEFT JOIN models AS m
      ON m.id = CASE
          WHEN COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.model_idx') AS INTEGER), 0) = 0
              THEN COALESCE(a.model_id, (SELECT value FROM settings WHERE key = 'default_model'))
          WHEN json_type(a.config) = 'object'
           AND json_type(a.config, '$.fallback_models') = 'array'
              THEN a.config ->> (
                  '$.fallback_models['
                  || (CAST(w.tasks ->> ('$.' || w.active_task || '.model_idx') AS INTEGER) - 1)
                  || ']'
              )
      END
    -- Bind waiting_on[0], error check, retry policy, token/cost usage, and normalized tool_calls once.
    JOIN json_each(json_array(w.tasks ->> ('$.' || w.active_task || '.waiting_on[0]'))) AS eff
    JOIN json_each(json_array(
        CASE
            -- json_type(...) = 'true' checks JSON booleans strictly without SQLite 1/0 coercion.
            -- COALESCE guards missing keys because SQL NULL != 'array' is UNKNOWN in CASE.
            WHEN COALESCE(json_type(w.completions, '$.' || eff.value || '.ok'), '') != 'true'
                THEN COALESCE(w.completions ->> ('$.' || eff.value || '.error'), 'unknown error')
            WHEN COALESCE(json_type(w.completions, '$.' || eff.value || '.value.body'), '') != 'object'
                THEN 'Invalid JSON response from LLM'
            WHEN COALESCE(json_type(w.completions, '$.' || eff.value || '.value.body.choices'), '') != 'array'
              OR json_array_length(w.completions -> ('$.' || eff.value || '.value.body.choices')) = 0
                THEN 'LLM response missing choices'
            WHEN COALESCE(json_type(w.completions, '$.' || eff.value || '.value.body.choices[0]'), '') != 'object'
              OR COALESCE(json_type(w.completions, '$.' || eff.value || '.value.body.choices[0].message'), '') != 'object'
                THEN 'LLM response choice missing message'
        END
    )) AS call_err
    JOIN json_each(json_array(
        CASE
            WHEN call_err.value IS NULL THEN json_object(
                'in', CASE
                    WHEN json_type(w.completions, '$.' || eff.value || '.value.body.usage.prompt_tokens') IN ('integer', 'real')
                        THEN CASE
                            WHEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.prompt_tokens') AS INTEGER) > 0
                                THEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.prompt_tokens') AS INTEGER)
                            ELSE 0
                        END
                    WHEN json_type(w.completions, '$.' || eff.value || '.value.body.usage.input_tokens') IN ('integer', 'real')
                        THEN CASE
                            WHEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.input_tokens') AS INTEGER) > 0
                                THEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.input_tokens') AS INTEGER)
                            ELSE 0
                        END
                    ELSE 0
                END,
                'out', CASE
                    WHEN json_type(w.completions, '$.' || eff.value || '.value.body.usage.completion_tokens') IN ('integer', 'real')
                        THEN CASE
                            WHEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.completion_tokens') AS INTEGER) > 0
                                THEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.completion_tokens') AS INTEGER)
                            ELSE 0
                        END
                    WHEN json_type(w.completions, '$.' || eff.value || '.value.body.usage.output_tokens') IN ('integer', 'real')
                        THEN CASE
                            WHEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.output_tokens') AS INTEGER) > 0
                                THEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.output_tokens') AS INTEGER)
                            ELSE 0
                        END
                    ELSE 0
                END,
                'total', CASE
                    WHEN json_type(w.completions, '$.' || eff.value || '.value.body.usage.total_tokens') IN ('integer', 'real')
                        THEN CASE
                            WHEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.total_tokens') AS INTEGER) > 0
                                THEN CAST(w.completions ->> ('$.' || eff.value || '.value.body.usage.total_tokens') AS INTEGER)
                            ELSE 0
                        END
                    ELSE NULL
                END,
                'in_rate', CASE
                    WHEN m.id IS NOT NULL
                     AND json_type(m.config, '$.input_cost_per_1m') IN ('integer', 'real')
                     AND CAST(m.config ->> '$.input_cost_per_1m' AS REAL) >= 0.0
                        THEN CAST(m.config ->> '$.input_cost_per_1m' AS REAL)
                    ELSE 0.0
                END,
                'out_rate', CASE
                    WHEN m.id IS NOT NULL
                     AND json_type(m.config, '$.output_cost_per_1m') IN ('integer', 'real')
                     AND CAST(m.config ->> '$.output_cost_per_1m' AS REAL) >= 0.0
                        THEN CAST(m.config ->> '$.output_cost_per_1m' AS REAL)
                    ELSE 0.0
                END
            )
        END
    )) AS tok
    JOIN json_each(json_array(
        COALESCE(
            CASE
                WHEN json_type(a.config) = 'object'
                 AND json_type(a.config, '$.max_retries') = 'integer'
                 AND CAST(a.config ->> '$.max_retries' AS INTEGER) >= 0
                    THEN CAST(a.config ->> '$.max_retries' AS INTEGER)
            END,
            (
                SELECT CAST(s.value AS INTEGER)
                FROM settings AS s
                WHERE s.key = 'llm_max_retries'
                  AND s.value != ''
                  AND s.value NOT GLOB '*[^0-9]*'
            ),
            0
        )
    )) AS max_retries
    JOIN json_each(json_array(
        CASE
            WHEN call_err.value IS NOT NULL
             AND call_err.value != 'cancelled'
             AND COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.retries') AS INTEGER), 0)
                 < CAST(max_retries.value AS INTEGER)
                THEN 1
            ELSE 0
        END
    )) AS should_retry
    JOIN json_each(json_array(
        CASE
            WHEN call_err.value IS NOT NULL
             AND call_err.value != 'cancelled'
             AND should_retry.value = 0
             AND json_type(a.config) = 'object'
             AND json_type(a.config, '$.fallback_models') = 'array'
             AND COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.model_idx') AS INTEGER), 0)
                 < json_array_length(a.config -> '$.fallback_models')
                THEN 1
            ELSE 0
        END
    )) AS should_failover
    JOIN json_each(json_array(
        CASE
            WHEN call_err.value IS NULL
             AND json_type(w.completions, '$.' || eff.value || '.value.body.choices[0].message.tool_calls') = 'array'
             AND json_array_length(w.completions -> ('$.' || eff.value || '.value.body.choices[0].message.tool_calls')) > 0
            THEN COALESCE((
                SELECT json_group_array(
                    CASE
                        -- Preserve `extra_content` (e.g. Gemini `thought_signature`) across turns.
                        WHEN json_type(tc.value, '$.extra_content') = 'object' THEN json_object(
                            'id', CASE
                                WHEN json_type(tc.value, '$.id') = 'text' AND (tc.value ->> '$.id') != ''
                                    THEN tc.value ->> '$.id'
                                ELSE 'call_' || w.tick || '_' || tc.key
                            END,
                            'type', 'function',
                            'extra_content', json(tc.value -> '$.extra_content'),
                            'function', json_object(
                                'name', COALESCE(tc.value ->> '$.function.name', ''),
                                -- Strip JSON subtype with `'' ||` so `arguments` stays a JSON string.
                                'arguments', CASE
                                    WHEN json_type(tc.value, '$.function.arguments') = 'text'
                                        THEN tc.value ->> '$.function.arguments'
                                    WHEN json_type(tc.value, '$.function.arguments') IS NOT NULL
                                        THEN '' || (tc.value -> '$.function.arguments')
                                    ELSE '{}'
                                END
                            )
                        )
                        ELSE json_object(
                            'id', CASE
                                WHEN json_type(tc.value, '$.id') = 'text' AND (tc.value ->> '$.id') != ''
                                    THEN tc.value ->> '$.id'
                                ELSE 'call_' || w.tick || '_' || tc.key
                            END,
                            'type', 'function',
                            'function', json_object(
                                'name', COALESCE(tc.value ->> '$.function.name', ''),
                                -- Strip JSON subtype with `'' ||` so `arguments` stays a JSON string.
                                'arguments', CASE
                                    WHEN json_type(tc.value, '$.function.arguments') = 'text'
                                        THEN tc.value ->> '$.function.arguments'
                                    WHEN json_type(tc.value, '$.function.arguments') IS NOT NULL
                                        THEN '' || (tc.value -> '$.function.arguments')
                                    ELSE '{}'
                                END
                            )
                        )
                    END
                    ORDER BY tc.key ASC
                )
                FROM json_each(w.completions -> ('$.' || eff.value || '.value.body.choices[0].message.tool_calls')) AS tc
                WHERE tc.type = 'object'
                  AND json_type(tc.value, '$.function') = 'object'
            ), '[]')
            ELSE '[]'
        END
    )) AS norm_calls
    WHERE w.status = 'running'
      AND w.phase = 'llm_step'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'waiting'
      AND COALESCE(w.tasks ->> ('$.' || w.active_task || '.mode'), 'chat') = 'chat'

    UNION ALL

    -- Tool cycle: `chat waiting` queues tool calls into `tool_queue`, `tool_dispatch` checks
    -- each call against `agent_tools` (queuing `e<seq>` effects) and `agent_subagents` (spawning
    -- `t<seq>` child tasks) before `effect` runs the `pending` batch concurrently, and
    -- `tool_collect` appends tool messages back in call order (pruning finished sub-agent
    -- contexts) before flipping the task to `ready` (`mode` cleared) for the next LLM turn.
    -- `inflight_calls` maps untrusted `call_id`s to our `dep_id`s (or `dep_id = NULL` for
    -- SQL-rejected errors) without putting `call_id` in JSON paths.
    --
    -- REDUCE (llm_step, tool_dispatch): micro-step tool_queue[0] into pending, child task, or error.
    SELECT
        w.tick + 1,
        CASE WHEN dep_id.value IS NOT NULL THEN w.seq + 1 ELSE w.seq END,
        'running',
        CASE
            WHEN more.value = 1
             AND w.tick + 1 < COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_ticks'), 500)
             AND LENGTH(CAST(w.tasks AS BLOB)) + LENGTH(w.contexts) + LENGTH(CAST(w.pending AS BLOB)) + LENGTH(CAST(w.completions AS BLOB)) + LENGTH(CAST(w.usage AS BLOB))
                 <= COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_world_bytes' AND value != '' AND value NOT GLOB '*[^0-9]*' AND CAST(value AS INTEGER) > 0), 4194304)
                THEN 'llm_step'
            ELSE 'sched'
        END,
        CASE
            WHEN more.value = 1
             AND w.tick + 1 < COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_ticks'), 500)
             AND LENGTH(CAST(w.tasks AS BLOB)) + LENGTH(w.contexts) + LENGTH(CAST(w.pending AS BLOB)) + LENGTH(CAST(w.completions AS BLOB)) + LENGTH(CAST(w.usage AS BLOB))
                 <= COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_world_bytes' AND value != '' AND value NOT GLOB '*[^0-9]*' AND CAST(value AS INTEGER) > 0), 4194304)
                THEN w.active_task
            ELSE NULL
        END,
        CASE
            WHEN dep_id.value GLOB 't*' THEN json_set(
                w.tasks,
                '$.' || w.active_task || '.status', CASE WHEN more.value = 1 THEN 'ready' ELSE 'waiting' END,
                '$.' || w.active_task || '.mode', CASE WHEN more.value = 1 THEN 'tool_dispatch' ELSE 'tool_collect' END,
                '$.' || w.active_task || '.waiting_on', json(
                    json_insert(
                        w.tasks -> ('$.' || w.active_task || '.waiting_on'),
                        '$[#]',
                        dep_id.value
                    )
                ),
                '$.' || dep_id.value,
                CASE
                    WHEN sub.kind = 'loop' THEN json_object(
                        'seq', w.seq + 1,
                        'agent', sub.id,
                        'parent', w.active_task,
                        'status', 'ready',
                        'waiting_on', json('[]'),
                        'pc', 0,
                        'iter', 1,
                        'result', NULL
                    )
                    WHEN sub.kind IN ('sequential', 'parallel', 'map') THEN json_object(
                        'seq', w.seq + 1,
                        'agent', sub.id,
                        'parent', w.active_task,
                        'status', 'ready',
                        'waiting_on', json('[]'),
                        'pc', 0,
                        'result', NULL
                    )
                    ELSE json_object(
                        'seq', w.seq + 1,
                        'agent', sub.id,
                        'parent', w.active_task,
                        'status', 'ready',
                        'waiting_on', json('[]'),
                        'result', NULL
                    )
                END
            )
            ELSE json_set(
                w.tasks,
                '$.' || w.active_task || '.status', CASE WHEN more.value = 1 THEN 'ready' ELSE 'waiting' END,
                '$.' || w.active_task || '.mode', CASE WHEN more.value = 1 THEN 'tool_dispatch' ELSE 'tool_collect' END,
                '$.' || w.active_task || '.waiting_on', json(
                    CASE
                        WHEN dep_id.value IS NOT NULL THEN json_insert(
                            w.tasks -> ('$.' || w.active_task || '.waiting_on'),
                            '$[#]',
                            dep_id.value
                        )
                        ELSE w.tasks -> ('$.' || w.active_task || '.waiting_on')
                    END
                )
            )
        END,
        jsonb_remove(
            jsonb_insert(
                CASE
                    WHEN dep_id.value GLOB 't*' THEN jsonb_set(
                        w.contexts,
                        '$.' || dep_id.value,
                        CASE
                            WHEN sub.kind = 'llm' THEN jsonb_object(
                                'input', jsonb(parsed_args.value),
                                'messages', CASE
                                    WHEN sub_instr.value != ''
                                     AND json_type(parsed_args.value, '$.prompt') = 'text'
                                     AND (parsed_args.value ->> '$.prompt') != '' THEN jsonb_array(
                                        jsonb_object('role', 'system', 'content', sub_instr.value),
                                        jsonb_object('role', 'user', 'content', parsed_args.value ->> '$.prompt')
                                    )
                                    WHEN sub_instr.value != '' THEN jsonb_array(
                                        jsonb_object('role', 'system', 'content', sub_instr.value)
                                    )
                                    WHEN json_type(parsed_args.value, '$.prompt') = 'text'
                                     AND (parsed_args.value ->> '$.prompt') != '' THEN jsonb_array(
                                        jsonb_object('role', 'user', 'content', parsed_args.value ->> '$.prompt')
                                    )
                                    ELSE jsonb('[]')
                                END
                            )
                            WHEN sub.kind IN ('sequential', 'router', 'loop', 'parallel', 'map') THEN jsonb_object(
                                'scope', jsonb(parsed_args.value)
                            )
                            ELSE jsonb_object(
                                'input', jsonb(parsed_args.value)
                            )
                        END
                    )
                    ELSE w.contexts
                END,
                '$.' || w.active_task || '.inflight_calls[#]',
                jsonb_object(
                    'call_id', tc.value ->> '$.id',
                    'dep_id', dep_id.value,
                    'is_mcp', CASE
                        WHEN dep_id.value GLOB 'e*'
                         AND (resolved.value ->> '$.server_kind') = 'mcp'
                            THEN jsonb('true')
                        ELSE jsonb('false')
                    END,
                    'error', CASE
                        WHEN dep_id.value IS NOT NULL THEN NULL
                        WHEN resolved.value IS NOT NULL AND sub.id IS NOT NULL
                            THEN 'Ambiguous tool name (matches both tool and sub-agent): ' || COALESCE(tc.value ->> '$.function.name', '')
                        WHEN resolved.value IS NULL AND sub.id IS NULL
                            THEN 'Tool is not bound to this agent: ' || COALESCE(tc.value ->> '$.function.name', '')
                        WHEN resolved.value IS NOT NULL AND (resolved.value ->> '$.server_kind') NOT IN ('python', 'sql', 'mcp')
                            THEN 'Unsupported tool server kind: ' || (resolved.value ->> '$.server_kind')
                        WHEN resolved.value IS NOT NULL
                         AND (resolved.value ->> '$.server_kind') = 'sql'
                         AND TRIM(COALESCE(resolved.value ->> '$.body', '')) = ''
                            THEN 'SQL tool requires a non-empty SQL body: '
                                || (resolved.value ->> '$.server_id') || '.' || (resolved.value ->> '$.name')
                        WHEN parsed_args.value IS NULL
                            THEN 'Tool arguments must be a JSON object'
                        ELSE schema_err.value
                    END
                )
            ),
            CASE
                WHEN more.value = 1 THEN '$.' || w.active_task || '.tool_queue[0]'
                ELSE '$.' || w.active_task || '.tool_queue'
            END
        ),
        CASE
            WHEN dep_id.value GLOB 'e*' THEN
                json_insert(
                    w.pending,
                    '$[#]',
                    CASE
                        WHEN (resolved.value ->> '$.server_kind') = 'sql'
                         AND json_type(resolved.value, '$.server_config.timeout_s') IN ('integer', 'real')
                         AND CAST(resolved.value ->> '$.server_config.timeout_s' AS REAL) > 0.0 THEN
                            json_object(
                                'id', dep_id.value,
                                'op', 'sql.query',
                                'timeout_s', json(resolved.value -> '$.server_config.timeout_s'),
                                'args', json_object(
                                    'server', resolved.value ->> '$.server_id',
                                    'name', resolved.value ->> '$.name',
                                    'sql', resolved.value ->> '$.body',
                                    'config', json(resolved.value -> '$.server_config'),
                                    'arguments', json(parsed_args.value)
                                )
                            )
                        WHEN (resolved.value ->> '$.server_kind') = 'sql' THEN
                            json_object(
                                'id', dep_id.value,
                                'op', 'sql.query',
                                'args', json_object(
                                    'server', resolved.value ->> '$.server_id',
                                    'name', resolved.value ->> '$.name',
                                    'sql', resolved.value ->> '$.body',
                                    'config', json(resolved.value -> '$.server_config'),
                                    'arguments', json(parsed_args.value)
                                )
                            )
                        WHEN (resolved.value ->> '$.server_kind') = 'mcp'
                         AND json_type(resolved.value, '$.server_config.timeout_s') IN ('integer', 'real')
                         AND CAST(resolved.value ->> '$.server_config.timeout_s' AS REAL) > 0.0 THEN
                            json_object(
                                'id', dep_id.value,
                                'op', 'http.post',
                                'timeout_s', json(resolved.value -> '$.server_config.timeout_s'),
                                'args', json(mcp_call_args.value)
                            )
                        WHEN (resolved.value ->> '$.server_kind') = 'mcp' THEN
                            json_object(
                                'id', dep_id.value,
                                'op', 'http.post',
                                'args', json(mcp_call_args.value)
                            )
                        ELSE
                            json_object(
                                'id', dep_id.value,
                                'op', 'py.call',
                                'args', json_object(
                                    'server', resolved.value ->> '$.server_id',
                                    'name', resolved.value ->> '$.name',
                                    'arguments', json(parsed_args.value)
                                )
                            )
                    END
                )
            ELSE w.pending
        END,
        w.completions,
        w.usage
    FROM world AS w
    JOIN json_each(json_array(w.contexts -> ('$.' || w.active_task || '.tool_queue[0]'))) AS tc
    JOIN json_each(json_array((
        SELECT json_object(
            'server_id', cand.server_id,
            'server_kind', cand.server_kind,
            'name', cand.name,
            'body', cand.body,
            'input_schema', json(cand.input_schema),
            'server_config', json(cand.server_config),
            'session_id', cand.session_id
        )
        FROM (
            SELECT
                ts.id AS server_id,
                ts.kind AS server_kind,
                t.name AS name,
                t.body AS body,
                t.input_schema AS input_schema,
                ts.config AS server_config,
                NULL AS session_id,
                CASE WHEN at.tool_name IS NOT NULL THEN 0 ELSE 1 END AS priority
            FROM agent_tools AS at
            JOIN tool_servers AS ts ON ts.id = at.server_id
            JOIN tools AS t
              ON t.server_id = at.server_id
             AND (at.tool_name IS NULL OR at.tool_name = t.name)
            WHERE at.agent_id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
              AND ts.kind != 'mcp'
              AND t.name = (tc.value ->> '$.function.name')
            UNION ALL
            SELECT
                ts.id AS server_id,
                ts.kind AS server_kind,
                mt.value ->> '$.name' AS name,
                NULL AS body,
                CASE
                    WHEN json_type(mt.value, '$.input_schema') = 'object'
                        THEN mt.value -> '$.input_schema'
                    ELSE '{"type":"object","properties":{}}'
                END AS input_schema,
                ts.config AS server_config,
                CASE
                    WHEN json_type(w.contexts, '$._mcp.' || ts.id || '.session_id') = 'text'
                        THEN w.contexts ->> ('$._mcp.' || ts.id || '.session_id')
                END AS session_id,
                CASE WHEN at.tool_name IS NOT NULL THEN 0 ELSE 1 END AS priority
            FROM agent_tools AS at
            JOIN tool_servers AS ts ON ts.id = at.server_id
            JOIN json_each(
                CASE
                    WHEN json_type(w.contexts, '$._mcp.' || ts.id || '.tools') = 'array'
                        THEN w.contexts -> ('$._mcp.' || ts.id || '.tools')
                    ELSE '[]'
                END
            ) AS mt
            WHERE at.agent_id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
              AND ts.kind = 'mcp'
              AND COALESCE(w.contexts ->> ('$._mcp.' || ts.id || '.status'), '') = 'ready'
              AND (at.tool_name IS NULL OR at.tool_name = (mt.value ->> '$.name'))
              AND (mt.value ->> '$.name') = (tc.value ->> '$.function.name')
        ) AS cand
        ORDER BY cand.priority ASC, cand.server_id ASC
        LIMIT 1
    ))) AS resolved
    LEFT JOIN agent_subagents AS asub
      ON asub.agent_id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
     AND asub.subagent_id = (tc.value ->> '$.function.name')
    LEFT JOIN agents AS sub ON sub.id = asub.subagent_id
    JOIN json_each(json_array(
        CASE
            WHEN TRIM(tc.value ->> '$.function.arguments') = '' THEN '{}'
            WHEN json_valid(tc.value ->> '$.function.arguments') = 1
             AND json_type(tc.value ->> '$.function.arguments') = 'object'
                THEN tc.value ->> '$.function.arguments'
        END
    )) AS parsed_args
    JOIN json_each(json_array(
        CASE
            WHEN parsed_args.value IS NULL THEN NULL
            WHEN resolved.value IS NOT NULL AND sub.id IS NOT NULL THEN NULL
            WHEN sub.id IS NOT NULL THEN
                CASE
                    WHEN sub.input_schema IS NOT NULL AND json_type(sub.input_schema) = 'object'
                        THEN sub.input_schema
                    WHEN sub.kind = 'llm'
                        THEN '{"type":"object","properties":{"prompt":{"type":"string"}}}'
                    ELSE '{"type":"object","properties":{}}'
                END
            WHEN resolved.value IS NOT NULL
             AND (
                 (resolved.value ->> '$.server_kind') IN ('python', 'mcp')
                 OR (
                     (resolved.value ->> '$.server_kind') = 'sql'
                     AND TRIM(COALESCE(resolved.value ->> '$.body', '')) != ''
                 )
             )
             AND json_type(resolved.value, '$.input_schema') = 'object'
                THEN resolved.value -> '$.input_schema'
        END
    )) AS target_schema
    JOIN json_each(json_array(
        CASE
            WHEN target_schema.value IS NOT NULL THEN (
                WITH RECURSIVE chk(path, val, vtype, sch, depth) AS (
                    SELECT '', parsed_args.value, json_type(parsed_args.value), target_schema.value, 0
                    UNION ALL
                    SELECT
                        chk.path || '[' || e.key || ']',
                        CASE e.type
                            WHEN 'object' THEN json(e.value)
                            WHEN 'array'  THEN json(e.value)
                            WHEN 'true'   THEN 'true'
                            WHEN 'false'  THEN 'false'
                            WHEN 'null'   THEN 'null'
                            ELSE json_quote(e.value)
                        END,
                        e.type,
                        json(chk.sch -> '$.items'),
                        chk.depth + 1
                    FROM chk
                    JOIN json_each(chk.val) AS e
                    WHERE chk.vtype = 'array'
                      AND json_type(chk.sch, '$.items') = 'object'
                      AND chk.depth < 16
                    UNION ALL
                    SELECT
                        CASE WHEN chk.path = '' THEN e.key ELSE chk.path || '.' || e.key END,
                        CASE e.type
                            WHEN 'object' THEN json(e.value)
                            WHEN 'array'  THEN json(e.value)
                            WHEN 'true'   THEN 'true'
                            WHEN 'false'  THEN 'false'
                            WHEN 'null'   THEN 'null'
                            ELSE json_quote(e.value)
                        END,
                        e.type,
                        COALESCE(
                            (
                                SELECT json(p.value)
                                FROM json_each(
                                    CASE
                                        WHEN json_type(chk.sch, '$.properties') = 'object'
                                            THEN chk.sch -> '$.properties'
                                        ELSE '{}'
                                    END
                                ) AS p
                                WHERE p.key = e.key AND p.type = 'object'
                            ),
                            CASE
                                WHEN json_type(chk.sch, '$.additionalProperties') = 'object'
                                    THEN json(chk.sch -> '$.additionalProperties')
                            END
                        ),
                        chk.depth + 1
                    FROM chk
                    JOIN json_each(chk.val) AS e
                    WHERE chk.vtype = 'object'
                      AND chk.depth < 16
                      AND (
                          EXISTS (
                              SELECT 1
                              FROM json_each(
                                  CASE
                                      WHEN json_type(chk.sch, '$.properties') = 'object'
                                          THEN chk.sch -> '$.properties'
                                      ELSE '{}'
                                  END
                              ) AS p
                              WHERE p.key = e.key AND p.type = 'object'
                          )
                          OR (
                              NOT EXISTS (
                                  SELECT 1
                                  FROM json_each(
                                      CASE
                                          WHEN json_type(chk.sch, '$.properties') = 'object'
                                              THEN chk.sch -> '$.properties'
                                          ELSE '{}'
                                      END
                                  ) AS p
                                  WHERE p.key = e.key
                              )
                              AND json_type(chk.sch, '$.additionalProperties') = 'object'
                          )
                      )
                )
                SELECT err
                FROM (
                    SELECT
                        chk.depth,
                        chk.path,
                        CASE
                            WHEN json_type(chk.sch, '$.type') = 'text'
                             AND (chk.sch ->> '$.type') IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                             AND NOT (
                                 ((chk.sch ->> '$.type') = 'string'  AND chk.vtype = 'text')
                                 OR ((chk.sch ->> '$.type') = 'integer' AND chk.vtype = 'integer')
                                 OR ((chk.sch ->> '$.type') = 'number'  AND chk.vtype IN ('integer', 'real'))
                                 OR ((chk.sch ->> '$.type') = 'boolean' AND chk.vtype IN ('true', 'false'))
                                 OR ((chk.sch ->> '$.type') = 'null'    AND chk.vtype = 'null')
                                 OR ((chk.sch ->> '$.type') = 'array'   AND chk.vtype = 'array')
                                 OR ((chk.sch ->> '$.type') = 'object'  AND chk.vtype = 'object')
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' must be ' || (chk.sch ->> '$.type')
                            WHEN json_type(chk.sch, '$.type') = 'array'
                             AND EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.type') AS t
                                 WHERE t.type = 'text'
                                   AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                             )
                             AND NOT EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.type') AS t
                                 WHERE t.type = 'text'
                                   AND (
                                       (t.value = 'string'  AND chk.vtype = 'text')
                                       OR (t.value = 'integer' AND chk.vtype = 'integer')
                                       OR (t.value = 'number'  AND chk.vtype IN ('integer', 'real'))
                                       OR (t.value = 'boolean' AND chk.vtype IN ('true', 'false'))
                                       OR (t.value = 'null'    AND chk.vtype = 'null')
                                       OR (t.value = 'array'   AND chk.vtype = 'array')
                                       OR (t.value = 'object'  AND chk.vtype = 'object')
                                   )
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' must be one of ' || (chk.sch -> '$.type')
                            WHEN json_type(chk.sch, '$.enum') = 'array'
                             AND NOT EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.enum') AS m
                                 WHERE CASE
                                     WHEN chk.vtype IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                         THEN (chk.val ->> '$') = m.value
                                     WHEN chk.vtype != m.type THEN 0
                                     WHEN m.type IN ('null', 'true', 'false') THEN 1
                                     WHEN m.type = 'text' THEN (chk.val ->> '$') = m.value
                                     ELSE json(chk.val) = json(m.value)
                                 END
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' must be one of ' || (chk.sch -> '$.enum')
                            WHEN json_type(chk.sch, '$.anyOf') = 'array'
                             AND EXISTS (SELECT 1 FROM json_each(chk.sch -> '$.anyOf') AS b WHERE b.type = 'object')
                             AND NOT EXISTS (
                                 SELECT 1
                                 FROM json_each(chk.sch -> '$.anyOf') AS b
                                 WHERE b.type = 'object'
                                   AND (
                                       COALESCE(json_type(b.value, '$.type'), '') != 'text'
                                       OR (b.value ->> '$.type') NOT IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                       OR ((b.value ->> '$.type') = 'string'  AND chk.vtype = 'text')
                                       OR ((b.value ->> '$.type') = 'integer' AND chk.vtype = 'integer')
                                       OR ((b.value ->> '$.type') = 'number'  AND chk.vtype IN ('integer', 'real'))
                                       OR ((b.value ->> '$.type') = 'boolean' AND chk.vtype IN ('true', 'false'))
                                       OR ((b.value ->> '$.type') = 'null'    AND chk.vtype = 'null')
                                       OR ((b.value ->> '$.type') = 'array'   AND chk.vtype = 'array')
                                       OR ((b.value ->> '$.type') = 'object'  AND chk.vtype = 'object')
                                   )
                                   AND (
                                       COALESCE(json_type(b.value, '$.type'), '') != 'array'
                                       OR NOT EXISTS (
                                           SELECT 1 FROM json_each(b.value -> '$.type') AS t
                                           WHERE t.type = 'text'
                                             AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                       )
                                       OR EXISTS (
                                           SELECT 1 FROM json_each(b.value -> '$.type') AS t
                                           WHERE t.type = 'text'
                                             AND (
                                                 (t.value = 'string'  AND chk.vtype = 'text')
                                                 OR (t.value = 'integer' AND chk.vtype = 'integer')
                                                 OR (t.value = 'number'  AND chk.vtype IN ('integer', 'real'))
                                                 OR (t.value = 'boolean' AND chk.vtype IN ('true', 'false'))
                                                 OR (t.value = 'null'    AND chk.vtype = 'null')
                                                 OR (t.value = 'array'   AND chk.vtype = 'array')
                                                 OR (t.value = 'object'  AND chk.vtype = 'object')
                                             )
                                       )
                                   )
                                   AND (
                                       COALESCE(json_type(b.value, '$.enum'), '') != 'array'
                                       OR EXISTS (
                                           SELECT 1 FROM json_each(b.value -> '$.enum') AS m
                                           WHERE CASE
                                               WHEN chk.vtype IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                                   THEN (chk.val ->> '$') = m.value
                                               WHEN chk.vtype != m.type THEN 0
                                               WHEN m.type IN ('null', 'true', 'false') THEN 1
                                               WHEN m.type = 'text' THEN (chk.val ->> '$') = m.value
                                               ELSE json(chk.val) = json(m.value)
                                           END
                                       )
                                   )
                                   AND (
                                       chk.vtype != 'array'
                                       OR COALESCE(json_type(b.value, '$.items'), '') != 'object'
                                       OR NOT EXISTS (
                                           SELECT 1 FROM json_each(chk.val) AS item
                                           WHERE (
                                               COALESCE(json_type(b.value, '$.items.type'), '') = 'text'
                                               AND (b.value ->> '$.items.type') IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                               AND NOT (
                                                   ((b.value ->> '$.items.type') = 'string'  AND item.type = 'text')
                                                   OR ((b.value ->> '$.items.type') = 'integer' AND item.type = 'integer')
                                                   OR ((b.value ->> '$.items.type') = 'number'  AND item.type IN ('integer', 'real'))
                                                   OR ((b.value ->> '$.items.type') = 'boolean' AND item.type IN ('true', 'false'))
                                                   OR ((b.value ->> '$.items.type') = 'null'    AND item.type = 'null')
                                                   OR ((b.value ->> '$.items.type') = 'array'   AND item.type = 'array')
                                                   OR ((b.value ->> '$.items.type') = 'object'  AND item.type = 'object')
                                               )
                                           )
                                           OR (
                                               COALESCE(json_type(b.value, '$.items.type'), '') = 'array'
                                               AND EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.items.type') AS t
                                                   WHERE t.type = 'text'
                                                     AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                               )
                                               AND NOT EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.items.type') AS t
                                                   WHERE t.type = 'text'
                                                     AND (
                                                         (t.value = 'string'  AND item.type = 'text')
                                                         OR (t.value = 'integer' AND item.type = 'integer')
                                                         OR (t.value = 'number'  AND item.type IN ('integer', 'real'))
                                                         OR (t.value = 'boolean' AND item.type IN ('true', 'false'))
                                                         OR (t.value = 'null'    AND item.type = 'null')
                                                         OR (t.value = 'array'   AND item.type = 'array')
                                                         OR (t.value = 'object'  AND item.type = 'object')
                                                     )
                                               )
                                           )
                                           OR (
                                               COALESCE(json_type(b.value, '$.items.enum'), '') = 'array'
                                               AND NOT EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.items.enum') AS m
                                                   WHERE CASE
                                                       WHEN item.type IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                                           THEN item.value = m.value
                                                       WHEN item.type != m.type THEN 0
                                                       WHEN m.type IN ('null', 'true', 'false') THEN 1
                                                       WHEN m.type = 'text' THEN item.value = m.value
                                                       ELSE json(item.value) = json(m.value)
                                                   END
                                               )
                                           )
                                       )
                                   )
                                   AND (
                                       chk.vtype != 'object'
                                       OR (
                                           (
                                               COALESCE(json_type(b.value, '$.required'), '') != 'array'
                                               OR NOT EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.required') AS req
                                                   WHERE req.type = 'text'
                                                     AND NOT EXISTS (SELECT 1 FROM json_each(chk.val) AS k WHERE k.key = req.value)
                                               )
                                           )
                                           AND (
                                               COALESCE(json_type(b.value, '$.additionalProperties'), '') != 'false'
                                               OR NOT EXISTS (
                                                   SELECT 1 FROM json_each(chk.val) AS k
                                                   WHERE NOT EXISTS (
                                                       SELECT 1
                                                       FROM json_each(CASE WHEN json_type(b.value, '$.properties') = 'object' THEN b.value -> '$.properties' ELSE '{}' END) AS p
                                                       WHERE p.key = k.key
                                                   )
                                               )
                                           )
                                           AND (
                                               COALESCE(json_type(b.value, '$.additionalProperties'), '') != 'object'
                                               OR NOT EXISTS (
                                                   SELECT 1 FROM json_each(chk.val) AS k
                                                   WHERE NOT EXISTS (
                                                       SELECT 1
                                                       FROM json_each(CASE WHEN json_type(b.value, '$.properties') = 'object' THEN b.value -> '$.properties' ELSE '{}' END) AS p
                                                       WHERE p.key = k.key
                                                   )
                                                   AND (
                                                       (
                                                           COALESCE(json_type(b.value, '$.additionalProperties.type'), '') = 'text'
                                                           AND (b.value ->> '$.additionalProperties.type') IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                                           AND NOT (
                                                               ((b.value ->> '$.additionalProperties.type') = 'string'  AND k.type = 'text')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'integer' AND k.type = 'integer')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'number'  AND k.type IN ('integer', 'real'))
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'boolean' AND k.type IN ('true', 'false'))
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'null'    AND k.type = 'null')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'array'   AND k.type = 'array')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'object'  AND k.type = 'object')
                                                           )
                                                       )
                                                       OR (
                                                           COALESCE(json_type(b.value, '$.additionalProperties.type'), '') = 'array'
                                                           AND EXISTS (
                                                               SELECT 1 FROM json_each(b.value -> '$.additionalProperties.type') AS t
                                                               WHERE t.type = 'text'
                                                                 AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                                           )
                                                           AND NOT EXISTS (
                                                               SELECT 1 FROM json_each(b.value -> '$.additionalProperties.type') AS t
                                                               WHERE t.type = 'text'
                                                                 AND (
                                                                     (t.value = 'string'  AND k.type = 'text')
                                                                     OR (t.value = 'integer' AND k.type = 'integer')
                                                                     OR (t.value = 'number'  AND k.type IN ('integer', 'real'))
                                                                     OR (t.value = 'boolean' AND k.type IN ('true', 'false'))
                                                                     OR (t.value = 'null'    AND k.type = 'null')
                                                                     OR (t.value = 'array'   AND k.type = 'array')
                                                                     OR (t.value = 'object'  AND k.type = 'object')
                                                                 )
                                                           )
                                                       )
                                                       OR (
                                                           COALESCE(json_type(b.value, '$.additionalProperties.enum'), '') = 'array'
                                                           AND NOT EXISTS (
                                                               SELECT 1 FROM json_each(b.value -> '$.additionalProperties.enum') AS m
                                                               WHERE CASE
                                                                   WHEN k.type IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                                                       THEN k.value = m.value
                                                                   WHEN k.type != m.type THEN 0
                                                                   WHEN m.type IN ('null', 'true', 'false') THEN 1
                                                                   WHEN m.type = 'text' THEN k.value = m.value
                                                                   ELSE json(k.value) = json(m.value)
                                                               END
                                                           )
                                                       )
                                                   )
                                               )
                                           )
                                       )
                                   )
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' does not match expected schema'
                            WHEN chk.vtype = 'object'
                             AND json_type(chk.sch, '$.required') = 'array'
                             AND EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.required') AS req
                                 WHERE req.type = 'text'
                                   AND NOT EXISTS (SELECT 1 FROM json_each(chk.val) AS k WHERE k.key = req.value)
                             )
                                THEN 'Missing required argument ' || quote((
                                    SELECT req.value FROM json_each(chk.sch -> '$.required') AS req
                                    WHERE req.type = 'text'
                                      AND NOT EXISTS (SELECT 1 FROM json_each(chk.val) AS k WHERE k.key = req.value)
                                    ORDER BY req.key ASC
                                    LIMIT 1
                                )) || CASE WHEN chk.path != '' THEN ' in ' || chk.path ELSE '' END
                            WHEN chk.vtype = 'object'
                             AND json_type(chk.sch, '$.additionalProperties') = 'false'
                             AND EXISTS (
                                 SELECT 1 FROM json_each(chk.val) AS k
                                 WHERE NOT EXISTS (
                                     SELECT 1
                                     FROM json_each(
                                         CASE
                                             WHEN json_type(chk.sch, '$.properties') = 'object'
                                                 THEN chk.sch -> '$.properties'
                                             ELSE '{}'
                                         END
                                     ) AS p
                                     WHERE p.key = k.key
                                 )
                             )
                                THEN 'Unexpected argument ' || quote((
                                    SELECT k.key FROM json_each(chk.val) AS k
                                    WHERE NOT EXISTS (
                                        SELECT 1
                                        FROM json_each(
                                            CASE
                                                WHEN json_type(chk.sch, '$.properties') = 'object'
                                                    THEN chk.sch -> '$.properties'
                                                ELSE '{}'
                                            END
                                        ) AS p
                                        WHERE p.key = k.key
                                    )
                                    ORDER BY k.key ASC
                                    LIMIT 1
                                )) || CASE WHEN chk.path != '' THEN ' in ' || chk.path ELSE '' END
                        END AS err
                    FROM chk
                )
                WHERE err IS NOT NULL
                ORDER BY depth ASC, path ASC
                LIMIT 1
            )
        END
    )) AS schema_err
    JOIN json_each(json_array(json_array_length(w.contexts, '$.' || w.active_task || '.tool_queue') > 1)) AS more
    JOIN json_each(json_array(
        CASE
            WHEN resolved.value IS NOT NULL AND sub.id IS NOT NULL THEN NULL
            WHEN sub.id IS NOT NULL AND parsed_args.value IS NOT NULL AND schema_err.value IS NULL
                THEN 't' || (w.seq + 1)
            WHEN resolved.value IS NOT NULL
             AND (
                 (resolved.value ->> '$.server_kind') IN ('python', 'mcp')
                 OR (
                     (resolved.value ->> '$.server_kind') = 'sql'
                     AND TRIM(COALESCE(resolved.value ->> '$.body', '')) != ''
                 )
             )
             AND parsed_args.value IS NOT NULL
             AND schema_err.value IS NULL
                THEN 'e' || (w.seq + 1)
        END
    )) AS dep_id
    JOIN json_each(json_array(
        CASE
            WHEN dep_id.value GLOB 'e*'
             AND (resolved.value ->> '$.server_kind') = 'mcp' THEN (
                SELECT json_group_object(
                    kv.k,
                    CASE kv.t
                        WHEN 'object'  THEN json(kv.v)
                        WHEN 'array'   THEN json(kv.v)
                        WHEN 'integer' THEN CAST(kv.v AS INTEGER)
                        WHEN 'real'    THEN CAST(kv.v AS REAL)
                        WHEN 'true'    THEN json('true')
                        WHEN 'false'   THEN json('false')
                        WHEN 'null'    THEN NULL
                        ELSE kv.v
                    END
                )
                FROM (
                    SELECT 'url' AS k, 'text' AS t, resolved.value ->> '$.server_config.url' AS v
                    UNION ALL
                    SELECT 'headers', 'object', (
                        SELECT json_group_object(hk.k, hk.v)
                        FROM (
                            SELECT h.key AS k, h.value AS v
                            FROM json_each(
                                CASE WHEN json_type(resolved.value, '$.server_config.headers') = 'object'
                                     THEN resolved.value -> '$.server_config.headers' ELSE '{}' END
                            ) AS h
                            WHERE h.type = 'text'
                              AND NOT (
                                  json_type(resolved.value, '$.session_id') = 'text'
                                  AND LOWER(h.key) = 'mcp-session-id'
                              )
                            UNION ALL
                            SELECT 'Accept', 'application/json, text/event-stream'
                            WHERE NOT EXISTS (
                                SELECT 1
                                FROM json_each(
                                    CASE WHEN json_type(resolved.value, '$.server_config.headers') = 'object'
                                         THEN resolved.value -> '$.server_config.headers' ELSE '{}' END
                                ) AS h
                                WHERE LOWER(h.key) = 'accept'
                            )
                            UNION ALL
                            SELECT 'Mcp-Session-Id', resolved.value ->> '$.session_id'
                            WHERE json_type(resolved.value, '$.session_id') = 'text'
                        ) AS hk
                    )
                    UNION ALL
                    SELECT 'body', 'object', json_object(
                        'jsonrpc', '2.0',
                        'id', w.seq + 1,
                        'method', 'tools/call',
                        'params', json_object(
                            'name', resolved.value ->> '$.name',
                            'arguments', json(parsed_args.value)
                        )
                    )
                    UNION ALL
                    SELECT 'auth_env', 'text', resolved.value ->> '$.server_config.auth_env'
                    WHERE json_type(resolved.value, '$.server_config.auth_env') = 'text'
                    UNION ALL
                    SELECT
                        'timeout_s',
                        json_type(resolved.value, '$.server_config.timeout_s'),
                        resolved.value ->> '$.server_config.timeout_s'
                    WHERE json_type(resolved.value, '$.server_config.timeout_s') IN ('integer', 'real')
                      AND CAST(resolved.value ->> '$.server_config.timeout_s' AS REAL) > 0.0
                ) AS kv
            )
        END
    )) AS mcp_call_args
    JOIN json_each(json_array(
        CASE
            WHEN dep_id.value GLOB 't*' AND sub.kind = 'llm' AND sub.instruction != '' THEN
                CASE
                    WHEN INSTR(sub.instruction, '{') = 0 THEN sub.instruction
                    ELSE (
                        WITH RECURSIVE scan(rest, out) AS (
                            SELECT sub.instruction, ''
                            UNION ALL
                            SELECT
                                CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN ''
                                    WHEN esc.value = 1 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 2)
                                    WHEN esc.value = 0 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 1)
                                    ELSE tl.value
                                END,
                                scan.out || CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN scan.rest
                                    WHEN esc.value = 1 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || '{' || cand.value || '}'
                                    WHEN esc.value = 0 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || CASE
                                            WHEN json_type(parsed_args.value, '$.' || cand.value) IS NOT NULL THEN
                                                CASE json_type(parsed_args.value, '$.' || cand.value)
                                                    WHEN 'text' THEN parsed_args.value ->> ('$.' || cand.value)
                                                    ELSE parsed_args.value -> ('$.' || cand.value)
                                                END
                                            ELSE '{' || cand.value || '}'
                                        END
                                    ELSE SUBSTR(scan.rest, 1, op.value)
                                END
                            FROM scan
                            JOIN json_each(json_array(INSTR(scan.rest, '{'))) AS op
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN SUBSTR(scan.rest, op.value + 1) ELSE '' END)) AS tl
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN INSTR(tl.value, '}') ELSE 0 END)) AS cl
                            JOIN json_each(json_array(CASE
                                WHEN op.value > 0 AND cl.value > 0
                                 AND SUBSTR(scan.rest, op.value, 2) = '{{'
                                 AND SUBSTR(tl.value, cl.value, 2) = '}}'
                                    THEN 1
                                ELSE 0
                            END)) AS esc
                            JOIN json_each(json_array(CASE
                                WHEN op.value = 0 OR cl.value = 0 THEN ''
                                WHEN esc.value = 1 THEN SUBSTR(tl.value, 2, cl.value - 2)
                                ELSE SUBSTR(tl.value, 1, cl.value - 1)
                            END)) AS cand
                            JOIN json_each(json_array(CASE
                                -- Separate WHEN short-circuits quotes/backslashes before json_each split.
                                WHEN op.value = 0 OR cl.value = 0
                                  OR cand.value = ''
                                  OR cand.value GLOB '*[^]a-zA-Z0-9_.[-]*'
                                    THEN 0
                                WHEN EXISTS (
                                    SELECT 1
                                    FROM json_each('["' || REPLACE(cand.value, '.', '","') || '"]') AS seg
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
                                    THEN 0
                                ELSE 1
                            END)) AS ok
                            WHERE scan.rest != ''
                        )
                        SELECT out FROM scan WHERE rest = ''
                    )
                END
            ELSE ''
        END
    )) AS sub_instr
    WHERE w.status = 'running'
      AND w.phase = 'llm_step'
      AND (w.tasks ->> ('$.' || w.active_task || '.mode')) = 'tool_dispatch'

    UNION ALL

    -- REDUCE (llm_step, tool_collect): micro-step inflight_calls[0] into a `tool` message.
    -- Tool and sub-agent errors become tool messages so the LLM can recover; sub-agent contexts
    -- and consumed results are pruned (keeping task status for trace).
    SELECT
        w.tick + 1,
        w.seq,
        'running',
        CASE
            WHEN more.value = 1
             AND w.tick + 1 < COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_ticks'), 500)
             AND LENGTH(CAST(w.tasks AS BLOB)) + LENGTH(w.contexts) + LENGTH(CAST(w.pending AS BLOB)) + LENGTH(CAST(w.completions AS BLOB)) + LENGTH(CAST(w.usage AS BLOB))
                 <= COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_world_bytes' AND value != '' AND value NOT GLOB '*[^0-9]*' AND CAST(value AS INTEGER) > 0), 4194304)
                THEN 'llm_step'
            ELSE 'sched'
        END,
        CASE
            WHEN more.value = 1
             AND w.tick + 1 < COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_ticks'), 500)
             AND LENGTH(CAST(w.tasks AS BLOB)) + LENGTH(w.contexts) + LENGTH(CAST(w.pending AS BLOB)) + LENGTH(CAST(w.completions AS BLOB)) + LENGTH(CAST(w.usage AS BLOB))
                 <= COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_world_bytes' AND value != '' AND value NOT GLOB '*[^0-9]*' AND CAST(value AS INTEGER) > 0), 4194304)
                THEN w.active_task
            ELSE NULL
        END,
        CASE
            WHEN more.value = 1 AND (item.value ->> '$.dep_id') GLOB 't*' THEN
                json_set(w.tasks, '$.' || (item.value ->> '$.dep_id') || '.result', NULL)
            WHEN more.value = 1 THEN w.tasks
            WHEN (item.value ->> '$.dep_id') GLOB 't*' THEN
                json_remove(
                    json_set(
                        w.tasks,
                        '$.' || w.active_task || '.status', 'ready',
                        '$.' || w.active_task || '.waiting_on', json('[]'),
                        '$.' || (item.value ->> '$.dep_id') || '.result', NULL
                    ),
                    '$.' || w.active_task || '.mode'
                )
            ELSE
                json_remove(
                    json_set(
                        w.tasks,
                        '$.' || w.active_task || '.status', 'ready',
                        '$.' || w.active_task || '.waiting_on', json('[]')
                    ),
                    '$.' || w.active_task || '.mode'
                )
        END,
        jsonb_remove(
            jsonb_insert(
                CASE
                    WHEN (item.value ->> '$.dep_id') GLOB 't*'
                        THEN jsonb_remove(w.contexts, '$.' || (item.value ->> '$.dep_id'))
                    ELSE w.contexts
                END,
                '$.' || w.active_task || '.messages[#]',
                jsonb(tool_msg.value)
            ),
            CASE
                WHEN more.value = 1 THEN '$.' || w.active_task || '.inflight_calls[0]'
                ELSE '$.' || w.active_task || '.inflight_calls'
            END
        ),
        w.pending,
        CASE
            WHEN (item.value ->> '$.dep_id') GLOB 'e*'
                THEN json_remove(w.completions, '$.' || (item.value ->> '$.dep_id'))
            ELSE w.completions
        END,
        w.usage
    FROM world AS w
    JOIN json_each(json_array(w.contexts -> ('$.' || w.active_task || '.inflight_calls[0]'))) AS item
    JOIN json_each(json_array(json_array_length(w.contexts, '$.' || w.active_task || '.inflight_calls') > 1)) AS more
    JOIN json_each(json_array(
        CASE
            WHEN (item.value ->> '$.dep_id') GLOB 'e*'
             AND COALESCE(json_type(item.value, '$.is_mcp'), '') = 'true'
             AND json_type(w.completions, '$.' || (item.value ->> '$.dep_id') || '.ok') = 'true'
            THEN COALESCE(
                CASE
                    WHEN json_type(w.completions, '$.' || (item.value ->> '$.dep_id') || '.value.events') = 'array'
                    THEN (
                        SELECT json(ev.value)
                        FROM json_each(w.completions -> ('$.' || (item.value ->> '$.dep_id') || '.value.events')) AS ev
                        WHERE ev.type = 'object'
                          AND (
                              json_type(ev.value, '$.result') IS NOT NULL
                              OR json_type(ev.value, '$.error') IS NOT NULL
                          )
                        ORDER BY CAST(ev.key AS INTEGER) DESC
                        LIMIT 1
                    )
                END,
                w.completions -> ('$.' || (item.value ->> '$.dep_id') || '.value.body')
            )
        END
    )) AS mcp_rpc
    JOIN json_each(json_array(
        CASE
            WHEN COALESCE(json_type(mcp_rpc.value, '$.result.content'), '') = 'array'
             AND json_array_length(mcp_rpc.value -> '$.result.content') > 0
             AND NOT EXISTS (
                 SELECT 1
                 FROM json_each(mcp_rpc.value -> '$.result.content') AS cb
                 WHERE cb.type != 'object'
                    OR COALESCE(json_type(cb.value, '$.type'), '') != 'text'
                    OR (cb.value ->> '$.type') != 'text'
                    OR COALESCE(json_type(cb.value, '$.text'), '') != 'text'
             )
            THEN (
                SELECT group_concat(cb.value ->> '$.text', CHAR(10) ORDER BY CAST(cb.key AS INTEGER) ASC)
                FROM json_each(mcp_rpc.value -> '$.result.content') AS cb
            )
        END
    )) AS mcp_text
    JOIN json_each(json_array(
        CASE
            WHEN (item.value ->> '$.dep_id') IS NULL THEN
                '' || json_object('error', COALESCE(item.value ->> '$.error', 'tool call rejected'))
            WHEN (item.value ->> '$.dep_id') GLOB 't*' THEN
                CASE
                    WHEN (w.tasks ->> ('$.' || (item.value ->> '$.dep_id') || '.status')) = 'done' THEN
                        CASE
                            WHEN json_type(w.tasks, '$.' || (item.value ->> '$.dep_id') || '.result') = 'text'
                                THEN w.tasks ->> ('$.' || (item.value ->> '$.dep_id') || '.result')
                            ELSE '' || COALESCE(w.tasks -> ('$.' || (item.value ->> '$.dep_id') || '.result'), 'null')
                        END
                    WHEN json_type(w.tasks, '$.' || (item.value ->> '$.dep_id') || '.result') = 'object'
                     AND json_type(w.tasks, '$.' || (item.value ->> '$.dep_id') || '.result.error') IS NOT NULL
                        THEN '' || (w.tasks -> ('$.' || (item.value ->> '$.dep_id') || '.result'))
                    ELSE '' || json_object(
                        'error',
                        COALESCE(w.tasks ->> ('$.' || (item.value ->> '$.dep_id') || '.result'), 'subagent failed')
                    )
                END
            WHEN json_type(w.completions, '$.' || (item.value ->> '$.dep_id') || '.ok') = 'true'
             AND COALESCE(json_type(item.value, '$.is_mcp'), '') = 'true' THEN
                CASE
                    WHEN COALESCE(json_type(mcp_rpc.value), '') != 'object'
                        THEN '' || json_object('error', 'Invalid JSON-RPC response from MCP server')
                    WHEN json_type(mcp_rpc.value, '$.error') IS NOT NULL
                     AND json_type(mcp_rpc.value, '$.error') != 'null'
                        THEN '' || json_object(
                            'error',
                            'MCP error: ' || CASE
                                WHEN json_type(mcp_rpc.value, '$.error') = 'object'
                                 AND json_type(mcp_rpc.value, '$.error.message') = 'text'
                                    THEN mcp_rpc.value ->> '$.error.message'
                                WHEN json_type(mcp_rpc.value, '$.error') = 'text'
                                    THEN mcp_rpc.value ->> '$.error'
                                ELSE '' || (mcp_rpc.value -> '$.error')
                            END
                        )
                    WHEN COALESCE(json_type(mcp_rpc.value, '$.result'), '') != 'object'
                        THEN '' || json_object('error', 'MCP tools/call result must be a JSON object')
                    WHEN COALESCE(json_type(mcp_rpc.value, '$.result.isError'), '') = 'true'
                        THEN '' || json_object(
                            'error',
                            COALESCE(
                                mcp_text.value,
                                CASE
                                    WHEN json_type(mcp_rpc.value, '$.result.content') IS NOT NULL
                                        THEN '' || (mcp_rpc.value -> '$.result.content')
                                    ELSE '' || (mcp_rpc.value -> '$.result')
                                END
                            )
                        )
                    WHEN json_type(mcp_rpc.value, '$.result.structuredContent') IS NOT NULL
                     AND json_type(mcp_rpc.value, '$.result.structuredContent') != 'null'
                        THEN CASE
                            WHEN json_type(mcp_rpc.value, '$.result.structuredContent') = 'text'
                                THEN mcp_rpc.value ->> '$.result.structuredContent'
                            ELSE '' || (mcp_rpc.value -> '$.result.structuredContent')
                        END
                    WHEN mcp_text.value IS NOT NULL
                        THEN mcp_text.value
                    WHEN json_type(mcp_rpc.value, '$.result.content') = 'array'
                        THEN '' || (mcp_rpc.value -> '$.result.content')
                    ELSE '' || (mcp_rpc.value -> '$.result')
                END
            WHEN json_type(w.completions, '$.' || (item.value ->> '$.dep_id') || '.ok') = 'true' THEN
                CASE
                    WHEN json_type(w.completions, '$.' || (item.value ->> '$.dep_id') || '.value') = 'text'
                        THEN w.completions ->> ('$.' || (item.value ->> '$.dep_id') || '.value')
                    ELSE '' || COALESCE(w.completions -> ('$.' || (item.value ->> '$.dep_id') || '.value'), 'null')
                END
            ELSE
                '' || json_object(
                    'error',
                    COALESCE(w.completions ->> ('$.' || (item.value ->> '$.dep_id') || '.error'), 'unknown tool error')
                )
        END
    )) AS raw_content
    JOIN json_each(json_array((
        SELECT CAST(s.value AS INTEGER)
        FROM settings AS s
        WHERE s.key = 'max_tool_output_chars'
          AND s.value != ''
          AND s.value NOT GLOB '*[^0-9]*'
          AND CAST(s.value AS INTEGER) > 0
    ))) AS max_chars
    JOIN json_each(json_array(
        json_object(
            'role', 'tool',
            'tool_call_id', item.value ->> '$.call_id',
            'content', CASE
                WHEN max_chars.value IS NOT NULL
                 AND LENGTH(raw_content.value) > CAST(max_chars.value AS INTEGER)
                    THEN SUBSTR(raw_content.value, 1, CAST(max_chars.value AS INTEGER))
                         || '... [truncated '
                         || (LENGTH(raw_content.value) - CAST(max_chars.value AS INTEGER))
                         || ' chars]'
                ELSE raw_content.value
            END
        )
    )) AS tool_msg
    WHERE w.status = 'running'
      AND w.phase = 'llm_step'
      AND (w.tasks ->> ('$.' || w.active_task || '.mode')) = 'tool_collect'

    UNION ALL

    -- REDUCE (call_step, ready): lazily initialize needed Streamable HTTP MCP servers,
    -- validate config/tool/input_schema, and enqueue py.call, sql.query, http.post (MCP), io.emit, or human.ask.
    -- Config and schema errors fail the task cleanly with zero sys() calls.
    SELECT
        w.tick + 1,
        CASE
            WHEN base_call_err.value IS NOT NULL THEN w.seq
            WHEN call_mcp_err.value IS NOT NULL THEN w.seq
            WHEN call_uninit_mcp.value IS NOT NULL THEN w.seq + 1
            WHEN json_array_length(call_waiting_mcp_ids.value) > 0 THEN w.seq
            WHEN final_err.value IS NULL THEN w.seq + 1
            ELSE w.seq
        END,
        'running',
        'sched',
        NULL,
        CASE
            WHEN base_call_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', base_call_err.value)
                )
            WHEN call_mcp_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', call_mcp_err.value)
                )
            WHEN call_uninit_mcp.value IS NOT NULL AND call_more_uninit_mcp.value = 1 THEN
                w.tasks
            WHEN call_uninit_mcp.value IS NOT NULL OR json_array_length(call_waiting_mcp_ids.value) > 0 THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'waiting',
                    '$.' || w.active_task || '.mode', 'mcp_wait',
                    '$.' || w.active_task || '.waiting_on', json(call_waiting_mcp_ids.value)
                )
            WHEN final_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', final_err.value)
                )
            WHEN resolved.value IS NOT NULL AND (resolved.value ->> '$.server_kind') = 'mcp' THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'waiting',
                    '$.' || w.active_task || '.mode', 'mcp_call',
                    '$.' || w.active_task || '.waiting_on', json_array('e' || (w.seq + 1))
                )
            ELSE
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'waiting',
                    '$.' || w.active_task || '.waiting_on', json_array('e' || (w.seq + 1))
                )
        END,
        CASE
            WHEN base_call_err.value IS NULL
             AND call_mcp_err.value IS NULL
             AND call_uninit_mcp.value IS NOT NULL THEN
                CASE
                    WHEN json_type(w.contexts, '$._mcp') = 'object' THEN
                        jsonb_set(
                            w.contexts,
                            '$._mcp.' || (call_uninit_mcp.value ->> '$.id'),
                            jsonb_object(
                                'status', 'init_sent',
                                'effect_id', 'e' || (w.seq + 1),
                                'session_id', NULL,
                                'tools', jsonb('[]')
                            )
                        )
                    ELSE
                        jsonb_set(
                            w.contexts,
                            '$._mcp',
                            jsonb_object(
                                call_uninit_mcp.value ->> '$.id',
                                jsonb_object(
                                    'status', 'init_sent',
                                    'effect_id', 'e' || (w.seq + 1),
                                    'session_id', NULL,
                                    'tools', jsonb('[]')
                                )
                            )
                        )
                END
            ELSE w.contexts
        END,
        CASE
            WHEN base_call_err.value IS NULL
             AND call_mcp_err.value IS NULL
             AND call_uninit_mcp.value IS NOT NULL THEN
                json_insert(
                    w.pending,
                    '$[#]',
                    CASE
                        WHEN json_type(call_uninit_mcp.value, '$.config.timeout_s') IN ('integer', 'real')
                         AND CAST(call_uninit_mcp.value ->> '$.config.timeout_s' AS REAL) > 0.0 THEN json_object(
                            'id', 'e' || (w.seq + 1),
                            'op', 'http.post',
                            'timeout_s', json(call_uninit_mcp.value -> '$.config.timeout_s'),
                            'args', json(call_mcp_init_args.value)
                        )
                        ELSE json_object(
                            'id', 'e' || (w.seq + 1),
                            'op', 'http.post',
                            'args', json(call_mcp_init_args.value)
                        )
                    END
                )
            WHEN base_call_err.value IS NULL
             AND call_mcp_err.value IS NULL
             AND call_uninit_mcp.value IS NULL
             AND json_array_length(call_waiting_mcp_ids.value) = 0
             AND final_err.value IS NULL
                THEN json_insert(w.pending, '$[#]', json(eff_spec.value))
            ELSE w.pending
        END,
        w.completions,
        w.usage
    FROM world AS w
    JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
    JOIN json_each(json_array(
        CASE
            WHEN a.kind = 'call'
             AND json_type(a.config) = 'object'
             AND json_type(a.config, '$.op') IS NULL
             AND json_type(a.config, '$.tool') = 'text'
             AND (a.config ->> '$.tool') != ''
             AND (
                 json_type(a.config, '$.server') IS NULL
                 OR (
                     json_type(a.config, '$.server') = 'text'
                     AND (a.config ->> '$.server') != ''
                 )
             )
            THEN COALESCE((
                SELECT json_group_array(json_object('id', sub.id, 'config', json(sub.config)) ORDER BY sub.id ASC)
                FROM (
                    SELECT ts.id, ts.config
                    FROM tool_servers AS ts
                    WHERE json_type(a.config, '$.server') = 'text'
                      AND ts.id = (a.config ->> '$.server')
                      AND ts.kind = 'mcp'
                    UNION
                    SELECT ts.id, ts.config
                    FROM agent_tools AS at_m
                    JOIN tool_servers AS ts ON ts.id = at_m.server_id
                    WHERE json_type(a.config, '$.server') IS NULL
                      AND at_m.agent_id = a.id
                      AND ts.kind = 'mcp'
                      AND (at_m.tool_name IS NULL OR at_m.tool_name = (a.config ->> '$.tool'))
                ) AS sub
            ), '[]')
            ELSE '[]'
        END
    )) AS call_needed_mcp
    JOIN json_each(json_array(
        CASE
            WHEN a.kind = 'call'
             AND json_type(a.config) = 'object'
             AND json_type(a.config, '$.op') IS NULL
             AND json_type(a.config, '$.tool') = 'text'
             AND (a.config ->> '$.tool') != ''
             AND (
                 json_type(a.config, '$.server') IS NULL
                 OR (
                     json_type(a.config, '$.server') = 'text'
                     AND (a.config ->> '$.server') != ''
                 )
             )
            THEN (
                SELECT json_object(
                    'server_id', chosen.server_id,
                    'server_kind', chosen.server_kind,
                    'name', chosen.name,
                    'body', chosen.body,
                    'input_schema', json(chosen.input_schema),
                    'server_config', json(chosen.server_config),
                    'session_id', chosen.session_id,
                    'ambiguous', CASE
                        WHEN json_type(a.config, '$.server') IS NULL AND (
                            (
                                SELECT COUNT(DISTINCT m_c.server_id)
                                FROM (
                                    SELECT at_m.server_id
                                    FROM agent_tools AS at_m
                                    JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
                                    JOIN tools AS t_m
                                      ON t_m.server_id = at_m.server_id
                                     AND (at_m.tool_name IS NULL OR at_m.tool_name = t_m.name)
                                    WHERE at_m.agent_id = a.id
                                      AND ts_m.kind != 'mcp'
                                      AND t_m.name = chosen.name
                                    UNION ALL
                                    SELECT at_m.server_id
                                    FROM agent_tools AS at_m
                                    JOIN tool_servers AS ts_m ON ts_m.id = at_m.server_id
                                    JOIN json_each(
                                        CASE WHEN json_type(w.contexts, '$._mcp.' || ts_m.id || '.tools') = 'array'
                                             THEN w.contexts -> ('$._mcp.' || ts_m.id || '.tools') ELSE '[]' END
                                    ) AS mt_m
                                    WHERE at_m.agent_id = a.id
                                      AND ts_m.kind = 'mcp'
                                      AND COALESCE(w.contexts ->> ('$._mcp.' || ts_m.id || '.status'), '') = 'ready'
                                      AND (at_m.tool_name IS NULL OR at_m.tool_name = (mt_m.value ->> '$.name'))
                                      AND (mt_m.value ->> '$.name') = chosen.name
                                ) AS m_c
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
                                                    AND t_m.name = chosen.name
                                              )
                                          )
                                          OR (
                                              ts_m.kind = 'mcp'
                                              AND COALESCE(w.contexts ->> ('$._mcp.' || ts_m.id || '.status'), '') = 'ready'
                                              AND EXISTS (
                                                  SELECT 1
                                                  FROM json_each(
                                                      CASE WHEN json_type(w.contexts, '$._mcp.' || ts_m.id || '.tools') = 'array'
                                                           THEN w.contexts -> ('$._mcp.' || ts_m.id || '.tools') ELSE '[]' END
                                                  ) AS mt_m
                                                  WHERE (at_m.tool_name IS NULL OR at_m.tool_name = (mt_m.value ->> '$.name'))
                                                    AND (mt_m.value ->> '$.name') = chosen.name
                                              )
                                          )
                                      )
                                )
                                AND (
                                    SELECT COUNT(*)
                                    FROM tools AS t2
                                    JOIN tool_servers AS ts2 ON ts2.id = t2.server_id
                                    WHERE ts2.kind != 'mcp'
                                      AND t2.name = chosen.name
                                ) > 1
                            )
                        ) THEN 1
                        ELSE 0
                    END
                )
                FROM (
                    SELECT
                        ts.id AS server_id,
                        ts.kind AS server_kind,
                        t.name AS name,
                        t.body AS body,
                        t.input_schema AS input_schema,
                        ts.config AS server_config,
                        NULL AS session_id,
                        CASE
                            WHEN at_exact.server_id IS NOT NULL THEN 0
                            WHEN at_wild.server_id IS NOT NULL THEN 1
                            ELSE 2
                        END AS priority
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
                    UNION ALL
                    SELECT
                        ts.id AS server_id,
                        ts.kind AS server_kind,
                        mt.value ->> '$.name' AS name,
                        NULL AS body,
                        CASE
                            WHEN json_type(mt.value, '$.input_schema') = 'object'
                                THEN mt.value -> '$.input_schema'
                            ELSE '{"type":"object","properties":{}}'
                        END AS input_schema,
                        ts.config AS server_config,
                        CASE
                            WHEN json_type(w.contexts, '$._mcp.' || ts.id || '.session_id') = 'text'
                                THEN w.contexts ->> ('$._mcp.' || ts.id || '.session_id')
                        END AS session_id,
                        CASE
                            WHEN at_exact.server_id IS NOT NULL THEN 0
                            WHEN at_wild.server_id IS NOT NULL THEN 1
                            ELSE 2
                        END AS priority
                    FROM tool_servers AS ts
                    JOIN json_each(
                        CASE WHEN json_type(w.contexts, '$._mcp.' || ts.id || '.tools') = 'array'
                             THEN w.contexts -> ('$._mcp.' || ts.id || '.tools') ELSE '[]' END
                    ) AS mt
                    LEFT JOIN agent_tools AS at_exact
                      ON at_exact.agent_id = a.id
                     AND at_exact.server_id = ts.id
                     AND at_exact.tool_name = (mt.value ->> '$.name')
                    LEFT JOIN agent_tools AS at_wild
                      ON at_wild.agent_id = a.id
                     AND at_wild.server_id = ts.id
                     AND at_wild.tool_name IS NULL
                    WHERE ts.kind = 'mcp'
                      AND COALESCE(w.contexts ->> ('$._mcp.' || ts.id || '.status'), '') = 'ready'
                      AND (mt.value ->> '$.name') = (a.config ->> '$.tool')
                      AND (
                          ts.id = (a.config ->> '$.server')
                          OR (
                              json_type(a.config, '$.server') IS NULL
                              AND (at_exact.server_id IS NOT NULL OR at_wild.server_id IS NOT NULL)
                          )
                      )
                ) AS chosen
                ORDER BY chosen.priority ASC, chosen.server_id ASC
                LIMIT 1
            )
        END
    )) AS resolved
    JOIN json_each(json_array(
        CASE
            WHEN a.kind = 'call'
             AND json_type(a.config) = 'object'
             AND json_type(a.config, '$.arguments') = 'object'
            THEN (
                SELECT checked.err
                FROM (
                    SELECT
                        arg.key AS arg_key,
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
                    FROM json_each(a.config -> '$.arguments') AS arg
                    WHERE arg.type = 'object'
                      AND json_type(arg.value, '$."$ref"') IS NOT NULL
                ) AS checked
                WHERE checked.err IS NOT NULL
                ORDER BY checked.arg_key ASC
                LIMIT 1
            )
        END
    )) AS ref_err
    JOIN json_each(json_array(
        CASE
            WHEN a.kind = 'call'
             AND json_type(a.config) = 'object'
             AND json_type(a.config, '$.arguments') = 'object'
             AND ref_err.value IS NULL
            THEN (
                SELECT 'call argument "' || arg.key || '" $ref path not found in input: ' || (arg.value ->> '$."$ref"')
                FROM json_each(a.config -> '$.arguments') AS arg
                WHERE arg.type = 'object'
                  AND json_type(arg.value, '$."$ref"') IS NOT NULL
                  AND json_type(
                      w.contexts,
                      '$.' || w.active_task || '.input' || SUBSTR(arg.value ->> '$."$ref"', 2)
                  ) IS NULL
                  AND json_type(arg.value, '$.default') IS NULL
                ORDER BY arg.key ASC
                LIMIT 1
            )
        END
    )) AS ref_missing
    JOIN json_each(json_array(
        CASE
            WHEN json_type(a.config) != 'object'
                THEN 'agent config must be a JSON object'
            WHEN json_type(a.config, '$.timeout_s') IS NOT NULL
             AND (
                 json_type(a.config, '$.timeout_s') NOT IN ('integer', 'real')
                 OR CAST(a.config ->> '$.timeout_s' AS REAL) <= 0.0
             )
                THEN a.kind || ' config.timeout_s must be a positive number'
            WHEN a.kind = 'human'
             AND json_type(a.config, '$.prompt') IS NOT NULL
             AND json_type(a.config, '$.prompt') != 'text'
                THEN 'human config.prompt must be a string'
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.op') IS NOT NULL
             AND json_type(a.config, '$.tool') IS NOT NULL
                THEN 'call agent cannot specify both config.op and config.tool'
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.op') IS NULL
             AND json_type(a.config, '$.tool') IS NULL
                THEN 'call agent requires config.tool or config.op = "io.emit"'
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.arguments') IS NOT NULL
             AND json_type(a.config, '$.arguments') != 'object'
                THEN 'call config.arguments must be a JSON object'
            WHEN ref_err.value IS NOT NULL
                THEN ref_err.value
            WHEN ref_missing.value IS NOT NULL
                THEN ref_missing.value
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.op') IS NOT NULL
             AND (
                 json_type(a.config, '$.op') != 'text'
                 OR (a.config ->> '$.op') != 'io.emit'
             )
                THEN 'Unsupported call op: ' || COALESCE(a.config ->> '$.op', '')
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.tool') IS NOT NULL
             AND (
                 json_type(a.config, '$.tool') != 'text'
                 OR (a.config ->> '$.tool') = ''
             )
                THEN 'call config.tool must be a non-empty string'
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.tool') IS NOT NULL
             AND json_type(a.config, '$.server') IS NOT NULL
             AND (
                 json_type(a.config, '$.server') != 'text'
                 OR (a.config ->> '$.server') = ''
             )
                THEN 'call config.server must be a non-empty string'
            ELSE NULL
        END
    )) AS base_call_err
    JOIN json_each(json_array(
        CASE
            WHEN base_call_err.value IS NULL AND json_array_length(call_needed_mcp.value) > 0 THEN (
                SELECT CASE
                    WHEN json_type(nm.value, '$.config') != 'object'
                      OR COALESCE(json_type(nm.value, '$.config.url'), '') != 'text'
                      OR NOT (
                          (nm.value ->> '$.config.url') GLOB 'http://?*'
                          OR (nm.value ->> '$.config.url') GLOB 'https://?*'
                      )
                      OR (nm.value ->> '$.config.url') GLOB 'http:///*'
                      OR (nm.value ->> '$.config.url') GLOB 'https:///*'
                      OR INSTR(nm.value ->> '$.config.url', ' ') > 0
                      OR INSTR(nm.value ->> '$.config.url', CHAR(9)) > 0
                      OR INSTR(nm.value ->> '$.config.url', CHAR(10)) > 0
                      OR INSTR(nm.value ->> '$.config.url', CHAR(13)) > 0
                        THEN 'mcp tool_server ' || (nm.value ->> '$.id') || ' config.url must be a valid http(s) URL without whitespace'
                    WHEN json_type(nm.value, '$.config.auth_env') IS NOT NULL
                     AND (
                         json_type(nm.value, '$.config.auth_env') != 'text'
                         OR (nm.value ->> '$.config.auth_env') = ''
                         OR (nm.value ->> '$.config.auth_env') NOT GLOB '[A-Z_]*'
                         OR (nm.value ->> '$.config.auth_env') GLOB '*[^A-Z0-9_]*'
                     )
                        THEN 'mcp tool_server ' || (nm.value ->> '$.id') || ' config.auth_env must be an uppercase env var name'
                    WHEN json_type(nm.value, '$.config.headers') IS NOT NULL
                     AND (
                         json_type(nm.value, '$.config.headers') != 'object'
                         OR EXISTS (
                             SELECT 1
                             FROM json_each(
                                 CASE WHEN json_type(nm.value, '$.config.headers') = 'object' THEN nm.value -> '$.config.headers' ELSE '{}' END
                             ) AS h
                             WHERE h.key = ''
                                OR h.type != 'text'
                                OR LOWER(h.key) = 'authorization'
                                OR INSTR(h.key, CHAR(10)) > 0
                                OR INSTR(h.key, CHAR(13)) > 0
                                OR INSTR(h.value, CHAR(10)) > 0
                                OR INSTR(h.value, CHAR(13)) > 0
                         )
                     )
                        THEN 'mcp tool_server ' || (nm.value ->> '$.id') || ' config.headers must map non-empty strings (no Authorization or CR/LF) to strings'
                    WHEN json_type(nm.value, '$.config.timeout_s') IS NOT NULL
                     AND (
                         json_type(nm.value, '$.config.timeout_s') NOT IN ('integer', 'real')
                         OR CAST(nm.value ->> '$.config.timeout_s' AS REAL) <= 0.0
                     )
                        THEN 'mcp tool_server ' || (nm.value ->> '$.id') || ' config.timeout_s must be a positive number'
                    WHEN COALESCE(w.contexts ->> ('$._mcp.' || (nm.value ->> '$.id') || '.status'), '') = 'failed'
                        THEN COALESCE(w.contexts ->> ('$._mcp.' || (nm.value ->> '$.id') || '.error'), 'MCP server failed: ' || (nm.value ->> '$.id'))
                END
                FROM json_each(call_needed_mcp.value) AS nm
                WHERE json_type(nm.value, '$.config') != 'object'
                   OR COALESCE(json_type(nm.value, '$.config.url'), '') != 'text'
                   OR NOT ((nm.value ->> '$.config.url') GLOB 'http://?*' OR (nm.value ->> '$.config.url') GLOB 'https://?*')
                   OR (nm.value ->> '$.config.url') GLOB 'http:///*'
                   OR (nm.value ->> '$.config.url') GLOB 'https:///*'
                   OR INSTR(nm.value ->> '$.config.url', ' ') > 0
                   OR INSTR(nm.value ->> '$.config.url', CHAR(9)) > 0
                   OR INSTR(nm.value ->> '$.config.url', CHAR(10)) > 0
                   OR INSTR(nm.value ->> '$.config.url', CHAR(13)) > 0
                   OR (
                       json_type(nm.value, '$.config.auth_env') IS NOT NULL
                       AND (
                           json_type(nm.value, '$.config.auth_env') != 'text'
                           OR (nm.value ->> '$.config.auth_env') = ''
                           OR (nm.value ->> '$.config.auth_env') NOT GLOB '[A-Z_]*'
                           OR (nm.value ->> '$.config.auth_env') GLOB '*[^A-Z0-9_]*'
                       )
                   )
                   OR (
                       json_type(nm.value, '$.config.headers') IS NOT NULL
                       AND (
                           json_type(nm.value, '$.config.headers') != 'object'
                           OR EXISTS (
                               SELECT 1
                               FROM json_each(
                                   CASE WHEN json_type(nm.value, '$.config.headers') = 'object' THEN nm.value -> '$.config.headers' ELSE '{}' END
                               ) AS h
                               WHERE h.key = ''
                                  OR h.type != 'text'
                                  OR LOWER(h.key) = 'authorization'
                                  OR INSTR(h.key, CHAR(10)) > 0
                                  OR INSTR(h.key, CHAR(13)) > 0
                                  OR INSTR(h.value, CHAR(10)) > 0
                                  OR INSTR(h.value, CHAR(13)) > 0
                           )
                       )
                   )
                   OR (
                       json_type(nm.value, '$.config.timeout_s') IS NOT NULL
                       AND (
                           json_type(nm.value, '$.config.timeout_s') NOT IN ('integer', 'real')
                           OR CAST(nm.value ->> '$.config.timeout_s' AS REAL) <= 0.0
                       )
                   )
                   OR COALESCE(w.contexts ->> ('$._mcp.' || (nm.value ->> '$.id') || '.status'), '') = 'failed'
                ORDER BY nm.value ->> '$.id' ASC
                LIMIT 1
            )
        END
    )) AS call_mcp_err
    JOIN json_each(json_array(
        CASE
            WHEN base_call_err.value IS NULL AND call_mcp_err.value IS NULL THEN (
                SELECT json(nm.value)
                FROM json_each(call_needed_mcp.value) AS nm
                WHERE COALESCE(json_type(w.contexts, '$._mcp.' || (nm.value ->> '$.id')), '') = ''
                ORDER BY nm.value ->> '$.id' ASC
                LIMIT 1
            )
        END
    )) AS call_uninit_mcp
    JOIN json_each(json_array(
        CASE
            WHEN base_call_err.value IS NULL AND call_mcp_err.value IS NULL AND call_uninit_mcp.value IS NOT NULL THEN EXISTS (
                SELECT 1
                FROM json_each(call_needed_mcp.value) AS nm
                WHERE (nm.value ->> '$.id') != (call_uninit_mcp.value ->> '$.id')
                  AND COALESCE(json_type(w.contexts, '$._mcp.' || (nm.value ->> '$.id')), '') = ''
            )
            ELSE 0
        END
    )) AS call_more_uninit_mcp
    JOIN json_each(json_array(
        CASE
            WHEN base_call_err.value IS NULL AND call_mcp_err.value IS NULL THEN COALESCE((
                SELECT json_group_array('m_' || (nm.value ->> '$.id') ORDER BY nm.value ->> '$.id' ASC)
                FROM json_each(call_needed_mcp.value) AS nm
                WHERE COALESCE(w.contexts ->> ('$._mcp.' || (nm.value ->> '$.id') || '.status'), '') != 'ready'
            ), '[]')
            ELSE '[]'
        END
    )) AS call_waiting_mcp_ids
    JOIN json_each(json_array(
        CASE
            WHEN base_call_err.value IS NULL AND call_mcp_err.value IS NULL AND call_uninit_mcp.value IS NOT NULL THEN (
                SELECT json_group_object(
                    kv.k,
                    CASE kv.t
                        WHEN 'object'  THEN json(kv.v)
                        WHEN 'array'   THEN json(kv.v)
                        WHEN 'integer' THEN CAST(kv.v AS INTEGER)
                        WHEN 'real'    THEN CAST(kv.v AS REAL)
                        WHEN 'true'    THEN json('true')
                        WHEN 'false'   THEN json('false')
                        WHEN 'null'    THEN NULL
                        ELSE kv.v
                    END
                )
                FROM (
                    SELECT 'url' AS k, 'text' AS t, call_uninit_mcp.value ->> '$.config.url' AS v
                    UNION ALL
                    SELECT 'headers', 'object', (
                        SELECT json_group_object(hk.k, hk.v)
                        FROM (
                            SELECT h.key AS k, h.value AS v
                            FROM json_each(
                                CASE WHEN json_type(call_uninit_mcp.value, '$.config.headers') = 'object'
                                     THEN call_uninit_mcp.value -> '$.config.headers' ELSE '{}' END
                            ) AS h
                            WHERE h.type = 'text'
                            UNION ALL
                            SELECT 'Accept', 'application/json, text/event-stream'
                            WHERE NOT EXISTS (
                                SELECT 1
                                FROM json_each(
                                    CASE WHEN json_type(call_uninit_mcp.value, '$.config.headers') = 'object'
                                         THEN call_uninit_mcp.value -> '$.config.headers' ELSE '{}' END
                                ) AS h
                                WHERE LOWER(h.key) = 'accept'
                            )
                        ) AS hk
                    )
                    UNION ALL
                    SELECT 'body', 'object', json_object(
                        'jsonrpc', '2.0',
                        'id', w.seq + 1,
                        'method', 'initialize',
                        'params', json_object(
                            'protocolVersion', '2025-03-26',
                            'capabilities', json_object(),
                            'clientInfo', json_object('name', 'agent.sql', 'version', '0.0.1')
                        )
                    )
                    UNION ALL
                    SELECT 'auth_env', 'text', call_uninit_mcp.value ->> '$.config.auth_env'
                    WHERE json_type(call_uninit_mcp.value, '$.config.auth_env') = 'text'
                    UNION ALL
                    SELECT 'timeout_s', json_type(call_uninit_mcp.value, '$.config.timeout_s'), call_uninit_mcp.value ->> '$.config.timeout_s'
                    WHERE json_type(call_uninit_mcp.value, '$.config.timeout_s') IN ('integer', 'real')
                      AND CAST(call_uninit_mcp.value ->> '$.config.timeout_s' AS REAL) > 0.0
                ) AS kv
            )
        END
    )) AS call_mcp_init_args
    JOIN json_each(json_array(
        CASE
            WHEN base_call_err.value IS NOT NULL THEN base_call_err.value
            WHEN call_mcp_err.value IS NOT NULL THEN call_mcp_err.value
            WHEN call_uninit_mcp.value IS NOT NULL OR json_array_length(call_waiting_mcp_ids.value) > 0 THEN NULL
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.tool') IS NOT NULL
             AND resolved.value IS NULL
                THEN 'Unknown tool: ' || (a.config ->> '$.tool')
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.tool') IS NOT NULL
             AND (resolved.value ->> '$.ambiguous') = 1
                THEN 'Ambiguous tool (specify config.server): ' || (a.config ->> '$.tool')
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.tool') IS NOT NULL
             AND (resolved.value ->> '$.server_kind') NOT IN ('python', 'sql', 'mcp')
                THEN 'Unsupported tool server kind: ' || (resolved.value ->> '$.server_kind')
            WHEN a.kind = 'call'
             AND json_type(a.config, '$.tool') IS NOT NULL
             AND (resolved.value ->> '$.server_kind') = 'sql'
             AND TRIM(COALESCE(resolved.value ->> '$.body', '')) = ''
                THEN 'SQL tool requires a non-empty SQL body: '
                    || (resolved.value ->> '$.server_id') || '.' || (resolved.value ->> '$.name')
            ELSE NULL
        END
    )) AS call_err
    JOIN json_each(json_array(
        CASE
            WHEN call_err.value IS NULL
             AND a.kind = 'call'
             AND json_type(a.config, '$.arguments') = 'object'
            THEN COALESCE((
                SELECT json_group_object(
                    arg.key,
                    CASE
                        WHEN arg.type = 'object' AND json_type(arg.value, '$."$ref"') IS NOT NULL THEN
                            CASE
                                WHEN json_type(
                                    w.contexts,
                                    '$.' || w.active_task || '.input' || SUBSTR(arg.value ->> '$."$ref"', 2)
                                ) IS NOT NULL THEN
                                    CASE json_type(
                                        w.contexts,
                                        '$.' || w.active_task || '.input' || SUBSTR(arg.value ->> '$."$ref"', 2)
                                    )
                                        WHEN 'object' THEN json(
                                            w.contexts -> ('$.' || w.active_task || '.input' || SUBSTR(arg.value ->> '$."$ref"', 2))
                                        )
                                        WHEN 'array' THEN json(
                                            w.contexts -> ('$.' || w.active_task || '.input' || SUBSTR(arg.value ->> '$."$ref"', 2))
                                        )
                                        WHEN 'true' THEN json('true')
                                        WHEN 'false' THEN json('false')
                                        ELSE w.contexts ->> ('$.' || w.active_task || '.input' || SUBSTR(arg.value ->> '$."$ref"', 2))
                                    END
                                ELSE
                                    CASE json_type(arg.value, '$.default')
                                        WHEN 'object' THEN json(arg.value -> '$.default')
                                        WHEN 'array' THEN json(arg.value -> '$.default')
                                        WHEN 'true' THEN json('true')
                                        WHEN 'false' THEN json('false')
                                        ELSE arg.value ->> '$.default'
                                    END
                            END
                        ELSE
                            CASE arg.type
                                WHEN 'object' THEN json(arg.value)
                                WHEN 'array' THEN json(arg.value)
                                WHEN 'true' THEN json('true')
                                WHEN 'false' THEN json('false')
                                ELSE arg.value
                            END
                    END
                )
                FROM json_each(a.config -> '$.arguments') AS arg
            ), '{}')
        END
    )) AS resolved_args
    JOIN json_each(json_array(
        CASE
            WHEN call_err.value IS NULL
             AND call_uninit_mcp.value IS NULL
             AND json_array_length(call_waiting_mcp_ids.value) = 0
             AND resolved.value IS NOT NULL THEN
                CASE
                    WHEN json_type(a.config, '$.arguments') = 'object'
                        THEN resolved_args.value
                    ELSE json(w.contexts -> ('$.' || w.active_task || '.input'))
                END
        END
    )) AS call_args
    JOIN json_each(json_array(
        CASE
            WHEN call_args.value IS NOT NULL AND json_type(call_args.value) != 'object'
                THEN 'Tool arguments must be a JSON object'
            WHEN call_args.value IS NOT NULL
             AND json_type(resolved.value, '$.input_schema') = 'object' THEN (
                WITH RECURSIVE chk(path, val, vtype, sch, depth) AS (
                    SELECT '', call_args.value, json_type(call_args.value), resolved.value -> '$.input_schema', 0
                    UNION ALL
                    SELECT
                        chk.path || '[' || e.key || ']',
                        CASE e.type
                            WHEN 'object' THEN json(e.value)
                            WHEN 'array'  THEN json(e.value)
                            WHEN 'true'   THEN 'true'
                            WHEN 'false'  THEN 'false'
                            WHEN 'null'   THEN 'null'
                            ELSE json_quote(e.value)
                        END,
                        e.type,
                        json(chk.sch -> '$.items'),
                        chk.depth + 1
                    FROM chk
                    JOIN json_each(chk.val) AS e
                    WHERE chk.vtype = 'array'
                      AND json_type(chk.sch, '$.items') = 'object'
                      AND chk.depth < 16
                    UNION ALL
                    SELECT
                        CASE WHEN chk.path = '' THEN e.key ELSE chk.path || '.' || e.key END,
                        CASE e.type
                            WHEN 'object' THEN json(e.value)
                            WHEN 'array'  THEN json(e.value)
                            WHEN 'true'   THEN 'true'
                            WHEN 'false'  THEN 'false'
                            WHEN 'null'   THEN 'null'
                            ELSE json_quote(e.value)
                        END,
                        e.type,
                        COALESCE(
                            (
                                SELECT json(p.value)
                                FROM json_each(
                                    CASE
                                        WHEN json_type(chk.sch, '$.properties') = 'object'
                                            THEN chk.sch -> '$.properties'
                                        ELSE '{}'
                                    END
                                ) AS p
                                WHERE p.key = e.key AND p.type = 'object'
                            ),
                            CASE
                                WHEN json_type(chk.sch, '$.additionalProperties') = 'object'
                                    THEN json(chk.sch -> '$.additionalProperties')
                            END
                        ),
                        chk.depth + 1
                    FROM chk
                    JOIN json_each(chk.val) AS e
                    WHERE chk.vtype = 'object'
                      AND chk.depth < 16
                      AND (
                          EXISTS (
                              SELECT 1
                              FROM json_each(
                                  CASE
                                      WHEN json_type(chk.sch, '$.properties') = 'object'
                                          THEN chk.sch -> '$.properties'
                                      ELSE '{}'
                                  END
                              ) AS p
                              WHERE p.key = e.key AND p.type = 'object'
                          )
                          OR (
                              NOT EXISTS (
                                  SELECT 1
                                  FROM json_each(
                                      CASE
                                          WHEN json_type(chk.sch, '$.properties') = 'object'
                                              THEN chk.sch -> '$.properties'
                                          ELSE '{}'
                                      END
                                  ) AS p
                                  WHERE p.key = e.key
                              )
                              AND json_type(chk.sch, '$.additionalProperties') = 'object'
                          )
                      )
                )
                SELECT err
                FROM (
                    SELECT
                        chk.depth,
                        chk.path,
                        CASE
                            WHEN json_type(chk.sch, '$.type') = 'text'
                             AND (chk.sch ->> '$.type') IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                             AND NOT (
                                 ((chk.sch ->> '$.type') = 'string'  AND chk.vtype = 'text')
                                 OR ((chk.sch ->> '$.type') = 'integer' AND chk.vtype = 'integer')
                                 OR ((chk.sch ->> '$.type') = 'number'  AND chk.vtype IN ('integer', 'real'))
                                 OR ((chk.sch ->> '$.type') = 'boolean' AND chk.vtype IN ('true', 'false'))
                                 OR ((chk.sch ->> '$.type') = 'null'    AND chk.vtype = 'null')
                                 OR ((chk.sch ->> '$.type') = 'array'   AND chk.vtype = 'array')
                                 OR ((chk.sch ->> '$.type') = 'object'  AND chk.vtype = 'object')
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' must be ' || (chk.sch ->> '$.type')
                            WHEN json_type(chk.sch, '$.type') = 'array'
                             AND EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.type') AS t
                                 WHERE t.type = 'text'
                                   AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                             )
                             AND NOT EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.type') AS t
                                 WHERE t.type = 'text'
                                   AND (
                                       (t.value = 'string'  AND chk.vtype = 'text')
                                       OR (t.value = 'integer' AND chk.vtype = 'integer')
                                       OR (t.value = 'number'  AND chk.vtype IN ('integer', 'real'))
                                       OR (t.value = 'boolean' AND chk.vtype IN ('true', 'false'))
                                       OR (t.value = 'null'    AND chk.vtype = 'null')
                                       OR (t.value = 'array'   AND chk.vtype = 'array')
                                       OR (t.value = 'object'  AND chk.vtype = 'object')
                                   )
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' must be one of ' || (chk.sch -> '$.type')
                            WHEN json_type(chk.sch, '$.enum') = 'array'
                             AND NOT EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.enum') AS m
                                 WHERE CASE
                                     WHEN chk.vtype IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                         THEN (chk.val ->> '$') = m.value
                                     WHEN chk.vtype != m.type THEN 0
                                     WHEN m.type IN ('null', 'true', 'false') THEN 1
                                     WHEN m.type = 'text' THEN (chk.val ->> '$') = m.value
                                     ELSE json(chk.val) = json(m.value)
                                 END
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' must be one of ' || (chk.sch -> '$.enum')
                            WHEN json_type(chk.sch, '$.anyOf') = 'array'
                             AND EXISTS (SELECT 1 FROM json_each(chk.sch -> '$.anyOf') AS b WHERE b.type = 'object')
                             AND NOT EXISTS (
                                 SELECT 1
                                 FROM json_each(chk.sch -> '$.anyOf') AS b
                                 WHERE b.type = 'object'
                                   AND (
                                       COALESCE(json_type(b.value, '$.type'), '') != 'text'
                                       OR (b.value ->> '$.type') NOT IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                       OR ((b.value ->> '$.type') = 'string'  AND chk.vtype = 'text')
                                       OR ((b.value ->> '$.type') = 'integer' AND chk.vtype = 'integer')
                                       OR ((b.value ->> '$.type') = 'number'  AND chk.vtype IN ('integer', 'real'))
                                       OR ((b.value ->> '$.type') = 'boolean' AND chk.vtype IN ('true', 'false'))
                                       OR ((b.value ->> '$.type') = 'null'    AND chk.vtype = 'null')
                                       OR ((b.value ->> '$.type') = 'array'   AND chk.vtype = 'array')
                                       OR ((b.value ->> '$.type') = 'object'  AND chk.vtype = 'object')
                                   )
                                   AND (
                                       COALESCE(json_type(b.value, '$.type'), '') != 'array'
                                       OR NOT EXISTS (
                                           SELECT 1 FROM json_each(b.value -> '$.type') AS t
                                           WHERE t.type = 'text'
                                             AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                       )
                                       OR EXISTS (
                                           SELECT 1 FROM json_each(b.value -> '$.type') AS t
                                           WHERE t.type = 'text'
                                             AND (
                                                 (t.value = 'string'  AND chk.vtype = 'text')
                                                 OR (t.value = 'integer' AND chk.vtype = 'integer')
                                                 OR (t.value = 'number'  AND chk.vtype IN ('integer', 'real'))
                                                 OR (t.value = 'boolean' AND chk.vtype IN ('true', 'false'))
                                                 OR (t.value = 'null'    AND chk.vtype = 'null')
                                                 OR (t.value = 'array'   AND chk.vtype = 'array')
                                                 OR (t.value = 'object'  AND chk.vtype = 'object')
                                             )
                                       )
                                   )
                                   AND (
                                       COALESCE(json_type(b.value, '$.enum'), '') != 'array'
                                       OR EXISTS (
                                           SELECT 1 FROM json_each(b.value -> '$.enum') AS m
                                           WHERE CASE
                                               WHEN chk.vtype IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                                   THEN (chk.val ->> '$') = m.value
                                               WHEN chk.vtype != m.type THEN 0
                                               WHEN m.type IN ('null', 'true', 'false') THEN 1
                                               WHEN m.type = 'text' THEN (chk.val ->> '$') = m.value
                                               ELSE json(chk.val) = json(m.value)
                                           END
                                       )
                                   )
                                   AND (
                                       chk.vtype != 'array'
                                       OR COALESCE(json_type(b.value, '$.items'), '') != 'object'
                                       OR NOT EXISTS (
                                           SELECT 1 FROM json_each(chk.val) AS item
                                           WHERE (
                                               COALESCE(json_type(b.value, '$.items.type'), '') = 'text'
                                               AND (b.value ->> '$.items.type') IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                               AND NOT (
                                                   ((b.value ->> '$.items.type') = 'string'  AND item.type = 'text')
                                                   OR ((b.value ->> '$.items.type') = 'integer' AND item.type = 'integer')
                                                   OR ((b.value ->> '$.items.type') = 'number'  AND item.type IN ('integer', 'real'))
                                                   OR ((b.value ->> '$.items.type') = 'boolean' AND item.type IN ('true', 'false'))
                                                   OR ((b.value ->> '$.items.type') = 'null'    AND item.type = 'null')
                                                   OR ((b.value ->> '$.items.type') = 'array'   AND item.type = 'array')
                                                   OR ((b.value ->> '$.items.type') = 'object'  AND item.type = 'object')
                                               )
                                           )
                                           OR (
                                               COALESCE(json_type(b.value, '$.items.type'), '') = 'array'
                                               AND EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.items.type') AS t
                                                   WHERE t.type = 'text'
                                                     AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                               )
                                               AND NOT EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.items.type') AS t
                                                   WHERE t.type = 'text'
                                                     AND (
                                                         (t.value = 'string'  AND item.type = 'text')
                                                         OR (t.value = 'integer' AND item.type = 'integer')
                                                         OR (t.value = 'number'  AND item.type IN ('integer', 'real'))
                                                         OR (t.value = 'boolean' AND item.type IN ('true', 'false'))
                                                         OR (t.value = 'null'    AND item.type = 'null')
                                                         OR (t.value = 'array'   AND item.type = 'array')
                                                         OR (t.value = 'object'  AND item.type = 'object')
                                                     )
                                               )
                                           )
                                           OR (
                                               COALESCE(json_type(b.value, '$.items.enum'), '') = 'array'
                                               AND NOT EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.items.enum') AS m
                                                   WHERE CASE
                                                       WHEN item.type IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                                           THEN item.value = m.value
                                                       WHEN item.type != m.type THEN 0
                                                       WHEN m.type IN ('null', 'true', 'false') THEN 1
                                                       WHEN m.type = 'text' THEN item.value = m.value
                                                       ELSE json(item.value) = json(m.value)
                                                   END
                                               )
                                           )
                                       )
                                   )
                                   AND (
                                       chk.vtype != 'object'
                                       OR (
                                           (
                                               COALESCE(json_type(b.value, '$.required'), '') != 'array'
                                               OR NOT EXISTS (
                                                   SELECT 1 FROM json_each(b.value -> '$.required') AS req
                                                   WHERE req.type = 'text'
                                                     AND NOT EXISTS (SELECT 1 FROM json_each(chk.val) AS k WHERE k.key = req.value)
                                               )
                                           )
                                           AND (
                                               COALESCE(json_type(b.value, '$.additionalProperties'), '') != 'false'
                                               OR NOT EXISTS (
                                                   SELECT 1 FROM json_each(chk.val) AS k
                                                   WHERE NOT EXISTS (
                                                       SELECT 1
                                                       FROM json_each(CASE WHEN json_type(b.value, '$.properties') = 'object' THEN b.value -> '$.properties' ELSE '{}' END) AS p
                                                       WHERE p.key = k.key
                                                   )
                                               )
                                           )
                                           AND (
                                               COALESCE(json_type(b.value, '$.additionalProperties'), '') != 'object'
                                               OR NOT EXISTS (
                                                   SELECT 1 FROM json_each(chk.val) AS k
                                                   WHERE NOT EXISTS (
                                                       SELECT 1
                                                       FROM json_each(CASE WHEN json_type(b.value, '$.properties') = 'object' THEN b.value -> '$.properties' ELSE '{}' END) AS p
                                                       WHERE p.key = k.key
                                                   )
                                                   AND (
                                                       (
                                                           COALESCE(json_type(b.value, '$.additionalProperties.type'), '') = 'text'
                                                           AND (b.value ->> '$.additionalProperties.type') IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                                           AND NOT (
                                                               ((b.value ->> '$.additionalProperties.type') = 'string'  AND k.type = 'text')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'integer' AND k.type = 'integer')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'number'  AND k.type IN ('integer', 'real'))
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'boolean' AND k.type IN ('true', 'false'))
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'null'    AND k.type = 'null')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'array'   AND k.type = 'array')
                                                               OR ((b.value ->> '$.additionalProperties.type') = 'object'  AND k.type = 'object')
                                                           )
                                                       )
                                                       OR (
                                                           COALESCE(json_type(b.value, '$.additionalProperties.type'), '') = 'array'
                                                           AND EXISTS (
                                                               SELECT 1 FROM json_each(b.value -> '$.additionalProperties.type') AS t
                                                               WHERE t.type = 'text'
                                                                 AND t.value IN ('string', 'integer', 'number', 'boolean', 'null', 'array', 'object')
                                                           )
                                                           AND NOT EXISTS (
                                                               SELECT 1 FROM json_each(b.value -> '$.additionalProperties.type') AS t
                                                               WHERE t.type = 'text'
                                                                 AND (
                                                                     (t.value = 'string'  AND k.type = 'text')
                                                                     OR (t.value = 'integer' AND k.type = 'integer')
                                                                     OR (t.value = 'number'  AND k.type IN ('integer', 'real'))
                                                                     OR (t.value = 'boolean' AND k.type IN ('true', 'false'))
                                                                     OR (t.value = 'null'    AND k.type = 'null')
                                                                     OR (t.value = 'array'   AND k.type = 'array')
                                                                     OR (t.value = 'object'  AND k.type = 'object')
                                                                 )
                                                           )
                                                       )
                                                       OR (
                                                           COALESCE(json_type(b.value, '$.additionalProperties.enum'), '') = 'array'
                                                           AND NOT EXISTS (
                                                               SELECT 1 FROM json_each(b.value -> '$.additionalProperties.enum') AS m
                                                               WHERE CASE
                                                                   WHEN k.type IN ('integer', 'real') AND m.type IN ('integer', 'real')
                                                                       THEN k.value = m.value
                                                                   WHEN k.type != m.type THEN 0
                                                                   WHEN m.type IN ('null', 'true', 'false') THEN 1
                                                                   WHEN m.type = 'text' THEN k.value = m.value
                                                                   ELSE json(k.value) = json(m.value)
                                                               END
                                                           )
                                                       )
                                                   )
                                               )
                                           )
                                       )
                                   )
                             )
                                THEN COALESCE(NULLIF(chk.path, ''), 'arguments') || ' does not match expected schema'
                            WHEN chk.vtype = 'object'
                             AND json_type(chk.sch, '$.required') = 'array'
                             AND EXISTS (
                                 SELECT 1 FROM json_each(chk.sch -> '$.required') AS req
                                 WHERE req.type = 'text'
                                   AND NOT EXISTS (SELECT 1 FROM json_each(chk.val) AS k WHERE k.key = req.value)
                             )
                                THEN 'Missing required argument ' || quote((
                                    SELECT req.value FROM json_each(chk.sch -> '$.required') AS req
                                    WHERE req.type = 'text'
                                      AND NOT EXISTS (SELECT 1 FROM json_each(chk.val) AS k WHERE k.key = req.value)
                                    ORDER BY req.key ASC
                                    LIMIT 1
                                )) || CASE WHEN chk.path != '' THEN ' in ' || chk.path ELSE '' END
                            WHEN chk.vtype = 'object'
                             AND json_type(chk.sch, '$.additionalProperties') = 'false'
                             AND EXISTS (
                                 SELECT 1 FROM json_each(chk.val) AS k
                                 WHERE NOT EXISTS (
                                     SELECT 1
                                     FROM json_each(
                                         CASE
                                             WHEN json_type(chk.sch, '$.properties') = 'object'
                                                 THEN chk.sch -> '$.properties'
                                             ELSE '{}'
                                         END
                                     ) AS p
                                     WHERE p.key = k.key
                                 )
                             )
                                THEN 'Unexpected argument ' || quote((
                                    SELECT k.key FROM json_each(chk.val) AS k
                                    WHERE NOT EXISTS (
                                        SELECT 1
                                        FROM json_each(
                                            CASE
                                                WHEN json_type(chk.sch, '$.properties') = 'object'
                                                    THEN chk.sch -> '$.properties'
                                                ELSE '{}'
                                            END
                                        ) AS p
                                        WHERE p.key = k.key
                                    )
                                    ORDER BY k.key ASC
                                    LIMIT 1
                                )) || CASE WHEN chk.path != '' THEN ' in ' || chk.path ELSE '' END
                        END AS err
                    FROM chk
                )
                WHERE err IS NOT NULL
                ORDER BY depth ASC, path ASC
                LIMIT 1
            )
        END
    )) AS schema_err
    JOIN json_each(json_array(COALESCE(call_err.value, schema_err.value))) AS final_err
    JOIN json_each(json_array(
        CASE
            WHEN final_err.value IS NOT NULL THEN NULL
            WHEN a.kind = 'human' AND a.instruction != '' THEN a.instruction
            WHEN a.kind = 'human' AND json_type(a.config, '$.prompt') = 'text'
                THEN a.config ->> '$.prompt'
            WHEN a.kind = 'call'
             AND (a.config ->> '$.op') = 'io.emit'
             AND COALESCE(json_type(a.config, '$.arguments'), '') != 'object'
             AND a.instruction != ''
                THEN a.instruction
        END
    )) AS raw_tpl
    JOIN json_each(json_array(
        CASE
            WHEN raw_tpl.value IS NULL OR INSTR(raw_tpl.value, '{') = 0 THEN raw_tpl.value
            ELSE (
                WITH RECURSIVE scan(rest, out) AS (
                    SELECT raw_tpl.value, ''
                    UNION ALL
                    SELECT
                        CASE
                            WHEN op.value = 0 OR cl.value = 0 THEN ''
                            WHEN esc.value = 1 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 2)
                            WHEN esc.value = 0 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 1)
                            ELSE tl.value
                        END,
                        scan.out || CASE
                            WHEN op.value = 0 OR cl.value = 0 THEN scan.rest
                            WHEN esc.value = 1 AND ok.value = 1
                                THEN SUBSTR(scan.rest, 1, op.value - 1) || '{' || cand.value || '}'
                            WHEN esc.value = 0 AND ok.value = 1
                                THEN SUBSTR(scan.rest, 1, op.value - 1) || CASE
                                    WHEN json_type(w.contexts, '$.' || w.active_task || '.input') = 'object'
                                     AND json_type(w.contexts, '$.' || w.active_task || '.input.' || cand.value) IS NOT NULL THEN
                                        CASE json_type(w.contexts, '$.' || w.active_task || '.input.' || cand.value)
                                            WHEN 'text' THEN w.contexts ->> ('$.' || w.active_task || '.input.' || cand.value)
                                            ELSE w.contexts -> ('$.' || w.active_task || '.input.' || cand.value)
                                        END
                                    ELSE '{' || cand.value || '}'
                                END
                            ELSE SUBSTR(scan.rest, 1, op.value)
                        END
                    FROM scan
                    JOIN json_each(json_array(INSTR(scan.rest, '{'))) AS op
                    JOIN json_each(json_array(CASE WHEN op.value > 0 THEN SUBSTR(scan.rest, op.value + 1) ELSE '' END)) AS tl
                    JOIN json_each(json_array(CASE WHEN op.value > 0 THEN INSTR(tl.value, '}') ELSE 0 END)) AS cl
                    JOIN json_each(json_array(CASE
                        WHEN op.value > 0 AND cl.value > 0
                         AND SUBSTR(scan.rest, op.value, 2) = '{{'
                         AND SUBSTR(tl.value, cl.value, 2) = '}}'
                            THEN 1
                        ELSE 0
                    END)) AS esc
                    JOIN json_each(json_array(CASE
                        WHEN op.value = 0 OR cl.value = 0 THEN ''
                        WHEN esc.value = 1 THEN SUBSTR(tl.value, 2, cl.value - 2)
                        ELSE SUBSTR(tl.value, 1, cl.value - 1)
                    END)) AS cand
                    JOIN json_each(json_array(CASE
                        -- Separate WHEN short-circuits quotes/backslashes before json_each split.
                        WHEN op.value = 0 OR cl.value = 0
                          OR cand.value = ''
                          OR cand.value GLOB '*[^]a-zA-Z0-9_.[-]*'
                            THEN 0
                        WHEN EXISTS (
                            SELECT 1
                            FROM json_each('["' || REPLACE(cand.value, '.', '","') || '"]') AS seg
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
                            THEN 0
                        ELSE 1
                    END)) AS ok
                    WHERE scan.rest != ''
                )
                SELECT out FROM scan WHERE rest = ''
            )
        END
    )) AS rendered_tpl
    JOIN json_each(json_array(
        CASE
            WHEN final_err.value IS NOT NULL THEN NULL
            WHEN a.kind = 'human' THEN json_object(
                'prompt', CASE
                    WHEN rendered_tpl.value IS NOT NULL
                        THEN rendered_tpl.value
                    WHEN json_type(w.contexts, '$.' || w.active_task || '.input.prompt') = 'text'
                        THEN w.contexts ->> ('$.' || w.active_task || '.input.prompt')
                    ELSE ''
                END
            )
            WHEN (a.config ->> '$.op') = 'io.emit' THEN CASE
                WHEN json_type(a.config, '$.arguments') = 'object'
                    THEN json(resolved_args.value)
                WHEN rendered_tpl.value IS NOT NULL
                    THEN json_object('text', rendered_tpl.value)
                ELSE json(w.contexts -> ('$.' || w.active_task || '.input'))
            END
            WHEN (resolved.value ->> '$.server_kind') = 'sql' THEN json_object(
                'server', resolved.value ->> '$.server_id',
                'name', resolved.value ->> '$.name',
                'sql', resolved.value ->> '$.body',
                'config', json(resolved.value -> '$.server_config'),
                'arguments', json(call_args.value)
            )
            WHEN (resolved.value ->> '$.server_kind') = 'mcp' THEN (
                SELECT json_group_object(
                    kv.k,
                    CASE kv.t
                        WHEN 'object'  THEN json(kv.v)
                        WHEN 'array'   THEN json(kv.v)
                        WHEN 'integer' THEN CAST(kv.v AS INTEGER)
                        WHEN 'real'    THEN CAST(kv.v AS REAL)
                        WHEN 'true'    THEN json('true')
                        WHEN 'false'   THEN json('false')
                        WHEN 'null'    THEN NULL
                        ELSE kv.v
                    END
                )
                FROM (
                    SELECT 'url' AS k, 'text' AS t, resolved.value ->> '$.server_config.url' AS v
                    UNION ALL
                    SELECT 'headers', 'object', (
                        SELECT json_group_object(hk.k, hk.v)
                        FROM (
                            SELECT h.key AS k, h.value AS v
                            FROM json_each(
                                CASE WHEN json_type(resolved.value, '$.server_config.headers') = 'object'
                                     THEN resolved.value -> '$.server_config.headers' ELSE '{}' END
                            ) AS h
                            WHERE h.type = 'text'
                              AND NOT (
                                  json_type(resolved.value, '$.session_id') = 'text'
                                  AND LOWER(h.key) = 'mcp-session-id'
                              )
                            UNION ALL
                            SELECT 'Accept', 'application/json, text/event-stream'
                            WHERE NOT EXISTS (
                                SELECT 1
                                FROM json_each(
                                    CASE WHEN json_type(resolved.value, '$.server_config.headers') = 'object'
                                         THEN resolved.value -> '$.server_config.headers' ELSE '{}' END
                                ) AS h
                                WHERE LOWER(h.key) = 'accept'
                            )
                            UNION ALL
                            SELECT 'Mcp-Session-Id', resolved.value ->> '$.session_id'
                            WHERE json_type(resolved.value, '$.session_id') = 'text'
                        ) AS hk
                    )
                    UNION ALL
                    SELECT 'body', 'object', json_object(
                        'jsonrpc', '2.0',
                        'id', w.seq + 1,
                        'method', 'tools/call',
                        'params', json_object(
                            'name', resolved.value ->> '$.name',
                            'arguments', json(call_args.value)
                        )
                    )
                    UNION ALL
                    SELECT 'auth_env', 'text', resolved.value ->> '$.server_config.auth_env'
                    WHERE json_type(resolved.value, '$.server_config.auth_env') = 'text'
                    UNION ALL
                    SELECT
                        'timeout_s',
                        CASE
                            WHEN json_type(a.config, '$.timeout_s') IN ('integer', 'real')
                                THEN json_type(a.config, '$.timeout_s')
                            ELSE json_type(resolved.value, '$.server_config.timeout_s')
                        END,
                        CASE
                            WHEN json_type(a.config, '$.timeout_s') IN ('integer', 'real')
                                THEN a.config ->> '$.timeout_s'
                            ELSE resolved.value ->> '$.server_config.timeout_s'
                        END
                    WHERE json_type(a.config, '$.timeout_s') IN ('integer', 'real')
                       OR (
                           json_type(resolved.value, '$.server_config.timeout_s') IN ('integer', 'real')
                           AND CAST(resolved.value ->> '$.server_config.timeout_s' AS REAL) > 0.0
                       )
                ) AS kv
            )
            ELSE json_object(
                'server', resolved.value ->> '$.server_id',
                'name', resolved.value ->> '$.name',
                'arguments', json(call_args.value)
            )
        END
    )) AS eff_args
    JOIN json_each(json_array(
        CASE
            WHEN final_err.value IS NOT NULL THEN NULL
            WHEN json_type(a.config, '$.timeout_s') IN ('integer', 'real') THEN json_object(
                'id', 'e' || (w.seq + 1),
                'op', CASE
                    WHEN a.kind = 'human' THEN 'human.ask'
                    WHEN (a.config ->> '$.op') = 'io.emit' THEN 'io.emit'
                    WHEN (resolved.value ->> '$.server_kind') = 'sql' THEN 'sql.query'
                    WHEN (resolved.value ->> '$.server_kind') = 'mcp' THEN 'http.post'
                    ELSE 'py.call'
                END,
                'timeout_s', json(a.config -> '$.timeout_s'),
                'args', json(eff_args.value)
            )
            WHEN (resolved.value ->> '$.server_kind') IN ('sql', 'mcp')
             AND json_type(resolved.value, '$.server_config.timeout_s') IN ('integer', 'real')
             AND CAST(resolved.value ->> '$.server_config.timeout_s' AS REAL) > 0.0 THEN json_object(
                'id', 'e' || (w.seq + 1),
                'op', CASE
                    WHEN (resolved.value ->> '$.server_kind') = 'mcp' THEN 'http.post'
                    ELSE 'sql.query'
                END,
                'timeout_s', json(resolved.value -> '$.server_config.timeout_s'),
                'args', json(eff_args.value)
            )
            ELSE json_object(
                'id', 'e' || (w.seq + 1),
                'op', CASE
                    WHEN a.kind = 'human' THEN 'human.ask'
                    WHEN (a.config ->> '$.op') = 'io.emit' THEN 'io.emit'
                    WHEN (resolved.value ->> '$.server_kind') = 'sql' THEN 'sql.query'
                    WHEN (resolved.value ->> '$.server_kind') = 'mcp' THEN 'http.post'
                    ELSE 'py.call'
                END,
                'args', json(eff_args.value)
            )
        END
    )) AS eff_spec
    WHERE w.status = 'running'
      AND w.phase = 'call_step'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'ready'

    UNION ALL

    -- REDUCE (call_step, waiting): consume call/human/io.emit or MCP tools/call completion with strict JSON types.
    SELECT
        w.tick + 1,
        w.seq,
        'running',
        'sched',
        NULL,
        CASE
            WHEN COALESCE(w.tasks ->> ('$.' || w.active_task || '.mode'), '') = 'mcp_call' THEN
                CASE
                    WHEN mcp_call_err.value IS NOT NULL THEN
                        json_remove(
                            json_set(
                                w.tasks,
                                '$.' || w.active_task || '.status', 'failed',
                                '$.' || w.active_task || '.waiting_on', json('[]'),
                                '$.' || w.active_task || '.result', json_object('error', mcp_call_err.value)
                            ),
                            '$.' || w.active_task || '.mode'
                        )
                    ELSE
                        json_remove(
                            json_set(
                                w.tasks,
                                '$.' || w.active_task || '.status', 'done',
                                '$.' || w.active_task || '.waiting_on', json('[]'),
                                '$.' || w.active_task || '.result',
                                CASE
                                    WHEN json_type(mcp_rpc.value, '$.result.structuredContent') IS NOT NULL
                                     AND json_type(mcp_rpc.value, '$.result.structuredContent') != 'null' THEN
                                        CASE json_type(mcp_rpc.value, '$.result.structuredContent')
                                            WHEN 'object' THEN json(mcp_rpc.value -> '$.result.structuredContent')
                                            WHEN 'array'  THEN json(mcp_rpc.value -> '$.result.structuredContent')
                                            WHEN 'true'   THEN json('true')
                                            WHEN 'false'  THEN json('false')
                                            ELSE mcp_rpc.value ->> '$.result.structuredContent'
                                        END
                                    WHEN mcp_text.value IS NOT NULL THEN mcp_text.value
                                    WHEN json_type(mcp_rpc.value, '$.result.content') = 'array'
                                        THEN json(mcp_rpc.value -> '$.result.content')
                                    ELSE json(mcp_rpc.value -> '$.result')
                                END
                            ),
                            '$.' || w.active_task || '.mode'
                        )
                END
            WHEN json_type(w.completions, '$.' || eff.value || '.ok') != 'true' THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object(
                        'error', COALESCE(w.completions ->> ('$.' || eff.value || '.error'), 'unknown error')
                    )
                )
            ELSE
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'done',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result',
                    CASE json_type(w.completions, '$.' || eff.value || '.value')
                        WHEN 'object' THEN json(w.completions -> ('$.' || eff.value || '.value'))
                        WHEN 'array'  THEN json(w.completions -> ('$.' || eff.value || '.value'))
                        WHEN 'true'   THEN json('true')
                        WHEN 'false'  THEN json('false')
                        ELSE w.completions ->> ('$.' || eff.value || '.value')
                    END
                )
        END,
        w.contexts,
        w.pending,
        json_remove(w.completions, '$.' || eff.value),
        w.usage
    FROM world AS w
    JOIN json_each(json_array(w.tasks ->> ('$.' || w.active_task || '.waiting_on[0]'))) AS eff
    JOIN json_each(json_array(
        CASE
            WHEN COALESCE(w.tasks ->> ('$.' || w.active_task || '.mode'), '') = 'mcp_call'
             AND json_type(w.completions, '$.' || eff.value || '.ok') = 'true'
            THEN COALESCE(
                CASE
                    WHEN json_type(w.completions, '$.' || eff.value || '.value.events') = 'array'
                    THEN (
                        SELECT json(ev.value)
                        FROM json_each(w.completions -> ('$.' || eff.value || '.value.events')) AS ev
                        WHERE ev.type = 'object'
                          AND (
                              json_type(ev.value, '$.result') IS NOT NULL
                              OR json_type(ev.value, '$.error') IS NOT NULL
                          )
                        ORDER BY CAST(ev.key AS INTEGER) DESC
                        LIMIT 1
                    )
                END,
                w.completions -> ('$.' || eff.value || '.value.body')
            )
        END
    )) AS mcp_rpc
    JOIN json_each(json_array(
        CASE
            WHEN COALESCE(json_type(mcp_rpc.value, '$.result.content'), '') = 'array'
             AND json_array_length(mcp_rpc.value -> '$.result.content') > 0
             AND NOT EXISTS (
                 SELECT 1
                 FROM json_each(mcp_rpc.value -> '$.result.content') AS cb
                 WHERE cb.type != 'object'
                    OR COALESCE(json_type(cb.value, '$.type'), '') != 'text'
                    OR (cb.value ->> '$.type') != 'text'
                    OR COALESCE(json_type(cb.value, '$.text'), '') != 'text'
             )
            THEN (
                SELECT group_concat(cb.value ->> '$.text', CHAR(10) ORDER BY CAST(cb.key AS INTEGER) ASC)
                FROM json_each(mcp_rpc.value -> '$.result.content') AS cb
            )
        END
    )) AS mcp_text
    JOIN json_each(json_array(
        CASE
            WHEN COALESCE(w.tasks ->> ('$.' || w.active_task || '.mode'), '') != 'mcp_call' THEN NULL
            WHEN COALESCE(json_type(w.completions, '$.' || eff.value || '.ok'), '') != 'true'
                THEN COALESCE(w.completions ->> ('$.' || eff.value || '.error'), 'unknown error')
            WHEN COALESCE(json_type(mcp_rpc.value), '') != 'object'
                THEN 'Invalid JSON-RPC response from MCP server'
            WHEN json_type(mcp_rpc.value, '$.error') IS NOT NULL
             AND json_type(mcp_rpc.value, '$.error') != 'null'
                THEN 'MCP error: ' || CASE
                    WHEN json_type(mcp_rpc.value, '$.error') = 'object'
                     AND json_type(mcp_rpc.value, '$.error.message') = 'text'
                        THEN mcp_rpc.value ->> '$.error.message'
                    WHEN json_type(mcp_rpc.value, '$.error') = 'text'
                        THEN mcp_rpc.value ->> '$.error'
                    ELSE '' || (mcp_rpc.value -> '$.error')
                END
            WHEN COALESCE(json_type(mcp_rpc.value, '$.result'), '') != 'object'
                THEN 'MCP tools/call result must be a JSON object'
            WHEN COALESCE(json_type(mcp_rpc.value, '$.result.isError'), '') = 'true'
                THEN COALESCE(
                    mcp_text.value,
                    CASE
                        WHEN json_type(mcp_rpc.value, '$.result.content') IS NOT NULL
                            THEN '' || (mcp_rpc.value -> '$.result.content')
                        ELSE '' || (mcp_rpc.value -> '$.result')
                    END
                )
        END
    )) AS mcp_call_err
    WHERE w.status = 'running'
      AND w.phase = 'call_step'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'waiting'

    UNION ALL

    -- REDUCE (step, ready): validate sequential/router/loop children and spawn next child.
    -- `step_err` runs before `next_edge` so invalid condition paths never reach json_type().
    SELECT
        w.tick + 1,
        CASE WHEN step_err.value IS NULL AND c.id IS NOT NULL THEN w.seq + 1 ELSE w.seq END,
        'running',
        'sched',
        NULL,
        CASE
            WHEN step_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', step_err.value)
                )
            WHEN c.id IS NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'done',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json(w.contexts -> ('$.' || w.active_task || '.scope'))
                )
            ELSE
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'waiting',
                    '$.' || w.active_task || '.waiting_on', json_array('t' || (w.seq + 1)),
                    '$.t' || (w.seq + 1),
                    CASE
                        WHEN c.kind = 'loop' THEN json_object(
                            'seq', w.seq + 1,
                            'agent', c.id,
                            'parent', w.active_task,
                            'status', 'ready',
                            'waiting_on', json('[]'),
                            'pc', 0,
                            'iter', 1,
                            'result', NULL
                        )
                        WHEN c.kind IN ('sequential', 'parallel', 'map') THEN json_object(
                            'seq', w.seq + 1,
                            'agent', c.id,
                            'parent', w.active_task,
                            'status', 'ready',
                            'waiting_on', json('[]'),
                            'pc', 0,
                            'result', NULL
                        )
                        ELSE json_object(
                            'seq', w.seq + 1,
                            'agent', c.id,
                            'parent', w.active_task,
                            'status', 'ready',
                            'waiting_on', json('[]'),
                            'result', NULL
                        )
                    END
                )
        END,
        CASE
            WHEN step_err.value IS NOT NULL OR c.id IS NULL THEN w.contexts
            ELSE
                jsonb_set(
                    w.contexts,
                    '$.t' || (w.seq + 1),
                    CASE
                        WHEN c.kind = 'llm' THEN jsonb_object(
                            'input', jsonb(w.contexts -> ('$.' || w.active_task || '.scope')),
                            'messages', CASE
                                WHEN child_instr.value != ''
                                 AND json_type(w.contexts, '$.' || w.active_task || '.scope.prompt') = 'text'
                                 AND (w.contexts ->> ('$.' || w.active_task || '.scope.prompt')) != '' THEN jsonb_array(
                                    jsonb_object('role', 'system', 'content', child_instr.value),
                                    jsonb_object('role', 'user', 'content', w.contexts ->> ('$.' || w.active_task || '.scope.prompt'))
                                )
                                WHEN child_instr.value != '' THEN jsonb_array(
                                    jsonb_object('role', 'system', 'content', child_instr.value)
                                )
                                WHEN json_type(w.contexts, '$.' || w.active_task || '.scope.prompt') = 'text'
                                 AND (w.contexts ->> ('$.' || w.active_task || '.scope.prompt')) != '' THEN jsonb_array(
                                    jsonb_object('role', 'user', 'content', w.contexts ->> ('$.' || w.active_task || '.scope.prompt'))
                                )
                                ELSE jsonb('[]')
                            END
                        )
                        WHEN c.kind IN ('sequential', 'router', 'loop', 'parallel', 'map') THEN jsonb_object(
                            'scope', jsonb(w.contexts -> ('$.' || w.active_task || '.scope'))
                        )
                        ELSE jsonb_object(
                            'input', jsonb(w.contexts -> ('$.' || w.active_task || '.scope'))
                        )
                    END
                )
        END,
        w.pending,
        w.completions,
        w.usage
    FROM world AS w
    JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
    JOIN json_each(json_array(
        CASE
            WHEN a.kind IN ('router', 'loop') THEN (
                SELECT checked.prefix || checked.err
                FROM (
                    SELECT
                        src.pos,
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
                            ac.position AS pos,
                            'router child at position ' || ac.position || ': ' AS prefix,
                            ac.condition AS cond
                        FROM agent_children AS ac
                        WHERE a.kind = 'router' AND ac.parent_id = a.id AND ac.condition IS NOT NULL
                        UNION ALL
                        SELECT
                            0 AS pos,
                            'loop config.until: ' AS prefix,
                            a.config -> '$.until' AS cond
                        WHERE a.kind = 'loop'
                          AND json_type(a.config) = 'object'
                          AND json_type(a.config, '$.until') IS NOT NULL
                    ) AS src
                ) AS checked
                WHERE checked.err IS NOT NULL
                ORDER BY checked.pos ASC
                LIMIT 1
            )
        END
    )) AS cond_err
    JOIN json_each(json_array(
        CASE
            WHEN json_type(a.config) != 'object'
                THEN 'agent config must be a JSON object'
            WHEN a.kind = 'sequential'
             AND COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) = 0
             AND NOT EXISTS (SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id)
                THEN 'sequential agent requires at least one child in agent_children'
            WHEN a.kind = 'sequential'
             AND EXISTS (
                 SELECT 1
                 FROM agent_children AS ac
                 WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
             )
                THEN 'sequential child at position ' || (
                    SELECT MIN(ac.position)
                    FROM agent_children AS ac
                    WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
                ) || ' cannot have a condition'
            WHEN a.kind = 'router'
             AND NOT EXISTS (SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id)
                THEN 'router agent requires at least one child in agent_children'
            WHEN a.kind = 'router'
             AND EXISTS (
                 SELECT 1
                 FROM agent_children AS ac
                 WHERE ac.parent_id = a.id
                   AND ac.condition IS NULL
                   AND EXISTS (
                       SELECT 1 FROM agent_children AS ac2
                       WHERE ac2.parent_id = ac.parent_id AND ac2.position > ac.position
                   )
             )
                THEN 'router default branch (condition IS NULL) at position ' || (
                    SELECT MIN(ac.position)
                    FROM agent_children AS ac
                    WHERE ac.parent_id = a.id
                      AND ac.condition IS NULL
                      AND EXISTS (
                          SELECT 1 FROM agent_children AS ac2
                          WHERE ac2.parent_id = ac.parent_id AND ac2.position > ac.position
                      )
                ) || ' must be the last child'
            WHEN a.kind = 'loop'
             AND COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) = 0
             AND NOT EXISTS (SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id)
                THEN 'loop agent requires at least one child in agent_children'
            WHEN a.kind = 'loop'
             AND EXISTS (
                 SELECT 1
                 FROM agent_children AS ac
                 WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
             )
                THEN 'loop child at position ' || (
                    SELECT MIN(ac.position)
                    FROM agent_children AS ac
                    WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
                ) || ' cannot have a condition'
            WHEN a.kind = 'loop'
             AND (
                 COALESCE(json_type(a.config, '$.max_iterations'), '') != 'integer'
                 OR CAST(a.config ->> '$.max_iterations' AS INTEGER) <= 0
             )
                THEN 'loop config.max_iterations must be a positive integer'
            WHEN cond_err.value IS NOT NULL THEN cond_err.value
            ELSE NULL
        END
    )) AS step_err
    JOIN json_each(json_array(
        CASE
            WHEN step_err.value IS NOT NULL THEN NULL
            WHEN a.kind IN ('sequential', 'loop') THEN (
                SELECT ac.child_id
                FROM agent_children AS ac
                WHERE ac.parent_id = a.id
                  -- Use a PK-indexed count instead of OFFSET because SQLite rejects outer columns in OFFSET.
                  AND (
                      SELECT COUNT(*)
                      FROM agent_children AS ac2
                      WHERE ac2.parent_id = ac.parent_id
                        AND ac2.position < ac.position
                  ) = COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0)
            )
            WHEN a.kind = 'router' THEN (
                SELECT ac.child_id
                FROM agent_children AS ac
                JOIN json_each(json_array(
                    CASE
                        WHEN ac.condition IS NOT NULL
                            THEN '$.' || w.active_task || '.scope' || SUBSTR(ac.condition ->> '$.path', 2)
                    END
                )) AS sp
                WHERE ac.parent_id = a.id
                  AND (
                      ac.condition IS NULL
                      OR CASE (ac.condition ->> '$.op')
                          WHEN 'exists' THEN json_type(w.contexts, sp.value) IS NOT NULL
                          WHEN 'not_exists' THEN json_type(w.contexts, sp.value) IS NULL
                          WHEN '=' THEN CASE
                              WHEN json_type(w.contexts, sp.value) IS NULL THEN 0
                              WHEN json_type(w.contexts, sp.value) IN ('integer', 'real')
                               AND json_type(ac.condition, '$.value') IN ('integer', 'real')
                                  THEN (w.contexts ->> sp.value) = (ac.condition ->> '$.value')
                              WHEN json_type(w.contexts, sp.value) != json_type(ac.condition, '$.value') THEN 0
                              WHEN json_type(w.contexts, sp.value) IN ('null', 'true', 'false') THEN 1
                              WHEN json_type(w.contexts, sp.value) = 'text'
                                  THEN (w.contexts ->> sp.value) = (ac.condition ->> '$.value')
                              ELSE json(w.contexts -> sp.value) = json(ac.condition -> '$.value')
                          END
                          WHEN '!=' THEN CASE
                              WHEN json_type(w.contexts, sp.value) IS NULL THEN 1
                              WHEN json_type(w.contexts, sp.value) IN ('integer', 'real')
                               AND json_type(ac.condition, '$.value') IN ('integer', 'real')
                                  THEN (w.contexts ->> sp.value) != (ac.condition ->> '$.value')
                              WHEN json_type(w.contexts, sp.value) != json_type(ac.condition, '$.value') THEN 1
                              WHEN json_type(w.contexts, sp.value) IN ('null', 'true', 'false') THEN 0
                              WHEN json_type(w.contexts, sp.value) = 'text'
                                  THEN (w.contexts ->> sp.value) != (ac.condition ->> '$.value')
                              ELSE json(w.contexts -> sp.value) != json(ac.condition -> '$.value')
                          END
                          WHEN '<' THEN (
                              (json_type(w.contexts, sp.value) IN ('integer', 'real')
                               AND json_type(ac.condition, '$.value') IN ('integer', 'real'))
                              OR (json_type(w.contexts, sp.value) = 'text'
                               AND json_type(ac.condition, '$.value') = 'text')
                          ) AND (w.contexts ->> sp.value) < (ac.condition ->> '$.value')
                          WHEN '<=' THEN (
                              (json_type(w.contexts, sp.value) IN ('integer', 'real')
                               AND json_type(ac.condition, '$.value') IN ('integer', 'real'))
                              OR (json_type(w.contexts, sp.value) = 'text'
                               AND json_type(ac.condition, '$.value') = 'text')
                          ) AND (w.contexts ->> sp.value) <= (ac.condition ->> '$.value')
                          WHEN '>' THEN (
                              (json_type(w.contexts, sp.value) IN ('integer', 'real')
                               AND json_type(ac.condition, '$.value') IN ('integer', 'real'))
                              OR (json_type(w.contexts, sp.value) = 'text'
                               AND json_type(ac.condition, '$.value') = 'text')
                          ) AND (w.contexts ->> sp.value) > (ac.condition ->> '$.value')
                          WHEN '>=' THEN (
                              (json_type(w.contexts, sp.value) IN ('integer', 'real')
                               AND json_type(ac.condition, '$.value') IN ('integer', 'real'))
                              OR (json_type(w.contexts, sp.value) = 'text'
                               AND json_type(ac.condition, '$.value') = 'text')
                          ) AND (w.contexts ->> sp.value) >= (ac.condition ->> '$.value')
                          WHEN 'in' THEN json_type(w.contexts, sp.value) IS NOT NULL AND EXISTS (
                              SELECT 1
                              FROM json_each(ac.condition -> '$.value') AS elem
                              WHERE CASE
                                  WHEN json_type(w.contexts, sp.value) IN ('integer', 'real')
                                   AND elem.type IN ('integer', 'real')
                                      THEN (w.contexts ->> sp.value) = elem.value
                                  WHEN json_type(w.contexts, sp.value) != elem.type THEN 0
                                  WHEN elem.type IN ('null', 'true', 'false') THEN 1
                                  WHEN elem.type = 'text'
                                      THEN (w.contexts ->> sp.value) = elem.value
                                  ELSE json(w.contexts -> sp.value) = json(elem.value)
                              END
                          )
                          ELSE 0
                      END = 1
                  )
                ORDER BY ac.position ASC
                LIMIT 1
            )
        END
    )) AS next_edge
    LEFT JOIN agents AS c ON c.id = next_edge.value
    JOIN json_each(json_array(
        CASE
            WHEN step_err.value IS NULL AND c.kind = 'llm' AND c.instruction != '' THEN
                CASE
                    WHEN INSTR(c.instruction, '{') = 0 THEN c.instruction
                    ELSE (
                        WITH RECURSIVE scan(rest, out) AS (
                            SELECT c.instruction, ''
                            UNION ALL
                            SELECT
                                CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN ''
                                    WHEN esc.value = 1 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 2)
                                    WHEN esc.value = 0 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 1)
                                    ELSE tl.value
                                END,
                                scan.out || CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN scan.rest
                                    WHEN esc.value = 1 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || '{' || cand.value || '}'
                                    WHEN esc.value = 0 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || CASE
                                            WHEN json_type(w.contexts, '$.' || w.active_task || '.scope') = 'object'
                                             AND json_type(w.contexts, '$.' || w.active_task || '.scope.' || cand.value) IS NOT NULL THEN
                                                CASE json_type(w.contexts, '$.' || w.active_task || '.scope.' || cand.value)
                                                    WHEN 'text' THEN w.contexts ->> ('$.' || w.active_task || '.scope.' || cand.value)
                                                    ELSE w.contexts -> ('$.' || w.active_task || '.scope.' || cand.value)
                                                END
                                            ELSE '{' || cand.value || '}'
                                        END
                                    ELSE SUBSTR(scan.rest, 1, op.value)
                                END
                            FROM scan
                            JOIN json_each(json_array(INSTR(scan.rest, '{'))) AS op
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN SUBSTR(scan.rest, op.value + 1) ELSE '' END)) AS tl
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN INSTR(tl.value, '}') ELSE 0 END)) AS cl
                            JOIN json_each(json_array(CASE
                                WHEN op.value > 0 AND cl.value > 0
                                 AND SUBSTR(scan.rest, op.value, 2) = '{{'
                                 AND SUBSTR(tl.value, cl.value, 2) = '}}'
                                    THEN 1
                                ELSE 0
                            END)) AS esc
                            JOIN json_each(json_array(CASE
                                WHEN op.value = 0 OR cl.value = 0 THEN ''
                                WHEN esc.value = 1 THEN SUBSTR(tl.value, 2, cl.value - 2)
                                ELSE SUBSTR(tl.value, 1, cl.value - 1)
                            END)) AS cand
                            JOIN json_each(json_array(CASE
                                -- Separate WHEN short-circuits quotes/backslashes before json_each split.
                                WHEN op.value = 0 OR cl.value = 0
                                  OR cand.value = ''
                                  OR cand.value GLOB '*[^]a-zA-Z0-9_.[-]*'
                                    THEN 0
                                WHEN EXISTS (
                                    SELECT 1
                                    FROM json_each('["' || REPLACE(cand.value, '.', '","') || '"]') AS seg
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
                                    THEN 0
                                ELSE 1
                            END)) AS ok
                            WHERE scan.rest != ''
                        )
                        SELECT out FROM scan WHERE rest = ''
                    )
                END
            ELSE ''
        END
    )) AS child_instr
    WHERE w.status = 'running'
      AND w.phase = 'step'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'ready'

    UNION ALL

    -- REDUCE (step, waiting): capture finished child result into parent scope[output_key],
    -- prune cold child contexts and consumed child result (keeping task status for trace), and advance or halt.
    SELECT
        w.tick + 1,
        w.seq,
        'running',
        'sched',
        NULL,
        CASE
            WHEN (w.tasks ->> ('$.' || child_tid.value || '.status')) != 'done' THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result',
                    CASE json_type(w.tasks, '$.' || child_tid.value || '.result')
                        WHEN 'object' THEN json(w.tasks -> ('$.' || child_tid.value || '.result'))
                        WHEN 'array'  THEN json(w.tasks -> ('$.' || child_tid.value || '.result'))
                        WHEN 'true'   THEN json('true')
                        WHEN 'false'  THEN json('false')
                        ELSE w.tasks ->> ('$.' || child_tid.value || '.result')
                    END,
                    '$.' || child_tid.value || '.result', NULL
                )
            WHEN has_next.value = 1 THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'ready',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.pc',
                    COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) + 1,
                    '$.' || child_tid.value || '.result', NULL
                )
            WHEN loop_continue.value = 1 THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'ready',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.pc', 0,
                    '$.' || w.active_task || '.iter',
                    COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.iter') AS INTEGER), 1) + 1,
                    '$.' || child_tid.value || '.result', NULL
                )
            ELSE
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'done',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json(next_scope.value),
                    '$.' || child_tid.value || '.result', NULL
                )
        END,
        CASE
            WHEN (w.tasks ->> ('$.' || child_tid.value || '.status')) = 'done'
             AND c.output_key IS NOT NULL THEN
                jsonb_remove(
                    jsonb_set(w.contexts, '$.' || w.active_task || '.scope', jsonb(next_scope.value)),
                    '$.' || child_tid.value
                )
            ELSE
                jsonb_remove(w.contexts, '$.' || child_tid.value)
        END,
        w.pending,
        w.completions,
        w.usage
    FROM world AS w
    JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
    JOIN json_each(json_array(w.tasks ->> ('$.' || w.active_task || '.waiting_on[0]'))) AS child_tid
    JOIN agents AS c ON c.id = (w.tasks ->> ('$.' || child_tid.value || '.agent'))
    JOIN json_each(json_array(
        CASE
            WHEN (w.tasks ->> ('$.' || child_tid.value || '.status')) = 'done'
             AND c.output_key IS NOT NULL THEN
                json_set(
                    w.contexts -> ('$.' || w.active_task || '.scope'),
                    '$.' || c.output_key,
                    CASE json_type(w.tasks, '$.' || child_tid.value || '.result')
                        WHEN 'object' THEN json(w.tasks -> ('$.' || child_tid.value || '.result'))
                        WHEN 'array'  THEN json(w.tasks -> ('$.' || child_tid.value || '.result'))
                        WHEN 'true'   THEN json('true')
                        WHEN 'false'  THEN json('false')
                        ELSE w.tasks ->> ('$.' || child_tid.value || '.result')
                    END
                )
            ELSE json(w.contexts -> ('$.' || w.active_task || '.scope'))
        END
    )) AS next_scope
    JOIN json_each(json_array(
        a.kind IN ('sequential', 'loop')
        AND (
            SELECT COUNT(*)
            FROM agent_children AS ac
            WHERE ac.parent_id = a.id
        ) > (COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) + 1)
    )) AS has_next
    -- Post-check loop exit (`do ... until`) against `next_scope` after a full pass finishes.
    JOIN json_each(json_array(
        CASE
            WHEN a.kind != 'loop'
              OR (w.tasks ->> ('$.' || child_tid.value || '.status')) != 'done'
              OR has_next.value = 1
              OR COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.iter') AS INTEGER), 1)
                 >= CAST(a.config ->> '$.max_iterations' AS INTEGER)
                THEN 0
            WHEN json_type(a.config, '$.until') IS NULL THEN 1
            ELSE (
                COALESCE(CASE (a.config ->> '$.until.op')
                    WHEN 'exists' THEN json_type(next_scope.value, a.config ->> '$.until.path') IS NOT NULL
                    WHEN 'not_exists' THEN json_type(next_scope.value, a.config ->> '$.until.path') IS NULL
                    WHEN '=' THEN CASE
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') IS NULL THEN 0
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') IN ('integer', 'real')
                         AND json_type(a.config, '$.until.value') IN ('integer', 'real')
                            THEN (next_scope.value ->> (a.config ->> '$.until.path')) = (a.config ->> '$.until.value')
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') != json_type(a.config, '$.until.value') THEN 0
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') IN ('null', 'true', 'false') THEN 1
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') = 'text'
                            THEN (next_scope.value ->> (a.config ->> '$.until.path')) = (a.config ->> '$.until.value')
                        ELSE json(next_scope.value -> (a.config ->> '$.until.path')) = json(a.config -> '$.until.value')
                    END
                    WHEN '!=' THEN CASE
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') IS NULL THEN 1
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') IN ('integer', 'real')
                         AND json_type(a.config, '$.until.value') IN ('integer', 'real')
                            THEN (next_scope.value ->> (a.config ->> '$.until.path')) != (a.config ->> '$.until.value')
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') != json_type(a.config, '$.until.value') THEN 1
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') IN ('null', 'true', 'false') THEN 0
                        WHEN json_type(next_scope.value, a.config ->> '$.until.path') = 'text'
                            THEN (next_scope.value ->> (a.config ->> '$.until.path')) != (a.config ->> '$.until.value')
                        ELSE json(next_scope.value -> (a.config ->> '$.until.path')) != json(a.config -> '$.until.value')
                    END
                    WHEN '<' THEN (
                        (json_type(next_scope.value, a.config ->> '$.until.path') IN ('integer', 'real')
                         AND json_type(a.config, '$.until.value') IN ('integer', 'real'))
                        OR (json_type(next_scope.value, a.config ->> '$.until.path') = 'text'
                         AND json_type(a.config, '$.until.value') = 'text')
                    ) AND (next_scope.value ->> (a.config ->> '$.until.path')) < (a.config ->> '$.until.value')
                    WHEN '<=' THEN (
                        (json_type(next_scope.value, a.config ->> '$.until.path') IN ('integer', 'real')
                         AND json_type(a.config, '$.until.value') IN ('integer', 'real'))
                        OR (json_type(next_scope.value, a.config ->> '$.until.path') = 'text'
                         AND json_type(a.config, '$.until.value') = 'text')
                    ) AND (next_scope.value ->> (a.config ->> '$.until.path')) <= (a.config ->> '$.until.value')
                    WHEN '>' THEN (
                        (json_type(next_scope.value, a.config ->> '$.until.path') IN ('integer', 'real')
                         AND json_type(a.config, '$.until.value') IN ('integer', 'real'))
                        OR (json_type(next_scope.value, a.config ->> '$.until.path') = 'text'
                         AND json_type(a.config, '$.until.value') = 'text')
                    ) AND (next_scope.value ->> (a.config ->> '$.until.path')) > (a.config ->> '$.until.value')
                    WHEN '>=' THEN (
                        (json_type(next_scope.value, a.config ->> '$.until.path') IN ('integer', 'real')
                         AND json_type(a.config, '$.until.value') IN ('integer', 'real'))
                        OR (json_type(next_scope.value, a.config ->> '$.until.path') = 'text'
                         AND json_type(a.config, '$.until.value') = 'text')
                    ) AND (next_scope.value ->> (a.config ->> '$.until.path')) >= (a.config ->> '$.until.value')
                    WHEN 'in' THEN json_type(next_scope.value, a.config ->> '$.until.path') IS NOT NULL AND EXISTS (
                        SELECT 1
                        FROM json_each(a.config -> '$.until.value') AS elem
                        WHERE CASE
                            WHEN json_type(next_scope.value, a.config ->> '$.until.path') IN ('integer', 'real')
                             AND elem.type IN ('integer', 'real')
                                THEN (next_scope.value ->> (a.config ->> '$.until.path')) = elem.value
                            WHEN json_type(next_scope.value, a.config ->> '$.until.path') != elem.type THEN 0
                            WHEN elem.type IN ('null', 'true', 'false') THEN 1
                            WHEN elem.type = 'text'
                                THEN (next_scope.value ->> (a.config ->> '$.until.path')) = elem.value
                            ELSE json(next_scope.value -> (a.config ->> '$.until.path')) = json(elem.value)
                        END
                    )
                    ELSE 0
                END, 0) != 1
            )
        END
    )) AS loop_continue
    WHERE w.status = 'running'
      AND w.phase = 'step'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'waiting'

    UNION ALL

    -- REDUCE (fanout, ready): validate parallel/map and micro-step spawning one child per tick.
    SELECT
        w.tick + 1,
        CASE WHEN fanout_err.value IS NULL AND total_items.value > 0 THEN w.seq + 1 ELSE w.seq END,
        'running',
        CASE
            WHEN fanout_err.value IS NULL
             AND total_items.value > 0
             AND has_more.value = 1
             AND w.tick + 1 < COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_ticks'), 500)
             AND LENGTH(CAST(w.tasks AS BLOB)) + LENGTH(w.contexts) + LENGTH(CAST(w.pending AS BLOB)) + LENGTH(CAST(w.completions AS BLOB)) + LENGTH(CAST(w.usage AS BLOB))
                 <= COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_world_bytes' AND value != '' AND value NOT GLOB '*[^0-9]*' AND CAST(value AS INTEGER) > 0), 4194304)
                THEN 'fanout'
            ELSE 'sched'
        END,
        CASE
            WHEN fanout_err.value IS NULL
             AND total_items.value > 0
             AND has_more.value = 1
             AND w.tick + 1 < COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_ticks'), 500)
             AND LENGTH(CAST(w.tasks AS BLOB)) + LENGTH(w.contexts) + LENGTH(CAST(w.pending AS BLOB)) + LENGTH(CAST(w.completions AS BLOB)) + LENGTH(CAST(w.usage AS BLOB))
                 <= COALESCE((SELECT CAST(value AS INTEGER) FROM settings WHERE key = 'max_world_bytes' AND value != '' AND value NOT GLOB '*[^0-9]*' AND CAST(value AS INTEGER) > 0), 4194304)
                THEN w.active_task
            ELSE NULL
        END,
        CASE
            WHEN fanout_err.value IS NOT NULL THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'failed',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json_object('error', fanout_err.value)
                )
            WHEN total_items.value = 0 THEN
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', 'done',
                    '$.' || w.active_task || '.waiting_on', json('[]'),
                    '$.' || w.active_task || '.result', json('[]')
                )
            ELSE
                json_set(
                    w.tasks,
                    '$.' || w.active_task || '.status', CASE WHEN has_more.value = 1 THEN 'ready' ELSE 'waiting' END,
                    '$.' || w.active_task || '.pc',
                    COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) + 1,
                    '$.' || w.active_task || '.waiting_on',
                    json(json_insert(
                        w.tasks -> ('$.' || w.active_task || '.waiting_on'),
                        '$[#]',
                        't' || (w.seq + 1)
                    )),
                    '$.t' || (w.seq + 1),
                    CASE
                        WHEN c.kind = 'loop' THEN json_object(
                            'seq', w.seq + 1,
                            'agent', c.id,
                            'parent', w.active_task,
                            'status', 'ready',
                            'waiting_on', json('[]'),
                            'pc', 0,
                            'iter', 1,
                            'result', NULL
                        )
                        WHEN c.kind IN ('sequential', 'parallel', 'map') THEN json_object(
                            'seq', w.seq + 1,
                            'agent', c.id,
                            'parent', w.active_task,
                            'status', 'ready',
                            'waiting_on', json('[]'),
                            'pc', 0,
                            'result', NULL
                        )
                        ELSE json_object(
                            'seq', w.seq + 1,
                            'agent', c.id,
                            'parent', w.active_task,
                            'status', 'ready',
                            'waiting_on', json('[]'),
                            'result', NULL
                        )
                    END
                )
        END,
        CASE
            WHEN fanout_err.value IS NOT NULL OR total_items.value = 0 THEN w.contexts
            ELSE
                jsonb_set(
                    w.contexts,
                    '$.t' || (w.seq + 1),
                    CASE
                        WHEN c.kind = 'llm' THEN jsonb_object(
                            'input', jsonb(child_scope.value),
                            'messages', CASE
                                WHEN child_instr.value != ''
                                 AND json_type(child_scope.value, '$.prompt') = 'text'
                                 AND (child_scope.value ->> '$.prompt') != '' THEN jsonb_array(
                                    jsonb_object('role', 'system', 'content', child_instr.value),
                                    jsonb_object('role', 'user', 'content', child_scope.value ->> '$.prompt')
                                )
                                WHEN child_instr.value != '' THEN jsonb_array(
                                    jsonb_object('role', 'system', 'content', child_instr.value)
                                )
                                WHEN json_type(child_scope.value, '$.prompt') = 'text'
                                 AND (child_scope.value ->> '$.prompt') != '' THEN jsonb_array(
                                    jsonb_object('role', 'user', 'content', child_scope.value ->> '$.prompt')
                                )
                                ELSE jsonb('[]')
                            END
                        )
                        WHEN c.kind IN ('sequential', 'router', 'loop', 'parallel', 'map') THEN jsonb_object(
                            'scope', jsonb(child_scope.value)
                        )
                        ELSE jsonb_object(
                            'input', jsonb(child_scope.value)
                        )
                    END
                )
        END,
        w.pending,
        w.completions,
        w.usage
    FROM world AS w
    JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
    JOIN json_each(json_array(
        CASE
            WHEN json_type(a.config) != 'object'
                THEN 'agent config must be a JSON object'
            WHEN a.kind = 'parallel'
             AND COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) = 0
             AND NOT EXISTS (SELECT 1 FROM agent_children AS ac WHERE ac.parent_id = a.id)
                THEN 'parallel agent requires at least one child in agent_children'
            WHEN a.kind = 'parallel'
             AND EXISTS (
                 SELECT 1
                 FROM agent_children AS ac
                 WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
             )
                THEN 'parallel child at position ' || (
                    SELECT MIN(ac.position)
                    FROM agent_children AS ac
                    WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
                ) || ' cannot have a condition'
            WHEN a.kind = 'parallel'
             AND EXISTS (
                 SELECT 1
                 FROM agent_children AS ac
                 JOIN agents AS c_dup ON c_dup.id = ac.child_id
                 WHERE ac.parent_id = a.id AND c_dup.output_key IS NOT NULL
                 GROUP BY c_dup.output_key
                 HAVING COUNT(*) > 1
             )
                THEN 'parallel children share duplicate output_key: ' || (
                    SELECT c_dup.output_key
                    FROM agent_children AS ac
                    JOIN agents AS c_dup ON c_dup.id = ac.child_id
                    WHERE ac.parent_id = a.id AND c_dup.output_key IS NOT NULL
                    GROUP BY c_dup.output_key
                    HAVING COUNT(*) > 1
                    ORDER BY c_dup.output_key ASC
                    LIMIT 1
                )
            WHEN a.kind = 'map'
             AND (SELECT COUNT(*) FROM agent_children AS ac WHERE ac.parent_id = a.id) != 1
                THEN 'map agent requires exactly one child in agent_children'
            WHEN a.kind = 'map'
             AND EXISTS (
                 SELECT 1
                 FROM agent_children AS ac
                 WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
             )
                THEN 'map child at position ' || (
                    SELECT MIN(ac.position)
                    FROM agent_children AS ac
                    WHERE ac.parent_id = a.id AND ac.condition IS NOT NULL
                ) || ' cannot have a condition'
            -- Separate WHEN short-circuits quotes/backslashes before json_each split and json_type().
            WHEN a.kind = 'map'
             AND (
                 COALESCE(json_type(a.config, '$.over'), '') != 'text'
                 OR (a.config ->> '$.over') NOT GLOB '$.*'
                 OR SUBSTR(a.config ->> '$.over', 3) = ''
                 OR SUBSTR(a.config ->> '$.over', 3) GLOB '*[^]a-zA-Z0-9_.[-]*'
             )
                THEN 'map config.over must be a safe JSON path starting with $.'
            WHEN a.kind = 'map'
             AND EXISTS (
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
                THEN 'map config.over must be a safe JSON path starting with $.'
            WHEN a.kind = 'map'
             AND json_type(a.config, '$.item_key') IS NOT NULL
             AND (
                 json_type(a.config, '$.item_key') != 'text'
                 OR (a.config ->> '$.item_key') = ''
                 OR (a.config ->> '$.item_key') GLOB '*[^a-zA-Z0-9_-]*'
             )
                THEN 'map config.item_key must be a non-empty identifier ([a-zA-Z0-9_-]+)'
            WHEN a.kind = 'map'
             AND COALESCE(
                 json_type(w.contexts, '$.' || w.active_task || '.scope' || SUBSTR(a.config ->> '$.over', 2)),
                 ''
             ) != 'array'
                THEN 'map config.over path must resolve to a JSON array: ' || (a.config ->> '$.over')
            ELSE NULL
        END
    )) AS fanout_err
    JOIN json_each(json_array(
        CASE
            WHEN a.kind = 'map' AND fanout_err.value IS NULL
                THEN '$.' || w.active_task || '.scope' || SUBSTR(a.config ->> '$.over', 2)
        END
    )) AS over_path
    JOIN json_each(json_array(
        CASE
            WHEN fanout_err.value IS NOT NULL THEN 0
            WHEN a.kind = 'map' THEN json_array_length(w.contexts, over_path.value)
            ELSE (SELECT COUNT(*) FROM agent_children AS ac WHERE ac.parent_id = a.id)
        END
    )) AS total_items
    LEFT JOIN agents AS c ON fanout_err.value IS NULL AND total_items.value > 0 AND c.id = (
        CASE
            WHEN a.kind = 'map' THEN (
                SELECT ac.child_id
                FROM agent_children AS ac
                WHERE ac.parent_id = a.id
                LIMIT 1
            )
            ELSE (
                SELECT ac.child_id
                FROM agent_children AS ac
                WHERE ac.parent_id = a.id
                  AND (
                      SELECT COUNT(*)
                      FROM agent_children AS ac2
                      WHERE ac2.parent_id = ac.parent_id
                        AND ac2.position < ac.position
                  ) = COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0)
            )
        END
    )
    JOIN json_each(json_array(
        fanout_err.value IS NULL
        AND total_items.value > (COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) + 1)
    )) AS has_more
    JOIN json_each(json_array(
        CASE
            WHEN fanout_err.value IS NOT NULL OR total_items.value = 0 THEN NULL
            WHEN a.kind = 'map' THEN
                json_set(
                    w.contexts -> ('$.' || w.active_task || '.scope'),
                    '$.' || COALESCE(a.config ->> '$.item_key', 'item'),
                    CASE json_type(w.contexts, over_path.value || '[' || COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) || ']')
                        WHEN 'object' THEN json(w.contexts -> (over_path.value || '[' || COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) || ']'))
                        WHEN 'array'  THEN json(w.contexts -> (over_path.value || '[' || COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) || ']'))
                        WHEN 'true'   THEN json('true')
                        WHEN 'false'  THEN json('false')
                        ELSE w.contexts ->> (over_path.value || '[' || COALESCE(CAST(w.tasks ->> ('$.' || w.active_task || '.pc') AS INTEGER), 0) || ']')
                    END
                )
            ELSE json(w.contexts -> ('$.' || w.active_task || '.scope'))
        END
    )) AS child_scope
    JOIN json_each(json_array(
        CASE
            WHEN fanout_err.value IS NULL AND total_items.value > 0 AND c.kind = 'llm' AND c.instruction != '' THEN
                CASE
                    WHEN INSTR(c.instruction, '{') = 0 THEN c.instruction
                    ELSE (
                        WITH RECURSIVE scan(rest, out) AS (
                            SELECT c.instruction, ''
                            UNION ALL
                            SELECT
                                CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN ''
                                    WHEN esc.value = 1 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 2)
                                    WHEN esc.value = 0 AND ok.value = 1 THEN SUBSTR(tl.value, cl.value + 1)
                                    ELSE tl.value
                                END,
                                scan.out || CASE
                                    WHEN op.value = 0 OR cl.value = 0 THEN scan.rest
                                    WHEN esc.value = 1 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || '{' || cand.value || '}'
                                    WHEN esc.value = 0 AND ok.value = 1
                                        THEN SUBSTR(scan.rest, 1, op.value - 1) || CASE
                                            WHEN json_type(child_scope.value) = 'object'
                                             AND json_type(child_scope.value, '$.' || cand.value) IS NOT NULL THEN
                                                CASE json_type(child_scope.value, '$.' || cand.value)
                                                    WHEN 'text' THEN child_scope.value ->> ('$.' || cand.value)
                                                    ELSE child_scope.value -> ('$.' || cand.value)
                                                END
                                            ELSE '{' || cand.value || '}'
                                        END
                                    ELSE SUBSTR(scan.rest, 1, op.value)
                                END
                            FROM scan
                            JOIN json_each(json_array(INSTR(scan.rest, '{'))) AS op
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN SUBSTR(scan.rest, op.value + 1) ELSE '' END)) AS tl
                            JOIN json_each(json_array(CASE WHEN op.value > 0 THEN INSTR(tl.value, '}') ELSE 0 END)) AS cl
                            JOIN json_each(json_array(CASE
                                WHEN op.value > 0 AND cl.value > 0
                                 AND SUBSTR(scan.rest, op.value, 2) = '{{'
                                 AND SUBSTR(tl.value, cl.value, 2) = '}}'
                                    THEN 1
                                ELSE 0
                            END)) AS esc
                            JOIN json_each(json_array(CASE
                                WHEN op.value = 0 OR cl.value = 0 THEN ''
                                WHEN esc.value = 1 THEN SUBSTR(tl.value, 2, cl.value - 2)
                                ELSE SUBSTR(tl.value, 1, cl.value - 1)
                            END)) AS cand
                            JOIN json_each(json_array(CASE
                                -- Separate WHEN short-circuits quotes/backslashes before json_each split.
                                WHEN op.value = 0 OR cl.value = 0
                                  OR cand.value = ''
                                  OR cand.value GLOB '*[^]a-zA-Z0-9_.[-]*'
                                    THEN 0
                                WHEN EXISTS (
                                    SELECT 1
                                    FROM json_each('["' || REPLACE(cand.value, '.', '","') || '"]') AS seg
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
                                    THEN 0
                                ELSE 1
                            END)) AS ok
                            WHERE scan.rest != ''
                        )
                        SELECT out FROM scan WHERE rest = ''
                    )
                END
            ELSE ''
        END
    )) AS child_instr
    WHERE w.status = 'running'
      AND w.phase = 'fanout'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'ready'

    UNION ALL

    -- REDUCE (fanout, waiting): fail-fast cancel descendants on any failed child (stripping
    -- their pending/completed effects), or ordered-join finished child results (array for map,
    -- scope merge for parallel), and prune descendant contexts and consumed child results.
    SELECT
        w.tick + 1,
        w.seq,
        'running',
        'sched',
        NULL,
        CASE
            WHEN failed_child.value IS NOT NULL THEN (
                SELECT json_group_object(
                    t.key,
                    CASE
                        WHEN t.key = w.active_task THEN json_set(
                            t.value,
                            '$.status', 'failed',
                            '$.waiting_on', json('[]'),
                            '$.result',
                            CASE json_type(w.tasks, '$.' || failed_child.value || '.result')
                                WHEN 'object' THEN json(w.tasks -> ('$.' || failed_child.value || '.result'))
                                WHEN 'array'  THEN json(w.tasks -> ('$.' || failed_child.value || '.result'))
                                WHEN 'true'   THEN json('true')
                                WHEN 'false'  THEN json('false')
                                ELSE w.tasks ->> ('$.' || failed_child.value || '.result')
                            END
                        )
                        WHEN EXISTS (
                            WITH RECURSIVE anc(tid) AS (
                                SELECT t.value ->> '$.parent'
                                UNION ALL
                                SELECT w.tasks ->> ('$.' || anc.tid || '.parent')
                                FROM anc
                                WHERE anc.tid IS NOT NULL
                                  AND (w.tasks ->> ('$.' || anc.tid || '.parent')) IS NOT NULL
                            )
                            SELECT 1 FROM anc WHERE anc.tid = w.active_task
                        ) THEN
                            CASE
                                WHEN (t.value ->> '$.status') NOT IN ('done', 'failed', 'cancelled')
                                    THEN json_set(t.value, '$.status', 'cancelled', '$.waiting_on', json('[]'), '$.result', NULL)
                                ELSE json_set(t.value, '$.result', NULL)
                            END
                        ELSE json(t.value)
                    END
                )
                FROM json_each(w.tasks) AS t
            )
            ELSE (
                SELECT json_group_object(
                    t.key,
                    CASE
                        WHEN t.key = w.active_task THEN json_set(
                            t.value,
                            '$.status', 'done',
                            '$.waiting_on', json('[]'),
                            '$.result', json(next_result.value)
                        )
                        WHEN (t.value ->> '$.parent') = w.active_task
                            THEN json_set(t.value, '$.result', NULL)
                        ELSE json(t.value)
                    END
                )
                FROM json_each(w.tasks) AS t
            )
        END,
        (
            SELECT jsonb_group_object(
                ctx.key,
                CASE
                    WHEN ctx.key = w.active_task AND failed_child.value IS NULL AND a.kind = 'parallel'
                        THEN jsonb_set(jsonb(ctx.value), '$.scope', jsonb(next_result.value))
                    ELSE jsonb(ctx.value)
                END
            )
            FROM json_each(w.contexts) AS ctx
            WHERE NOT EXISTS (
                WITH RECURSIVE anc(tid) AS (
                    SELECT w.tasks ->> ('$.' || ctx.key || '.parent')
                    UNION ALL
                    SELECT w.tasks ->> ('$.' || anc.tid || '.parent')
                    FROM anc
                    WHERE anc.tid IS NOT NULL
                      AND (w.tasks ->> ('$.' || anc.tid || '.parent')) IS NOT NULL
                )
                SELECT 1 FROM anc WHERE anc.tid = w.active_task
            )
        ),
        CASE
            WHEN failed_child.value IS NOT NULL AND json_array_length(cancelled_eids.value) > 0 THEN COALESCE((
                SELECT json_group_array(json(p.value) ORDER BY p.key ASC)
                FROM json_each(w.pending) AS p
                WHERE NOT EXISTS (
                    SELECT 1 FROM json_each(cancelled_eids.value) AS ce WHERE ce.value = (p.value ->> '$.id')
                )
            ), '[]')
            ELSE w.pending
        END,
        CASE
            WHEN failed_child.value IS NOT NULL AND json_array_length(cancelled_eids.value) > 0 THEN COALESCE((
                SELECT json_group_object(
                    c_entry.key,
                    CASE c_entry.type
                        WHEN 'object' THEN json(c_entry.value)
                        WHEN 'array'  THEN json(c_entry.value)
                        WHEN 'true'   THEN json('true')
                        WHEN 'false'  THEN json('false')
                        ELSE c_entry.value
                    END
                )
                FROM json_each(w.completions) AS c_entry
                WHERE NOT EXISTS (
                    SELECT 1 FROM json_each(cancelled_eids.value) AS ce WHERE ce.value = c_entry.key
                )
            ), '{}')
            ELSE w.completions
        END,
        w.usage
    FROM world AS w
    JOIN agents AS a ON a.id = (w.tasks ->> ('$.' || w.active_task || '.agent'))
    -- Pick the first failed child in waiting_on (child position / array index) order.
    JOIN json_each(json_array((
        SELECT dep.value
        FROM json_each(w.tasks -> ('$.' || w.active_task || '.waiting_on')) AS dep
        WHERE COALESCE(w.tasks ->> ('$.' || dep.value || '.status'), '') = 'failed'
        ORDER BY dep.key ASC
        LIMIT 1
    ))) AS failed_child
    -- Collect effect ids owned by descendants being cancelled so they never execute or leak.
    JOIN json_each(json_array(
        CASE
            WHEN failed_child.value IS NOT NULL THEN COALESCE((
                SELECT json_group_array(DISTINCT dep.value)
                FROM json_each(w.tasks) AS t
                JOIN json_each(t.value -> '$.waiting_on') AS dep
                WHERE (t.value ->> '$.status') NOT IN ('done', 'failed', 'cancelled')
                  AND dep.value GLOB 'e*'
                  AND EXISTS (
                      WITH RECURSIVE anc(tid) AS (
                          SELECT t.value ->> '$.parent'
                          UNION ALL
                          SELECT w.tasks ->> ('$.' || anc.tid || '.parent')
                          FROM anc
                          WHERE anc.tid IS NOT NULL
                            AND (w.tasks ->> ('$.' || anc.tid || '.parent')) IS NOT NULL
                      )
                      SELECT 1 FROM anc WHERE anc.tid = w.active_task
                  )
            ), '[]')
            ELSE '[]'
        END
    )) AS cancelled_eids
    JOIN json_each(json_array(
        CASE
            WHEN failed_child.value IS NOT NULL THEN '{}'
            WHEN a.kind = 'map' THEN COALESCE((
                SELECT json_group_array(
                    CASE json_type(w.tasks, '$.' || dep.value || '.result')
                        WHEN 'object' THEN json(w.tasks -> ('$.' || dep.value || '.result'))
                        WHEN 'array'  THEN json(w.tasks -> ('$.' || dep.value || '.result'))
                        WHEN 'true'   THEN json('true')
                        WHEN 'false'  THEN json('false')
                        ELSE w.tasks ->> ('$.' || dep.value || '.result')
                    END
                    ORDER BY dep.key ASC
                )
                FROM json_each(w.tasks -> ('$.' || w.active_task || '.waiting_on')) AS dep
            ), '[]')
            ELSE COALESCE((
                SELECT json_group_object(
                    merged.k,
                    CASE merged.t
                        WHEN 'object' THEN json(merged.v)
                        WHEN 'array'  THEN json(merged.v)
                        WHEN 'true'   THEN json('true')
                        WHEN 'false'  THEN json('false')
                        ELSE merged.v
                    END
                )
                FROM (
                    SELECT b.key AS k, b.type AS t, b.value AS v
                    FROM json_each(w.contexts -> ('$.' || w.active_task || '.scope')) AS b
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM json_each(w.tasks -> ('$.' || w.active_task || '.waiting_on')) AS dep
                        JOIN agents AS c ON c.id = (w.tasks ->> ('$.' || dep.value || '.agent'))
                        WHERE c.output_key = b.key
                    )
                    UNION ALL
                    SELECT
                        c.output_key AS k,
                        json_type(w.tasks, '$.' || dep.value || '.result') AS t,
                        CASE json_type(w.tasks, '$.' || dep.value || '.result')
                            WHEN 'object' THEN w.tasks -> ('$.' || dep.value || '.result')
                            WHEN 'array'  THEN w.tasks -> ('$.' || dep.value || '.result')
                            ELSE w.tasks ->> ('$.' || dep.value || '.result')
                        END AS v
                    FROM json_each(w.tasks -> ('$.' || w.active_task || '.waiting_on')) AS dep
                    JOIN agents AS c ON c.id = (w.tasks ->> ('$.' || dep.value || '.agent'))
                    WHERE c.output_key IS NOT NULL
                ) AS merged
            ), '{}')
        END
    )) AS next_result
    WHERE w.status = 'running'
      AND w.phase = 'fanout'
      AND (w.tasks ->> ('$.' || w.active_task || '.status')) = 'waiting'

    UNION ALL

    -- REDUCE (mcp_step, server): advance Streamable HTTP MCP handshake and paginated tools/list.
    SELECT
        w.tick + 1,
        CASE WHEN next_req.value IS NOT NULL THEN w.seq + 1 ELSE w.seq END,
        'running',
        'sched',
        NULL,
        w.tasks,
        jsonb_set(w.contexts, '$._mcp.' || ts.id, jsonb(next_srv_state.value)),
        CASE
            WHEN next_req.value IS NOT NULL THEN json_insert(w.pending, '$[#]', json(next_req.value))
            ELSE w.pending
        END,
        json_remove(w.completions, '$.' || eff.value),
        w.usage
    FROM world AS w
    JOIN tool_servers AS ts ON ts.id = SUBSTR(w.active_task, 3)
    JOIN json_each(json_array(w.contexts -> ('$._mcp.' || ts.id))) AS srv
    JOIN json_each(json_array(srv.value ->> '$.status')) AS st
    JOIN json_each(json_array(srv.value ->> '$.effect_id')) AS eff
    JOIN json_each(json_array(
        CASE
            WHEN json_type(w.completions, '$.' || eff.value || '.ok') = 'true'
            THEN COALESCE(
                CASE
                    WHEN json_type(w.completions, '$.' || eff.value || '.value.events') = 'array'
                    THEN (
                        SELECT json(ev.value)
                        FROM json_each(w.completions -> ('$.' || eff.value || '.value.events')) AS ev
                        WHERE ev.type = 'object'
                          AND (
                              json_type(ev.value, '$.result') IS NOT NULL
                              OR json_type(ev.value, '$.error') IS NOT NULL
                          )
                        ORDER BY CAST(ev.key AS INTEGER) DESC
                        LIMIT 1
                    )
                END,
                w.completions -> ('$.' || eff.value || '.value.body')
            )
        END
    )) AS rpc_msg
    JOIN json_each(json_array(
        COALESCE(
            CASE
                WHEN json_type(w.completions, '$.' || eff.value || '.value.headers."mcp-session-id"') = 'text'
                 AND (w.completions ->> ('$.' || eff.value || '.value.headers."mcp-session-id"')) != ''
                    THEN w.completions ->> ('$.' || eff.value || '.value.headers."mcp-session-id"')
            END,
            CASE
                WHEN json_type(srv.value, '$.session_id') = 'text'
                    THEN srv.value ->> '$.session_id'
            END
        )
    )) AS next_sid
    JOIN json_each(json_array(
        CASE
            WHEN COALESCE(json_type(w.completions, '$.' || eff.value || '.ok'), '') != 'true'
                THEN COALESCE(w.completions ->> ('$.' || eff.value || '.error'), 'MCP HTTP request failed')
            WHEN st.value = 'init_sent' THEN
                CASE
                    WHEN COALESCE(json_type(rpc_msg.value), '') != 'object'
                        THEN 'Invalid JSON-RPC initialize response from MCP server ' || ts.id
                    WHEN json_type(rpc_msg.value, '$.error') IS NOT NULL
                     AND json_type(rpc_msg.value, '$.error') != 'null'
                        THEN 'MCP error: ' || CASE
                            WHEN json_type(rpc_msg.value, '$.error') = 'object'
                             AND json_type(rpc_msg.value, '$.error.message') = 'text'
                                THEN rpc_msg.value ->> '$.error.message'
                            WHEN json_type(rpc_msg.value, '$.error') = 'text'
                                THEN rpc_msg.value ->> '$.error'
                            ELSE '' || (rpc_msg.value -> '$.error')
                        END
                    WHEN COALESCE(json_type(rpc_msg.value, '$.result'), '') != 'object'
                        THEN 'MCP initialize response missing result object'
                END
            WHEN st.value = 'initialized_sent' THEN
                CASE
                    WHEN COALESCE(json_type(rpc_msg.value), '') = 'object'
                     AND json_type(rpc_msg.value, '$.error') IS NOT NULL
                     AND json_type(rpc_msg.value, '$.error') != 'null'
                        THEN 'MCP error: ' || CASE
                            WHEN json_type(rpc_msg.value, '$.error') = 'object'
                             AND json_type(rpc_msg.value, '$.error.message') = 'text'
                                THEN rpc_msg.value ->> '$.error.message'
                            WHEN json_type(rpc_msg.value, '$.error') = 'text'
                                THEN rpc_msg.value ->> '$.error'
                            ELSE '' || (rpc_msg.value -> '$.error')
                        END
                END
            WHEN st.value = 'list_sent' THEN
                CASE
                    WHEN COALESCE(json_type(rpc_msg.value), '') != 'object'
                        THEN 'Invalid JSON-RPC tools/list response from MCP server ' || ts.id
                    WHEN json_type(rpc_msg.value, '$.error') IS NOT NULL
                     AND json_type(rpc_msg.value, '$.error') != 'null'
                        THEN 'MCP error: ' || CASE
                            WHEN json_type(rpc_msg.value, '$.error') = 'object'
                             AND json_type(rpc_msg.value, '$.error.message') = 'text'
                                THEN rpc_msg.value ->> '$.error.message'
                            WHEN json_type(rpc_msg.value, '$.error') = 'text'
                                THEN rpc_msg.value ->> '$.error'
                            ELSE '' || (rpc_msg.value -> '$.error')
                        END
                    WHEN COALESCE(json_type(rpc_msg.value, '$.result'), '') != 'object'
                      OR COALESCE(json_type(rpc_msg.value, '$.result.tools'), '') != 'array'
                        THEN 'MCP tools/list response missing result.tools array'
                    WHEN EXISTS (
                        SELECT 1
                        FROM json_each(rpc_msg.value -> '$.result.tools') AS item
                        WHERE item.type != 'object'
                           OR COALESCE(json_type(item.value, '$.name'), '') != 'text'
                           OR (item.value ->> '$.name') = ''
                           OR (item.value ->> '$.name') GLOB '*[^a-zA-Z0-9_-]*'
                           OR (
                               json_type(item.value, '$.inputSchema') IS NOT NULL
                               AND json_type(item.value, '$.inputSchema') NOT IN ('object', 'null')
                           )
                    )
                        THEN 'MCP tools/list returned invalid tool entry on server ' || ts.id
                    WHEN json_type(rpc_msg.value, '$.result.nextCursor') = 'text'
                     AND (rpc_msg.value ->> '$.result.nextCursor') != ''
                     AND COALESCE(CAST(srv.value ->> '$.pages' AS INTEGER), 1) >= 100
                        THEN 'MCP tools/list exceeded 100 pages'
                END
        END
    )) AS proto_err
    JOIN json_each(json_array(
        CASE
            WHEN proto_err.value IS NULL AND st.value = 'list_sent' THEN COALESCE((
                SELECT json_group_array(json(entry.obj) ORDER BY entry.grp ASC, entry.ord ASC)
                FROM (
                    SELECT 0 AS grp, CAST(old_t.key AS INTEGER) AS ord, old_t.value AS obj
                    FROM json_each(
                        CASE WHEN json_type(srv.value, '$.tools') = 'array'
                             THEN srv.value -> '$.tools' ELSE '[]' END
                    ) AS old_t
                    UNION ALL
                    SELECT
                        1 AS grp,
                        CAST(new_t.key AS INTEGER) AS ord,
                        json_object(
                            'name', new_t.value ->> '$.name',
                            'description', CASE
                                WHEN json_type(new_t.value, '$.description') = 'text'
                                    THEN new_t.value ->> '$.description'
                                ELSE ''
                            END,
                            'input_schema', CASE
                                WHEN json_type(new_t.value, '$.inputSchema') = 'object'
                                    THEN json(new_t.value -> '$.inputSchema')
                                ELSE json('{"type":"object","properties":{}}')
                            END
                        ) AS obj
                    FROM json_each(rpc_msg.value -> '$.result.tools') AS new_t
                ) AS entry
            ), '[]')
        END
    )) AS merged_tools
    JOIN json_each(json_array(
        CASE
            WHEN proto_err.value IS NULL
             AND st.value = 'list_sent'
             AND json_type(rpc_msg.value, '$.result.nextCursor') = 'text'
             AND (rpc_msg.value ->> '$.result.nextCursor') != ''
                THEN rpc_msg.value ->> '$.result.nextCursor'
        END
    )) AS next_cursor
    JOIN json_each(json_array(
        CASE
            WHEN proto_err.value IS NOT NULL THEN NULL
            WHEN st.value = 'init_sent' THEN json_object(
                'jsonrpc', '2.0',
                'method', 'notifications/initialized'
            )
            WHEN st.value = 'initialized_sent' THEN json_object(
                'jsonrpc', '2.0',
                'id', w.seq + 1,
                'method', 'tools/list',
                'params', json_object()
            )
            WHEN st.value = 'list_sent' AND next_cursor.value IS NOT NULL THEN json_object(
                'jsonrpc', '2.0',
                'id', w.seq + 1,
                'method', 'tools/list',
                'params', json_object('cursor', next_cursor.value)
            )
        END
    )) AS next_body
    JOIN json_each(json_array(
        CASE
            WHEN next_body.value IS NOT NULL THEN (
                SELECT json_group_object(
                    kv.k,
                    CASE kv.t
                        WHEN 'object'  THEN json(kv.v)
                        WHEN 'array'   THEN json(kv.v)
                        WHEN 'integer' THEN CAST(kv.v AS INTEGER)
                        WHEN 'real'    THEN CAST(kv.v AS REAL)
                        WHEN 'true'    THEN json('true')
                        WHEN 'false'   THEN json('false')
                        WHEN 'null'    THEN NULL
                        ELSE kv.v
                    END
                )
                FROM (
                    SELECT 'url' AS k, 'text' AS t, ts.config ->> '$.url' AS v
                    UNION ALL
                    SELECT 'headers', 'object', (
                        SELECT json_group_object(hk.k, hk.v)
                        FROM (
                            SELECT h.key AS k, h.value AS v
                            FROM json_each(
                                CASE WHEN json_type(ts.config, '$.headers') = 'object'
                                     THEN ts.config -> '$.headers' ELSE '{}' END
                            ) AS h
                            WHERE h.type = 'text'
                              AND NOT (next_sid.value IS NOT NULL AND LOWER(h.key) = 'mcp-session-id')
                            UNION ALL
                            SELECT 'Accept', 'application/json, text/event-stream'
                            WHERE NOT EXISTS (
                                SELECT 1
                                FROM json_each(
                                    CASE WHEN json_type(ts.config, '$.headers') = 'object'
                                         THEN ts.config -> '$.headers' ELSE '{}' END
                                ) AS h
                                WHERE LOWER(h.key) = 'accept'
                            )
                            UNION ALL
                            SELECT 'Mcp-Session-Id', next_sid.value
                            WHERE next_sid.value IS NOT NULL
                        ) AS hk
                    )
                    UNION ALL
                    SELECT 'body', 'object', next_body.value
                    UNION ALL
                    SELECT 'auth_env', 'text', ts.config ->> '$.auth_env'
                    WHERE json_type(ts.config, '$.auth_env') = 'text'
                    UNION ALL
                    SELECT 'timeout_s', json_type(ts.config, '$.timeout_s'), ts.config ->> '$.timeout_s'
                    WHERE json_type(ts.config, '$.timeout_s') IN ('integer', 'real')
                      AND CAST(ts.config ->> '$.timeout_s' AS REAL) > 0.0
                ) AS kv
            )
        END
    )) AS next_http_args
    JOIN json_each(json_array(
        CASE
            WHEN next_http_args.value IS NOT NULL THEN
                CASE
                    WHEN json_type(ts.config, '$.timeout_s') IN ('integer', 'real')
                     AND CAST(ts.config ->> '$.timeout_s' AS REAL) > 0.0 THEN json_object(
                        'id', 'e' || (w.seq + 1),
                        'op', 'http.post',
                        'timeout_s', json(ts.config -> '$.timeout_s'),
                        'args', json(next_http_args.value)
                    )
                    ELSE json_object(
                        'id', 'e' || (w.seq + 1),
                        'op', 'http.post',
                        'args', json(next_http_args.value)
                    )
                END
        END
    )) AS next_req
    JOIN json_each(json_array(
        CASE
            WHEN proto_err.value IS NOT NULL THEN json_object(
                'status', 'failed',
                'error', proto_err.value,
                'tools', json('[]')
            )
            WHEN st.value = 'init_sent' THEN json_object(
                'status', 'initialized_sent',
                'effect_id', 'e' || (w.seq + 1),
                'session_id', next_sid.value,
                'tools', json('[]')
            )
            WHEN st.value = 'initialized_sent' THEN json_object(
                'status', 'list_sent',
                'effect_id', 'e' || (w.seq + 1),
                'session_id', next_sid.value,
                'pages', 1,
                'tools', json('[]')
            )
            WHEN st.value = 'list_sent' AND next_cursor.value IS NOT NULL THEN json_object(
                'status', 'list_sent',
                'effect_id', 'e' || (w.seq + 1),
                'session_id', next_sid.value,
                'pages', COALESCE(CAST(srv.value ->> '$.pages' AS INTEGER), 1) + 1,
                'tools', json(merged_tools.value)
            )
            ELSE json_object(
                'status', 'ready',
                'session_id', next_sid.value,
                'tools', json(merged_tools.value)
            )
        END
    )) AS next_srv_state
    WHERE w.status = 'running'
      AND w.phase = 'mcp_step'
      AND w.active_task GLOB 'm_*'

    UNION ALL

    -- REDUCE (mcp_step, task): wake a task after awaited MCP server(s) finish initialization.
    SELECT
        w.tick + 1,
        w.seq,
        'running',
        'sched',
        NULL,
        CASE
            WHEN failed_mcp_err.value IS NOT NULL THEN
                json_remove(
                    json_set(
                        w.tasks,
                        '$.' || w.active_task || '.status', 'failed',
                        '$.' || w.active_task || '.waiting_on', json('[]'),
                        '$.' || w.active_task || '.result', json_object('error', failed_mcp_err.value)
                    ),
                    '$.' || w.active_task || '.mode'
                )
            ELSE
                json_remove(
                    json_set(
                        w.tasks,
                        '$.' || w.active_task || '.status', 'ready',
                        '$.' || w.active_task || '.waiting_on', json('[]')
                    ),
                    '$.' || w.active_task || '.mode'
                )
        END,
        w.contexts,
        w.pending,
        w.completions,
        w.usage
    FROM world AS w
    JOIN json_each(json_array((
        SELECT COALESCE(
            w.contexts ->> ('$._mcp.' || SUBSTR(dep.value, 3) || '.error'),
            'MCP server failed: ' || SUBSTR(dep.value, 3)
        )
        FROM json_each(w.tasks -> ('$.' || w.active_task || '.waiting_on')) AS dep
        WHERE dep.value GLOB 'm_*'
          AND COALESCE(w.contexts ->> ('$._mcp.' || SUBSTR(dep.value, 3) || '.status'), '') = 'failed'
        ORDER BY dep.key ASC
        LIMIT 1
    ))) AS failed_mcp_err
    WHERE w.status = 'running'
      AND w.phase = 'mcp_step'
      AND w.active_task GLOB 't*'

    UNION ALL

    -- EFFECT: execute pending batch once via sys(w.pending), clear pending, and merge results.
    -- Avoid json_patch (RFC 7396 strips `null` keys inside payloads); instead merge via
    -- json_each(json_array(old, new)) preferring src.key = 1, re-tagging containers/booleans
    -- with json() so SQLite preserves nested JSON types instead of stringifying or coercing to 0/1.
    SELECT
        w.tick + 1,
        w.seq,
        'running',
        'sched',
        NULL,
        w.tasks,
        w.contexts,
        '[]',
        COALESCE((
            SELECT json_group_object(
                m.key,
                CASE m.type
                    WHEN 'object' THEN json(m.value)
                    WHEN 'array'  THEN json(m.value)
                    WHEN 'true'   THEN json('true')
                    WHEN 'false'  THEN json('false')
                    ELSE m.value
                END
            )
            FROM json_each(json_array(json(w.completions), json(batch.value))) AS src
            JOIN json_each(src.value) AS m
            WHERE src.key = 1
               OR json_type(batch.value, '$.' || m.key) IS NULL
        ), '{}'),
        json_set(
            w.usage,
            '$.wall_ms',
            COALESCE(CAST(w.usage ->> '$.wall_ms' AS INTEGER), 0)
            + COALESCE((
                SELECT MAX(
                    CASE
                        WHEN json_type(b.value, '$.meta.ms') IN ('integer', 'real')
                         AND CAST(b.value ->> '$.meta.ms' AS INTEGER) > 0
                            THEN CAST(b.value ->> '$.meta.ms' AS INTEGER)
                        ELSE 0
                    END
                )
                FROM json_each(batch.value) AS b
            ), 0)
        )
    FROM world AS w
    JOIN json_each(json_array(sys(w.pending))) AS batch
    WHERE w.status = 'running' AND w.phase = 'effect'
)
-- Keep outer SELECT plain (no ORDER BY or WHERE) so SQLite streams CTE ticks via CO-ROUTINE.
SELECT tick, seq, status, phase, active_task, tasks, json(contexts) AS contexts, pending, completions, usage
FROM world;
