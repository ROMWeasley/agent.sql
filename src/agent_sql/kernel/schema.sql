-- Idempotent v4 schema applied on every open_db() call; safe against existing data
-- because tables use IF NOT EXISTS and defaults use INSERT OR IGNORE.

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- `api_key_env` stores only an uppercase env var name (e.g. 'GEMINI_API_KEY'), never a key.
CREATE TABLE IF NOT EXISTS models (
    id          TEXT PRIMARY KEY
                CHECK (id != '' AND id NOT GLOB '*[^a-zA-Z0-9_-]*'),
    provider    TEXT NOT NULL DEFAULT 'google'
                CHECK (provider != '' AND provider NOT GLOB '*[^a-zA-Z0-9_-]*'),
    model_name  TEXT NOT NULL CHECK (model_name != ''),
    base_url    TEXT NOT NULL
                CHECK (base_url GLOB 'http://*' OR base_url GLOB 'https://*'),
    api_key_env TEXT
                CHECK (
                    api_key_env IS NULL
                    OR (
                        api_key_env != ''
                        AND api_key_env GLOB '[A-Z_]*'
                        AND api_key_env NOT GLOB '*[^A-Z0-9_]*'
                    )
                ),
    config      TEXT NOT NULL DEFAULT '{}'
                CHECK (json_valid(config) AND json_type(config) = 'object')
);

-- Identifiers (`id`, `output_key`) are interpolated directly into SQLite JSON paths
-- (`'$.' || id`), so restrict them to path-safe characters at insert time.
CREATE TABLE IF NOT EXISTS agents (
    id           TEXT PRIMARY KEY
                 CHECK (id != '' AND id NOT GLOB '*[^a-zA-Z0-9_-]*'),
    kind         TEXT NOT NULL DEFAULT 'llm'
                 CHECK (kind IN ('llm', 'call', 'human', 'sequential', 'parallel', 'loop', 'router', 'map')),
    model_id     TEXT,
    instruction  TEXT NOT NULL DEFAULT '',
    output_key   TEXT
                 CHECK (output_key IS NULL OR (output_key != '' AND output_key NOT GLOB '*[^a-zA-Z0-9_-]*')),
    description  TEXT,
    input_schema TEXT CHECK (input_schema IS NULL OR json_valid(input_schema)),
    config       TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(config))
);

CREATE TABLE IF NOT EXISTS agent_children (
    parent_id TEXT    NOT NULL REFERENCES agents(id),
    position  INTEGER NOT NULL CHECK (position >= 0),
    child_id  TEXT    NOT NULL REFERENCES agents(id),
    condition TEXT    CHECK (condition IS NULL OR json_valid(condition)),
    PRIMARY KEY (parent_id, position)
);

CREATE INDEX IF NOT EXISTS idx_agent_children_child_id ON agent_children(child_id);

CREATE TABLE IF NOT EXISTS tool_servers (
    id     TEXT PRIMARY KEY
           CHECK (id != '' AND id NOT GLOB '*[^a-zA-Z0-9_-]*'),
    kind   TEXT NOT NULL
           CHECK (kind IN ('python', 'mcp', 'sql')),
    config TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(config) AND json_type(config) = 'object')
);

CREATE TABLE IF NOT EXISTS tools (
    server_id    TEXT NOT NULL REFERENCES tool_servers(id),
    name         TEXT NOT NULL
                 CHECK (name != '' AND name NOT GLOB '*[^a-zA-Z0-9_-]*'),
    description  TEXT NOT NULL DEFAULT '',
    input_schema TEXT NOT NULL DEFAULT '{"type":"object","properties":{}}'
                 CHECK (json_valid(input_schema) AND json_type(input_schema) = 'object'),
    body         TEXT,
    PRIMARY KEY (server_id, name)
);

-- tool_name = NULL binds every tool registered/discovered under server_id.
-- Non-MCP catalog membership is enforced in views.sql so MCP servers need no pre-populated tools rows.
CREATE TABLE IF NOT EXISTS agent_tools (
    agent_id  TEXT NOT NULL REFERENCES agents(id),
    server_id TEXT NOT NULL REFERENCES tool_servers(id),
    tool_name TEXT
              CHECK (tool_name IS NULL OR (tool_name != '' AND tool_name NOT GLOB '*[^a-zA-Z0-9_-]*'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_tools_binding
    ON agent_tools(agent_id, server_id, COALESCE(tool_name, ''));

CREATE TABLE IF NOT EXISTS agent_subagents (
    agent_id    TEXT NOT NULL REFERENCES agents(id),
    subagent_id TEXT NOT NULL REFERENCES agents(id),
    PRIMARY KEY (agent_id, subagent_id)
);

CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id    TEXT    NOT NULL REFERENCES agents(id),
    session_id  TEXT    CHECK (session_id IS NULL OR session_id != ''),
    status      TEXT    NOT NULL DEFAULT 'running'
                CHECK (status IN ('running', 'done', 'failed', 'limit', 'stuck', 'suspended', 'cancelled')),
    input       TEXT    NOT NULL DEFAULT '{}'
                CHECK (json_valid(input) AND json_type(input) = 'object'),
    result      TEXT    CHECK (result IS NULL OR json_valid(result)),
    usage       TEXT    NOT NULL DEFAULT '{"tokens":0,"input_tokens":0,"output_tokens":0,"cost_usd":0.0,"wall_ms":0}' CHECK (json_valid(usage)),
    definitions TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(definitions)),
    messages    TEXT    CHECK (messages IS NULL OR (json_valid(messages) AND json_type(messages) = 'array')),
    started_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_session_agent
    ON runs(session_id, agent_id, id DESC)
    WHERE session_id IS NOT NULL;

-- Durable effect journal written by sys() as each effect completes; powers idempotency and replay.
CREATE TABLE IF NOT EXISTS effects (
    run_id     INTEGER NOT NULL REFERENCES runs(id),
    effect_id  TEXT    NOT NULL
               CHECK (effect_id != '' AND effect_id NOT GLOB '*[^a-zA-Z0-9_-]*'),
    op         TEXT    NOT NULL,
    args       TEXT    NOT NULL CHECK (json_valid(args)),
    completion TEXT    NOT NULL CHECK (json_valid(completion)),
    created_at TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (run_id, effect_id)
);

CREATE TABLE IF NOT EXISTS trace (
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    tick        INTEGER NOT NULL,
    seq         INTEGER NOT NULL,
    status      TEXT    NOT NULL,
    phase       TEXT    NOT NULL,
    active_task TEXT,
    tasks       TEXT    CHECK (tasks IS NULL OR json_valid(tasks)),
    contexts    TEXT    CHECK (contexts IS NULL OR json_valid(contexts)),
    pending     TEXT    CHECK (pending IS NULL OR json_valid(pending)),
    completions TEXT    CHECK (completions IS NULL OR json_valid(completions)),
    usage       TEXT    CHECK (usage IS NULL OR json_valid(usage)),
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (run_id, tick)
);

INSERT OR IGNORE INTO settings (key, value) VALUES ('max_ticks', '500');
INSERT OR IGNORE INTO settings (key, value) VALUES ('max_world_bytes', '4194304');
INSERT OR IGNORE INTO settings (key, value) VALUES ('max_tool_output_chars', '16000');
INSERT OR IGNORE INTO settings (key, value) VALUES ('trace_level', 'steps');
INSERT OR IGNORE INTO settings (key, value) VALUES ('effect_timeout_s', '60');
INSERT OR IGNORE INTO settings (key, value) VALUES ('llm_max_retries', '0');

-- Checked by host/db.py on open to fail fast on incompatible schema versions.
PRAGMA user_version = 4;
