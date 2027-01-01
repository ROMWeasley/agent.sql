#!/usr/bin/env bash
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
cd "$REPO_ROOT"

MODE="${1:-mock}"
PORT="${MOCK_LLM_PORT:-8765}"
MCP_PORT="${MCP_PORT:-8766}"
DB="$(mktemp -t agent_sql_demo04_XXXXXX.db)"
MOCK_PID=""
MCP_PID=""

cleanup() {
    if [[ -n "$MOCK_PID" ]]; then
        kill "$MOCK_PID" 2>/dev/null || true
        wait "$MOCK_PID" 2>/dev/null || true
    fi
    if [[ -n "$MCP_PID" ]]; then
        kill "$MCP_PID" 2>/dev/null || true
        wait "$MCP_PID" 2>/dev/null || true
    fi
    rm -f "$DB" "${DB}-wal" "${DB}-shm"
}
trap cleanup EXIT

run() { printf '\n\033[1;34m$ %s\033[0m\n' "$*"; "$@"; }

wait_health() {
    uv run python - "$1" "$2" <<'PY'
import sys, time, urllib.request
url, label = f"http://127.0.0.1:{sys.argv[1]}/health", sys.argv[2]
for _ in range(50):
    try:
        with urllib.request.urlopen(url, timeout=0.2) as resp:
            if resp.status == 200:
                sys.exit(0)
    except OSError:
        time.sleep(0.1)
sys.exit(f"{label} failed to start")
PY
}

if [[ "$MODE" == "--live" ]]; then
    MODEL_SQL="examples/models.sql"
else
    MODEL_SQL="examples/models_mock.sql"
    uv run python examples/mock_llm.py --port "$PORT" &
    MOCK_PID=$!
    wait_health "$PORT" "mock_llm.py"
fi

uv run python "$DEMO_DIR/mcp_server.py" --port "$MCP_PORT" &
MCP_PID=$!
wait_health "$MCP_PORT" "mcp_server.py"

run uv run agent-sql --db "$DB" sql -f "$MODEL_SQL"
if [[ "$MODE" != "--live" && "$PORT" != "8765" ]]; then
    run uv run agent-sql --db "$DB" sql \
        "UPDATE models SET base_url = 'http://127.0.0.1:${PORT}/v1' WHERE id IN ('default', 'strong');"
fi
run uv run agent-sql --db "$DB" sql -f "$DEMO_DIR/workflow.sql"
if [[ "$MCP_PORT" != "8766" ]]; then
    run uv run agent-sql --db "$DB" sql \
        "UPDATE tool_servers SET config = json_set(config, '$.url', 'http://127.0.0.1:${MCP_PORT}/mcp') WHERE id = 'ops_mcp';"
fi
run uv run agent-sql --db "$DB" check
run uv run agent-sql --db "$DB" run ops_assistant \
    '{"service": "checkout-api", "symptom": "Elevated 502 errors after deploy"}' --stream
run uv run agent-sql --db "$DB" trace
