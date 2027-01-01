#!/usr/bin/env bash
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
cd "$REPO_ROOT"

MODE="${1:-mock}"
PORT="${MOCK_LLM_PORT:-8765}"
DB="$(mktemp -t agent_sql_demo03_XXXXXX.db)"
MOCK_PID=""

cleanup() {
    if [[ -n "$MOCK_PID" ]]; then
        kill "$MOCK_PID" 2>/dev/null || true
        wait "$MOCK_PID" 2>/dev/null || true
    fi
    rm -f "$DB" "${DB}-wal" "${DB}-shm"
}
trap cleanup EXIT

run() { printf '\n\033[1;34m$ %s\033[0m\n' "$*"; "$@"; }

if [[ "$MODE" == "--live" ]]; then
    MODEL_SQL="examples/models.sql"
else
    MODEL_SQL="examples/models_mock.sql"
    uv run python examples/mock_llm.py --port "$PORT" &
    MOCK_PID=$!
    uv run python - "$PORT" <<'PY'
import sys, time, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/health"
for _ in range(50):
    try:
        with urllib.request.urlopen(url, timeout=0.2) as resp:
            if resp.status == 200:
                sys.exit(0)
    except OSError:
        time.sleep(0.1)
sys.exit("mock_llm.py failed to start")
PY
fi

run uv run agent-sql --db "$DB" sql -f "$MODEL_SQL"
if [[ "$MODE" != "--live" && "$PORT" != "8765" ]]; then
    run uv run agent-sql --db "$DB" sql \
        "UPDATE models SET base_url = 'http://127.0.0.1:${PORT}/v1' WHERE id IN ('default', 'strong');"
fi
run uv run agent-sql --db "$DB" sql -f "examples/01_draft_review_loop/workflow.sql"
run uv run agent-sql --db "$DB" sql -f "$DEMO_DIR/workflow.sql"
run uv run agent-sql --db "$DB" check
run uv run agent-sql --db "$DB" run draft_review \
    '{"topic": "Dark mode support and keyboard shortcuts for a markdown note app"}'
run uv run agent-sql --db "$DB" run inspector \
    "Which runs have happened so far, and what is the effect breakdown?" \
    --session audit-1 --stream
run uv run agent-sql --db "$DB" run inspector \
    "Give a one-sentence takeaway from those numbers." \
    --session audit-1 --stream
run uv run agent-sql --db "$DB" sql \
    "SELECT run_id, agent_id, session_id, status, ticks, effect_count, tokens, wall_ms FROM run_summary WHERE session_id = 'audit-1' ORDER BY run_id DESC;"
run uv run agent-sql --db "$DB" trace
