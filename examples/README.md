# Examples

Four runnable workflows defined as SQL rows and executed by [kernel.sql](../src/agent_sql/kernel/kernel.sql).

| Example | SQL | Highlights |
|---|---|---|
| [01 - Draft & Review Loop](01_draft_review_loop/README.md) | [workflow.sql](01_draft_review_loop/workflow.sql) | `sequential`, `loop`, `io.emit`, `{key}` templates |
| [02 - Triage, Parallel Review & Map Fan-out](02_triage_and_fanout/README.md) | [workflow.sql](02_triage_and_fanout/workflow.sql) | `router`, `parallel`, `map`, `default`/`strong` models, `$ref` |
| [03 - Self-Inspecting SQL Agent](03_self_inspector/README.md) | [workflow.sql](03_self_inspector/workflow.sql) | Read-only `sql.query` tools, WAL self-inspection, `--session` |
| [04 - MCP Approval Gate & Dynamic Sub-Agents](04_mcp_and_subagents/README.md) | [workflow.sql](04_mcp_and_subagents/workflow.sql) | Streamable HTTP MCP (pure-SQL lazy discovery), `agent_subagents`, `human.ask`, approval `router` |

## Running

```bash
./examples/01_draft_review_loop/run.sh          # offline mock (mock_llm.py + models_mock.sql)
./examples/01_draft_review_loop/run.sh --live   # live LLM (models.sql + API key env var)
```

Set `MOCK_LLM_PORT` if port 8765 is busy.
