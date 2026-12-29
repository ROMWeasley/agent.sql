"""SQL-driven MCP tool discovery outside the kernel loop (`discover.sql`)."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from agent_sql.handlers.mcp import DEFAULT_MCP_TIMEOUT_S, McpToolsListHandler
from agent_sql.host.db import KERNEL_DIR
from agent_sql.host.sys import EffectHandler


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Outcome of a batched SQL MCP discovery run."""

    discovered: list[tuple[str, str]]
    errors: dict[str, str]


def discover_mcp_tools(
    conn: sqlite3.Connection,
    *,
    server_id: str | None = None,
    agent_id: str | None = None,
    handler: EffectHandler | None = None,
    timeout_s: float = DEFAULT_MCP_TIMEOUT_S,
) -> DiscoveryResult:
    """Run `discover.sql` via a one-shot `sys()` UDF and optionally bind tools to `agent_id`."""
    if server_id is not None:
        row = conn.execute(
            "SELECT kind FROM tool_servers WHERE id = ?", (server_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown tool server: {server_id}")
        if row[0] != "mcp":
            raise ValueError(f"Tool server {server_id!r} has kind {row[0]!r}, expected 'mcp'")

    if agent_id is not None:
        agent_row = conn.execute("SELECT 1 FROM agents WHERE id = ?", (agent_id,)).fetchone()
        if agent_row is None:
            raise ValueError(f"Unknown agent: {agent_id}")

    list_handler = handler if handler is not None else McpToolsListHandler(timeout_s=timeout_s)
    errors: dict[str, str] = {}

    def _sys(pending_json: str) -> str:
        results: dict[str, Any] = {}
        for eff in json.loads(pending_json):
            eff_id = eff.get("id")
            args = eff.get("args")
            srv = args.get("server") if isinstance(args, dict) else None
            if not isinstance(eff_id, str) or not eff_id:
                continue
            try:
                raw = list_handler(args if isinstance(args, dict) else {})
            except Exception as exc:
                raw = {"ok": False, "error": str(exc)}
            if not isinstance(raw, dict) or raw.get("ok") is not True:
                err_msg = (
                    str(raw.get("error", "tools.list failed"))
                    if isinstance(raw, dict)
                    else "tools.list returned invalid completion"
                )
                errors[str(srv or eff_id)] = err_msg
                results[eff_id] = {"ok": False, "error": err_msg}
            else:
                results[eff_id] = raw
        return json.dumps(results, allow_nan=False)

    discover_sql = (KERNEL_DIR / "discover.sql").read_text(encoding="utf-8")
    conn.create_function("sys", 1, _sys)
    try:
        with closing(conn.execute(discover_sql, {"server_id": server_id})) as cur:
            discovered = [(str(r[0]), str(r[1])) for r in cur.fetchall()]
    finally:
        # Remove the temporary UDF so the connection doesn't retain impure `sys()` afterward.
        conn.create_function("sys", 1, None)

    if agent_id is not None and discovered:
        conn.executemany(
            "INSERT OR IGNORE INTO agent_tools (agent_id, server_id, tool_name) VALUES (?, ?, ?)",
            [(agent_id, srv, name) for srv, name in discovered],
        )

    return DiscoveryResult(discovered=discovered, errors=errors)
