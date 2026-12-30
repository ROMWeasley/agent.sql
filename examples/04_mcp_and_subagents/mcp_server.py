"""Minimal stdlib stdio MCP server simulating a service controller (zero dependencies)."""

import json
import sys
from typing import Any

TOOLS = [
    {
        "name": "get_service_status",
        "description": "Read-only health status for a service.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "service": {"type": "string", "description": "Service name"},
            },
            "required": ["service"],
        },
    },
    {
        "name": "restart_service",
        "description": "Restart unhealthy pods for a service (write action).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "service": {"type": "string", "description": "Service name"},
            },
            "required": ["service"],
        },
    },
]


def _handle_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    service = str(args.get("service", "")).strip()
    if not service:
        return {"isError": True, "content": [{"type": "text", "text": "service is required"}]}
    if name == "get_service_status":
        return {
            "structuredContent": {
                "service": service,
                "status": "degraded",
                "error_rate": "14.2%",
                "healthy_pods": 1,
                "total_pods": 3,
                "last_deploy": "v2.18.4 (12m ago)",
            }
        }
    if name == "restart_service":
        return {
            "structuredContent": {
                "service": service,
                "restarted": True,
                "healthy_pods": 3,
                "total_pods": 3,
                "status": "healthy",
            }
        }
    return {"isError": True, "content": [{"type": "text", "text": f"unknown tool: {name}"}]}


def main() -> None:
    """Serve JSON-RPC 2.0 MCP messages over stdin/stdout until EOF."""
    for raw in sys.stdin:
        if not raw.strip():
            continue
        msg = json.loads(raw)
        method, msg_id = msg.get("method"), msg.get("id")
        if method == "notifications/initialized":
            continue
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2025-03-26",
                "serverInfo": {"name": "ops_mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            }
            resp: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "result": result}
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
        elif method == "tools/call":
            params = msg.get("params") or {}
            res = _handle_call(str(params.get("name", "")), params.get("arguments") or {})
            resp = {"jsonrpc": "2.0", "id": msg_id, "result": res}
        else:
            resp = {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": "nope"}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
