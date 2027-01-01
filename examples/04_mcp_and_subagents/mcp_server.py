"""Minimal stdlib Streamable HTTP MCP server simulating a service controller (zero deps)."""

from __future__ import annotations

import argparse
import json
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_BODY_BYTES = 1_048_576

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


class _McpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    sessions: set[str]
    sessions_lock: threading.Lock


class _McpHandler(BaseHTTPRequestHandler):
    server: _McpServer

    def _send_json(
        self, code: int, payload: dict[str, Any], *, extra_headers: dict[str, str] | None = None
    ) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_empty(self, code: int) -> None:
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"ok": True})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/mcp":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "invalid Content-Length"})
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "request body too large"})
            return
        try:
            msg = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json(400, {"error": "invalid JSON"})
            return
        if not isinstance(msg, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        method, msg_id = msg.get("method"), msg.get("id")
        if method == "initialize":
            sid = uuid.uuid4().hex
            with self.server.sessions_lock:
                self.server.sessions.add(sid)
            self._send_json(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {"name": "ops_mcp", "version": "1.0.0"},
                        "capabilities": {"tools": {}},
                    },
                },
                extra_headers={"Mcp-Session-Id": sid},
            )
            return

        sid = self.headers.get("Mcp-Session-Id")
        with self.server.sessions_lock:
            valid_session = sid is not None and sid in self.server.sessions
        if not valid_session:
            self._send_json(
                400,
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32000, "message": "Missing or invalid Mcp-Session-Id"},
                },
            )
            return

        if method == "notifications/initialized":
            self._send_empty(202)
            return
        if method == "tools/list":
            self._send_json(200, {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}})
            return
        if method == "tools/call":
            params = msg.get("params") or {}
            res = _handle_call(str(params.get("name", "")), params.get("arguments") or {})
            self._send_json(200, {"jsonrpc": "2.0", "id": msg_id, "result": res})
            return

        self._send_json(
            200,
            {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": "nope"}},
        )

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def _make_server(host: str, port: int) -> _McpServer:
    server = _McpServer((host, port), _McpHandler)
    server.sessions = set()
    server.sessions_lock = threading.Lock()
    return server


@contextmanager
def start_mcp_server(host: str = "127.0.0.1", port: int = 0) -> Iterator[str]:
    """Run the Streamable HTTP MCP server in a daemon thread and yield its `/mcp` URL."""
    server = _make_server(host, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        actual_port = server.server_address[1]
        yield f"http://{host}:{actual_port}/mcp"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main() -> None:
    """Serve Streamable HTTP MCP JSON-RPC 2.0 requests until interrupted."""
    parser = argparse.ArgumentParser(description="Demo Streamable HTTP MCP server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    server = _make_server(args.host, args.port)
    print(f"[ops-mcp] listening on http://{args.host}:{server.server_address[1]}/mcp", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
