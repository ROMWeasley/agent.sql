"""Pooled stdio `mcp.call` and one-shot `tools.list` handlers for MCP servers."""

import json
import threading
from typing import Any

from agent_sql.handlers.mcp_stdio import (
    DEFAULT_MCP_TIMEOUT_S,
    McpProtocolError,
    StdioMcpSession,
    build_child_env,
    canonical_json,
    compute_deadline,
    is_cancelled,
    parse_mcp_config,
)
from agent_sql.handlers.tool_schema import SAFE_NAME_RE
from agent_sql.host.batch import current_item_cancel

__all__ = ["DEFAULT_MCP_TIMEOUT_S", "McpToolHandler", "McpToolsListHandler"]

_MAX_LIST_PAGES = 100


def _format_content_text(content: Any) -> str | None:
    if (
        isinstance(content, list)
        and content
        and all(
            isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
            for b in content
        )
    ):
        return "\n".join(b["text"] for b in content)
    return None


def _format_call_result(result: Any) -> dict[str, Any]:
    """Unwrap an MCP `tools/call` result into a strict-JSON completion envelope."""
    if not isinstance(result, dict):
        return {"ok": False, "error": "MCP tools/call result must be a JSON object"}
    if result.get("isError") is True:
        text = _format_content_text(result.get("content"))
        if text is not None:
            return {"ok": False, "error": text}
        try:
            err_json = canonical_json(result.get("content", result))
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"Non-JSON MCP error payload: {exc}"}
        return {"ok": False, "error": err_json}

    if "structuredContent" in result and result["structuredContent"] is not None:
        value = result["structuredContent"]
    else:
        text = _format_content_text(result.get("content"))
        if text is not None:
            value = text
        elif isinstance(result.get("content"), list):
            value = result["content"]
        else:
            value = result
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"Non-JSON MCP tool result: {exc}"}
    return {"ok": True, "value": value}


class McpToolHandler:
    """Pooled per-run stdio `mcp.call` handler returning errors as data."""

    def __init__(
        self,
        *,
        timeout_s: float = DEFAULT_MCP_TIMEOUT_S,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._timeout_s = timeout_s
        self._cancel_event = cancel_event
        self._pool_lock = threading.Lock()
        self._sessions: dict[tuple[str, str], StdioMcpSession] = {}

    def _get_session(
        self, key: tuple[str, str], command: list[str], cwd: str | None, env_vars: list[str]
    ) -> StdioMcpSession:
        stale: StdioMcpSession | None = None
        with self._pool_lock:
            existing = self._sessions.get(key)
            if existing is not None and existing.is_alive():
                return existing
            stale = existing
            session = StdioMcpSession(command, cwd, build_child_env(env_vars))
            self._sessions[key] = session
        if stale is not None:
            stale.close()
        return session

    def _evict_session(self, key: tuple[str, str], session: StdioMcpSession) -> None:
        with self._pool_lock:
            if self._sessions.get(key) is session:
                del self._sessions[key]
        session.close()

    def close(self) -> None:
        """Close all pooled MCP subprocess sessions."""
        with self._pool_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.close()

    def __enter__(self) -> "McpToolHandler":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Execute one `mcp.call` effect against a pooled stdio MCP session, never raising."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "mcp.call args must be an object"}
        server = args.get("server")
        name = args.get("name")
        raw_arguments = args.get("arguments", {})
        if not isinstance(server, str) or not server:
            return {"ok": False, "error": "mcp.call requires a non-empty 'server'"}
        if not isinstance(name, str) or not SAFE_NAME_RE.fullmatch(name):
            return {"ok": False, "error": "mcp.call requires a valid tool 'name'"}
        if not isinstance(raw_arguments, dict):
            return {"ok": False, "error": "mcp.call 'arguments' must be an object"}

        try:
            command, cwd, env_vars, timeout_s = parse_mcp_config(
                args.get("config"), self._timeout_s
            )
            key = (server, canonical_json(args.get("config")))
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

        cancels = (self._cancel_event, current_item_cancel())
        if is_cancelled(*cancels):
            return {"ok": False, "error": "cancelled"}
        deadline = compute_deadline(timeout_s)
        session: StdioMcpSession | None = None
        try:
            session = self._get_session(key, command, cwd, env_vars)
            session.ensure_initialized(deadline, cancels)
            result = session.request(
                "tools/call", {"name": name, "arguments": raw_arguments}, deadline, cancels
            )
            return _format_call_result(result)
        except McpProtocolError as exc:
            # Protocol-level errors leave the JSON-RPC stream intact; keep the pooled session.
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            if session is not None:
                self._evict_session(key, session)
            msg = "timeout" if isinstance(exc, TimeoutError) else str(exc)
            return {"ok": False, "error": msg}


class McpToolsListHandler:
    """One-shot stdio `tools.list` handler used by SQL MCP discovery."""

    def __init__(
        self,
        *,
        timeout_s: float = DEFAULT_MCP_TIMEOUT_S,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._timeout_s = timeout_s
        self._cancel_event = cancel_event

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Connect, paginate `tools/list`, validate tool names, and close the session."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "tools.list args must be an object"}
        try:
            command, cwd, env_vars, timeout_s = parse_mcp_config(
                args.get("config"), self._timeout_s
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        cancels = (self._cancel_event, current_item_cancel())
        if is_cancelled(*cancels):
            return {"ok": False, "error": "cancelled"}
        deadline = compute_deadline(timeout_s)
        session: StdioMcpSession | None = None
        try:
            session = StdioMcpSession(command, cwd, build_child_env(env_vars))
            session.ensure_initialized(deadline, cancels)
            tools: list[dict[str, Any]] = []
            cursor: str | None = None
            for _ in range(_MAX_LIST_PAGES):
                params = {"cursor": cursor} if cursor is not None else {}
                result = session.request("tools/list", params, deadline, cancels)
                if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
                    return {"ok": False, "error": "MCP tools/list response missing 'tools' list"}
                for item in result["tools"]:
                    if not isinstance(item, dict):
                        return {"ok": False, "error": "MCP tool entry must be an object"}
                    name = item.get("name")
                    if not isinstance(name, str) or not SAFE_NAME_RE.fullmatch(name):
                        return {"ok": False, "error": f"Invalid MCP tool name: {name!r}"}
                    schema = item.get("inputSchema")
                    if schema is not None and not isinstance(schema, dict):
                        return {
                            "ok": False,
                            "error": f"MCP tool {name!r} inputSchema must be an object",
                        }
                    desc = item.get("description")
                    default_schema = {"type": "object", "properties": {}}
                    tools.append(
                        {
                            "name": name,
                            "description": desc if isinstance(desc, str) else "",
                            "inputSchema": schema if schema is not None else default_schema,
                        }
                    )
                next_cursor = result.get("nextCursor")
                if not isinstance(next_cursor, str) or not next_cursor:
                    json.dumps(tools, allow_nan=False)
                    return {"ok": True, "value": tools}
                cursor = next_cursor
            return {"ok": False, "error": f"MCP tools/list exceeded {_MAX_LIST_PAGES} pages"}
        except Exception as exc:
            msg = "timeout" if isinstance(exc, TimeoutError) else str(exc)
            return {"ok": False, "error": msg}
        finally:
            if session is not None:
                session.close()
