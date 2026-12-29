"""Stateless Python @tool decorator, ToolRegistry, and py.call handler."""

import json
import sqlite3
from collections.abc import Callable, Iterable
from typing import Any

from agent_sql.handlers.tool_schema import (
    SAFE_NAME_RE,
    ToolSpec,
    build_tool_spec,
    validate_arguments,
    validate_identifier,
)

__all__ = ["SAFE_NAME_RE", "ToolRegistry", "ToolSpec", "make_py_call_handler", "tool"]


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Decorate a typed Python function as an agent.sql tool, attaching `__tool_spec__`."""

    def _decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        spec = build_tool_spec(target, name=name, description=description)
        target.__tool_spec__ = spec  # type: ignore[attr-defined]
        return target

    if fn is not None:
        return _decorate(fn)
    return _decorate


class ToolRegistry:
    """In-memory Python tool catalog that syncs rows to SQLite and handles `py.call` effects."""

    def __init__(self) -> None:
        """Create an empty Python tool registry keyed by `(server_id, tool_name)`."""
        self._tools: dict[tuple[str, str], ToolSpec] = {}

    def register(
        self,
        fn: Callable[..., Any],
        *,
        server_id: str = "python",
        name: str | None = None,
        description: str | None = None,
    ) -> ToolSpec:
        """Register a `@tool`-decorated or plain typed function under `server_id`."""
        srv = validate_identifier(server_id, "server_id")
        existing = getattr(fn, "__tool_spec__", None)
        if isinstance(existing, ToolSpec) and name is None and description is None:
            spec = existing
        else:
            spec = build_tool_spec(fn, name=name, description=description)

        key = (srv, spec.name)
        if key in self._tools:
            raise ValueError(f"Duplicate tool registration for {srv}.{spec.name}")
        self._tools[key] = spec
        return spec

    def sync_to_db(self, conn: sqlite3.Connection, *, agent_id: str | None = None) -> None:
        """Upsert `tool_servers` and `tools` rows and optionally bind them to `agent_id`."""
        servers = sorted({srv for srv, _ in self._tools})
        for srv in servers:
            row = conn.execute(
                "SELECT kind FROM tool_servers WHERE id = ?",
                (srv,),
            ).fetchone()
            if row is not None and row[0] != "python":
                raise ValueError(
                    f"Tool server {srv!r} already exists with kind {row[0]!r}"
                )
        for srv in servers:
            conn.execute(
                "INSERT OR IGNORE INTO tool_servers (id, kind) VALUES (?, 'python')",
                (srv,),
            )

        for (srv, _), spec in sorted(self._tools.items()):
            conn.execute(
                """
                INSERT INTO tools (server_id, name, description, input_schema)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(server_id, name) DO UPDATE SET
                    description = excluded.description,
                    input_schema = excluded.input_schema
                """,
                (srv, spec.name, spec.description, json.dumps(spec.input_schema)),
            )
            if agent_id is not None:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO agent_tools (agent_id, server_id, tool_name)
                    VALUES (?, ?, ?)
                    """,
                    (agent_id, srv, spec.name),
                )

    def _resolve(self, server: Any, name: Any) -> ToolSpec | str:
        """Resolve `(server, name)` to a ToolSpec, or return an error message string."""
        if not isinstance(name, str) or not name:
            return "py.call requires a non-empty tool 'name'"
        if server is not None:
            if not isinstance(server, str) or not server:
                return "py.call 'server' must be a non-empty string when provided"
            spec = self._tools.get((server, name))
            if spec is None:
                return f"Unknown python tool: {server}.{name}"
            return spec

        matches = [spec for (srv, tool_name), spec in self._tools.items() if tool_name == name]
        if not matches:
            return f"Unknown python tool: {name}"
        if len(matches) > 1:
            return f"Ambiguous python tool {name!r}; specify 'server'"
        return matches[0]

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Execute a `py.call` effect, returning errors as data and never raising."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "py.call args must be an object"}

        resolved = self._resolve(args.get("server"), args.get("name"))
        if isinstance(resolved, str):
            return {"ok": False, "error": resolved}

        raw_arguments = args.get("arguments", {})
        validation_err = validate_arguments(resolved, raw_arguments)
        if validation_err is not None:
            return {"ok": False, "error": validation_err}

        try:
            value = resolved.fn(**raw_arguments)
            # Validate strict JSON serializability so sys() never hits encoding/CHECK errors.
            json.dumps(value, allow_nan=False)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        return {"ok": True, "value": value}


def make_py_call_handler(
    tools: Iterable[Callable[..., Any]],
    *,
    server_id: str = "python",
) -> ToolRegistry:
    """Build a ToolRegistry pre-populated with `tools` under `server_id`."""
    registry = ToolRegistry()
    for fn in tools:
        registry.register(fn, server_id=server_id)
    return registry
