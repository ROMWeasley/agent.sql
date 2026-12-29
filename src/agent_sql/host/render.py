"""Deterministic pure-SQL helper UDFs registered on SQLite connections."""

import json
import re
import sqlite3
from typing import Any

# Matches safe dot/index paths matching condition.path / map.config.over (without leading `$.`).
_SAFE_PATH = r"[a-zA-Z0-9_-]+(?:\[[0-9]+\])*(?:\.[a-zA-Z0-9_-]+(?:\[[0-9]+\])*)*"
_PLACEHOLDER_RE = re.compile(rf"\{{{{({_SAFE_PATH})\}}\}}|\{{({_SAFE_PATH})\}}")
_SEGMENT_RE = re.compile(r"([a-zA-Z0-9_-]+)|\[([0-9]+)\]")
_MISSING = object()


def _resolve_path(scope: dict[str, Any], path: str) -> Any:
    """Resolve a validated dot/index path against a dict scope, or return _MISSING."""
    cur: Any = scope
    for match in _SEGMENT_RE.finditer(path):
        key, idx_str = match.group(1), match.group(2)
        if key is not None:
            if not isinstance(cur, dict) or key not in cur:
                return _MISSING
            cur = cur[key]
        else:
            idx = int(idx_str)
            # Restrict indexing to lists so strings are never sliced by character.
            if not isinstance(cur, list) or idx >= len(cur):
                return _MISSING
            cur = cur[idx]
    return cur


def render_template(template: str | None, scope_json: str | None) -> str | None:
    """Render {path} placeholders from a JSON object scope in a single pass.

    Supports nested safe paths, {{path}} escaping for literal braces, leaves
    unresolved placeholders and non-path braces intact, and never re-expands
    substituted values.
    """
    if template is None:
        return None
    if not isinstance(template, str):
        template = str(template)
    if "{" not in template:
        return template

    scope: dict[str, Any] = {}
    if isinstance(scope_json, str):
        try:
            parsed = json.loads(scope_json)
            if isinstance(parsed, dict):
                scope = parsed
        except (TypeError, ValueError):
            scope = {}

    def _replace(match: re.Match[str]) -> str:
        escaped = match.group(1)
        if escaped is not None:
            return f"{{{escaped}}}"
        val = _resolve_path(scope, match.group(2))
        if val is _MISSING:
            return match.group(0)
        if isinstance(val, str):
            return val
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"))

    return _PLACEHOLDER_RE.sub(_replace, template)


def register_pure_udfs(conn: sqlite3.Connection) -> None:
    """Register all deterministic pure helper UDFs used by kernel.sql."""
    conn.create_function("render", 2, render_template, deterministic=True)
