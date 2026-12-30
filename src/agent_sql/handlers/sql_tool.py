"""Sandboxed read-only SQLite tool handler (`sql.query`)."""

import base64
import json
import math
import sqlite3
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from agent_sql.handlers.tool_schema import SAFE_NAME_RE

DEFAULT_ALLOWED_TABLES: frozenset[str] = frozenset(
    {"runs", "trace", "effects", "run_summary", "trace_timeline"}
)
_BUILTIN_READ_VTABS: frozenset[str] = frozenset({"json_each", "json_tree"})
_DENIED_FUNCTIONS: frozenset[str] = frozenset({"load_extension", "zeroblob", "randomblob"})
_TYPE_CHECKS: dict[str, Any] = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}

DEFAULT_MAX_ROWS = 100
DEFAULT_MAX_BYTES = 65_536
DEFAULT_TIMEOUT_S = 5.0
_PROGRESS_N = 1000


def _opt_positive_int(config: dict[str, Any], key: str, default: int) -> int:
    val = config.get(key)
    if val is None:
        return default
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    raise ValueError(f"sql.query config.{key} must be a positive integer")


def _parse_config(
    raw_config: Any,
    *,
    default_max_rows: int,
    default_max_bytes: int,
    default_timeout_s: float,
) -> tuple[frozenset[str], int, int, float]:
    """Validate and resolve `tool_servers.config` for a `sql.query` invocation."""
    if raw_config is None:
        config: dict[str, Any] = {}
    elif isinstance(raw_config, dict):
        config = raw_config
    else:
        raise ValueError("sql.query config must be a JSON object")

    raw_tables = config.get("allowed_tables")
    if raw_tables is None:
        allowed_tables = DEFAULT_ALLOWED_TABLES
    else:
        if not isinstance(raw_tables, list):
            raise ValueError("sql.query config.allowed_tables must be a list of identifiers")
        normalized: set[str] = set()
        for entry in raw_tables:
            if (
                not isinstance(entry, str)
                or not SAFE_NAME_RE.fullmatch(entry)
                or entry.lower().startswith("sqlite_")
            ):
                raise ValueError(f"Invalid sql.query allowed_tables entry: {entry!r}")
            normalized.add(entry.lower())
        allowed_tables = frozenset(normalized)

    max_rows = _opt_positive_int(config, "max_rows", default_max_rows)
    max_bytes = _opt_positive_int(config, "max_bytes", default_max_bytes)

    raw_timeout = config.get("timeout_s")
    if raw_timeout is None:
        timeout_s = default_timeout_s
    elif (
        isinstance(raw_timeout, (int, float))
        and not isinstance(raw_timeout, bool)
        and math.isfinite(float(raw_timeout))
        and float(raw_timeout) > 0.0
    ):
        timeout_s = float(raw_timeout)
    else:
        raise ValueError("sql.query config.timeout_s must be a positive number")

    return allowed_tables, max_rows, max_bytes, timeout_s


def _validate_prop(key: str, value: Any, schema: dict[str, Any]) -> None:
    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        candidates = [raw_type]
    elif isinstance(raw_type, list) and all(isinstance(t, str) for t in raw_type):
        candidates = raw_type
    else:
        candidates = []
    valid = [t for t in candidates if t in _TYPE_CHECKS]
    if valid and not any(_TYPE_CHECKS[t](value) for t in valid):
        raise ValueError(f"Argument {key!r} must be {' | '.join(valid)}")

    enum = schema.get("enum")
    if isinstance(enum, list) and not any(type(value) is type(m) and value == m for m in enum):
        raise ValueError(f"Argument {key!r} must be one of {enum!r}")


def _prepare_arguments(raw_args: Any, input_schema: Any) -> dict[str, Any]:
    """Validate arguments against a JSON Schema subset and serialize containers for SQLite."""
    if raw_args is None:
        args: dict[str, Any] = {}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        raise ValueError("sql.query arguments must be an object")

    if isinstance(input_schema, dict):
        for req in input_schema.get("required") or ():
            if isinstance(req, str) and req not in args:
                raise ValueError(f"Missing required argument {req!r}")
        raw_props = input_schema.get("properties")
        props = raw_props if isinstance(raw_props, dict) else {}
        if input_schema.get("additionalProperties") is False:
            for key in args:
                if key not in props:
                    raise ValueError(f"Unexpected argument {key!r}")
        for key, value in args.items():
            if isinstance(props.get(key), dict):
                _validate_prop(key, value, props[key])

    binds: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Argument {key!r} must be a finite number")
        if value is None or isinstance(value, (bool, int, float, str)):
            binds[key] = value
        elif isinstance(value, (dict, list)):
            try:
                binds[key] = json.dumps(value, separators=(",", ":"), allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Argument {key!r} is not JSON-serializable: {exc}") from exc
        else:
            raise ValueError(f"Argument {key!r} has unsupported type {type(value).__name__}")
    return binds


def _make_authorizer(
    allowed_tables: frozenset[str],
    blocked_names: frozenset[str] = frozenset(),
) -> Any:
    """Restrict reads to `allowed_tables` without trusting the spoofable `source` arg."""

    def _authorize(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        _source: str | None,
    ) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or "").lower() in _DENIED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            # Never trust `_source`: CTEs shadowing view names pass the CTE name there.
            if dbname not in ("main", None) or not isinstance(arg1, str):
                return sqlite3.SQLITE_DENY
            table = arg1.lower()
            if table.startswith("sqlite_") or table.startswith("pragma_"):
                return sqlite3.SQLITE_DENY
            if table in allowed_tables or table in _BUILTIN_READ_VTABS:
                return sqlite3.SQLITE_OK
            # Columnless CTE scans (e.g. `WITH RECURSIVE c ... SELECT COUNT(*) FROM c`)
            # emit (SQLITE_READ, '<cte>', '', None, None); block real schema/vtab names.
            if dbname is None and arg2 == "" and table not in blocked_names:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return _authorize


def _unique_columns(description: Sequence[tuple[Any, ...]]) -> list[str]:
    seen: dict[str, int] = {}
    columns: list[str] = []
    for col in description:
        base = str(col[0])
        count = seen.get(base, 0) + 1
        seen[base] = count
        columns.append(base if count == 1 else f"{base}_{count}")
    return columns


class SqlToolHandler:
    """Executes read-only `sql.query` effects on an isolated, authorizer-restricted connection."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_rows: int = DEFAULT_MAX_ROWS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._db_path = db_path
        self._timeout_s = timeout_s
        self._max_rows = max_rows
        self._max_bytes = max_bytes
        self._cancel_event = cancel_event

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Run one `sql.query` effect on a fresh read-only connection, never raising."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "sql.query args must be an object"}
        if str(self._db_path) == ":memory:":
            return {"ok": False, "error": "sql.query requires a file-backed database"}
        sql = args.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            return {"ok": False, "error": "sql.query requires a non-empty SQL body"}

        try:
            allowed_tables, max_rows, max_bytes, timeout_s = _parse_config(
                args.get("config"),
                default_max_rows=self._max_rows,
                default_max_bytes=self._max_bytes,
                default_timeout_s=self._timeout_s,
            )
            bind_params = _prepare_arguments(args.get("arguments"), args.get("input_schema"))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        if self._cancel_event is not None and self._cancel_event.is_set():
            return {"ok": False, "error": "cancelled"}

        uri = f"{Path(self._db_path).resolve().as_uri()}?mode=ro"
        conn: sqlite3.Connection | None = None
        cur: sqlite3.Cursor | None = None
        abort_reason: str | None = None
        deadline = time.monotonic() + timeout_s

        def _progress() -> int:
            nonlocal abort_reason
            if self._cancel_event is not None and self._cancel_event.is_set():
                abort_reason = "cancelled"
                return 1
            if time.monotonic() >= deadline:
                abort_reason = "sql.query timeout"
                return 1
            return 0

        try:
            conn = sqlite3.connect(uri, uri=True, isolation_level=None)
            # Configure pragmas/limits before installing the authorizer (which denies PRAGMAs).
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA temp_store = FILE")
            conn.execute("PRAGMA busy_timeout = 2000")
            if hasattr(conn, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_LENGTH"):
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, max(max_bytes * 4, 1_048_576))

            # Pin a read-only WAL snapshot so `blocked_names` cannot race concurrent DDL.
            conn.execute("BEGIN")
            schema_objects = {
                row[0].lower()
                for row in conn.execute(
                    "SELECT name FROM sqlite_schema WHERE type IN ('table', 'view')"
                ).fetchall()
                if isinstance(row[0], str)
            }
            vtab_modules = {
                row[0].lower()
                for row in conn.execute("PRAGMA module_list").fetchall()
                if isinstance(row[0], str)
            }
            blocked_names = frozenset(schema_objects | vtab_modules)

            conn.set_progress_handler(_progress, _PROGRESS_N)
            conn.set_authorizer(_make_authorizer(allowed_tables, blocked_names))
            cur = conn.execute(sql, bind_params)
            if cur.description is None:
                return {"ok": False, "error": "sql.query statement must return rows"}

            columns = _unique_columns(cur.description)
            rows: list[dict[str, Any]] = []
            bytes_used = 0
            truncated = False
            while (raw_row := cur.fetchone()) is not None:
                if len(rows) == max_rows:
                    truncated = True
                    break
                row_dict = {
                    col: base64.b64encode(bytes(val)).decode("ascii")
                    if isinstance(val, (bytes, bytearray, memoryview))
                    else val
                    for col, val in zip(columns, raw_row, strict=True)
                }
                row_bytes = len(
                    json.dumps(row_dict, separators=(",", ":"), allow_nan=False).encode("utf-8")
                )
                if bytes_used + row_bytes > max_bytes:
                    if not rows:
                        return {
                            "ok": False,
                            "error": f"sql.query first row exceeds max_bytes limit ({max_bytes})",
                        }
                    truncated = True
                    break
                rows.append(row_dict)
                bytes_used += row_bytes

            return {
                "ok": True,
                "value": {
                    "columns": columns,
                    "rows": rows,
                    "row_count": len(rows),
                    "truncated": truncated,
                },
            }
        except Exception as exc:
            if abort_reason is not None:
                return {"ok": False, "error": abort_reason}
            is_op_err = isinstance(exc, sqlite3.OperationalError)
            prefix = "SQLite error" if is_op_err else type(exc).__name__
            return {"ok": False, "error": f"{prefix}: {exc}"}
        finally:
            if conn is not None:
                with suppress(Exception):
                    conn.set_progress_handler(None, 0)
                    conn.set_authorizer(None)
                with suppress(Exception):
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
            if cur is not None:
                with suppress(Exception):
                    cur.close()
            if conn is not None:
                with suppress(Exception):
                    conn.close()
