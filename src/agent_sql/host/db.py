"""SQLite connection setup, idempotent schema initialization, and WAL helpers."""

import re
import sqlite3
from pathlib import Path

SCHEMA_VERSION = 4
KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernel"
_SQL_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    """Apply per-connection pragmas (foreign keys, disk temp spill, lock timeout, NORMAL sync)."""
    conn.execute("PRAGMA foreign_keys = ON")
    # Spill CTE/subquery temp materializations to disk rather than exhausting RAM.
    conn.execute("PRAGMA temp_store = FILE")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA synchronous = NORMAL")


def validate_db_path(path: str | Path) -> None:
    """Reject empty/whitespace paths before SQLite opens a silent temporary DB."""
    if not str(path).strip():
        raise ValueError("Database path must not be empty")


def connect_db(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Open a SQLite connection with runtime pragmas, without running DDL.

    Separate reader connections (such as the kernel cursor under WAL) use this
    so they never contend for a write lock on an already-initialized database.
    """
    validate_db_path(path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _apply_pragmas(conn)
    return conn


def connect_readonly_db(path: str | Path) -> sqlite3.Connection:
    """Open an existing file-backed DB in read-only mode without running DDL or creating files."""
    validate_db_path(path)
    if str(path) == ":memory:":
        raise ValueError("connect_readonly_db requires a file-backed database path")
    db_path = Path(path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database file not found: {path}")

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA temp_store = FILE")
        conn.execute("PRAGMA busy_timeout = 5000")
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version != SCHEMA_VERSION:
            raise RuntimeError(
                f"Unsupported schema version {version} (expected {SCHEMA_VERSION})"
            )
    except Exception:
        conn.close()
        raise
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Apply pragmas and idempotently ensure the v4 schema and default settings exist."""
    _apply_pragmas(conn)
    # WAL lets readers/writers operate concurrently while the kernel cursor stays open.
    conn.execute("PRAGMA journal_mode = WAL")

    # Fail fast instead of silently mutating an unknown or newer schema version.
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version not in (0, SCHEMA_VERSION):
        raise RuntimeError(
            f"Unsupported schema version {version} (expected 0 or {SCHEMA_VERSION})"
        )

    schema_sql = (KERNEL_DIR / "schema.sql").read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    views_sql = (KERNEL_DIR / "views.sql").read_text(encoding="utf-8")
    conn.executescript(views_sql)


def open_db(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Open a DB connection, safely initializing new DBs while leaving existing data intact."""
    conn = connect_db(path)
    try:
        init_db(conn)
    except Exception:
        conn.close()
        raise
    return conn


def checkpoint_wal(conn: sqlite3.Connection) -> tuple[int, int, int]:
    """Truncate the WAL back to zero bytes; returns (busy, log_frames, checkpointed_frames)."""
    busy, log, checkpointed = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    return int(busy), int(log), int(checkpointed)


def _has_sql_code(text: str) -> bool:
    return bool(_SQL_COMMENT_RE.sub("", text).strip(" \t\r\n;"))


def split_sql_statements(script: str) -> list[str]:
    """Split a SQL script into executable statements via sqlite3.complete_statement()."""
    statements: list[str] = []
    buf = ""
    parts = script.split(";")
    for idx, part in enumerate(parts):
        if idx < len(parts) - 1:
            buf += part + ";"
            if sqlite3.complete_statement(buf):
                if _has_sql_code(buf):
                    statements.append(buf.strip())
                buf = ""
        else:
            buf += part
    if _has_sql_code(buf):
        statements.append(buf.strip())
    return statements
