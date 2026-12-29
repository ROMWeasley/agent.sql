"""Stdlib stdio JSON-RPC 2.0 transport session and config helpers for MCP servers."""

import json
import math
import os
import re
import subprocess
import threading
import time
from collections import deque
from contextlib import suppress
from typing import Any

from agent_sql.host.batch import current_item_deadline

MCP_PROTOCOL_VERSION = "2025-03-26"
DEFAULT_MCP_TIMEOUT_S = 30.0
_MAX_STDERR_BYTES = 4096
_MAX_LINE_BYTES = 4 * 1024 * 1024
_SAFE_ENV_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_BASELINE_ENV_KEYS = frozenset(
    {
        "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "USER", "LOGNAME",
        "LANG", "VIRTUAL_ENV", "PYTHONPATH", "SSL_CERT_FILE", "SSL_CERT_DIR", "SYSTEMROOT",
    }
)


class McpProtocolError(Exception):
    """Raised on a JSON-RPC error response while the stdio session remains healthy."""


def canonical_json(value: Any) -> str:
    """Serialize strict RFC 8259 JSON with sorted keys and compact separators."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_mcp_config(
    raw_config: Any, default_timeout_s: float
) -> tuple[list[str], str | None, list[str], float]:
    """Validate `tool_servers.config` for an MCP stdio server."""
    if not isinstance(raw_config, dict):
        raise ValueError("mcp config must be a JSON object")
    command = raw_config.get("command")
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(part, str) and part and "\x00" not in part for part in command)
    ):
        raise ValueError("mcp config.command must be a non-empty array of non-empty strings")

    raw_cwd = raw_config.get("cwd")
    if raw_cwd is not None and (not isinstance(raw_cwd, str) or not raw_cwd or "\x00" in raw_cwd):
        raise ValueError("mcp config.cwd must be a non-empty string")

    raw_env_vars = raw_config.get("env_vars")
    if raw_env_vars is None:
        env_vars: list[str] = []
    elif isinstance(raw_env_vars, list) and all(
        isinstance(k, str) and _SAFE_ENV_RE.fullmatch(k) for k in raw_env_vars
    ):
        env_vars = list(raw_env_vars)
    else:
        raise ValueError("mcp config.env_vars must be an array of uppercase env var names")

    raw_timeout = raw_config.get("timeout_s")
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
        raise ValueError("mcp config.timeout_s must be a positive number")
    return list(command), raw_cwd, env_vars, timeout_s


def build_child_env(env_vars: list[str]) -> dict[str, str]:
    """Build an isolated child env with safe baseline keys plus allowlisted `env_vars`."""
    env = {
        k: v for k, v in os.environ.items() if k in _BASELINE_ENV_KEYS or k.startswith("LC_")
    }
    for key in env_vars:
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def is_cancelled(*events: threading.Event | None) -> bool:
    """Return True if any provided threading event is set."""
    return any(ev is not None and ev.is_set() for ev in events)


def compute_deadline(timeout_s: float) -> float:
    """Compute a monotonic deadline clamped to any active batch executor deadline."""
    deadline = time.monotonic() + timeout_s
    batch_deadline = current_item_deadline()
    return min(deadline, batch_deadline) if batch_deadline is not None else deadline


class StdioMcpSession:
    """Line-delimited JSON-RPC 2.0 session over a single MCP child process."""

    def __init__(self, command: list[str], cwd: str | None, env: dict[str, str]) -> None:
        # `command` is a validated argv list of non-empty strings; shell=False prevents injection.
        self._proc = subprocess.Popen(  # noqa: S603
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            shell=False,
        )
        self._cond = threading.Condition()
        self._write_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._next_id = 0
        self._initialized = False
        self._closed = False
        self._fatal: str | None = None
        self._pending: dict[int, dict[str, Any] | None] = {}
        self._stderr: deque[bytes] = deque()
        self._stderr_len = 0
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread.start()
        self._stdout_thread.start()

    @property
    def pid(self) -> int:
        return self._proc.pid

    def _stderr_tail(self) -> str:
        raw = b"".join(self._stderr).decode("utf-8", errors="replace").strip()
        return f": {raw[-400:]}" if raw else ""

    def _fail(self, message: str) -> None:
        with self._cond:
            if self._fatal is None:
                self._fatal = message
            self._cond.notify_all()

    def _drain_stderr(self) -> None:
        pipe = self._proc.stderr
        if pipe is None:
            return
        try:
            while chunk := pipe.read(1024):
                self._stderr.append(chunk)
                self._stderr_len += len(chunk)
                while self._stderr_len > _MAX_STDERR_BYTES and self._stderr:
                    self._stderr_len -= len(self._stderr.popleft())
        except Exception:
            return

    def _read_stdout(self) -> None:
        pipe = self._proc.stdout
        if pipe is None:
            self._fail("MCP stdout pipe unavailable")
            return
        try:
            while True:
                line = pipe.readline(_MAX_LINE_BYTES + 1)
                if not line:
                    rc = self._proc.poll()
                    self._fail(f"MCP server exited (code={rc}){self._stderr_tail()}")
                    return
                if len(line) > _MAX_LINE_BYTES and not line.endswith(b"\n"):
                    self._fail(f"MCP response line exceeded {_MAX_LINE_BYTES} bytes")
                    return
                text = line.strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    self._fail(f"Invalid JSON from MCP server: {exc}")
                    return
                if not isinstance(msg, dict) or "id" not in msg:
                    continue
                msg_id = msg.get("id")
                if not isinstance(msg_id, int) or isinstance(msg_id, bool):
                    continue
                with self._cond:
                    if msg_id in self._pending:
                        self._pending[msg_id] = msg
                        self._cond.notify_all()
        except Exception as exc:
            self._fail(f"MCP read error: {exc}")

    def _send(self, payload: dict[str, Any]) -> None:
        data = (canonical_json(payload) + "\n").encode("utf-8")
        with self._write_lock:
            if self._closed or self._proc.stdin is None:
                raise RuntimeError(self._fatal or "MCP session is closed")
            try:
                self._proc.stdin.write(data)
                self._proc.stdin.flush()
            except OSError as exc:
                raise RuntimeError(f"MCP write error: {exc}{self._stderr_tail()}") from exc

    def is_alive(self) -> bool:
        """Return True while the child process and transport session remain healthy."""
        return not self._closed and self._fatal is None and self._proc.poll() is None

    def ensure_initialized(
        self, deadline: float, cancel_events: tuple[threading.Event | None, ...]
    ) -> None:
        """Send `initialize` and `notifications/initialized` once per session."""
        with self._init_lock:
            if self._initialized:
                return
            self.request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "agent.sql", "version": "0.0.1"},
                },
                deadline,
                cancel_events,
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self._initialized = True

    def request(
        self,
        method: str,
        params: dict[str, Any],
        deadline: float,
        cancel_events: tuple[threading.Event | None, ...],
    ) -> Any:
        """Send one JSON-RPC request and wait for its matching response, deadline, or cancel."""
        if is_cancelled(*cancel_events):
            raise RuntimeError("cancelled")
        with self._cond:
            if self._closed or self._fatal is not None:
                raise RuntimeError(self._fatal or "MCP session is closed")
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = None
        try:
            self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            while True:
                if is_cancelled(*cancel_events):
                    raise RuntimeError("cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("timeout")
                with self._cond:
                    msg = self._pending.get(req_id)
                    if msg is not None:
                        if "error" in msg:
                            err = msg["error"]
                            detail = err.get("message") if isinstance(err, dict) else err
                            raise McpProtocolError(f"MCP error: {detail}")
                        return msg.get("result")
                    if self._fatal is not None:
                        raise RuntimeError(self._fatal)
                    self._cond.wait(timeout=min(remaining, 0.05))
        finally:
            with self._cond:
                self._pending.pop(req_id, None)

    def close(self) -> None:
        """Close pipes, terminate the child process (killing if stubborn), and join readers."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._fatal = self._fatal or "MCP session closed"
            self._cond.notify_all()
        with suppress(OSError):
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        if self._proc.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=0.2)
        if self._proc.poll() is None:
            with suppress(OSError):
                self._proc.terminate()
            with suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=0.5)
        if self._proc.poll() is None:
            with suppress(OSError):
                self._proc.kill()
            with suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=0.5)
        self._stdout_thread.join(timeout=0.5)
        self._stderr_thread.join(timeout=0.5)
