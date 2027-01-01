"""Shared SQLite seeding, fake LLM `http.post`, and loopback HTTP helpers for tests."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def seed_model(
    conn: sqlite3.Connection,
    model_id: str = "demo",
    *,
    model_name: str = "test-model",
    provider: str = "test",
    base_url: str = "http://fake.local/v1",
    api_key_env: str | None = None,
    config: dict[str, Any] | None = None,
    set_default: bool = False,
) -> None:
    """Upsert a model row into `models` (and optionally `settings.default_model`)."""
    conn.execute(
        """
        INSERT INTO models (id, provider, model_name, base_url, api_key_env, config)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            provider    = excluded.provider,
            model_name  = excluded.model_name,
            base_url    = excluded.base_url,
            api_key_env = excluded.api_key_env,
            config      = excluded.config
        """,
        (
            model_id,
            provider,
            model_name,
            base_url.rstrip("/"),
            api_key_env,
            json.dumps(config or {}),
        ),
    )
    if set_default:
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', ?)",
            (model_id,),
        )


def llm_http_ok(
    content: str | None = None,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    status: int = 200,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build an `http.post` completion wrapping an OpenAI-compatible chat response."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {"choices": [{"message": message}]}
    if usage is not None:
        body["usage"] = usage
    resp: dict[str, Any] = {
        "ok": True,
        "value": {
            "status": status,
            "headers": {"content-type": "application/json"} if headers is None else headers,
            "body": body,
        },
    }
    if meta is not None:
        resp["meta"] = meta
    return resp


def llm_http_err(error: str, *, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a failed `http.post` completion dict."""
    resp: dict[str, Any] = {"ok": False, "error": error}
    if meta is not None:
        resp["meta"] = meta
    return resp


def make_fake_llm_handler(
    responder: Callable[[dict[str, Any]], str | dict[str, Any]] | Sequence[str | dict[str, Any]],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Wrap a callback or reply sequence into an `http.post` handler."""
    if callable(responder):
        def _cb_handler(args: dict[str, Any]) -> dict[str, Any]:
            out = responder(args["body"])
            return llm_http_ok(out) if isinstance(out, str) else out

        return _cb_handler

    replies = list(responder)
    idx = 0

    def _seq_handler(_args: dict[str, Any]) -> dict[str, Any]:
        nonlocal idx
        item = replies[idx]
        idx += 1
        return llm_http_ok(item) if isinstance(item, str) else item

    return _seq_handler


@contextmanager
def local_http_server(
    handler_fn: Callable[[str, dict[str, str], Any], tuple[int, dict[str, str], Any]],
    *,
    path_suffix: str = "/v1beta/openai",
) -> Generator[tuple[str, list[tuple[str, dict[str, str], Any]]], None, None]:
    """Run an in-process ThreadingHTTPServer capturing POST requests and returning JSON/bytes."""
    requests_log: list[tuple[str, dict[str, str], Any]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8")) if raw else None
            headers = {k.lower(): v for k, v in self.headers.items()}
            with lock:
                requests_log.append((self.path, headers, payload))
            status, resp_headers, body = handler_fn(self.path, headers, payload)
            self.send_response(status)
            has_ct = any(k.lower() == "content-type" for k in resp_headers)
            if not has_ct:
                self.send_header("Content-Type", "application/json")
            for k, v in resp_headers.items():
                self.send_header(k, v)
            encoded = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}{path_suffix}", requests_log
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
