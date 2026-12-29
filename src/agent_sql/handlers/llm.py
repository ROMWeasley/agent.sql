"""Stateless OpenAI-compatible llm.chat handler with Google Gemini support."""

import json
import math
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from agent_sql.host.batch import current_item_cancel, current_item_deadline

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_HYDROGEN_MODEL = "gemini-4-hydrogen"
GEMINI_FLASH_MODEL = "gemini-3.8-flash"

ALLOWED_GENERATION_KEYS = frozenset(
    {"temperature", "max_tokens", "max_completion_tokens", "top_p", "reasoning_effort", "stop"}
)
RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_SAFE_ENV_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")

type HttpTransport = Callable[
    [str, dict[str, str], bytes, float],
    tuple[int, Mapping[str, str], bytes],
]


def register_model(
    conn: sqlite3.Connection,
    *,
    model_id: str,
    model_name: str,
    provider: str = "google",
    base_url: str = GEMINI_OPENAI_BASE_URL,
    api_key_env: str | None = "GEMINI_API_KEY",
    config: dict[str, Any] | None = None,
    set_default: bool = False,
) -> None:
    """Upsert a model definition into `models` (storing `api_key_env`, never raw secrets)."""
    if not _SAFE_ID_RE.fullmatch(model_id):
        raise ValueError(f"model_id must match ^[a-zA-Z0-9_-]+$, got {model_id!r}")
    if not _SAFE_ID_RE.fullmatch(provider):
        raise ValueError(f"provider must match ^[a-zA-Z0-9_-]+$, got {provider!r}")
    if not model_name:
        raise ValueError("model_name must be non-empty")
    if api_key_env is not None and not _SAFE_ENV_RE.fullmatch(api_key_env):
        raise ValueError(
            "api_key_env must be an uppercase env var name (e.g. GEMINI_API_KEY),"
            f" got {api_key_env!r}"
        )

    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")

    cfg = {} if config is None else config
    if not isinstance(cfg, dict):
        raise TypeError(f"config must be a dict, got {type(cfg).__name__}")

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
        (model_id, provider, model_name, base_url.rstrip("/"), api_key_env, json.dumps(cfg)),
    )
    if set_default:
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', ?)",
            (model_id,),
        )


def register_google_model(
    conn: sqlite3.Connection,
    *,
    model_id: str = "gemini",
    model_name: str = GEMINI_HYDROGEN_MODEL,
    api_key_env: str = "GEMINI_API_KEY",
    config: dict[str, Any] | None = None,
    set_default: bool = False,
) -> None:
    """Register a Google Gemini model using the OpenAI-compatible Gemini endpoint."""
    register_model(
        conn,
        model_id=model_id,
        model_name=model_name,
        provider="google",
        base_url=GEMINI_OPENAI_BASE_URL,
        api_key_env=api_key_env,
        config=config,
        set_default=set_default,
    )


def _default_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: float,
) -> tuple[int, Mapping[str, str], bytes]:
    """Perform one HTTP POST over stdlib urllib after validating the http(s) scheme."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported URL scheme for llm.chat: {url!r}")

    # Scheme restricted strictly to http/https above.
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read() if exc.fp is not None else b""
        err_headers = dict(exc.headers.items()) if exc.headers is not None else {}
        return int(exc.code), err_headers, err_body


def _completions_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    if stripped.endswith("/chat/completions"):
        return stripped
    return f"{stripped}/chat/completions"


def _parse_retry_after(headers: Mapping[str, str], cap_s: float) -> float | None:
    for key, val in headers.items():
        if key.lower() == "retry-after":
            try:
                delay = float(val.strip())
            except ValueError:
                return None
            if delay >= 0:
                return min(delay, cap_s)
            return None
    return None


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    """Normalize provider tool_calls while preserving Gemini `extra_content` signatures."""
    if not isinstance(raw_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        raw_args = fn.get("arguments", "{}")
        args_text = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
        entry: dict[str, Any] = {
            "id": tc.get("id") or f"call_{idx}",
            "type": "function",
            "function": {
                "name": str(fn.get("name", "")),
                "arguments": args_text,
            },
        }
        if isinstance(tc.get("extra_content"), dict):
            entry["extra_content"] = tc["extra_content"]
        normalized.append(entry)
    return normalized


def _extract_error_snippet(raw_body: bytes) -> str:
    if not raw_body:
        return "empty error response"
    text = raw_body.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        return text[:400]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"][:400]
        if isinstance(err, str):
            return err[:400]
    return text[:400]


class OpenAIChatHandler:
    """Stateless `llm.chat` handler targeting OpenAI-compatible endpoints (incl. Gemini)."""

    def __init__(
        self,
        *,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        base_delay_s: float = 0.25,
        cancel_event: threading.Event | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        self._timeout_s = timeout_s
        self._max_retries = max(0, max_retries)
        self._base_delay_s = max(0.0, base_delay_s)
        self._cancel_event = cancel_event
        self._transport = _default_transport if transport is None else transport

    def _is_cancelled(self, item_cancel: threading.Event | None) -> bool:
        return (self._cancel_event is not None and self._cancel_event.is_set()) or (
            item_cancel is not None and item_cancel.is_set()
        )

    def _sleep(self, delay_s: float, item_cancel: threading.Event | None = None) -> bool:
        if item_cancel is not None and self._cancel_event is not None:
            end = time.monotonic() + delay_s
            while True:
                if self._is_cancelled(item_cancel):
                    return False
                rem = end - time.monotonic()
                if rem <= 0:
                    return True
                if item_cancel.wait(min(rem, 0.05)):
                    return False
        event = item_cancel if item_cancel is not None else self._cancel_event
        if event is not None:
            return not event.wait(delay_s)
        time.sleep(delay_s)
        return True

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Execute an OpenAI-compatible chat completion, returning errors as data."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "llm.chat args must be an object"}

        messages = args.get("messages")
        if not isinstance(messages, list):
            return {"ok": False, "error": "llm.chat requires a 'messages' list"}

        model_spec = args.get("model")
        if not isinstance(model_spec, dict):
            return {
                "ok": False,
                "error": f"Model {args.get('model_id')!r} is not registered in models",
            }

        model_name = model_spec.get("model")
        base_url = model_spec.get("base_url")
        if not isinstance(model_name, str) or not model_name:
            return {"ok": False, "error": "Model definition is missing 'model'"}
        if not isinstance(base_url, str) or not base_url:
            return {"ok": False, "error": "Model definition is missing 'base_url'"}

        api_key: str | None = None
        api_key_env = model_spec.get("api_key_env")
        if api_key_env is not None:
            if not isinstance(api_key_env, str) or not api_key_env:
                return {"ok": False, "error": "Model definition has invalid 'api_key_env'"}
            api_key = os.environ.get(api_key_env)
            if not api_key:
                return {
                    "ok": False,
                    "error": f"Missing API key in environment variable {api_key_env}",
                }

        config = model_spec.get("config")
        cfg = config if isinstance(config, dict) else {}

        payload: dict[str, Any] = {"model": model_name, "messages": messages}
        tools = args.get("tools")
        if isinstance(tools, list) and tools:
            payload["tools"] = tools
        for key in ALLOWED_GENERATION_KEYS:
            if key in cfg:
                payload[key] = cfg[key]

        base_timeout = (
            float(self._timeout_s)
            if math.isfinite(float(self._timeout_s)) and float(self._timeout_s) > 0.0
            else 60.0
        )
        raw_timeout = cfg.get("timeout_s")
        req_timeout = (
            float(raw_timeout)
            if (
                isinstance(raw_timeout, (int, float))
                and not isinstance(raw_timeout, bool)
                and math.isfinite(float(raw_timeout))
                and float(raw_timeout) > 0.0
            )
            else base_timeout
        )
        item_cancel = current_item_cancel()
        deadline = time.monotonic() + req_timeout
        batch_deadline = current_item_deadline()
        if batch_deadline is not None:
            deadline = min(deadline, batch_deadline)
        raw_retries = cfg.get("transport_retries", self._max_retries)
        retries = (
            max(0, int(raw_retries))
            if isinstance(raw_retries, int) and not isinstance(raw_retries, bool)
            else self._max_retries
        )

        url = _completions_url(base_url)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "agent.sql/0.0.1",
        }
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(retries + 1):
            if self._is_cancelled(item_cancel):
                return {"ok": False, "error": "cancelled"}
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return {"ok": False, "error": "timeout"}

            retry_delay: float | None = None
            last_error: str
            try:
                status, resp_headers, resp_body = self._transport(url, headers, body, remaining)
            except (TimeoutError, urllib.error.URLError, OSError, ValueError) as exc:
                last_error = f"Transport error: {exc}"
                if isinstance(exc, ValueError):
                    return {"ok": False, "error": last_error}
                retry_delay = self._base_delay_s * (2**attempt)
            else:
                if status == 200:
                    return self._parse_success(resp_body)
                snippet = _extract_error_snippet(resp_body)
                last_error = f"HTTP {status}: {snippet}"
                if status not in RETRYABLE_HTTP_STATUSES:
                    return {"ok": False, "error": last_error}
                parsed_after = _parse_retry_after(resp_headers, min(5.0, req_timeout))
                retry_delay = (
                    parsed_after if parsed_after is not None else self._base_delay_s * (2**attempt)
                )

            if self._is_cancelled(item_cancel):
                return {"ok": False, "error": "cancelled"}
            if attempt >= retries:
                return {"ok": False, "error": last_error}
            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or (retry_delay is not None and retry_delay >= remaining):
                return {"ok": False, "error": "timeout"}
            if retry_delay is not None and retry_delay > 0 and not self._sleep(
                retry_delay, item_cancel
            ):
                return {"ok": False, "error": "cancelled"}

        return {"ok": False, "error": "llm.chat exhausted retries"}

    @staticmethod
    def _parse_success(resp_body: bytes) -> dict[str, Any]:
        """Parse an HTTP 200 chat completion response into the kernel value envelope."""
        try:
            data = json.loads(resp_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return {"ok": False, "error": f"Invalid JSON response from LLM: {exc}"}

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            return {"ok": False, "error": "LLM response missing choices"}

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            return {"ok": False, "error": "LLM response choice missing message"}

        value: dict[str, Any] = {"content": message.get("content")}
        tool_calls = _normalize_tool_calls(message.get("tool_calls"))
        if tool_calls:
            value["tool_calls"] = tool_calls

        usage = data.get("usage")
        if isinstance(usage, dict):
            value["usage"] = usage

        return {"ok": True, "value": value}
