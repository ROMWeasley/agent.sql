"""Stateless http.post transport handler with auth_env resolution, retries, and SSE parsing."""

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agent_sql.host.sys import current_item_cancel, current_item_deadline

DEFAULT_USER_AGENT = "agent.sql/0.0.1"
RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})

_SAFE_ENV_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_SSE_LINE_SPLIT_RE = re.compile(r"\r\n|\n|\r")

type HeaderInput = Mapping[str, str] | Sequence[tuple[str, str]]
type HttpTransport = Callable[
    [str, dict[str, str], bytes, float],
    tuple[int, HeaderInput, bytes],
]


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _has_bad_header_value_char(val: str) -> bool:
    """Reject CTL bytes (except HTAB) and DEL in outbound HTTP header values."""
    return any((ord(ch) < 32 and ch != "\t") or ord(ch) == 127 for ch in val)


def _validate_http_url(url: Any) -> str | None:
    """Return an error string if `url` is not a clean http(s) URL, else None."""
    if not isinstance(url, str) or not url:
        return "http.post requires a non-empty 'url' string"
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return f"Invalid URL for http.post: {url!r}"
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return f"Unsupported URL scheme for http.post: {url!r}"
    return None


def _normalize_headers(headers: HeaderInput) -> dict[str, str]:
    """Lowercase response header keys, joining duplicate header names with ', '."""
    items = headers.items() if isinstance(headers, Mapping) else headers
    normalized: dict[str, str] = {}
    for raw_key, raw_val in items:
        key = str(raw_key).lower()
        val = str(raw_val)
        if key in normalized:
            normalized[key] = f"{normalized[key]}, {val}"
        else:
            normalized[key] = val
    return normalized


def _default_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: float,
) -> tuple[int, dict[str, str], bytes]:
    """Perform one HTTP POST over stdlib urllib after validating the http(s) scheme."""
    url_err = _validate_http_url(url)
    if url_err is not None:
        raise ValueError(url_err)

    # Scheme restricted strictly to http/https above.
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            return int(resp.status), _normalize_headers(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read() if exc.fp is not None else b""
        err_headers = _normalize_headers(exc.headers.items()) if exc.headers is not None else {}
        return int(exc.code), err_headers, err_body


def _encode_body(args: dict[str, Any]) -> tuple[bytes, str | None, str | None]:
    """Encode `args['body']` to bytes and default Content-Type; returns `(bytes, ct, error)`."""
    if "body" not in args or args["body"] is None:
        return b"", None, None
    raw_body = args["body"]
    if isinstance(raw_body, str):
        return raw_body.encode("utf-8"), "text/plain; charset=utf-8", None
    try:
        encoded = json.dumps(raw_body, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        return b"", None, f"http.post body is not valid JSON: {exc}"
    return encoded, "application/json", None


def _build_request_headers(
    raw_headers: Any,
    default_content_type: str | None,
    auth_token: str | None,
) -> tuple[dict[str, str] | None, str | None]:
    """Validate caller headers, attach defaults, and inject Authorization from `auth_env`."""
    headers: dict[str, str] = {}
    if raw_headers is not None:
        if not isinstance(raw_headers, dict):
            return None, "http.post headers must be an object"
        for key, val in raw_headers.items():
            if not isinstance(key, str) or not key or not isinstance(val, str):
                return None, "http.post headers must map non-empty strings to strings"
            if not _HEADER_NAME_RE.fullmatch(key) or _has_bad_header_value_char(val):
                return None, "http.post header contains invalid name or control character"
            headers[key] = val

    # auth_env always wins over any caller-provided Authorization header.
    if auth_token is not None:
        # Reject before http.client formats repr(b'Bearer <secret>\n'), which evades _redact_secret.
        if _has_bad_header_value_char(auth_token):
            return None, "http.post auth_env value contains invalid control character"
        for existing_key in [k for k in headers if k.lower() == "authorization"]:
            del headers[existing_key]
        headers["Authorization"] = f"Bearer {auth_token}"

    present_lower = {k.lower() for k in headers}
    if default_content_type is not None and "content-type" not in present_lower:
        headers["Content-Type"] = default_content_type
    if "accept" not in present_lower:
        headers["Accept"] = "application/json"
    if "user-agent" not in present_lower:
        headers["User-Agent"] = DEFAULT_USER_AGENT
    return headers, None


def _parse_retry_after(headers: Mapping[str, str], cap_s: float) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        delay = float(raw.strip())
    except ValueError:
        return None
    if math.isfinite(delay) and delay >= 0.0:
        return min(delay, cap_s)
    return None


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


def _redact_secret(message: str, secret: str | None) -> str:
    if secret:
        return message.replace(secret, "[REDACTED]")
    return message


def _positive_finite_float(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) and fval > 0.0 else None


def _parse_sse_body(raw_body: bytes) -> tuple[Any, list[Any] | None, str | None]:
    """Unwrap `text/event-stream` JSON `data:` frames; returns `(body, events, error)`."""
    try:
        text = raw_body.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, None, f"Invalid UTF-8 in SSE response: {exc}"

    text = text.removeprefix("\ufeff")
    frames: list[Any] = []
    data_lines: list[str] = []

    def _flush() -> str | None:
        if not data_lines:
            return None
        payload = "\n".join(data_lines)
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return None
        try:
            frames.append(json.loads(payload, parse_constant=_reject_non_finite))
        except ValueError as exc:
            return f"Invalid JSON in SSE frame: {exc}"
        return None

    # Split strictly on ASCII CR/LF so U+2028/U+2029/U+0085 inside JSON strings stay intact.
    for line in _SSE_LINE_SPLIT_RE.split(text):
        if line == "":
            err = _flush()
            if err is not None:
                return None, None, err
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            rest = line[5:]
            data_lines.append(rest[1:] if rest.startswith(" ") else rest)

    err = _flush()
    if err is not None:
        return None, None, err
    if not frames:
        return None, None, None
    if len(frames) == 1:
        return frames[0], None, None
    return frames[-1], frames, None


def _parse_success_response(
    status: int,
    norm_headers: dict[str, str],
    resp_body: bytes,
) -> dict[str, Any]:
    """Normalize a 2xx HTTP response (JSON, SSE, empty, or text) into a completion envelope."""
    media_type = norm_headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type == "text/event-stream":
        body, events, err = _parse_sse_body(resp_body)
        if err is not None:
            return {"ok": False, "error": err}
        value: dict[str, Any] = {"status": status, "headers": norm_headers, "body": body}
        if events is not None:
            value["events"] = events
        return {"ok": True, "value": value}

    if not resp_body:
        return {"ok": True, "value": {"status": status, "headers": norm_headers, "body": None}}

    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            parsed = json.loads(resp_body.decode("utf-8"), parse_constant=_reject_non_finite)
        except (UnicodeDecodeError, ValueError) as exc:
            return {"ok": False, "error": f"Invalid JSON response: {exc}"}
        return {"ok": True, "value": {"status": status, "headers": norm_headers, "body": parsed}}

    if media_type == "":
        try:
            parsed = json.loads(resp_body.decode("utf-8"), parse_constant=_reject_non_finite)
        except (UnicodeDecodeError, ValueError):
            parsed = resp_body.decode("utf-8", errors="replace")
        return {"ok": True, "value": {"status": status, "headers": norm_headers, "body": parsed}}

    text = resp_body.decode("utf-8", errors="replace")
    return {"ok": True, "value": {"status": status, "headers": norm_headers, "body": text}}


class HttpPostHandler:
    """Stateless `http.post` handler with socket-boundary `auth_env`, retries, and SSE support."""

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
                if rem <= 0.0:
                    return True
                if item_cancel.wait(min(rem, 0.05)):
                    return False
        event = item_cancel if item_cancel is not None else self._cancel_event
        if event is not None:
            return not event.wait(delay_s)
        time.sleep(delay_s)
        return True

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Execute one HTTP POST request with retries and return errors as data."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "http.post args must be an object"}

        url = args.get("url")
        url_err = _validate_http_url(url)
        if url_err is not None:
            return {"ok": False, "error": url_err}
        assert isinstance(url, str)  # noqa: S101

        auth_token: str | None = None
        auth_env = args.get("auth_env")
        if auth_env is not None:
            if not isinstance(auth_env, str) or not _SAFE_ENV_RE.fullmatch(auth_env):
                return {
                    "ok": False,
                    "error": "http.post auth_env must be an uppercase env var name",
                }
            auth_token = os.environ.get(auth_env)
            if not auth_token:
                return {"ok": False, "error": f"Missing secret in environment variable {auth_env}"}

        body_bytes, default_ct, body_err = _encode_body(args)
        if body_err is not None:
            return {"ok": False, "error": body_err}

        headers, hdr_err = _build_request_headers(args.get("headers"), default_ct, auth_token)
        if hdr_err is not None or headers is None:
            return {"ok": False, "error": hdr_err or "Invalid headers"}

        base_timeout = _positive_finite_float(self._timeout_s) or 60.0
        req_timeout = _positive_finite_float(args.get("timeout_s")) or base_timeout
        item_cancel = current_item_cancel()
        deadline = time.monotonic() + req_timeout
        batch_deadline = current_item_deadline()
        if batch_deadline is not None:
            deadline = min(deadline, batch_deadline)

        raw_retries = args.get("transport_retries", self._max_retries)
        retries = (
            max(0, raw_retries)
            if isinstance(raw_retries, int) and not isinstance(raw_retries, bool)
            else self._max_retries
        )

        for attempt in range(retries + 1):
            if self._is_cancelled(item_cancel):
                return {"ok": False, "error": "cancelled"}
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return {"ok": False, "error": "timeout"}

            retry_delay: float | None = None
            is_timeout = False
            last_error: str
            try:
                status, raw_resp_headers, resp_body = self._transport(
                    url, headers, body_bytes, remaining
                )
            except (TimeoutError, urllib.error.URLError, OSError, ValueError) as exc:
                if isinstance(exc, ValueError):
                    msg = _redact_secret(f"Transport error: {exc}", auth_token)
                    return {"ok": False, "error": msg}
                is_timeout = isinstance(exc, TimeoutError) or (
                    isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)
                )
                last_error = _redact_secret(f"Transport error: {exc}", auth_token)
                retry_delay = self._base_delay_s * (2**attempt)
            else:
                norm_headers = _normalize_headers(raw_resp_headers)
                if 200 <= status < 300:
                    result = _parse_success_response(status, norm_headers, resp_body)
                    if not result["ok"]:
                        result["error"] = _redact_secret(result["error"], auth_token)
                    return result
                snippet = _redact_secret(_extract_error_snippet(resp_body), auth_token)
                last_error = f"HTTP {status}: {snippet}"
                if status not in RETRYABLE_HTTP_STATUSES:
                    return {"ok": False, "error": last_error}
                parsed_after = _parse_retry_after(norm_headers, min(5.0, req_timeout))
                retry_delay = (
                    parsed_after if parsed_after is not None else self._base_delay_s * (2**attempt)
                )

            if self._is_cancelled(item_cancel):
                return {"ok": False, "error": "cancelled"}
            if attempt >= retries:
                return {"ok": False, "error": "timeout" if is_timeout else last_error}
            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or (retry_delay is not None and retry_delay >= remaining):
                return {"ok": False, "error": "timeout"}
            if retry_delay is not None and retry_delay > 0.0 and not self._sleep(
                retry_delay, item_cancel
            ):
                return {"ok": False, "error": "cancelled"}

        return {"ok": False, "error": "http.post exhausted retries"}
