"""Tests for the stateless `http.post` handler and generic concurrency semaphores."""

import json
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from agent_sql.handlers.http import HttpPostHandler


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "ftp://example.com/api",
        "file:///etc/passwd",
        "http://",
        "http://?q",
        "http://#f",
        "http://:80/mcp",
        "http://@/mcp",
        "https://ex.com/\nbad",
        "https://ex.com/\x7f",
    ],
)
def test_http_post_rejects_invalid_urls_before_reading_env(
    bad_url: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SOME_TOKEN", raising=False)
    res = HttpPostHandler()({"url": bad_url, "auth_env": "SOME_TOKEN"})
    assert res["ok"] is False
    assert "Missing secret" not in res["error"]


@pytest.mark.parametrize("bad_env", ["", "lower_key", "1BAD", 123])
def test_http_post_rejects_invalid_auth_env_names(bad_env: Any) -> None:
    res = HttpPostHandler()({"url": "https://example.com/post", "auth_env": bad_env})
    assert res["ok"] is False
    assert "auth_env" in res["error"]


def test_http_post_auth_env_missing_override_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEST_API_KEY", raising=False)
    missing = HttpPostHandler()({"url": "https://example.com/post", "auth_env": "TEST_API_KEY"})
    assert missing == {"ok": False, "error": "Missing secret in environment variable TEST_API_KEY"}

    token_val = "test-placeholder-value-99"  # noqa: S105
    monkeypatch.setenv("TEST_API_KEY", token_val)
    seen_headers: list[dict[str, str]] = []

    def ok_transport(
        _url: str, headers: dict[str, str], body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        seen_headers.append(headers)
        assert json.loads(body) == {"a": 1}
        return 200, {"Content-Type": "application/json", "Mcp-Session-Id": "sess-1"}, b'{"ok":true}'

    res = HttpPostHandler(transport=ok_transport)(
        {
            "url": "https://example.com/post",
            "auth_env": "TEST_API_KEY",
            "headers": {"authorization": "Bearer spoofed", "X-Custom": "v"},
            "body": {"a": 1},
            "concurrency_key": "k",
            "max_concurrency": 2,
        }
    )
    assert res == {
        "ok": True,
        "value": {
            "status": 200,
            "headers": {"content-type": "application/json", "mcp-session-id": "sess-1"},
            "body": {"ok": True},
        },
    }
    assert seen_headers[0]["Authorization"] == f"Bearer {token_val}"
    assert "authorization" not in seen_headers[0]
    assert seen_headers[0]["X-Custom"] == "v"
    assert seen_headers[0]["Content-Type"] == "application/json"

    def leaking_transport(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        raise OSError(f"boom with {token_val}")

    err = HttpPostHandler(max_retries=0, transport=leaking_transport)(
        {"url": "https://example.com/post", "auth_env": "TEST_API_KEY"}
    )
    assert err["ok"] is False
    assert token_val not in err["error"]
    assert "[REDACTED]" in err["error"]


@pytest.mark.parametrize(
    "bad_headers",
    [
        "not-a-dict",
        {"": "v"},
        {"X-A": 123},
        {"X-Bad\n": "v"},
        {"X-Bad:foo": "v"},
        {"X Bad": "v"},
        {"X-A": "bad\r\nvalue"},
        {"X-Ok": "v\x0b"},
        {"X-Ok": "v\x00"},
        {"X-Ok": "v\x7f"},
    ],
)
def test_http_post_rejects_invalid_headers(bad_headers: Any) -> None:
    res = HttpPostHandler()({"url": "https://example.com/post", "headers": bad_headers})
    assert res["ok"] is False
    assert "header" in res["error"].lower()


@pytest.mark.parametrize(
    "bad_secret", ["secret-val\n", "secret-val\r\n", "secret-val\x0b", "secret-val\x7f"]
)
def test_http_post_rejects_control_chars_in_auth_env_without_leaking(
    bad_secret: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BAD_SECRET_ENV", bad_secret)
    res = HttpPostHandler(max_retries=0)(
        {"url": "https://example.com/post", "auth_env": "BAD_SECRET_ENV"}
    )
    assert res["ok"] is False
    assert "control character" in res["error"]
    assert "secret-val" not in res["error"]


@pytest.mark.parametrize("status", [401, 500])
def test_http_post_redacts_secret_in_http_error_bodies(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_val = "http-err-secret-77"  # noqa: S105
    monkeypatch.setenv("ERR_SECRET_ENV", token_val)

    def echo_err(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        return status, {}, json.dumps({"error": f"bad token {token_val}"}).encode("utf-8")

    res = HttpPostHandler(max_retries=0, transport=echo_err)(
        {"url": "https://example.com/post", "auth_env": "ERR_SECRET_ENV"}
    )
    assert res["ok"] is False
    assert token_val not in res["error"]
    assert "[REDACTED]" in res["error"]


@pytest.mark.parametrize(
    ("body", "expected_bytes", "expected_ct"),
    [
        (None, b"", None),
        ("hello", b"hello", "text/plain; charset=utf-8"),
        ([1, True, None], b"[1, true, null]", "application/json"),
        ({"k": "v"}, b'{"k": "v"}', "application/json"),
    ],
)
def test_http_post_body_encoding(
    body: Any, expected_bytes: bytes, expected_ct: str | None
) -> None:
    seen: list[tuple[bytes, str | None]] = []

    def transport(
        _url: str, headers: dict[str, str], raw: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        seen.append((raw, headers.get("Content-Type")))
        return 202, {}, b""

    args: dict[str, Any] = {"url": "https://example.com/post"}
    if body is not None:
        args["body"] = body
    res = HttpPostHandler(transport=transport)(args)
    assert res == {"ok": True, "value": {"status": 202, "headers": {}, "body": None}}
    assert seen == [(expected_bytes, expected_ct)]


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_http_post_rejects_non_finite_json_outbound_and_inbound(bad_num: float) -> None:
    out_res = HttpPostHandler()({"url": "https://example.com/post", "body": {"x": bad_num}})
    assert out_res["ok"] is False
    assert "JSON" in out_res["error"]

    token = "NaN" if bad_num != bad_num else ("Infinity" if bad_num > 0 else "-Infinity")

    def bad_resp(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        return 200, {"Content-Type": "application/json"}, f'{{"x": {token}}}'.encode()

    in_res = HttpPostHandler(transport=bad_resp)({"url": "https://example.com/post"})
    assert in_res["ok"] is False
    assert "Invalid JSON" in in_res["error"]


@pytest.mark.parametrize(
    ("status", "headers", "raw", "expected_ok", "expected_body", "expected_events"),
    [
        (200, {"Content-Type": "application/json"}, b'{"n":1}', True, {"n": 1}, None),
        (200, {"Content-Type": "text/plain"}, b"plain", True, "plain", None),
        (200, {"Content-Type": "application/json"}, b"{bad", False, "Invalid JSON", None),
        (
            200,
            {"Content-Type": "text/event-stream"},
            b': comment\nevent: message\ndata: {"id":1,"result":{"ok":true}}\n\n',
            True,
            {"id": 1, "result": {"ok": True}},
            None,
        ),
        (
            200,
            {"Content-Type": "text/event-stream; charset=utf-8"},
            (
                b'data: {"step":1}\n\n'
                b'data: {"step":\n'
                b'data: 2}\n\n'
                b"data: [DONE]\n\n"
            ),
            True,
            {"step": 2},
            [{"step": 1}, {"step": 2}],
        ),
        (200, {"Content-Type": "text/event-stream"}, b": ping\n\n", True, None, None),
        (
            200,
            {"Content-Type": "text/event-stream"},
            b'id: p0\ndata:\n\nid: p1\ndata: {"ok":true}\n\n',
            True,
            {"ok": True},
            None,
        ),
        (
            200,
            {"Content-Type": "text/event-stream"},
            b'\xef\xbb\xbfdata: {"bom":1}\n\n',
            True,
            {"bom": 1},
            None,
        ),
        (
            200,
            {"Content-Type": "text/event-stream"},
            'data: {"txt":"a\u2028b\u2029c"}\n\n'.encode(),
            True,
            {"txt": "a\u2028b\u2029c"},
            None,
        ),
        (200, {"Content-Type": "text/event-stream"}, b"data: {bad\n\n", False, "SSE", None),
    ],
)
def test_http_post_response_and_sse_parsing(
    status: int,
    headers: dict[str, str],
    raw: bytes,
    expected_ok: bool,
    expected_body: Any,
    expected_events: list[Any] | None,
) -> None:
    def transport(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        return status, headers, raw

    res = HttpPostHandler(transport=transport)({"url": "https://example.com/post"})
    assert res["ok"] is expected_ok
    if expected_ok:
        assert res["value"]["body"] == expected_body
        assert res["value"].get("events") == expected_events
    else:
        assert expected_body in res["error"]


def test_http_post_retries_retryable_statuses_and_respects_fail_fast_and_deadline() -> None:
    attempts = 0

    def flaky(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 429, {"Retry-After": "0.01"}, b'{"error":{"message":"slow down"}}'
        if attempts == 2:
            return 502, {"Retry-After": "inf"}, b""
        if attempts == 3:
            return 503, {}, b'{"error":"busy"}'
        return 200, {"Content-Type": "application/json"}, b'{"ok":true}'

    res = HttpPostHandler(max_retries=3, base_delay_s=0.01, transport=flaky)(
        {"url": "https://example.com/post"}
    )
    assert attempts == 4 and res["ok"] is True and res["value"]["body"] == {"ok": True}

    calls = 0

    def fail_fast(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        return 400, {}, b'{"error":{"message":"bad request"}}'

    assert HttpPostHandler(max_retries=3, base_delay_s=0.01, transport=fail_fast)(
        {"url": "https://example.com/post"}
    ) == {"ok": False, "error": "HTTP 400: bad request"}
    assert calls == 1

    calls = 0

    def status_500(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        return 500, {}, b"boom"

    assert HttpPostHandler(max_retries=3, base_delay_s=0.01, transport=status_500)(
        {"url": "https://example.com/post"}
    ) == {"ok": False, "error": "HTTP 500: boom"}
    assert calls == 1

    calls = 0

    def retry_504(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal calls
        calls += 1
        return 504, {}, b"gateway"

    assert HttpPostHandler(max_retries=3, base_delay_s=0.01, transport=retry_504)(
        {"url": "https://example.com/post", "transport_retries": 0}
    ) == {"ok": False, "error": "HTTP 504: gateway"}
    assert calls == 1

    cancel = threading.Event()
    cancel.set()
    assert HttpPostHandler(cancel_event=cancel)(
        {"url": "https://example.com/post"}
    ) == {"ok": False, "error": "cancelled"}

    slow_calls = 0

    def slow_503(
        _url: str, _headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        nonlocal slow_calls
        slow_calls += 1
        time.sleep(0.15)
        return 503, {}, b"busy"

    assert HttpPostHandler(timeout_s=0.08, max_retries=2, base_delay_s=0.02, transport=slow_503)(
        {"url": "https://example.com/post"}
    ) == {"ok": False, "error": "timeout"}
    assert slow_calls == 1


@contextmanager
def _loopback_server() -> Generator[str, None, None]:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/sse":
                body = b'data: {"n":1}\n\ndata: {"n":2}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Mcp-Session-Id", "mcp-42")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"echo_auth": self.headers.get("Authorization")}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_http_post_loopback_json_and_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOPBACK_KEY", "loop-secret")
    handler = HttpPostHandler()
    with _loopback_server() as base:
        jres = handler({"url": f"{base}/json", "auth_env": "LOOPBACK_KEY", "body": {"ping": 1}})
        assert jres["ok"] is True
        assert jres["value"]["body"] == {"echo_auth": "Bearer loop-secret"}

        sres = handler({"url": f"{base}/sse", "body": {"ping": 2}})
        assert sres["ok"] is True
        assert sres["value"]["headers"]["mcp-session-id"] == "mcp-42"
        assert sres["value"]["body"] == {"n": 2}
        assert sres["value"]["events"] == [{"n": 1}, {"n": 2}]
