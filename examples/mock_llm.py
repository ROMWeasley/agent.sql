"""Minimal OpenAI-compatible offline mock server for examples/ (stdlib only)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_BODY_BYTES = 1_048_576


def _extract_text(messages: list[dict[str, Any]], role: str) -> str:
    for msg in reversed(messages):
        if msg.get("role") == role and isinstance(msg.get("content"), str):
            return msg["content"]
    return ""


def _tool_args(tool_def: dict[str, Any], user_text: str) -> dict[str, Any]:
    params = tool_def.get("function", {}).get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    required = set(params.get("required") or []) if isinstance(params, dict) else set()
    if not isinstance(props, dict):
        return {}
    defaults = {
        "prompt": user_text or "Summarize the current state.",
        "title": (user_text or "Demo note")[:60],
        "body": user_text or "Created by offline mock.",
    }
    type_defaults: dict[str, Any] = {"integer": 5, "number": 1.0, "boolean": True}
    args: dict[str, Any] = {}
    for name, schema in props.items():
        if name not in required and name not in defaults and name != "limit":
            continue
        typ = schema.get("type") if isinstance(schema, dict) else None
        args[name] = type_defaults.get(typ, defaults.get(name, user_text or "example"))
    return args


def generate_reply(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Produce a deterministic OpenAI-format assistant message for demo workflows."""
    system_text = _extract_text(messages, "system")
    user_text = _extract_text(messages, "user")
    sys_low = system_text.lower()
    user_low = user_text.lower()
    last_role = messages[-1].get("role") if messages else None
    tool_list = tools or []

    # Tool-calling workflows (03_self_inspector, 04_mcp_and_subagents, etc.).
    if tool_list and last_role != "tool":
        count = 2 if len(tool_list) > 1 and ("both" in sys_low or " and " in sys_low) else 1
        calls = [
            {
                "id": f"mock_call_{idx}",
                "type": "function",
                "function": {
                    "name": td["function"]["name"],
                    "arguments": json.dumps(_tool_args(td, user_text)),
                },
            }
            for idx, td in enumerate(tool_list[:count], start=1)
            if isinstance(td, dict) and isinstance(td.get("function", {}).get("name"), str)
        ]
        if calls:
            return {"role": "assistant", "content": None, "tool_calls": calls}

    if last_role == "tool":
        snippets = [
            str(m.get("content", ""))[:160] for m in messages if m.get("role") == "tool"
        ]
        return {
            "role": "assistant",
            "content": "Summary from tool results: " + " | ".join(snippets),
        }

    # Draft & review loop (01_draft_review_loop).
    if "reply with exactly approved" in sys_low:
        approved = "dark mode" in sys_low and "keyboard shortcuts" in sys_low
        msg = (
            "APPROVED"
            if approved
            else "Make it more concise and explicitly mention dark mode and keyboard shortcuts."
        )
        return {"role": "assistant", "content": msg}
    if "release note" in sys_low and "write" in sys_low:
        improved = "concise" in sys_low or "explicitly mention" in sys_low
        text = (
            "Dark mode and customizable keyboard shortcuts are now live, making long "
            "markdown writing sessions easier on the eyes and faster to navigate."
            if improved
            else "We are excited to announce a new update that introduces several visual "
            "improvements and navigation features for users writing markdown notes."
        )
        return {"role": "assistant", "content": text}

    # Triage, parallel review, synthesizer & map tagging (02_triage_and_fanout).
    if "classify" in sys_low:
        is_complex = any(k in user_low for k in ("security", "architecture", "migration"))
        return {"role": "assistant", "content": "complex" if is_complex else "simple"}
    for keyword, reply_text in (
        ("synthesize", f"Synthesis complete. {system_text[:120]}"),
        ("security", "Security: validate inputs and least privilege."),
        ("clarity", "Clarity: scope is clear; add a rollback note."),
        ("effort", "Effort: ~1 day including parametrized tests."),
    ):
        if keyword in sys_low:
            return {"role": "assistant", "content": reply_text}
    if "tag" in sys_low or "categorize" in sys_low:
        return {"role": "assistant", "content": f"tagged:{user_text or system_text[:60]}"}

    target = user_text or system_text or "(empty prompt)"
    return {"role": "assistant", "content": f"[mock] {target[:160]}"}


class _MockServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    quiet: bool = False


class _MockHandler(BaseHTTPRequestHandler):
    server: _MockServer

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"ok": True})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in {"/v1/chat/completions", "/chat/completions"}:
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "invalid Content-Length"})
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "request body too large"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json(400, {"error": "invalid JSON"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        tools = body.get("tools") if isinstance(body.get("tools"), list) else []
        reply = generate_reply(messages, tools)
        prompt_tokens = max(1, sum(len(json.dumps(m)) for m in messages) // 4)
        completion_tokens = max(1, len(json.dumps(reply)) // 4)

        if not self.server.quiet:
            preview = reply.get("content") or [
                c["function"]["name"] for c in reply.get("tool_calls", [])
            ]
            print(f"[mock-llm] -> {str(preview)[:80]}", file=sys.stderr, flush=True)

        self._send_json(
            200,
            {
                "id": "mock-chatcmpl-1",
                "object": "chat.completion",
                "model": body.get("model", "mock-v1"),
                "choices": [{"index": 0, "message": reply, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


@contextmanager
def start_mock_server(
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    quiet: bool = True,
) -> Iterator[str]:
    """Run the mock OpenAI-compatible server in a daemon thread and yield its `/v1` base URL."""
    server = _MockServer((host, port), _MockHandler)
    server.quiet = quiet
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        actual_port = server.server_address[1]
        yield f"http://{host}:{actual_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline OpenAI-compatible mock LLM server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    server = _MockServer((args.host, args.port), _MockHandler)
    server.quiet = args.quiet
    print(f"[mock-llm] listening on http://{args.host}:{server.server_address[1]}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
