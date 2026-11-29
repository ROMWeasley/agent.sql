"""Stateless I/O effect handlers (`io.emit` and blocking `human.ask`)."""

import io
import json
import select
import sys
import threading
from collections.abc import Callable
from typing import Any


class IoEmitHandler:
    """Stateless `io.emit` handler that writes deliberate workflow output."""

    def __init__(self, *, output_fn: Callable[[str], None] | None = None) -> None:
        self._output_fn = output_fn

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Emit text or JSON payload to output and return `{"ok": True, "value": None}`."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "io.emit args must be an object"}

        if isinstance(args.get("text"), str):
            text = args["text"]
        elif "value" in args:
            val = args["value"]
            text = val if isinstance(val, str) else json.dumps(val)
        else:
            text = json.dumps(args)

        try:
            if self._output_fn is not None:
                self._output_fn(text)
            else:
                sys.stdout.write(f"{text}\n")
                sys.stdout.flush()
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        return {"ok": True, "value": None}


class HumanAskHandler:
    """Stateless blocking `human.ask` handler with cancellation-aware stdin reads."""

    def __init__(
        self,
        *,
        input_fn: Callable[[str], str] | None = None,
        output_fn: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._input_fn = input_fn
        self._output_fn = output_fn
        self._cancel_event = cancel_event

    def _read_stdin_line(self, prompt: str) -> tuple[str | None, bool]:
        """Read one line from stdin, polling with select so `cancel_event` unblocks promptly."""
        if prompt:
            if self._output_fn is not None:
                self._output_fn(prompt)
            else:
                sys.stdout.write(prompt)
                sys.stdout.flush()

        if self._cancel_event is not None:
            try:
                fd = sys.stdin.fileno()
            except (AttributeError, io.UnsupportedOperation, OSError, ValueError):
                fd = -1

            if fd >= 0:
                while not self._cancel_event.is_set():
                    try:
                        readable, _, _ = select.select([fd], [], [], 0.05)
                    except (OSError, ValueError):
                        break
                    if readable:
                        break
                if self._cancel_event.is_set():
                    return None, True

        line = sys.stdin.readline()
        return line, False

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        """Prompt the user and return their answer as `{"ok": True, "value": str}`."""
        if not isinstance(args, dict):
            return {"ok": False, "error": "human.ask args must be an object"}
        if self._cancel_event is not None and self._cancel_event.is_set():
            return {"ok": False, "error": "cancelled"}

        raw_prompt = args.get("prompt", "")
        prompt = raw_prompt if isinstance(raw_prompt, str) else json.dumps(raw_prompt)

        try:
            if self._input_fn is not None:
                answer = self._input_fn(prompt)
                if self._cancel_event is not None and self._cancel_event.is_set():
                    return {"ok": False, "error": "cancelled"}
                return {"ok": True, "value": answer.rstrip("\r\n")}

            line, cancelled = self._read_stdin_line(prompt)
            if cancelled:
                return {"ok": False, "error": "cancelled"}
            if not line:
                return {"ok": False, "error": "EOF while waiting for human input"}
            return {"ok": True, "value": line.rstrip("\r\n")}
        except EOFError:
            return {"ok": False, "error": "EOF while waiting for human input"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
