"""Stateless sys() effect dispatcher with journal-backed idempotency."""

import json
import math
import sqlite3
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from typing import Any

from agent_sql.host.batch import AsyncBatchExecutor, BatchItem, normalize_handler_output

# Takes an effect's `args` dict and returns an envelope {"ok": bool, ...}.
type EffectHandler = Callable[[dict[str, Any]], Any]


def _canonical_json(value: Any) -> str:
    """Serialize JSON canonically so dict key order never triggers false mismatches.

    Comparing canonical JSON strings also preserves strict JSON types (for example,
    1 vs true, which Python dict equality treats as equal).
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class SysDispatcher:
    """Dispatches pending effect batches to op handlers and journals every completion.

    Lookup checks the durable `effects` table before calling a handler:
    - Same id + matching (op, args): return cached completion (replay / crash recovery).
    - Same id + mismatched (op, args): return an error without overwriting the journal.
    - New id: run handler (concurrently when an AsyncBatchExecutor is bound), attach
      meta.ms, persist immediately to `effects`, and commit.
    """

    def __init__(
        self,
        handlers: Mapping[str, EffectHandler],
        *,
        writer: sqlite3.Connection,
        run_id: int,
        executor: AsyncBatchExecutor | None = None,
    ) -> None:
        """Bind op handlers, serialized WAL writer, active run_id, and optional batch executor."""
        self._handlers = handlers
        self._writer = writer
        self._run_id = run_id
        self._executor = executor

    def __call__(self, effects: list[dict[str, Any]]) -> dict[str, Any]:
        """Dispatch one pending batch from SQLite into an {effect_id: completion} map."""
        if not isinstance(effects, list):
            raise TypeError(f"effects batch must be a list, got {type(effects).__name__}")

        if self._executor is None:
            completions: dict[str, Any] = {}
            for eff in effects:
                if not isinstance(eff, dict):
                    continue
                eff_id = eff.get("id")
                if not isinstance(eff_id, str) or not eff_id:
                    continue
                completions[eff_id] = self._dispatch_one(eff_id, eff)
            return completions

        completions = {}
        misses: list[BatchItem] = []
        seen_misses: dict[str, tuple[str, str]] = {}
        batch_errors: dict[str, dict[str, Any]] = {}
        for eff in effects:
            if not isinstance(eff, dict):
                continue
            eff_id = eff.get("id")
            if not isinstance(eff_id, str) or not eff_id:
                continue

            if eff_id in seen_misses:
                dup = self._validate_effect_args(eff_id, eff)
                if isinstance(dup, dict):
                    batch_errors[eff_id] = dup
                else:
                    op, canonical_args, _ = dup
                    if (op, canonical_args) != seen_misses[eff_id]:
                        expected_op = seen_misses[eff_id][0]
                        batch_errors[eff_id] = {
                            "ok": False,
                            "error": (
                                f"Effect idempotency mismatch for {eff_id}: expected {expected_op}"
                            ),
                        }
                continue

            prepared = self._prepare_effect(eff_id, eff)
            if isinstance(prepared, dict):
                completions[eff_id] = prepared
            else:
                seen_misses[eff_id] = (prepared[1], prepared[2])
                misses.append(prepared)

        if misses:
            completions.update(self._executor.execute_batch(misses, self._handlers, self._persist))
        completions.update(batch_errors)
        return completions

    @staticmethod
    def _validate_effect_args(
        eff_id: str,
        eff: dict[str, Any],
    ) -> dict[str, Any] | tuple[str, str, dict[str, Any]]:
        """Validate `op` and canonicalize `args` with strict RFC 8259 JSON encoding."""
        op = eff.get("op")
        if not isinstance(op, str) or not op:
            return {"ok": False, "error": f"Effect {eff_id} is missing a valid op"}

        args = eff.get("args", {})
        if not isinstance(args, dict):
            return {"ok": False, "error": f"Effect args for {eff_id} must be an object"}

        try:
            canonical_args = _canonical_json(args)
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"Effect args for {eff_id} are not JSON: {exc}"}
        return (op, canonical_args, args)

    def _prepare_effect(self, eff_id: str, eff: dict[str, Any]) -> dict[str, Any] | BatchItem:
        """Validate one effect and check the journal; return a cached dict or a miss BatchItem."""
        validated = self._validate_effect_args(eff_id, eff)
        if isinstance(validated, dict):
            return validated
        op, canonical_args, args = validated

        # Check the journal before dispatching so replay works even with an empty handler map.
        with closing(
            self._writer.execute(
                "SELECT op, args, completion FROM effects WHERE run_id = ? AND effect_id = ?",
                (self._run_id, eff_id),
            )
        ) as cur:
            row = cur.fetchone()

        if row is not None:
            stored_op = row["op"]
            stored_args = row["args"]
            stored_completion = row["completion"]
            if stored_op == op and stored_args == canonical_args:
                return json.loads(stored_completion)
            return {
                "ok": False,
                "error": f"Effect idempotency mismatch for {eff_id}: expected {stored_op}",
            }

        raw_timeout = eff.get("timeout_s")
        timeout_s = (
            float(raw_timeout)
            if (
                isinstance(raw_timeout, (int, float))
                and not isinstance(raw_timeout, bool)
                and math.isfinite(float(raw_timeout))
                and float(raw_timeout) > 0.0
            )
            else None
        )
        return (eff_id, op, canonical_args, args, timeout_s)

    def _dispatch_one(self, eff_id: str, eff: dict[str, Any]) -> dict[str, Any]:
        """Validate one effect, serve or reject from the effects journal, or run and persist it."""
        prepared = self._prepare_effect(eff_id, eff)
        if isinstance(prepared, dict):
            return prepared
        _, op, canonical_args, args, _ = prepared
        completion = self._run_handler(op, args)
        return self._persist(eff_id, op, canonical_args, completion)

    def _run_handler(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        """Invoke the matching handler, time it, and turn unknown ops or crashes into data."""
        handler = self._handlers.get(op)
        if handler is None:
            return {"ok": False, "error": f"Unknown effect op: {op}"}

        t0 = time.perf_counter()
        try:
            raw = handler(args)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return normalize_handler_output(raw, op, elapsed_ms)
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return {"ok": False, "error": str(exc), "meta": {"ms": elapsed_ms}}

    def _persist(
        self,
        eff_id: str,
        op: str,
        canonical_args: str,
        completion: dict[str, Any],
    ) -> dict[str, Any]:
        """Insert and commit a completed effect row immediately for crash-recovery durability."""
        try:
            completion_json = json.dumps(completion, allow_nan=False)
        except (TypeError, ValueError) as exc:
            completion = {"ok": False, "error": f"Non-JSON completion for {op}: {exc}"}
            completion_json = json.dumps(completion, allow_nan=False)

        # Commit each effect as it finishes so a crash mid-batch preserves completed work.
        try:
            self._writer.execute(
                """
                INSERT INTO effects (run_id, effect_id, op, args, completion)
                VALUES (?, ?, ?, ?, ?)
                """,
                (self._run_id, eff_id, op, canonical_args, completion_json),
            )
            self._writer.commit()
        except Exception as exc:
            self._writer.rollback()
            return {"ok": False, "error": f"Failed to persist effect {eff_id}: {exc}"}
        return completion
