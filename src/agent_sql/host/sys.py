"""Threadpool sys() effect dispatcher with journal-backed idempotency."""

import concurrent.futures
import json
import math
import queue
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import closing, suppress
from dataclasses import dataclass
from typing import Any

# Takes an effect's `args` dict and returns an envelope {"ok": bool, ...}.
type EffectHandler = Callable[[dict[str, Any]], Any]
# (effect_id, op, canonical_args, args_dict, optional_timeout_s)
type BatchItem = tuple[str, str, str, dict[str, Any], float | None]
type PersistCallback = Callable[[str, str, str, dict[str, Any]], dict[str, Any]]

_worker_ctx = threading.local()


def current_item_cancel() -> threading.Event | None:
    """Return the per-effect cancel event for the sync handler running on this thread."""
    event = getattr(_worker_ctx, "cancel_event", None)
    return event if isinstance(event, threading.Event) else None


def current_item_deadline() -> float | None:
    """Return the monotonic deadline for the sync handler running on this thread."""
    deadline = getattr(_worker_ctx, "deadline", None)
    return float(deadline) if isinstance(deadline, (int, float)) else None


def _positive_timeout(value: float | None) -> float | None:
    if value is None or not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) and fval > 0.0 else None


def with_timing(result: dict[str, Any], elapsed_ms: int) -> dict[str, Any]:
    """Shallow-copy a completion dict and ensure meta.ms is set without mutating handler output."""
    completion = dict(result)
    existing_meta = completion.get("meta")
    meta = dict(existing_meta) if isinstance(existing_meta, dict) else {}
    meta.setdefault("ms", elapsed_ms)
    completion["meta"] = meta
    return completion


def normalize_handler_output(raw: Any, op: str, elapsed_ms: int) -> dict[str, Any]:
    """Ensure a handler return value conforms to the `{"ok": bool, ...}` completion envelope."""
    if not isinstance(raw, dict) or not isinstance(raw.get("ok"), bool):
        return {
            "ok": False,
            "error": f"Handler for {op} must return a dict with boolean 'ok'",
            "meta": {"ms": elapsed_ms},
        }
    return with_timing(raw, elapsed_ms)


def _concurrency_limit_key(op: str, args: dict[str, Any]) -> tuple[str, int] | None:
    """Return `(concurrency_key, max_concurrency)` if args request a semaphore cap."""
    limit = args.get("max_concurrency")
    key = args.get("concurrency_key")
    if (
        isinstance(key, str)
        and key
        and isinstance(limit, int)
        and not isinstance(limit, bool)
        and limit > 0
    ):
        return key, limit
    if op == "llm.chat":
        model = args.get("model")
        cfg = model.get("config") if isinstance(model, dict) else None
        if isinstance(cfg, dict):
            m_limit = cfg.get("max_concurrency")
            if isinstance(m_limit, int) and not isinstance(m_limit, bool) and m_limit > 0:
                model_id = str(model.get("id") or args.get("model_id") or "default")
                return model_id, m_limit
    return None


def _canonical_json(value: Any) -> str:
    """Serialize strict JSON canonically so key order never triggers false mismatches."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(slots=True)
class _InFlight:
    eff_id: str
    op: str
    canonical_args: str
    args: dict[str, Any]
    timeout_s: float | None
    cancel_event: threading.Event
    started_at: float | None = None
    future: concurrent.futures.Future[None] | None = None


class BatchExecutor:
    """Runs effect batches concurrently on a thread pool while keeping SQLite commits serial.

    Completions flow back over a `SimpleQueue` so the SQLite worker thread commits each
    `effects` row immediately without cross-thread connection access.
    """

    def __init__(self, *, default_timeout_s: float = 60.0, max_workers: int = 16) -> None:
        self.default_timeout_s = default_timeout_s
        self.cancel_event = threading.Event()
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="agent_sql_io",
        )
        self._lock = threading.Lock()
        self._item_cancels: set[threading.Event] = set()
        self._active_queues: set[queue.SimpleQueue[tuple[Any, ...]]] = set()
        self._semaphores: dict[tuple[str, int], threading.Semaphore] = {}
        self._closed = False

    def _get_semaphore(self, key: tuple[str, int]) -> threading.Semaphore:
        with self._lock:
            sem = self._semaphores.get(key)
            if sem is None:
                sem = threading.Semaphore(key[1])
                self._semaphores[key] = sem
            return sem

    def cancel(self) -> None:
        """Signal cancellation and wake all active batch queues and in-flight handlers."""
        self.cancel_event.set()
        with self._lock:
            cancels = list(self._item_cancels)
            queues = list(self._active_queues)
        for ev in cancels:
            ev.set()
        for q in queues:
            q.put(("cancel",))

    def close(self) -> None:
        """Cancel pending items and shut down the thread pool."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "BatchExecutor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _run_one(
        self,
        entry: _InFlight,
        handler: EffectHandler,
        sem: threading.Semaphore | None,
        done_q: queue.SimpleQueue[tuple[Any, ...]],
    ) -> None:
        item_cancel = entry.cancel_event
        acquired = False
        try:
            # Poll semaphore acquisition briefly so queued items abort promptly on cancel.
            if sem is not None:
                while not (self.cancel_event.is_set() or item_cancel.is_set()):
                    if sem.acquire(timeout=0.05):
                        acquired = True
                        break
                if not acquired or self.cancel_event.is_set() or item_cancel.is_set():
                    cancelled = {"ok": False, "error": "cancelled", "meta": {"ms": 0}}
                    done_q.put(("done", entry.eff_id, cancelled))
                    return

            if self.cancel_event.is_set() or item_cancel.is_set():
                done_q.put(
                    ("done", entry.eff_id, {"ok": False, "error": "cancelled", "meta": {"ms": 0}})
                )
                return

            timeout = _positive_timeout(entry.timeout_s)
            if timeout is None:
                timeout = _positive_timeout(self.default_timeout_s)
            t0 = time.perf_counter()
            item_deadline = time.monotonic() + timeout if timeout is not None else None
            if item_deadline is not None:
                done_q.put(("started", entry.eff_id, item_deadline, t0))

            _worker_ctx.cancel_event = item_cancel
            _worker_ctx.deadline = item_deadline
            try:
                raw = handler(entry.args)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                completion = normalize_handler_output(raw, entry.op, elapsed_ms)
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                completion = {"ok": False, "error": str(exc), "meta": {"ms": elapsed_ms}}
            finally:
                _worker_ctx.cancel_event = None
                _worker_ctx.deadline = None

            done_q.put(("done", entry.eff_id, completion))
        finally:
            if acquired and sem is not None:
                sem.release()
            with self._lock:
                self._item_cancels.discard(item_cancel)

    def _settle_cancelled(
        self, pending: dict[str, _InFlight], completions: dict[str, Any]
    ) -> None:
        for eid, entry in pending.items():
            entry.cancel_event.set()
            completions[eid] = {"ok": False, "error": "cancelled", "meta": {"ms": 0}}
        pending.clear()

    def execute_batch(
        self,
        items: list[BatchItem],
        handlers: Mapping[str, EffectHandler],
        on_complete: PersistCallback,
    ) -> dict[str, Any]:
        """Run `items` concurrently and invoke `on_complete` on the caller thread per finish."""
        if not items:
            return {}

        done_q: queue.SimpleQueue[tuple[Any, ...]] = queue.SimpleQueue()
        with self._lock:
            if self._closed or self.cancel_event.is_set():
                return {
                    eff_id: {"ok": False, "error": "cancelled", "meta": {"ms": 0}}
                    for eff_id, _, _, _, _ in items
                }
            self._active_queues.add(done_q)

        completions: dict[str, Any] = {}
        pending: dict[str, _InFlight] = {}
        deadlines: dict[str, float] = {}
        batch_cancels: list[threading.Event] = []
        try:
            for eff_id, op, canonical_args, args, per_timeout in items:
                handler = handlers.get(op)
                if handler is None:
                    completions[eff_id] = on_complete(
                        eff_id,
                        op,
                        canonical_args,
                        {"ok": False, "error": f"Unknown effect op: {op}", "meta": {"ms": 0}},
                    )
                    continue

                item_cancel = threading.Event()
                with self._lock:
                    if self._closed or self.cancel_event.is_set():
                        completions[eff_id] = {
                            "ok": False,
                            "error": "cancelled",
                            "meta": {"ms": 0},
                        }
                        continue
                    self._item_cancels.add(item_cancel)
                    batch_cancels.append(item_cancel)

                limit_key = _concurrency_limit_key(op, args)
                sem = self._get_semaphore(limit_key) if limit_key is not None else None
                entry = _InFlight(eff_id, op, canonical_args, args, per_timeout, item_cancel)
                try:
                    entry.future = self._pool.submit(self._run_one, entry, handler, sem, done_q)
                except RuntimeError:
                    with self._lock:
                        self._item_cancels.discard(item_cancel)
                    completions[eff_id] = {"ok": False, "error": "cancelled", "meta": {"ms": 0}}
                    continue
                pending[eff_id] = entry

            while pending:
                if self.cancel_event.is_set():
                    self._settle_cancelled(pending, completions)
                    break

                wait_s = (
                    max(0.0, min(deadlines.values()) - time.monotonic()) if deadlines else None
                )
                events: list[tuple[Any, ...]] = []
                with suppress(queue.Empty):
                    events.append(done_q.get(timeout=wait_s))
                # Drain queued completions before checking deadlines to avoid spurious timeouts.
                while True:
                    try:
                        events.append(done_q.get_nowait())
                    except queue.Empty:
                        break

                cancelled = False
                for ev in events:
                    kind = ev[0]
                    if kind == "cancel":
                        self._settle_cancelled(pending, completions)
                        cancelled = True
                        break
                    if kind == "started":
                        _, eid, dl, t0 = ev
                        if eid in pending:
                            deadlines[eid] = dl
                            pending[eid].started_at = t0
                    elif kind == "done":
                        _, eid, comp = ev
                        entry = pending.pop(eid, None)
                        deadlines.pop(eid, None)
                        if entry is None:
                            continue
                        if self.cancel_event.is_set() and comp.get("error") == "cancelled":
                            completions[eid] = comp
                        else:
                            completions[eid] = on_complete(
                                eid, entry.op, entry.canonical_args, comp
                            )

                if cancelled:
                    break
                if self.cancel_event.is_set():
                    self._settle_cancelled(pending, completions)
                    break

                now_mono = time.monotonic()
                now_perf = time.perf_counter()
                expired = [eid for eid, dl in deadlines.items() if now_mono >= dl]
                for eid in expired:
                    deadlines.pop(eid, None)
                    entry = pending.pop(eid, None)
                    if entry is None:
                        continue
                    entry.cancel_event.set()
                    elapsed_ms = (
                        int((now_perf - entry.started_at) * 1000)
                        if entry.started_at is not None
                        else 0
                    )
                    completions[eid] = on_complete(
                        eid,
                        entry.op,
                        entry.canonical_args,
                        {"ok": False, "error": "timeout", "meta": {"ms": elapsed_ms}},
                    )
        finally:
            for entry in pending.values():
                entry.cancel_event.set()
                if entry.future is not None:
                    entry.future.cancel()
            with self._lock:
                self._active_queues.discard(done_q)
                for ev in batch_cancels:
                    self._item_cancels.discard(ev)

        return completions


class SysDispatcher:
    """Dispatches pending effect batches to op handlers and journals every completion.

    Lookup checks the durable `effects` table before calling a handler:
    - Same id + matching (op, args): return cached completion (replay / crash recovery).
    - Same id + mismatched (op, args): return an error without overwriting the journal.
    - New id: run handler concurrently via `BatchExecutor`, attach `meta.ms`, persist
      immediately to `effects`, and commit serially on the caller thread.
    """

    def __init__(
        self,
        handlers: Mapping[str, EffectHandler],
        *,
        writer: sqlite3.Connection,
        run_id: int,
        executor: BatchExecutor | None = None,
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

        completions: dict[str, Any] = {}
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
            if self._executor is not None:
                completions.update(
                    self._executor.execute_batch(misses, self._handlers, self._persist)
                )
            else:
                with BatchExecutor() as temp_executor:
                    completions.update(
                        temp_executor.execute_batch(misses, self._handlers, self._persist)
                    )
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
            stored_op, stored_args, stored_completion = (
                row["op"],
                row["args"],
                row["completion"],
            )
            if stored_op == op and stored_args == canonical_args:
                return json.loads(stored_completion)
            return {
                "ok": False,
                "error": f"Effect idempotency mismatch for {eff_id}: expected {stored_op}",
            }

        raw_timeout = eff.get("timeout_s")
        timeout_s = _positive_timeout(raw_timeout)
        return (eff_id, op, canonical_args, args, timeout_s)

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
