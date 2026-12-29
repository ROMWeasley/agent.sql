"""Background asyncio batch executor with thread pool, per-model concurrency, and cancel."""

import asyncio
import concurrent.futures
import inspect
import math
import queue
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext, suppress
from typing import Any

# (effect_id, op, canonical_args, args_dict, optional_timeout_s)
type BatchItem = tuple[str, str, str, dict[str, Any], float | None]
type PersistCallback = Callable[[str, str, str, dict[str, Any]], dict[str, Any]]
type AnyHandler = Callable[[dict[str, Any]], Any]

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
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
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


def _model_limit_key(op: str, args: dict[str, Any]) -> tuple[str, int] | None:
    """Return `(model_id, max_concurrency)` if `llm.chat` args specify a positive cap."""
    if op != "llm.chat":
        return None
    model = args.get("model")
    if not isinstance(model, dict):
        return None
    cfg = model.get("config")
    if not isinstance(cfg, dict):
        return None
    limit = cfg.get("max_concurrency")
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        model_id = str(model.get("id") or args.get("model_id") or "default")
        return model_id, limit
    return None


class AsyncBatchExecutor:
    """Runs effect batches concurrently on a background asyncio loop while keeping SQLite serial.

    Handlers run on the event loop (or in a thread pool for sync handlers). As each individual
    effect finishes, its completion is pushed back over a SimpleQueue so the SQLite worker
    thread commits every `effects` row serially without cross-thread connection access.
    """

    def __init__(self, *, default_timeout_s: float = 60.0, max_workers: int = 16) -> None:
        self.default_timeout_s = default_timeout_s
        self.cancel_event = threading.Event()
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="agent_sql_io",
        )
        self._loop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._item_cancels: set[threading.Event] = set()
        self._item_cancels_lock = threading.Lock()
        self._semaphores: dict[tuple[str, int], asyncio.Semaphore] = {}
        self._closed = False
        self._loop_thread = threading.Thread(
            target=self._run_loop,
            name="agent_sql_loop",
            daemon=True,
        )
        self._loop_thread.start()
        self._loop_ready.wait(timeout=5.0)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop_ready.set()
        self._loop.run_forever()

    def _get_semaphore(self, key: tuple[str, int]) -> asyncio.Semaphore:
        sem = self._semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(key[1])
            self._semaphores[key] = sem
        return sem

    def cancel(self) -> None:
        """Signal cancellation and abort all active asyncio effect tasks immediately."""
        self.cancel_event.set()
        with self._item_cancels_lock:
            for ev in list(self._item_cancels):
                ev.set()
        if self._closed or not self._loop.is_running():
            return

        def _cancel_tasks() -> None:
            for task in list(self._active_tasks):
                task.cancel()

        with suppress(RuntimeError):
            self._loop.call_soon_threadsafe(_cancel_tasks)

    def close(self) -> None:
        """Cancel pending tasks, stop the event loop, and join background threads."""
        if self._closed:
            return
        self.cancel()
        self._closed = True
        if self._loop.is_running():
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._loop.stop)
        self._loop_thread.join(timeout=2.0)
        if not self._loop.is_running():
            self._loop.close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "AsyncBatchExecutor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def execute_batch(
        self,
        items: list[BatchItem],
        handlers: Mapping[str, AnyHandler],
        on_complete: PersistCallback,
    ) -> dict[str, Any]:
        """Run `items` concurrently and invoke `on_complete` on the caller thread per finish."""
        if not items:
            return {}
        if self.cancel_event.is_set():
            return {
                eff_id: {"ok": False, "error": "cancelled", "meta": {"ms": 0}}
                for eff_id, _, _, _, _ in items
            }

        done_q: queue.SimpleQueue[tuple[str, str, str, dict[str, Any]] | None] = queue.SimpleQueue()

        async def _run_one(item: BatchItem) -> None:
            eff_id, op, canonical_args, args, per_timeout = item
            handler = handlers.get(op)
            if handler is None:
                done_q.put(
                    (
                        eff_id,
                        op,
                        canonical_args,
                        {"ok": False, "error": f"Unknown effect op: {op}", "meta": {"ms": 0}},
                    )
                )
                return

            timeout = _positive_timeout(per_timeout)
            if timeout is None:
                timeout = _positive_timeout(self.default_timeout_s)
            limit_key = _model_limit_key(op, args)
            sem_ctx = self._get_semaphore(limit_key) if limit_key is not None else nullcontext()

            item_cancel = threading.Event()
            with self._item_cancels_lock:
                self._item_cancels.add(item_cancel)

            t0 = time.perf_counter()
            completion: dict[str, Any]
            try:
                async with sem_ctx:
                    if self.cancel_event.is_set():
                        raise asyncio.CancelledError

                    item_deadline = time.monotonic() + timeout if timeout is not None else None

                    def _call_sync() -> Any:
                        _worker_ctx.cancel_event = item_cancel
                        _worker_ctx.deadline = item_deadline
                        try:
                            return handler(args)
                        finally:
                            _worker_ctx.cancel_event = None
                            _worker_ctx.deadline = None

                    async def _invoke() -> Any:
                        if inspect.iscoroutinefunction(handler):
                            return await handler(args)
                        return await self._loop.run_in_executor(self._pool, _call_sync)

                    raw = (
                        await asyncio.wait_for(_invoke(), timeout=timeout)
                        if timeout is not None
                        else await _invoke()
                    )
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                completion = normalize_handler_output(raw, op, elapsed_ms)
            except TimeoutError:
                item_cancel.set()
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                completion = {"ok": False, "error": "timeout", "meta": {"ms": elapsed_ms}}
            except asyncio.CancelledError:
                item_cancel.set()
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                completion = {"ok": False, "error": "cancelled", "meta": {"ms": elapsed_ms}}
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                completion = {"ok": False, "error": str(exc), "meta": {"ms": elapsed_ms}}
            finally:
                with self._item_cancels_lock:
                    self._item_cancels.discard(item_cancel)

            done_q.put((eff_id, op, canonical_args, completion))

        async def _run_batch() -> None:
            tasks: list[asyncio.Task[Any]] = []
            try:
                for item in items:
                    task = asyncio.create_task(_run_one(item))
                    self._active_tasks.add(task)
                    tasks.append(task)
                await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                for task in tasks:
                    self._active_tasks.discard(task)
                done_q.put(None)

        # Drain completions as each effect finishes so completed work hits `effects`
        # before slower sibling effects in the batch finish.
        batch_fut = asyncio.run_coroutine_threadsafe(_run_batch(), self._loop)
        completions: dict[str, Any] = {}
        while True:
            entry = done_q.get()
            if entry is None:
                break
            eff_id, op, canonical_args, completion = entry
            if self.cancel_event.is_set() and completion.get("error") == "cancelled":
                completions[eff_id] = completion
            else:
                completions[eff_id] = on_complete(eff_id, op, canonical_args, completion)

        batch_fut.result()
        return completions
