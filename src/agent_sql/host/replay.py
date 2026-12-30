"""Read-only deterministic journal replay and definition-drift verification."""

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_sql.host.db import connect_readonly_db
from agent_sql.host.runner import Tick, load_sql, run_kernel
from agent_sql.host.sys import _canonical_json

_HOST_ONLY_SETTINGS = frozenset({"trace_level", "effect_timeout_s"})
_REPLAYABLE_STATUSES = frozenset({"done", "failed", "limit", "stuck"})
_CHECKPOINT_COLS = ("tasks", "contexts", "pending", "completions")
_MAX_TICK_MISMATCHES = 5


class ReplayError(RuntimeError):
    """Raised when a run cannot be replayed (e.g. non-terminal or legacy snapshot)."""


class DefinitionDriftError(ReplayError):
    """Raised when live definitions diverge from the run's frozen catalog snapshot."""

    def __init__(self, run_id: int, diffs: tuple[str, ...]) -> None:
        self.run_id = run_id
        self.diffs = diffs
        super().__init__(f"Definition drift for run #{run_id}: {'; '.join(diffs)}")


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """Outcome of verifying one recorded run against its effects journal and trace."""

    run_id: int
    agent_id: str
    matched: bool
    status: str
    result: Any
    usage: dict[str, Any]
    ticks: int
    effects_replayed: int
    trace_ticks_checked: int
    trace_checkpoints_checked: int
    mismatches: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _eq_json(left: Any, right: Any) -> bool:
    """Compare JSON values with strict types and key-order-insensitive objects."""
    return _canonical_json(left) == _canonical_json(right)


def _diff_keyed_rows(
    label: str,
    stored_rows: list[dict[str, Any]],
    live_rows: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], Any],
    fmt_key: Callable[[Any], str],
) -> list[str]:
    """Diff two lists of row dicts by primary key and report field-level changes."""
    stored_map = {key_fn(r): r for r in stored_rows}
    live_map = {key_fn(r): r for r in live_rows}
    diffs: list[str] = []
    for key in sorted(stored_map.keys() | live_map.keys()):
        if key not in live_map:
            diffs.append(f"{label} {fmt_key(key)} removed")
        elif key not in stored_map:
            diffs.append(f"{label} {fmt_key(key)} added")
        else:
            s_row = stored_map[key]
            l_row = live_map[key]
            for field in sorted(s_row.keys() | l_row.keys()):
                if not _eq_json(s_row.get(field), l_row.get(field)):
                    diffs.append(f"{label} {fmt_key(key)}.{field} changed")
    return diffs


def _diff_edges(
    label: str,
    stored_rows: list[dict[str, Any]],
    live_rows: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], tuple[str, ...]],
) -> list[str]:
    """Diff two pure join-table row lists as sets of tuples."""
    stored_set = {key_fn(r) for r in stored_rows}
    live_set = {key_fn(r) for r in live_rows}
    diffs: list[str] = []
    for key in sorted(stored_set | live_set):
        if key not in live_set:
            diffs.append(f"{label} {key!r} removed")
        elif key not in stored_set:
            diffs.append(f"{label} {key!r} added")
    return diffs


def _uses_default_model(agents: list[dict[str, Any]]) -> bool:
    return any(a.get("kind") == "llm" and a.get("model_id") is None for a in agents)


_KEYED_SECTIONS: tuple[
    tuple[str, str, Callable[[dict[str, Any]], Any], Callable[[Any], str]], ...
] = (
    ("agent", "agents", lambda r: str(r["id"]), repr),
    (
        "agent_children",
        "agent_children",
        lambda r: (str(r["parent_id"]), int(r["position"])),
        lambda k: f"{k[0]!r}[{k[1]}]",
    ),
    ("model", "models", lambda r: str(r["id"]), repr),
    ("tool_server", "tool_servers", lambda r: str(r["id"]), repr),
    (
        "tool",
        "tools",
        lambda r: (str(r["server_id"]), str(r["name"])),
        lambda k: repr(f"{k[0]}.{k[1]}"),
    ),
)

_EDGE_SECTIONS: tuple[tuple[str, str, Callable[[dict[str, Any]], tuple[str, ...]]], ...] = (
    ("agent_subagent", "agent_subagents", lambda r: (str(r["agent_id"]), str(r["subagent_id"]))),
    (
        "agent_tool",
        "agent_tools",
        lambda r: (str(r["agent_id"]), str(r["server_id"]), r.get("tool_name") or "*"),
    ),
)


def _filter_settings(snap: dict[str, Any], keep_default_model: bool) -> dict[str, Any]:
    return {
        k: v
        for k, v in (snap.get("settings") or {}).items()
        if k not in _HOST_ONLY_SETTINGS and (keep_default_model or k != "default_model")
    }


def _diff_snapshots(stored: dict[str, Any], live: dict[str, Any]) -> list[str]:
    """Compare two catalog snapshots, ignoring host-only settings and unused default_model."""
    diffs: list[str] = []
    for label, section, key_fn, fmt_key in _KEYED_SECTIONS:
        diffs.extend(
            _diff_keyed_rows(label, stored.get(section, []), live.get(section, []), key_fn, fmt_key)
        )
    for label, section, key_fn in _EDGE_SECTIONS:
        diffs.extend(_diff_edges(label, stored.get(section, []), live.get(section, []), key_fn))

    keep_default = _uses_default_model(stored.get("agents", [])) or _uses_default_model(
        live.get("agents", [])
    )
    s_cfg = _filter_settings(stored, keep_default)
    l_cfg = _filter_settings(live, keep_default)
    for key in sorted(s_cfg.keys() | l_cfg.keys()):
        if key not in l_cfg:
            diffs.append(f"setting {key!r} removed")
        elif key not in s_cfg:
            diffs.append(f"setting {key!r} added ({l_cfg[key]!r})")
        elif s_cfg[key] != l_cfg[key]:
            diffs.append(f"setting {key!r} changed ({s_cfg[key]!r} -> {l_cfg[key]!r})")
    return diffs


class _ReplayJournal:
    """In-memory read-only sys() oracle backed by recorded `effects` rows."""

    def __init__(self, conn: sqlite3.Connection, run_id: int) -> None:
        self._entries: dict[str, tuple[str, str, str]] = {}
        self.consumed_ids: set[str] = set()
        self.divergences: list[str] = []
        with closing(
            conn.execute(
                "SELECT effect_id, op, args, completion FROM effects"
                " WHERE run_id = ? ORDER BY effect_id ASC",
                (run_id,),
            )
        ) as cur:
            for row in cur:
                canonical_args = _canonical_json(json.loads(row["args"]))
                self._entries[str(row["effect_id"])] = (
                    str(row["op"]),
                    canonical_args,
                    str(row["completion"]),
                )

    @property
    def effect_ids(self) -> set[str]:
        return set(self._entries)

    def _fail(self, eff_id: str, msg: str, out: dict[str, Any]) -> None:
        self.divergences.append(msg)
        out[eff_id] = {"ok": False, "error": msg}

    def __call__(self, effects: list[dict[str, Any]]) -> dict[str, Any]:
        completions: dict[str, Any] = {}
        seen_batch: dict[str, tuple[str, str]] = {}
        for eff in effects:
            if not isinstance(eff, dict):
                continue
            eff_id = eff.get("id")
            if not isinstance(eff_id, str) or not eff_id:
                continue
            op = eff.get("op")
            args = eff.get("args", {})
            if not isinstance(op, str) or not op or not isinstance(args, dict):
                self._fail(eff_id, f"effect '{eff_id}' has invalid op or args", completions)
                continue
            try:
                canonical_args = _canonical_json(args)
            except (TypeError, ValueError) as exc:
                self._fail(eff_id, f"effect '{eff_id}' args are not JSON: {exc}", completions)
                continue
            if eff_id in seen_batch:
                if (op, canonical_args) != seen_batch[eff_id]:
                    msg = f"duplicate effect '{eff_id}' with mismatched op/args in batch"
                    self._fail(eff_id, msg, completions)
                continue
            seen_batch[eff_id] = (op, canonical_args)

            entry = self._entries.get(eff_id)
            if entry is None:
                self._fail(eff_id, f"effect '{eff_id}' ({op}) missing from journal", completions)
                continue
            self.consumed_ids.add(eff_id)
            stored_op, stored_args, stored_completion = entry
            if stored_op != op or stored_args != canonical_args:
                msg = f"effect '{eff_id}' mismatch against journal (expected {stored_op})"
                self._fail(eff_id, msg, completions)
                continue
            completions[eff_id] = json.loads(stored_completion)
        return completions


def _verify_replay(
    conn: sqlite3.Connection,
    *,
    run_id: int,
    run_row: sqlite3.Row,
    journal: _ReplayJournal,
    replayed_ticks: list[Tick],
) -> tuple[list[str], int, int]:
    """Compare replayed outcome, journal usage, and trace rows against persisted DB records."""
    mismatches: list[str] = list(journal.divergences)

    unused = sorted(journal.effect_ids - journal.consumed_ids)
    if unused:
        mismatches.append(f"unused journal effect(s): {', '.join(unused)}")

    last_tick = replayed_ticks[-1]
    stored_status = str(run_row["status"])
    if last_tick.status != stored_status:
        mismatches.append(
            f"status mismatch: recorded {stored_status!r}, replayed {last_tick.status!r}"
        )

    stored_result = json.loads(run_row["result"]) if run_row["result"] is not None else None
    stored_usage = json.loads(run_row["usage"])
    stored_messages = json.loads(run_row["messages"]) if run_row["messages"] is not None else None
    t1_ctx = last_tick.contexts.get("t1", {})
    raw_messages = t1_ctx.get("messages") if isinstance(t1_ctx, dict) else None
    replayed_messages = raw_messages if isinstance(raw_messages, list) else None
    for label, recorded, replayed in (
        ("result", stored_result, last_tick.tasks.get("t1", {}).get("result")),
        ("usage", stored_usage, last_tick.usage),
        ("messages", stored_messages, replayed_messages),
    ):
        if not _eq_json(recorded, replayed):
            mismatches.append(f"{label} mismatch between runs.{label} and replayed {label}")

    with closing(
        conn.execute(
            "SELECT tick, seq, status, phase, active_task, tasks, contexts,"
            " pending, completions, usage FROM trace WHERE run_id = ? ORDER BY tick ASC",
            (run_id,),
        )
    ) as cur:
        trace_rows = cur.fetchall()

    if not trace_rows:
        return mismatches, 0, 0

    if len(replayed_ticks) != len(trace_rows):
        mismatches.append(
            f"trace tick count mismatch: recorded {len(trace_rows)}, replayed {len(replayed_ticks)}"
        )

    checkpoints_checked = 0
    tick_mismatches: list[str] = []
    for tick, row in zip(replayed_ticks, trace_rows, strict=False):
        meta_recorded = (
            int(row["tick"]),
            int(row["seq"]),
            str(row["status"]),
            str(row["phase"]),
            row["active_task"],
        )
        meta_replayed = (tick.tick, tick.seq, tick.status, tick.phase, tick.active_task)
        if meta_recorded != meta_replayed:
            tick_mismatches.append(f"tick {row['tick']} metadata mismatch")
            continue
        if row["usage"] is not None and not _eq_json(json.loads(row["usage"]), tick.usage):
            tick_mismatches.append(f"tick {row['tick']} usage mismatch")
            continue
        has_ckpt = False
        for col in _CHECKPOINT_COLS:
            raw_col = row[col]
            if raw_col is not None:
                has_ckpt = True
                if not _eq_json(json.loads(raw_col), getattr(tick, col)):
                    tick_mismatches.append(f"tick {row['tick']} checkpoint '{col}' mismatch")
                    break
        if has_ckpt:
            checkpoints_checked += 1

    if len(tick_mismatches) <= _MAX_TICK_MISMATCHES:
        mismatches.extend(tick_mismatches)
    else:
        mismatches.extend(tick_mismatches[:_MAX_TICK_MISMATCHES])
        mismatches.append(
            f"... and {len(tick_mismatches) - _MAX_TICK_MISMATCHES} more trace mismatch(es)"
        )

    return mismatches, len(trace_rows), checkpoints_checked


def replay_run(
    db_path: Path | str,
    *,
    run_id: int | None = None,
    on_tick: Callable[[Tick], None] | None = None,
) -> ReplayResult:
    """Replay a recorded run read-only from its effects journal and verify outcomes."""
    with closing(connect_readonly_db(db_path)) as conn:
        if run_id is None:
            latest = conn.execute("SELECT MAX(id) FROM runs").fetchone()
            if latest is None or latest[0] is None:
                raise ValueError("No runs recorded in database")
            target_id = int(latest[0])
        else:
            target_id = int(run_id)

        run_row = conn.execute("SELECT * FROM runs WHERE id = ?", (target_id,)).fetchone()
        if run_row is None:
            raise ValueError(f"Run #{target_id} not found")

        status = str(run_row["status"])
        if status not in _REPLAYABLE_STATUSES:
            raise ReplayError(f"Run #{target_id} has non-replayable status: {status}")

        stored_defs = json.loads(run_row["definitions"])
        if not isinstance(stored_defs, dict) or stored_defs.get("snapshot_version") != 2:
            raise ReplayError(
                f"Run #{target_id} uses a legacy snapshot without full catalog metadata"
            )

        warnings: list[str] = []
        live_sqlite = str(conn.execute("SELECT sqlite_version()").fetchone()[0])
        stored_sqlite = stored_defs.get("sqlite_version")
        if stored_sqlite != live_sqlite:
            warnings.append(
                f"SQLite version mismatch: recorded {stored_sqlite!r}, running {live_sqlite!r}"
            )

        agent_id = str(run_row["agent_id"])
        live_row = conn.execute(load_sql("snapshot.sql"), {"agent_id": agent_id}).fetchone()
        if live_row is None:
            raise DefinitionDriftError(target_id, (f"root agent {agent_id!r} no longer exists",))

        live_defs = json.loads(live_row["definitions"])
        diffs = _diff_snapshots(stored_defs, live_defs)
        if diffs:
            raise DefinitionDriftError(target_id, tuple(diffs))

        input_data = json.loads(run_row["input"])
        raw_seed = stored_defs.get("session_messages")
        seed_messages = raw_seed if isinstance(raw_seed, list) else []
        journal = _ReplayJournal(conn, target_id)

        replayed_ticks: list[Tick] = []
        with closing(
            run_kernel(
                conn,
                agent_id=agent_id,
                input_data=input_data,
                seed_messages=seed_messages,
                sys_fn=journal,
            )
        ) as stream:
            for tick in stream:
                replayed_ticks.append(tick)
                if on_tick is not None:
                    on_tick(tick)

        if not replayed_ticks:
            raise ReplayError(f"Kernel produced no ticks for run #{target_id}")

        mismatches, trace_ticks_checked, trace_checkpoints_checked = _verify_replay(
            conn,
            run_id=target_id,
            run_row=run_row,
            journal=journal,
            replayed_ticks=replayed_ticks,
        )
        last_tick = replayed_ticks[-1]
        return ReplayResult(
            run_id=target_id,
            agent_id=agent_id,
            matched=not mismatches,
            status=last_tick.status,
            result=last_tick.tasks.get("t1", {}).get("result"),
            usage=last_tick.usage,
            ticks=len(replayed_ticks),
            effects_replayed=len(journal.consumed_ids),
            trace_ticks_checked=trace_ticks_checked,
            trace_checkpoints_checked=trace_checkpoints_checked,
            mismatches=tuple(mismatches),
            warnings=tuple(warnings),
        )
