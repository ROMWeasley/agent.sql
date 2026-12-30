"""Terminal styling, table rendering, and trace formatting helpers."""

import json
import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TextIO

from agent_sql.host.runner import Tick

if TYPE_CHECKING:
    from agent_sql.host.replay import ReplayResult


class Style:
    """Minimal ANSI formatter that stays inert on pipes or when NO_COLOR is set."""

    def __init__(self, stream: TextIO, *, no_color: bool = False) -> None:
        self.enabled = (not no_color) and (not os.environ.get("NO_COLOR")) and stream.isatty()

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def status(self, value: str) -> str:
        if value == "done":
            return self.green(value)
        if value == "running":
            return self.cyan(value)
        if value in ("limit", "stuck", "cancelled", "suspended"):
            return self.yellow(value)
        if value == "failed":
            return self.red(value)
        return value


def format_cell(value: Any) -> str:
    """Format a single table cell value, truncating long strings cleanly."""
    if value is None:
        return "-"
    text = str(value).replace("\n", " ")
    return text if len(text) <= 72 else f"{text[:69]}..."


def print_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    stream: TextIO,
    style: Style,
    right_align: set[int] | None = None,
) -> None:
    """Render an aligned plain-text table with a light horizontal header rule."""
    str_rows = [[format_cell(v) for v in row] for row in rows]
    widths = [
        max([len(h), *(len(r[idx]) for r in str_rows)]) for idx, h in enumerate(headers)
    ]
    align_right = right_align or set()

    def _fmt_row(vals: Sequence[str]) -> str:
        parts = [
            v.rjust(widths[i]) if i in align_right else v.ljust(widths[i])
            for i, v in enumerate(vals)
        ]
        return "  ".join(parts).rstrip()

    print(style.bold(_fmt_row(headers)), file=stream)
    print(style.dim("─" * sum(widths) + "─" * (2 * max(0, len(widths) - 1))), file=stream)
    for row in str_rows:
        print(_fmt_row(row), file=stream)


def format_tick(t: Tick) -> str:
    """Format a single Tick as a compact one-line summary for terminal output."""
    pending_ids = [str(eff.get("id", "?")) for eff in t.pending]
    comp_keys = list(t.completions)
    return (
        f"tick={t.tick:<2d} phase={t.phase:<8s} status={t.status:<7s} "
        f"active={t.active_task or '-':<4s} pending={pending_ids} completions={comp_keys}"
    )


def format_stream_tick(t: Tick, style: Style) -> str | None:
    """Format an effect or halt tick for live `--stream` CLI output."""
    if t.phase == "effect" and t.pending:
        ops = ", ".join(
            f"{e.get('op')}({e['args'].get('name')})"
            if e.get("op") in ("py.call", "sql.query", "mcp.call")
            and isinstance(e.get("args"), dict)
            else str(e.get("op"))
            for e in t.pending
        )
        tick_prefix = style.dim(f"  tick {t.tick:<3d} ")
        return f"{tick_prefix}{style.cyan('effect  ')}{ops}"
    if t.phase == "halt":
        tokens = t.usage.get("tokens", 0)
        cost = float(t.usage.get("cost_usd", 0.0) or 0.0)
        wall = int(t.usage.get("wall_ms", 0) or 0)
        extras = ""
        if cost > 0:
            extras += f"  cost=${cost:.6f}"
        if wall > 0:
            extras += f"  wall={wall}ms"
        prefix = style.dim(f"  tick {t.tick:<3d} ")
        return f"{prefix}{style.status(t.status)}  tokens={tokens}{extras}"
    return None


def print_trace(
    summary: Mapping[str, Any],
    timeline: Sequence[Mapping[str, Any]],
    *,
    all_ticks: bool,
    stream: TextIO,
    style: Style,
) -> None:
    """Render a run summary header, execution timeline, and final result."""
    model_label = summary["model_name"] or "-"
    run_label = style.bold(f"run #{summary['run_id']}")
    summary_map = dict(summary)
    cost = float(summary_map.get("cost_usd") or 0.0)
    wall = int(summary_map.get("wall_ms") or 0)
    cost_part = f"  cost=${cost:.6f}" if cost > 0 else ""
    wall_part = f"  wall={wall}ms" if wall > 0 else ""
    session_part = f"  session={summary_map['session_id']}" if summary_map.get("session_id") else ""
    header = (
        f"{run_label}  "
        f"agent={summary['agent_id']}{session_part}  model={model_label}  "
        f"status={style.status(summary['status'])}  "
        f"tokens={summary['tokens']}{cost_part}  "
        f"effects={summary['effect_count']} ({summary['effect_ms']}ms){wall_part}"
    )
    print(header, file=stream)
    print(style.dim("─" * 78), file=stream)

    rows_to_show = (
        timeline
        if all_ticks
        else [r for r in timeline if r["tick"] == 0 or r["phase"] != "sched"]
    )
    for r in rows_to_show:
        phase = str(r["phase"])
        phase_txt = style.cyan(f"{phase:<8s}") if phase == "effect" else f"{phase:<8s}"
        detail = ""
        if r["effect_summary"]:
            ms_part = f" ({r['batch_ms']}ms)" if r["batch_ms"] is not None else ""
            detail = f"{r['effect_summary']}{ms_part}"
        elif phase == "halt":
            detail = style.status(str(r["status"]))
        elif r["active_task"]:
            detail = f"task={r['active_task']}"
        ckpt = style.dim(" [ckpt]") if r["has_checkpoint"] and all_ticks else ""
        tick_label = style.dim(f"t{r['tick']:<3d}")
        print(f"  {tick_label} {phase_txt} {detail}{ckpt}".rstrip(), file=stream)

    if summary["result"] is not None:
        print(style.dim("─" * 78), file=stream)
        raw_res = json.loads(summary["result"])
        res_text = raw_res if isinstance(raw_res, str) else json.dumps(raw_res)
        print(f"{style.dim('result:')} {res_text}", file=stream)


def print_runs(rows: Sequence[Mapping[str, Any]], *, stream: TextIO, style: Style) -> None:
    """Render recent `run_summary` rows as an aligned terminal table."""
    if not rows:
        print(style.dim("(no runs)"), file=stream)
        return

    table_rows = [
        (
            r["run_id"],
            r["agent_id"],
            r["session_id"] or "-",
            r["model_name"] or "-",
            r["status"],
            r["ticks"],
            r["effect_count"],
            r["tokens"],
            r["effect_ms"],
            r["started_at"],
        )
        for r in rows
    ]
    print_table(
        (
            "run",
            "agent",
            "session",
            "model",
            "status",
            "ticks",
            "effects",
            "tokens",
            "ms",
            "started_at",
        ),
        table_rows,
        stream=stream,
        style=style,
        right_align={0, 5, 6, 7, 8},
    )


def print_replay(
    result: "ReplayResult",
    *,
    out_stream: TextIO,
    err_stream: TextIO,
    style: Style,
    err_style: Style,
) -> None:
    """Render a read-only replay verification summary and any warnings or mismatches."""
    for warning in result.warnings:
        print(f"{err_style.yellow('warning')}: {warning}", file=err_stream)

    trace_info = (
        "trace=off"
        if result.trace_ticks_checked == 0
        else f"trace={result.trace_ticks_checked} ({result.trace_checkpoints_checked} ckpt)"
    )
    detail = (
        f"run #{result.run_id}  agent={result.agent_id}  status={style.status(result.status)}  "
        f"ticks={result.ticks}  effects={result.effects_replayed}  {trace_info}"
    )
    if result.matched:
        print(f"{style.green('ok')}  {detail}", file=out_stream)
        return

    print(f"{err_style.red('mismatch')}  {detail}", file=err_stream)
    for item in result.mismatches:
        print(f"  - {item}", file=err_stream)
