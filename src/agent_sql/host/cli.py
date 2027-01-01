"""Command-line interface for agent.sql (`agent-sql`)."""

import argparse
import importlib.util
import json
import os
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, TextIO

from agent_sql.handlers.py_tool import ToolRegistry, ToolSpec
from agent_sql.host.db import connect_readonly_db, open_db, split_sql_statements
from agent_sql.host.discover import discover_mcp_tools
from agent_sql.host.runner import Tick, run_agent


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


def _format_effect_label(eff: Mapping[str, Any]) -> str:
    """Render a concise label for live `--stream` effect output."""
    op = str(eff.get("op"))
    args = eff.get("args")
    if not isinstance(args, dict):
        return op
    if op in ("py.call", "sql.query", "mcp.call") and "name" in args:
        return f"{op}({args.get('name')})"
    if op == "http.post":
        body = args.get("body")
        if isinstance(body, dict):
            if isinstance(body.get("model"), str) and isinstance(body.get("messages"), list):
                return f"http.post({body['model']})"
            if isinstance(body.get("method"), str):
                params = body.get("params")
                if isinstance(params, dict) and isinstance(params.get("name"), str):
                    return f"http.post({body['method']}:{params['name']})"
                return f"http.post({body['method']})"
    return op


def format_stream_tick(t: Tick, style: Style) -> str | None:
    """Format an effect or halt tick for live `--stream` CLI output."""
    if t.phase == "effect" and t.pending:
        ops = ", ".join(_format_effect_label(e) for e in t.pending)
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


def _load_tool_files(paths: Sequence[str]) -> ToolRegistry:
    """Import Python files and register every `@tool`-decorated callable found."""
    registry = ToolRegistry()
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise ValueError(f"Tool file not found: {raw_path}")
        mod_name = f"agent_sql_user_tools_{path.stem}_{abs(hash(path))}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load tool module: {raw_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        found: list[tuple[str, Any]] = []
        for attr in vars(module).values():
            tool_spec = getattr(attr, "__tool_spec__", None)
            if isinstance(tool_spec, ToolSpec):
                found.append((tool_spec.name, attr))
        for _, fn in sorted(found, key=lambda item: item[0]):
            registry.register(fn)
    return registry


def _parse_run_input(raw: str | None) -> dict[str, Any]:
    if raw is None:
        return {}
    stripped = raw.lstrip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {"prompt": raw}
        if isinstance(parsed, dict):
            return parsed
    return {"prompt": raw}


def _cmd_sql(args: argparse.Namespace, style: Style) -> int:
    if args.file is None and args.statement is None and not args.tools:
        print("Provide a SQL statement, --file, or --tools", file=sys.stderr)
        return 2

    chunks: list[str] = []
    if args.file is not None:
        sql_path = Path(args.file)
        if not sql_path.is_file():
            print(f"SQL file not found: {args.file}", file=sys.stderr)
            return 1
        chunks.append(sql_path.read_text(encoding="utf-8"))
    if args.statement is not None:
        chunks.append(args.statement)

    with closing(open_db(args.db)) as conn:
        try:
            if args.tools:
                registry = _load_tool_files(args.tools)
                registry.sync_to_db(conn, agent_id=args.agent)

            for chunk in chunks:
                for stmt in split_sql_statements(chunk):
                    with closing(conn.execute(stmt)) as cur:
                        if cur.description is not None:
                            headers = [col[0] for col in cur.description]
                            rows = [tuple(r) for r in cur.fetchall()]
                            if rows:
                                print_table(headers, rows, stream=sys.stdout, style=style)
                            else:
                                print(style.dim("(0 rows)"))
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return 0


def _cmd_check(args: argparse.Namespace, style: Style) -> int:
    with closing(connect_readonly_db(args.db)) as conn:
        errors = conn.execute(
            "SELECT kind, entity_id, message FROM definition_errors ORDER BY kind, entity_id"
        ).fetchall()
        if errors:
            for row in errors:
                print(
                    f"{style.red('error')} [{row['kind']}] {row['entity_id']}: {row['message']}",
                    file=sys.stderr,
                )
            return 1
        agents_n = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
        models_n = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        tools_n = conn.execute("SELECT COUNT(*) FROM tools").fetchone()[0]
    print(f"{style.green('ok')} ({agents_n} agents, {models_n} models, {tools_n} tools)")
    return 0


def _cmd_run(args: argparse.Namespace, err_style: Style) -> int:
    input_data = _parse_run_input(args.input)
    handlers = None
    if args.tools:
        registry = _load_tool_files(args.tools)
        with closing(open_db(args.db)) as conn:
            registry.sync_to_db(conn, agent_id=args.agent if args.bind_tools else None)
            conn.commit()
        handlers = {"py.call": registry}

    def _stream_tick(t: Tick) -> None:
        line = format_stream_tick(t, err_style)
        if line is not None:
            print(line, file=sys.stderr)

    try:
        outcome = run_agent(
            args.db,
            agent_id=args.agent,
            input_data=input_data,
            handlers=handlers,
            session_id=args.session,
            on_tick=_stream_tick if args.stream else None,
        )
    except KeyboardInterrupt:
        print(err_style.yellow("cancelled"), file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"{err_style.red('error')}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "run_id": outcome.run_id,
                    "status": outcome.status,
                    "result": outcome.result,
                    "usage": outcome.usage,
                    "ticks": outcome.ticks,
                }
            )
        )
    elif outcome.result is not None:
        print(outcome.result if isinstance(outcome.result, str) else json.dumps(outcome.result))

    if outcome.status != "done":
        print(f"run #{outcome.run_id} ended with status: {outcome.status}", file=sys.stderr)
        return 1
    return 0


def _cmd_trace(args: argparse.Namespace, style: Style) -> int:
    with closing(connect_readonly_db(args.db)) as conn:
        run_id = args.run_id
        if run_id is None:
            row = conn.execute("SELECT MAX(id) FROM runs").fetchone()
            if row is None or row[0] is None:
                print("No runs recorded in database", file=sys.stderr)
                return 1
            run_id = int(row[0])

        summary = conn.execute(
            "SELECT * FROM run_summary WHERE run_id = ?", (run_id,)
        ).fetchone()
        if summary is None:
            print(f"Run #{run_id} not found", file=sys.stderr)
            return 1

        timeline = conn.execute(
            "SELECT * FROM trace_timeline WHERE run_id = ? ORDER BY tick ASC",
            (run_id,),
        ).fetchall()

    if args.json:
        print(
            json.dumps(
                {
                    "summary": dict(summary),
                    "timeline": [dict(r) for r in timeline],
                }
            )
        )
        return 0

    print_trace(
        summary,
        timeline,
        all_ticks=args.all_ticks,
        stream=sys.stdout,
        style=style,
    )
    return 0


def _cmd_discover(args: argparse.Namespace, out_style: Style, err_style: Style) -> int:
    with closing(open_db(args.db)) as conn:
        result = discover_mcp_tools(conn, server_id=args.server_id, agent_id=args.agent)
        conn.commit()

    if args.json:
        print(
            json.dumps(
                {
                    "discovered": [
                        {"server_id": srv, "name": name} for srv, name in result.discovered
                    ],
                    "errors": result.errors,
                }
            )
        )
    else:
        if result.discovered:
            print_table(("server", "tool"), result.discovered, stream=sys.stdout, style=out_style)
        else:
            print(out_style.dim("(0 tools discovered)"))
        for srv, msg in result.errors.items():
            print(f"{err_style.red('error')} [{srv}]: {msg}", file=sys.stderr)
    return 1 if result.errors else 0


def _build_parser() -> argparse.ArgumentParser:
    # Keep defaults on the root parser and SUPPRESS on subparsers so `--db` works before or after.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--db", default=argparse.SUPPRESS, help="SQLite database path")
    shared.add_argument(
        "--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI colors"
    )

    parser = argparse.ArgumentParser(
        prog="agent-sql",
        description="Single-query SQLite agent runtime.",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("AGENT_SQL_DB") or "agent.db",
        help="SQLite database path (default: $AGENT_SQL_DB or agent.db)",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    sub = parser.add_subparsers(dest="command", required=True)

    p_sql = sub.add_parser("sql", parents=[shared], help="Execute SQL or sync @tool modules")
    p_sql.add_argument("statement", nargs="?", help="Inline SQL statement to run")
    p_sql.add_argument("-f", "--file", help="Path to a .sql file")
    p_sql.add_argument("--tools", action="append", default=[], help="Python @tool module path")
    p_sql.add_argument("--agent", help="Bind loaded --tools to this agent id")

    sub.add_parser("check", parents=[shared], help="Validate definitions via definition_errors")

    p_run = sub.add_parser("run", parents=[shared], help="Run an agent")
    p_run.add_argument("agent", help="Agent id in `agents`")
    p_run.add_argument("input", nargs="?", help="Prompt string or JSON object")
    p_run.add_argument("--tools", action="append", default=[], help="Python @tool module path")
    p_run.add_argument("--bind-tools", action="store_true", help="Bind --tools to the agent")
    p_run.add_argument(
        "--session", help="Session id to continue multi-turn conversation history"
    )
    p_run.add_argument("--stream", action="store_true", help="Stream effect progress to stderr")
    p_run.add_argument("--json", action="store_true", help="Print structured JSON result")

    p_trace = sub.add_parser("trace", parents=[shared], help="Inspect a run's execution timeline")
    p_trace.add_argument("run_id", nargs="?", type=int, help="Run id (defaults to latest run)")
    p_trace.add_argument("--all-ticks", action="store_true", help="Include pure sched ticks")
    p_trace.add_argument("--json", action="store_true", help="Print structured JSON trace")

    p_disc = sub.add_parser(
        "discover", parents=[shared], help="Discover tools from registered MCP servers"
    )
    p_disc.add_argument("server_id", nargs="?", help="Specific MCP server id (default: all)")
    p_disc.add_argument("--agent", help="Bind discovered tools to this agent id")
    p_disc.add_argument("--json", action="store_true", help="Print structured JSON result")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning a POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_style = Style(sys.stdout, no_color=args.no_color)
    err_style = Style(sys.stderr, no_color=args.no_color)

    try:
        if args.command == "sql":
            return _cmd_sql(args, out_style)
        if args.command == "check":
            return _cmd_check(args, out_style)
        if args.command == "run":
            return _cmd_run(args, err_style)
        if args.command == "trace":
            return _cmd_trace(args, out_style)
        if args.command == "discover":
            return _cmd_discover(args, out_style, err_style)
    except (FileNotFoundError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"{err_style.red('error')}: {exc}", file=sys.stderr)
        return 1
    return 2
