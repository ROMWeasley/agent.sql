"""Command-line interface for agent.sql (`agent-sql`)."""

import argparse
import importlib.util
import json
import os
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from agent_sql.handlers.py_tool import ToolRegistry, ToolSpec
from agent_sql.host.db import connect_readonly_db, open_db
from agent_sql.host.discover import discover_mcp_tools
from agent_sql.host.format import (
    Style,
    format_stream_tick,
    print_replay,
    print_runs,
    print_table,
    print_trace,
)
from agent_sql.host.replay import replay_run
from agent_sql.host.runner import Tick, run_agent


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
        if args.tools:
            registry = _load_tool_files(args.tools)
            registry.sync_to_db(conn, agent_id=args.agent)

        for chunk in chunks:
            stripped = chunk.strip()
            if not stripped:
                continue
            try:
                with closing(conn.execute(stripped)) as cur:
                    if cur.description is not None:
                        headers = [col[0] for col in cur.description]
                        rows = [tuple(r) for r in cur.fetchall()]
                        if rows:
                            print_table(headers, rows, stream=sys.stdout, style=style)
                        else:
                            print(style.dim("(0 rows)"))
            except sqlite3.ProgrammingError:
                # Multi-statement scripts require executescript() (e.g. setup files).
                conn.executescript(stripped)
        conn.commit()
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


def _cmd_replay(args: argparse.Namespace, out_style: Style, err_style: Style) -> int:
    def _stream_tick(t: Tick) -> None:
        line = format_stream_tick(t, err_style)
        if line is not None:
            print(line, file=sys.stderr)

    result = replay_run(
        args.db,
        run_id=args.run_id,
        on_tick=_stream_tick if args.stream else None,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "agent_id": result.agent_id,
                    "matched": result.matched,
                    "status": result.status,
                    "result": result.result,
                    "usage": result.usage,
                    "ticks": result.ticks,
                    "effects_replayed": result.effects_replayed,
                    "trace_ticks_checked": result.trace_ticks_checked,
                    "trace_checkpoints_checked": result.trace_checkpoints_checked,
                    "mismatches": list(result.mismatches),
                    "warnings": list(result.warnings),
                }
            )
        )
    else:
        print_replay(
            result,
            out_stream=sys.stdout,
            err_stream=sys.stderr,
            style=out_style,
            err_style=err_style,
        )
    return 0 if result.matched else 1


def _cmd_runs(args: argparse.Namespace, style: Style) -> int:
    with closing(connect_readonly_db(args.db)) as conn:
        if args.session is not None:
            rows = conn.execute(
                "SELECT * FROM run_summary WHERE session_id = ? ORDER BY run_id DESC LIMIT ?",
                (args.session, args.limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM run_summary ORDER BY run_id DESC LIMIT ?",
                (args.limit,),
            ).fetchall()

    if args.json:
        print(json.dumps([dict(r) for r in rows]))
        return 0

    print_runs(rows, stream=sys.stdout, style=style)
    return 0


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
        default=os.environ.get("AGENT_SQL_DB", "agent.db"),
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

    p_replay = sub.add_parser(
        "replay", parents=[shared], help="Verify a recorded run read-only from its effects journal"
    )
    p_replay.add_argument("run_id", nargs="?", type=int, help="Run id (defaults to latest run)")
    p_replay.add_argument("--stream", action="store_true", help="Stream effect progress to stderr")
    p_replay.add_argument("--json", action="store_true", help="Print structured JSON result")

    p_disc = sub.add_parser(
        "discover", parents=[shared], help="Discover tools from registered MCP servers"
    )
    p_disc.add_argument("server_id", nargs="?", help="Specific MCP server id (default: all)")
    p_disc.add_argument("--agent", help="Bind discovered tools to this agent id")
    p_disc.add_argument("--json", action="store_true", help="Print structured JSON result")

    p_runs = sub.add_parser("runs", parents=[shared], help="List recent runs")
    p_runs.add_argument("--session", help="Filter runs to a specific session_id")
    p_runs.add_argument("--limit", type=int, default=20, help="Max runs to show (default: 20)")
    p_runs.add_argument("--json", action="store_true", help="Print structured JSON list")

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
        if args.command == "replay":
            return _cmd_replay(args, out_style, err_style)
        if args.command == "discover":
            return _cmd_discover(args, out_style, err_style)
        if args.command == "runs":
            return _cmd_runs(args, out_style)
    except (FileNotFoundError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"{err_style.red('error')}: {exc}", file=sys.stderr)
        return 1
    return 2
