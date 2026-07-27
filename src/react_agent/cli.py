"""Command-line entry point.

    react run "<task>" [--max-iter N] [--verbose] [--no-guard] [--save-trace PATH]
    react replay traces/some_run.json
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from rich.console import Console

from react_agent.config import CONFIG
from react_agent.llm import LLMError, OllamaClient
from react_agent.loop import run as run_loop
from react_agent.trace import Trace, render_event, render_trace


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len] or "task"


def _default_trace_path(task: str) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    return Path("traces") / f"{_slugify(task)}_{timestamp}.json"


def cmd_run(args: argparse.Namespace) -> int:
    console = Console()
    llm = OllamaClient()

    def on_event(event) -> None:
        render_event(event, console)

    try:
        result = run_loop(
            args.task,
            llm=llm,
            max_iterations=args.max_iter,
            use_guard=not args.no_guard,
            on_event=on_event if args.verbose else None,
        )
    except LLMError as exc:
        console.print(f"[bold red]LLM error:[/bold red] {exc}")
        return 1

    if not args.verbose:
        render_trace(result.trace, console)

    kind = "PARTIAL ANSWER (degraded)" if result.degraded else "FINAL ANSWER"
    console.print(f"\n[bold]{kind}[/bold] (in {result.iterations_used} iteration(s)):")
    console.print(result.answer)

    trace_path = Path(args.save_trace) if args.save_trace else _default_trace_path(args.task)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    result.trace.save(trace_path)
    console.print(f"\n[dim]Trace saved to {trace_path}[/dim]")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    console = Console()
    trace = Trace.load(args.trace_path)
    render_trace(trace, console)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="react", description="A from-scratch, framework-free ReAct planning agent."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the agent on a task.")
    run_parser.add_argument("task", help="The task for the agent to solve.")
    run_parser.add_argument(
        "--max-iter",
        type=int,
        default=CONFIG.max_iterations,
        help=f"Max iterations before degrading (default: {CONFIG.max_iterations}).",
    )
    run_parser.add_argument(
        "--verbose", action="store_true", help="Stream think/act/observe events live."
    )
    run_parser.add_argument(
        "--no-guard",
        action="store_true",
        help=(
            "Disable both the action-hash loop guard and the self-critique "
            "abort vote, leaving only the hard iteration cap (the naive "
            "'unbounded agent' baseline). For the guarded-vs-unguarded demo "
            "comparison — expect trap tasks to burn the full iteration "
            "budget instead of terminating early."
        ),
    )
    run_parser.add_argument(
        "--save-trace",
        help="Path to save the trace JSON (default: traces/<slug>_<timestamp>.json).",
    )
    run_parser.set_defaults(func=cmd_run)

    replay_parser = subparsers.add_parser("replay", help="Pretty-print a saved trace.")
    replay_parser.add_argument("trace_path", help="Path to a trace JSON file.")
    replay_parser.set_defaults(func=cmd_replay)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
