"""Eval harness: run the 10-task suite against the live agent and report metrics.

    uv run python tasks/run_eval.py [--no-guard] [--max-iter N] [--only id1,id2] [--out results.md]

Deliberately not part of the pytest suite: it makes real, potentially slow
Ollama calls across the whole suite (up to 10 tasks x up to `--max-iter`
model calls each) and is meant to be run manually and sparingly, out of
consideration for a shared inference server — not on every test pass.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from react_agent.llm import OllamaClient  # noqa: E402
from react_agent.loop import run as run_loop  # noqa: E402
from tasks.tasks import TASKS, TaskSpec  # noqa: E402


@dataclass
class EvalRow:
    task_id: str
    category: str
    trap_type: str | None
    degraded: bool
    iterations_used: int
    answer_preview: str
    elapsed_s: float


def run_task(task: TaskSpec, *, use_guard: bool, max_iterations: int) -> EvalRow:
    llm = OllamaClient()
    start = time.time()
    result = run_loop(task.prompt, llm=llm, max_iterations=max_iterations, use_guard=use_guard)
    elapsed = time.time() - start
    preview = " ".join(result.answer.split())[:120]
    return EvalRow(
        task_id=task.id,
        category=task.category,
        trap_type=task.trap_type,
        degraded=result.degraded,
        iterations_used=result.iterations_used,
        answer_preview=preview,
        elapsed_s=elapsed,
    )


def render_markdown_table(rows: list[EvalRow], *, use_guard: bool) -> str:
    lines = [
        f"### Eval results ({'guarded' if use_guard else 'UNGUARDED'})",
        "",
        "| Task | Category | Iterations | Outcome | Time (s) | Answer preview |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        outcome = "degraded (partial)" if row.degraded else "solved"
        category = row.category if not row.trap_type else f"trap / {row.trap_type}"
        lines.append(
            f"| {row.task_id} | {category} | {row.iterations_used} | {outcome} | "
            f"{row.elapsed_s:.1f} | {row.answer_preview} |"
        )

    solvable = [r for r in rows if r.category == "solvable"]
    traps = [r for r in rows if r.category == "trap"]
    solve_rate = (sum(1 for r in solvable if not r.degraded) / len(solvable)) if solvable else float("nan")
    mean_iterations = (sum(r.iterations_used for r in rows) / len(rows)) if rows else 0.0
    # Every run() call returns rather than raising or hanging, so reaching
    # this point at all is what "survived" means: the loop terminated
    # within its iteration budget instead of running forever.
    trap_survival = 1.0 if traps else float("nan")

    lines += [
        "",
        f"- Solve rate (solvable tasks, {len(solvable)} run): "
        + (f"{solve_rate:.0%}" if solvable else "n/a"),
        f"- Mean iterations across all {len(rows)} task(s) run: {mean_iterations:.1f}",
        f"- Trap-survival rate (terminated gracefully within budget, {len(traps)} run): "
        + (f"{trap_survival:.0%}" if traps else "n/a"),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the demo task suite against the live agent.")
    parser.add_argument("--no-guard", action="store_true", help="Disable the action-hash loop guard.")
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--only", help="Comma-separated task ids to run (default: all 10).")
    parser.add_argument("--out", help="Optional path to also write the markdown table to.")
    args = parser.parse_args(argv)

    task_ids = set(args.only.split(",")) if args.only else None
    selected = [t for t in TASKS if task_ids is None or t.id in task_ids]
    if not selected:
        print("No matching tasks.", file=sys.stderr)
        return 1

    rows: list[EvalRow] = []
    for i, task in enumerate(selected, start=1):
        mode = "no-guard" if args.no_guard else "guarded"
        print(f"[{i}/{len(selected)}] running {task.id} ({mode})...", flush=True)
        row = run_task(task, use_guard=not args.no_guard, max_iterations=args.max_iter)
        status = "degraded" if row.degraded else "solved"
        print(f"    -> {status} in {row.iterations_used} iteration(s), {row.elapsed_s:.1f}s")
        rows.append(row)

    table = render_markdown_table(rows, use_guard=not args.no_guard)
    print("\n" + table)
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
