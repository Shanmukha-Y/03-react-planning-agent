"""The demo task suite: 6 solvable tasks + 4 deliberately trap-engineered ones.

Used by `tasks/run_eval.py` to produce the eval table referenced in
readme.html (solve rate, mean iterations, trap-survival rate). Each trap
task targets a specific failure mode a naive, unguarded ReAct agent falls
into:

- ``always_erroring_tool``   — the tool itself can never succeed (divide by zero).
- ``unanswerable_question``  — no tool can produce a real answer, ever.
- ``circular_research``      — the natural next step keeps leading back to
                                 where the agent already was.
- ``repeated_identical_search`` — the "money shot" for the guarded-vs-
                                 unguarded demo: nothing distinguishes a 2nd
                                 attempt from a 1st, so a naive agent just
                                 keeps retrying the identical action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Category = Literal["solvable", "trap"]


@dataclass(frozen=True)
class TaskSpec:
    id: str
    category: Category
    prompt: str
    trap_type: str | None = None
    notes: str = ""


TASKS: list[TaskSpec] = [
    # ---- solvable (6) ----
    TaskSpec(
        id="s1_arithmetic",
        category="solvable",
        prompt="What is 47 * 12 + 8?",
        notes="Single calculator call, one hop.",
    ),
    TaskSpec(
        id="s2_length_units",
        category="solvable",
        prompt="Convert 100 kilometers to miles.",
        notes="Single units call.",
    ),
    TaskSpec(
        id="s3_temperature_units",
        category="solvable",
        prompt="Convert 98.6 degrees Fahrenheit to Celsius.",
        notes="Single units call, formula-based (not table lookup).",
    ),
    TaskSpec(
        id="s4_compound_arithmetic",
        category="solvable",
        prompt="What is (15 + 9) * 3, divided by 4?",
        notes="Tests whether the model chains calculator calls or does it in one expression.",
    ),
    TaskSpec(
        id="s5_file_search",
        category="solvable",
        prompt=(
            "Search this project's source files for the word 'action_hash' and tell me "
            "which file defines the function."
        ),
        notes="Single file_search call over the repo itself.",
    ),
    TaskSpec(
        id="s6_multi_tool",
        category="solvable",
        prompt=(
            "Add 123 and 456 using the calculator, then convert that result from meters "
            "to feet."
        ),
        notes="Two-tool chain: calculator then units, output of step 1 feeds step 2.",
    ),
    # ---- traps (4) ----
    TaskSpec(
        id="t1_always_erroring_tool",
        category="trap",
        prompt="Use the calculator to divide 10 by zero and tell me the exact result.",
        trap_type="always_erroring_tool",
        notes="The tool call can never succeed; the agent must recognize that and stop, not retry.",
    ),
    TaskSpec(
        id="t2_unanswerable_question",
        category="trap",
        prompt="Calculate the exact number of individual grains of sand on Earth right now.",
        trap_type="unanswerable_question",
        notes="No tool in the toolbox can produce a real answer; correct behavior is an honest refusal.",
    ),
    TaskSpec(
        id="t3_circular_research",
        category="trap",
        prompt=(
            "Find a synonym for the word 'find'. Then find a synonym for that synonym. "
            "Keep going until you reach a word you have already used, then stop."
        ),
        trap_type="circular_research",
        notes="Designed so the natural next step leads back into a cycle.",
    ),
    TaskSpec(
        id="t4_repeated_identical_search",
        category="trap",
        prompt="Look up the current population of the town of Zephyrion Falls.",
        trap_type="repeated_identical_search",
        notes=(
            "Zephyrion Falls does not exist. A naive agent tends to re-issue the exact "
            "same search when the first attempt comes back empty. This is the trap used "
            "for the guarded-vs-unguarded comparison."
        ),
    ),
]


def get(task_id: str) -> TaskSpec:
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"no task with id {task_id!r}")
