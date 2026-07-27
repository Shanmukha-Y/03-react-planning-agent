"""Typed event log for one agent run, plus a `rich` renderer.

Every transition the loop makes — thought, action, observation, guard
warning, critique, degrade decision, final answer — is appended here as a
typed event. The trace is the ground truth for `react replay` and for
`degrade.py`'s best-effort synthesis: degradation reads *this* log, never
re-derives facts from scratch.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel


class BaseEvent(BaseModel):
    step: int
    timestamp: float = Field(default_factory=time.time)


class ThoughtEvent(BaseEvent):
    type: Literal["thought"] = "thought"
    text: str


class ActionEvent(BaseEvent):
    type: Literal["action"] = "action"
    tool: str
    tool_input: str
    action_hash: str


class ObservationEvent(BaseEvent):
    type: Literal["observation"] = "observation"
    text: str
    is_error: bool = False


class CritiqueEvent(BaseEvent):
    type: Literal["critique"] = "critique"
    text: str
    abort_recommended: bool = False


class GuardWarningEvent(BaseEvent):
    type: Literal["guard_warning"] = "guard_warning"
    text: str
    repeat_count: int


class ParseErrorEvent(BaseEvent):
    type: Literal["parse_error"] = "parse_error"
    reason: str
    raw_output: str


class DegradeEvent(BaseEvent):
    type: Literal["degrade"] = "degrade"
    reason: str


class FinalAnswerEvent(BaseEvent):
    type: Literal["final_answer"] = "final_answer"
    text: str
    degraded: bool = False


TraceEvent = Annotated[
    Union[
        ThoughtEvent,
        ActionEvent,
        ObservationEvent,
        CritiqueEvent,
        GuardWarningEvent,
        ParseErrorEvent,
        DegradeEvent,
        FinalAnswerEvent,
    ],
    Field(discriminator="type"),
]


class Trace(BaseModel):
    task: str
    events: list[TraceEvent] = Field(default_factory=list)

    def add(self, event: TraceEvent) -> None:
        self.events.append(event)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)


_STYLE = {
    "thought": "cyan",
    "action": "yellow",
    "observation": "green",
    "critique": "magenta",
    "guard_warning": "bold red",
    "parse_error": "red",
    "degrade": "bold red",
    "final_answer": "bold green",
}


def render_event(event: TraceEvent, console: Console) -> None:
    """Pretty-print a single event. Used both live (--verbose) and in replay."""
    style = _STYLE.get(event.type, "white")
    if isinstance(event, ThoughtEvent):
        console.print(f"[{style}]Step {event.step} · Thought:[/{style}] {event.text}")
    elif isinstance(event, ActionEvent):
        console.print(
            f"[{style}]Step {event.step} · Action:[/{style}] "
            f"{event.tool}({event.tool_input!r})"
        )
    elif isinstance(event, ObservationEvent):
        label = "Observation (error)" if event.is_error else "Observation"
        console.print(f"[{style}]Step {event.step} · {label}:[/{style}] {event.text}")
    elif isinstance(event, CritiqueEvent):
        vote = " [ABORT VOTE]" if event.abort_recommended else ""
        console.print(
            f"[{style}]Step {event.step} · Critique{vote}:[/{style}] {event.text}"
        )
    elif isinstance(event, GuardWarningEvent):
        console.print(
            f"[{style}]Step {event.step} · Loop guard (repeat #{event.repeat_count}):"
            f"[/{style}] {event.text}"
        )
    elif isinstance(event, ParseErrorEvent):
        console.print(f"[{style}]Step {event.step} · Parse error:[/{style}] {event.reason}")
    elif isinstance(event, DegradeEvent):
        console.print(f"[{style}]Step {event.step} · Degrading:[/{style}] {event.reason}")
    elif isinstance(event, FinalAnswerEvent):
        kind = "Partial Answer (degraded)" if event.degraded else "Final Answer"
        console.print(Panel(event.text, title=kind, border_style=style))


def render_trace(trace: Trace, console: Console | None = None) -> None:
    """Pretty-print an entire trace, e.g. for `react replay`."""
    console = console or Console()
    console.print(Panel(trace.task, title="Task", border_style="bold blue"))
    for event in trace.events:
        render_event(event, console)
