"""Periodic self-critique: a second, independent model call reviews the trace.

Every ``critic_every_n_steps`` iterations, the loop hands the trace so far
to a fresh LLM call (same model, no shared context beyond what's in the
prompt) and asks a blunt question: is this working? The critic can vote to
abort, which is the third of the three independent termination guarantees
(alongside the iteration budget and the loop guard) — it catches semantic
non-progress that varies its wording each time, which hash-based repeat
detection cannot see.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from react_agent.llm import LLMClient
from react_agent.trace import ActionEvent, ObservationEvent, ThoughtEvent, Trace

_CRITIC_SYSTEM_PROMPT = """You are a strict, independent reviewer of another AI \
agent's problem-solving trace. You did not take these actions yourself — you \
are auditing them. Be skeptical. Your job is to catch wasted effort, not to \
be encouraging."""

_VERDICT_RE = re.compile(r"VERDICT:\s*(CONTINUE|ABORT)", re.IGNORECASE)


@dataclass
class CriticVerdict:
    text: str
    abort_recommended: bool


def _format_trace_for_critic(task: str, trace: Trace) -> str:
    lines = [f"Original task: {task}", "", "Trace so far:"]
    for event in trace.events:
        if isinstance(event, ThoughtEvent):
            lines.append(f"Thought: {event.text}")
        elif isinstance(event, ActionEvent):
            lines.append(f"Action: {event.tool}({event.tool_input!r})")
        elif isinstance(event, ObservationEvent):
            lines.append(f"Observation: {event.text}")
    return "\n".join(lines)


def run_critic(llm: LLMClient, task: str, trace: Trace) -> CriticVerdict:
    """Ask the critic model to judge progress on the trace so far."""
    prompt = (
        _format_trace_for_critic(task, trace)
        + "\n\n"
        + "Is the agent making real progress toward answering the original "
        "task, or is it stuck (repeating itself, hitting the same errors, "
        "going in circles)? Answer in 2-3 sentences. Then, on its own final "
        "line, write exactly one of:\n"
        "VERDICT: CONTINUE\n"
        "VERDICT: ABORT"
    )
    response = llm.complete(prompt, system=_CRITIC_SYSTEM_PROMPT)
    return CriticVerdict(
        text=_strip_verdict_line(response).strip(),
        abort_recommended=_extract_verdict(response),
    )


def _extract_verdict(response: str) -> bool:
    match = _VERDICT_RE.search(response)
    if match:
        return match.group(1).upper() == "ABORT"
    # Fail open: an unparsable critic response should not itself force an
    # abort. The loop guard and iteration budget remain as backstops.
    return False


def _strip_verdict_line(response: str) -> str:
    return _VERDICT_RE.sub("", response).strip()
