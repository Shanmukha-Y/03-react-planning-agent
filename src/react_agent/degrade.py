"""Graceful degradation: synthesize an honest partial answer from the trace.

Reached when the iteration budget is exhausted, the loop guard forces an
abort, or the critic votes to abort. In every case the contract is the
same: never return empty-handed, and never pretend the task succeeded.
The synthesis is grounded in the trace's own observations — it is not
allowed to invent facts.

If the LLM call for synthesis itself fails (the last thing you want during
degradation is a *second* failure mode), a deterministic trace-only
fallback kicks in so degradation always produces something concrete.
"""

from __future__ import annotations

from react_agent.llm import LLMClient, LLMError
from react_agent.trace import ObservationEvent, Trace

_DEGRADE_SYSTEM_PROMPT = """You are honestly summarizing a partially-completed \
research/reasoning task for the user. You must never claim success that did \
not happen. State plainly what was found and what was not, using only the \
facts you are given."""


def synthesize_partial_answer(llm: LLMClient, task: str, trace: Trace, reason: str) -> str:
    """Produce a best-effort, honest answer grounded in the trace's facts."""
    facts = _collect_facts(trace)
    try:
        return _llm_synthesis(llm, task, facts, reason)
    except LLMError:
        return _fallback_synthesis(task, facts, reason)


def _collect_facts(trace: Trace) -> list[str]:
    """Successful tool observations are the only facts we trust to cite."""
    return [
        event.text
        for event in trace.events
        if isinstance(event, ObservationEvent) and not event.is_error
    ]


def _llm_synthesis(llm: LLMClient, task: str, facts: list[str], reason: str) -> str:
    facts_block = "\n".join(f"- {f}" for f in facts) if facts else "(none gathered)"
    prompt = (
        f"Original task: {task}\n\n"
        f"The agent could not fully complete this task. Reason it stopped: {reason}\n\n"
        f"Facts gathered so far:\n{facts_block}\n\n"
        "Write a short, honest partial answer. Clearly state what was "
        "accomplished, using only the facts above, and explicitly state what "
        "was NOT accomplished. Do not invent any fact not listed above. Do "
        "not claim the task was fully solved."
    )
    response = llm.complete(prompt, system=_DEGRADE_SYSTEM_PROMPT)
    return response.strip()


def _fallback_synthesis(task: str, facts: list[str], reason: str) -> str:
    lines = [
        f'I was not able to fully complete this task: "{task}".',
        f"Reason for stopping: {reason}",
    ]
    if facts:
        lines.append("")
        lines.append("Here is what I was able to find before stopping:")
        lines.extend(f"- {fact}" for fact in facts)
    else:
        lines.append("")
        lines.append("No usable information was gathered before stopping.")
    return "\n".join(lines)
