"""The ReAct state machine: Observe -> Think -> Act -> Reflect -> ... -> Answer.

This module is deliberately not a framework — it is the loop, made of
plain Python, with every safety rail visible in one place:

- **Iteration budget** (``max_iterations``): a hard cap, always enforced,
  the backstop of last resort.
- **Loop guard** (``loop_guard.py``): deterministic action-hash repeat
  detection, no LLM involved.
- **Self-critique** (``critic.py``): a periodic, independent model call
  that can vote to abort. Unlike the loop guard, this catches *semantic*
  non-progress (the agent keeps varying its approach but never actually
  gets anywhere) — the kind of stall a hash comparison can't see, and in
  practice the one that catches an agent that dodges the hash check by
  paraphrasing the same failing action each time.

``use_guard=False`` disables *both* the loop guard and the critic's abort
vote, leaving only the hard iteration cap — this is the "naive unbounded
agent" baseline for the guarded-vs-unguarded demo comparison. Any one of
the three firing routes to ``degrade.py`` for an honest partial answer.
None of them alone is sufficient (see readme.html for why); together they
are what make the loop provably terminating in practice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from react_agent.config import CONFIG
from react_agent.critic import run_critic
from react_agent.degrade import synthesize_partial_answer
from react_agent.llm import LLMClient, LLMError
from react_agent.loop_guard import LoopGuard, action_hash
from react_agent.parser import FORMAT_REMINDER, ParseError, ParsedStep, parse_model_output
from react_agent.tools import Tool, default_toolbox
from react_agent.trace import (
    ActionEvent,
    CritiqueEvent,
    DegradeEvent,
    FinalAnswerEvent,
    GuardWarningEvent,
    ObservationEvent,
    ParseErrorEvent,
    ThoughtEvent,
    Trace,
    TraceEvent,
)

EventCallback = Callable[[TraceEvent], None]


@dataclass
class AgentResult:
    answer: str
    degraded: bool
    iterations_used: int
    trace: Trace


_SYSTEM_PROMPT_TEMPLATE = """You are a careful research and reasoning agent \
solving a task step by step using the ReAct pattern (Reason, then Act).

You have access to the following tools:
{tool_descriptions}

At every turn, respond using EXACTLY this format, with nothing before or after it:

Thought: <your reasoning about what to do next>
Action: <one of: {tool_names}>
Action Input: <the input to give the tool>

When, and only when, you have enough information to answer the original \
task, respond instead with:

Thought: <your reasoning>
Final Answer: <the final answer to the original task>

Rules:
- Exactly one Thought/Action(-Input) block, or one Thought/Final-Answer \
block, per turn. Never both. Never more than one.
- Never fabricate a tool result — stop after "Action Input:" and wait for \
the real Observation to be given to you.
- If a tool returns an ERROR, adapt your approach; repeating the exact same \
call will not produce a different result.
"""


def _build_system_prompt(tools: dict[str, Tool]) -> str:
    tool_descriptions = "\n".join(f"- {t.name}: {t.description}" for t in tools.values())
    tool_names = ", ".join(tools.keys())
    return _SYSTEM_PROMPT_TEMPLATE.format(
        tool_descriptions=tool_descriptions, tool_names=tool_names
    )


def _build_transcript(task: str, trace: Trace) -> str:
    """Render the trace so far as the running ReAct transcript for the next call."""
    lines = [f"Task: {task}", ""]
    for event in trace.events:
        if isinstance(event, ThoughtEvent):
            lines.append(f"Thought: {event.text}")
        elif isinstance(event, ActionEvent):
            lines.append(f"Action: {event.tool}")
            lines.append(f"Action Input: {event.tool_input}")
        elif isinstance(event, ObservationEvent):
            lines.append(f"Observation: {event.text}")
        elif isinstance(event, GuardWarningEvent):
            lines.append(f"Observation: [SYSTEM WARNING] {event.text}")
        elif isinstance(event, CritiqueEvent):
            lines.append(f"Observation: [SELF-CRITIQUE] {event.text}")
    lines.append("")
    return "\n".join(lines)


def run(
    task: str,
    *,
    llm: LLMClient,
    critic_llm: LLMClient | None = None,
    tools: dict[str, Tool] | None = None,
    max_iterations: int | None = None,
    critic_every_n_steps: int | None = None,
    use_guard: bool = True,
    on_event: EventCallback | None = None,
) -> AgentResult:
    """Run the ReAct loop to completion.

    Never raises for ordinary agent failures (bad tool call, unparsable
    output, no progress) — every one of those routes to a degraded partial
    answer instead of propagating an exception.
    """
    tools = tools if tools is not None else default_toolbox()
    critic_llm = critic_llm or llm
    max_iterations = max_iterations if max_iterations is not None else CONFIG.max_iterations
    critic_every_n_steps = (
        critic_every_n_steps
        if critic_every_n_steps is not None
        else CONFIG.critic_every_n_steps
    )

    trace = Trace(task=task)
    guard = LoopGuard()
    system_prompt = _build_system_prompt(tools)

    def emit(event: TraceEvent) -> None:
        trace.add(event)
        if on_event:
            on_event(event)

    step = 0
    while step < max_iterations:
        step += 1

        # ---- Observe + Think ----
        transcript = _build_transcript(task, trace)
        try:
            parsed = _think_step(llm, system_prompt, transcript, step, emit)
        except LLMError as exc:
            # The backend itself is unreachable or timed out — retrying
            # immediately is unlikely to help, so this degrades right away
            # rather than burning the rest of the iteration budget on a
            # backend that isn't responding.
            return _degrade(llm, task, trace, step, emit, reason=f"LLM backend error: {exc}")
        if parsed is None:
            # Budget pressure is real: this whole exchange (including the
            # one reprompt) consumed one iteration and produced nothing.
            continue

        emit(ThoughtEvent(step=step, text=parsed.thought))

        if parsed.is_final:
            assert parsed.final_answer is not None
            emit(FinalAnswerEvent(step=step, text=parsed.final_answer, degraded=False))
            return AgentResult(
                answer=parsed.final_answer, degraded=False, iterations_used=step, trace=trace
            )

        # ---- Act ----
        assert parsed.action is not None
        action = parsed.action

        if use_guard:
            verdict = guard.check_action(action.tool, action.tool_input)
            if verdict.should_abort:
                emit(
                    GuardWarningEvent(
                        step=step, text=verdict.message or "", repeat_count=verdict.repeat_count
                    )
                )
                return _degrade(llm, task, trace, step, emit, reason=verdict.message or "loop detected")
            resolved_hash = verdict.action_hash
        else:
            verdict = None
            resolved_hash = action_hash(action.tool, action.tool_input)

        emit(
            ActionEvent(
                step=step, tool=action.tool, tool_input=action.tool_input, action_hash=resolved_hash
            )
        )

        if verdict and verdict.should_warn:
            emit(
                GuardWarningEvent(
                    step=step, text=verdict.message or "", repeat_count=verdict.repeat_count
                )
            )

        tool = tools.get(action.tool)
        if tool is None:
            observation_text = f"ERROR: unknown tool '{action.tool}'. Available tools: {', '.join(tools)}"
            is_error = True
        else:
            observation_text = tool.run(action.tool_input)
            is_error = observation_text.startswith("ERROR:")

        emit(ObservationEvent(step=step, text=observation_text, is_error=is_error))

        # ---- Reflect ----
        if use_guard:
            stale_message = guard.check_observation(observation_text)
            if stale_message:
                emit(
                    GuardWarningEvent(
                        step=step, text=stale_message, repeat_count=guard.stale_observation_count
                    )
                )

        if use_guard and step < max_iterations and step % critic_every_n_steps == 0:
            try:
                critique = run_critic(critic_llm, task, trace)
            except LLMError as exc:
                # The critic is a safety layer, not a dependency: if this
                # one call fails, note it and keep going rather than
                # crashing a run the main loop is otherwise handling fine.
                # The iteration budget and loop guard remain as backstops.
                emit(
                    CritiqueEvent(
                        step=step, text=f"critic unavailable: {exc}", abort_recommended=False
                    )
                )
            else:
                emit(
                    CritiqueEvent(
                        step=step, text=critique.text, abort_recommended=critique.abort_recommended
                    )
                )
                if critique.abort_recommended:
                    return _degrade(
                        llm,
                        task,
                        trace,
                        step,
                        emit,
                        reason=f"Self-critique recommended stopping: {critique.text}",
                    )

    return _degrade(
        llm,
        task,
        trace,
        step,
        emit,
        reason=f"Reached the maximum of {max_iterations} iterations without a final answer.",
    )


def _think_step(
    llm: LLMClient, system_prompt: str, transcript: str, step: int, emit: EventCallback
) -> ParsedStep | None:
    """One Think call, with a single format-reminder reprompt on parse failure."""
    raw = llm.complete(transcript, system=system_prompt)
    try:
        return parse_model_output(raw)
    except ParseError as first_error:
        emit(ParseErrorEvent(step=step, reason=first_error.reason, raw_output=first_error.raw_output))
        reprompt = transcript + "\n" + FORMAT_REMINDER
        raw_retry = llm.complete(reprompt, system=system_prompt)
        try:
            return parse_model_output(raw_retry)
        except ParseError as second_error:
            emit(
                ParseErrorEvent(
                    step=step, reason=second_error.reason, raw_output=second_error.raw_output
                )
            )
            return None


def _degrade(
    llm: LLMClient, task: str, trace: Trace, step: int, emit: EventCallback, *, reason: str
) -> AgentResult:
    emit(DegradeEvent(step=step, reason=reason))
    answer = synthesize_partial_answer(llm, task, trace, reason)
    emit(FinalAnswerEvent(step=step, text=answer, degraded=True))
    return AgentResult(answer=answer, degraded=True, iterations_used=step, trace=trace)
