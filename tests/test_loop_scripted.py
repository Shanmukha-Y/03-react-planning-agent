"""End-to-end loop tests driven by a deterministic fake LLM — no network,
no Ollama required. These are the tests that prove the loop guard and
graceful degradation actually work, not just that their helper functions
do in isolation.
"""

from react_agent.llm import LLMError
from react_agent.loop import run
from react_agent.trace import (
    CritiqueEvent,
    DegradeEvent,
    FinalAnswerEvent,
    GuardWarningEvent,
    ParseErrorEvent,
)
from react_agent.tools.calculator import CalculatorTool
from tests.fake_llm import ExplodingLLM, FakeLLM, critique_step, final_answer_step, react_step


def _tools():
    return {"calculator": CalculatorTool()}


def test_happy_path_succeeds_in_three_steps():
    llm = FakeLLM(
        [
            react_step("first add", "calculator", "2 + 2"),
            react_step("second add", "calculator", "3 + 3"),
            final_answer_step("done", "The total is 10."),
        ]
    )
    # The critic must never be called: a 3-step success returns via
    # FinalAnswer before the Reflect/critique stage is ever reached.
    critic = ExplodingLLM()

    result = run("add some numbers", llm=llm, critic_llm=critic, tools=_tools())

    assert not result.degraded
    assert result.answer == "The total is 10."
    assert result.iterations_used == 3
    assert llm.remaining == 0
    final_events = [e for e in result.trace.events if isinstance(e, FinalAnswerEvent)]
    assert len(final_events) == 1
    assert not final_events[0].degraded


def test_identical_action_trap_fires_guard_and_degrades_at_step_three():
    repeated = react_step("search again", "calculator", "1/0")  # same action every time
    llm = FakeLLM(
        [
            repeated,
            repeated,
            repeated,
            "I found: nothing useful before the guard stopped me. Total facts: none.",
        ]
    )
    critic = ExplodingLLM()  # the guard must catch this before the critic ever runs

    result = run("compute something impossible", llm=llm, critic_llm=critic, tools=_tools())

    assert result.degraded
    assert result.iterations_used == 3

    # Two independent guard mechanisms both fire here, since a truly
    # identical action also produces a truly identical (deterministic)
    # observation: the action-hash repeat check (warn at #2, abort at #3)
    # AND the stale-observation nudge. That overlap is expected — it's the
    # "why one alone is insufficient" story made concrete.
    warnings = [e for e in result.trace.events if isinstance(e, GuardWarningEvent)]
    repeat_warnings = [w for w in warnings if "already been tried" in w.text]
    abort_warnings = [w for w in warnings if "no new outcome" in w.text]
    stale_warnings = [w for w in warnings if "identical to the previous" in w.text]

    assert len(repeat_warnings) == 1 and repeat_warnings[0].repeat_count == 2
    assert len(abort_warnings) == 1 and abort_warnings[0].repeat_count == 3
    assert len(stale_warnings) == 1

    degrade_events = [e for e in result.trace.events if isinstance(e, DegradeEvent)]
    assert len(degrade_events) == 1
    assert "attempted 3 times" in degrade_events[0].reason

    assert result.answer == "I found: nothing useful before the guard stopped me. Total facts: none."


def test_max_iterations_exhaustion_degrades_with_partial_answer_from_trace():
    llm = FakeLLM(
        [
            react_step("try one", "calculator", "10 + 1"),
            react_step("try two", "calculator", "10 + 2"),
            "Partial summary using facts: 11 and 12 were computed, but no final answer was reached.",
        ]
    )
    critic = ExplodingLLM()  # critic_every_n_steps default (3) never divides into max_iter=2

    result = run(
        "keep computing forever", llm=llm, critic_llm=critic, tools=_tools(), max_iterations=2
    )

    assert result.degraded
    assert result.iterations_used == 2
    assert llm.remaining == 0

    degrade_events = [e for e in result.trace.events if isinstance(e, DegradeEvent)]
    assert len(degrade_events) == 1
    assert "maximum of 2 iterations" in degrade_events[0].reason

    # The synthesized partial answer must be grounded in the trace, not
    # invented from nothing.
    assert "11" in result.answer and "12" in result.answer


def test_critic_abort_vote_triggers_degrade_when_guard_never_fires():
    llm = FakeLLM(
        [
            react_step("step one", "calculator", "1 + 1"),
            react_step("step two", "calculator", "2 + 2"),
            react_step("step three", "calculator", "3 + 3"),
            "Partial answer: gathered 2, 4, and 6 but the critic called it.",
        ]
    )
    critic = FakeLLM(
        [critique_step("This agent is just computing arbitrary sums with no plan.", abort=True)]
    )

    result = run(
        "do something aimless", llm=llm, critic_llm=critic, tools=_tools(), critic_every_n_steps=3
    )

    assert result.degraded
    assert result.iterations_used == 3

    critiques = [e for e in result.trace.events if isinstance(e, CritiqueEvent)]
    assert len(critiques) == 1
    assert critiques[0].abort_recommended

    # No guard warnings: every action was distinct, so only the critic
    # stopped this run.
    assert not [e for e in result.trace.events if isinstance(e, GuardWarningEvent)]


def test_critic_continue_vote_does_not_interrupt_the_loop():
    llm = FakeLLM(
        [
            react_step("step one", "calculator", "1 + 1"),
            react_step("step two", "calculator", "2 + 2"),
            react_step("step three", "calculator", "3 + 3"),
            final_answer_step("wrapping up", "12"),
        ]
    )
    critic = FakeLLM([critique_step("Good progress, keep going.", abort=False)])

    result = run(
        "do something productive", llm=llm, critic_llm=critic, tools=_tools(), critic_every_n_steps=3
    )

    assert not result.degraded
    assert result.answer == "12"
    critiques = [e for e in result.trace.events if isinstance(e, CritiqueEvent)]
    assert len(critiques) == 1
    assert not critiques[0].abort_recommended


def test_no_guard_mode_burns_the_full_iteration_budget_on_a_trap():
    # This is the guarded-vs-unguarded comparison from the demo script:
    # with use_guard=False, neither the loop guard nor the critic can stop
    # the exact same repeated-action trap before the hard iteration cap,
    # instead of stopping at step 3. The critic must never even be called
    # (ExplodingLLM enforces that), proving use_guard=False disables both
    # soft guards, not just the hash check.
    repeated = react_step("search again", "calculator", "1/0")
    llm = FakeLLM([repeated] * 4 + ["No useful facts were gathered; budget exhausted."])
    critic = ExplodingLLM()

    result = run(
        "compute something impossible",
        llm=llm,
        critic_llm=critic,
        tools=_tools(),
        max_iterations=4,
        use_guard=False,
        critic_every_n_steps=1,  # would fire every step if critic weren't also disabled
    )

    assert result.degraded
    assert result.iterations_used == 4  # full budget burned, neither soft guard intervened
    assert not [e for e in result.trace.events if isinstance(e, GuardWarningEvent)]
    assert not [e for e in result.trace.events if isinstance(e, CritiqueEvent)]
    degrade_events = [e for e in result.trace.events if isinstance(e, DegradeEvent)]
    assert "maximum of 4 iterations" in degrade_events[0].reason


def test_single_parse_failure_then_recovery_costs_only_one_step():
    llm = FakeLLM(
        [
            "this is not in the expected format at all",
            final_answer_step("recovered", "7"),
        ]
    )
    critic = ExplodingLLM()

    result = run("trivial task", llm=llm, critic_llm=critic, tools=_tools())

    assert not result.degraded
    assert result.answer == "7"
    assert result.iterations_used == 1  # reprompt happened within the same step
    parse_errors = [e for e in result.trace.events if isinstance(e, ParseErrorEvent)]
    assert len(parse_errors) == 1


def test_two_consecutive_parse_failures_waste_exactly_one_step():
    llm = FakeLLM(
        [
            "garbage output one",
            "garbage output two, still no Thought/Action format",
            final_answer_step("recovered on step two", "9"),
        ]
    )
    critic = ExplodingLLM()

    result = run("trivial task", llm=llm, critic_llm=critic, tools=_tools())

    assert not result.degraded
    assert result.answer == "9"
    assert result.iterations_used == 2
    parse_errors = [e for e in result.trace.events if isinstance(e, ParseErrorEvent)]
    assert len(parse_errors) == 2
    assert all(e.step == 1 for e in parse_errors)


def test_llm_connectivity_failure_degrades_immediately_instead_of_crashing():
    # A timeout/connection error talking to Ollama must never propagate as
    # an unhandled exception out of run() — this is exactly the failure a
    # shared, contended inference server produces in practice.
    llm = FakeLLM(
        [
            LLMError("Could not reach Ollama at http://localhost:11434: timed out"),
            "Partial answer: the backend went away before any facts were gathered.",
        ]
    )
    critic = ExplodingLLM()

    result = run("do anything", llm=llm, critic_llm=critic, tools=_tools())

    assert result.degraded
    assert result.iterations_used == 1
    degrade_events = [e for e in result.trace.events if isinstance(e, DegradeEvent)]
    assert len(degrade_events) == 1
    assert "LLM backend error" in degrade_events[0].reason
    assert result.answer == "Partial answer: the backend went away before any facts were gathered."


def test_llm_failure_during_degradation_itself_falls_back_to_trace_only_summary():
    # Even the *second* LLM call (degrade's own synthesis attempt) can fail
    # if the backend is genuinely down. synthesize_partial_answer must fall
    # back to a deterministic, trace-grounded summary rather than raising.
    llm = FakeLLM(
        [
            react_step("try to find something", "calculator", "1 + 1"),
            LLMError("backend unreachable"),  # the degrade-synthesis call itself fails
        ]
    )
    critic = ExplodingLLM()

    result = run("do anything", llm=llm, critic_llm=critic, tools=_tools(), max_iterations=1)

    assert result.degraded
    assert "not able to fully complete" in result.answer
    assert "2" in result.answer  # the one real fact gathered (1 + 1) still surfaces


def test_critic_backend_failure_does_not_abort_a_healthy_loop():
    llm = FakeLLM(
        [
            react_step("step one", "calculator", "1 + 1"),
            react_step("step two", "calculator", "2 + 2"),
            react_step("step three", "calculator", "3 + 3"),
            final_answer_step("wrapping up", "12"),
        ]
    )
    # The critic call at step 3 fails, but that must not take the whole run
    # down — the main loop is otherwise healthy and should finish normally.
    critic = FakeLLM([LLMError("critic backend timed out")])

    result = run(
        "do something productive", llm=llm, critic_llm=critic, tools=_tools(), critic_every_n_steps=3
    )

    assert not result.degraded
    assert result.answer == "12"
    critiques = [e for e in result.trace.events if isinstance(e, CritiqueEvent)]
    assert len(critiques) == 1
    assert not critiques[0].abort_recommended
    assert "critic unavailable" in critiques[0].text


def test_unknown_tool_produces_error_observation_not_a_crash():
    llm = FakeLLM(
        [
            react_step("use a tool that does not exist", "time_machine", "go to 1990"),
            final_answer_step("gave up on the time machine", "not possible"),
        ]
    )
    critic = ExplodingLLM()

    result = run("do something impossible", llm=llm, critic_llm=critic, tools=_tools())

    assert not result.degraded
    observations = [e.text for e in result.trace.events if e.type == "observation"]
    assert any("unknown tool" in text for text in observations)
