"""A deterministic, scriptable stand-in for an LLM.

Implements the same ``complete(prompt, *, system=None) -> str`` surface as
``react_agent.llm.LLMClient`` (a Protocol, so no subclassing needed) and
drives the real loop code end to end with zero network calls. Each call
pops the next response off a fixed script; running out of script is a
loud test failure rather than a silent hang, since a scripted test should
know exactly how many LLM calls it expects.
"""

from __future__ import annotations


class FakeLLM:
    """``responses`` items are returned in order; an item that is itself an
    exception instance is raised instead, so tests can script a connectivity
    failure (e.g. ``LLMError("timed out")``) at a specific call."""

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str | None]] = []

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append((prompt, system))
        if not self._responses:
            raise AssertionError(
                f"FakeLLM script exhausted after {len(self.calls)} call(s) — "
                "the loop made more LLM calls than this test scripted."
            )
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    @property
    def remaining(self) -> int:
        return len(self._responses)


class ExplodingLLM:
    """An LLM that must never be called. Used to prove a code path (e.g.
    the critic) is genuinely skipped, not just coincidentally unreached."""

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        raise AssertionError("ExplodingLLM.complete() was called but should never be invoked")


def react_step(thought: str, tool: str, tool_input: str) -> str:
    return f"Thought: {thought}\nAction: {tool}\nAction Input: {tool_input}"


def final_answer_step(thought: str, answer: str) -> str:
    return f"Thought: {thought}\nFinal Answer: {answer}"


def critique_step(text: str, *, abort: bool) -> str:
    verdict = "ABORT" if abort else "CONTINUE"
    return f"{text}\nVERDICT: {verdict}"
