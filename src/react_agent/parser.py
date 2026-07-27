"""Parse raw LLM text into a typed ``Thought`` + (``Action`` | final answer).

The expected wire format is plain text, not JSON — small local models are
far more reliable at producing this than at producing valid JSON on the
first try:

    Thought: <reasoning>
    Action: <tool name>
    Action Input: <input to the tool>

or, when the model is ready to answer:

    Thought: <reasoning>
    Final Answer: <the answer>

Anything that doesn't fit is a ``ParseError``. The loop reprompts once with
``FORMAT_REMINDER`` on a parse error; a second failure counts as a wasted
step against the iteration budget rather than looping silently.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, model_validator

FORMAT_REMINDER = """Your previous response did not follow the required format. \
Respond using EXACTLY one of the two formats below, with no extra text before \
or after it.

To use a tool:
Thought: <your reasoning about what to do next>
Action: <the exact tool name>
Action Input: <the input to give the tool>

To give your final answer:
Thought: <your reasoning>
Final Answer: <the final answer to the original task>
"""


class ParseError(Exception):
    """Raised when model output cannot be parsed into a valid step."""

    def __init__(self, reason: str, raw_output: str) -> None:
        self.reason = reason
        self.raw_output = raw_output
        super().__init__(f"{reason} (raw output: {raw_output!r})")


class Action(BaseModel):
    tool: str
    tool_input: str


class ParsedStep(BaseModel):
    """The result of parsing one round of model output."""

    thought: str
    action: Action | None = None
    final_answer: str | None = None

    @model_validator(mode="after")
    def _exactly_one_of_action_or_final_answer(self) -> "ParsedStep":
        has_action = self.action is not None
        has_final = self.final_answer is not None
        if has_action == has_final:  # both set or neither set
            raise ValueError(
                "ParsedStep must have exactly one of `action` or `final_answer`"
            )
        return self

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


_THOUGHT_RE = re.compile(
    r"Thought:[ \t]*(.*?)(?=\n\s*(?:Action:|Final Answer:)|\Z)", re.DOTALL | re.IGNORECASE
)
_ACTION_RE = re.compile(r"^Action:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_ACTION_INPUT_RE = re.compile(r"Action Input:\s*(.*)", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"Final Answer:\s*(.*)", re.DOTALL | re.IGNORECASE)

# Local models frequently keep talking past their turn and hallucinate the
# *next* Observation/Thought themselves. Truncate at the first such marker
# so we never feed a hallucinated observation back into a tool call.
_HALLUCINATION_MARKER_RE = re.compile(
    r"\n\s*(?:Observation:|Thought:|Action:)", re.IGNORECASE
)


def _truncate_hallucination(text: str) -> str:
    match = _HALLUCINATION_MARKER_RE.search(text)
    return text[: match.start()] if match else text


def parse_model_output(text: str) -> ParsedStep:
    """Parse raw model text into a ``ParsedStep``. Raises ``ParseError``."""
    thought_match = _THOUGHT_RE.search(text)
    if not thought_match:
        raise ParseError("missing 'Thought:' section", text)
    thought = thought_match.group(1).strip()
    if not thought:
        raise ParseError("empty 'Thought:' section", text)

    final_match = _FINAL_ANSWER_RE.search(text)
    action_match = _ACTION_RE.search(text)

    if final_match and action_match:
        # Whichever label appears first in the text is what the model meant;
        # the other is treated as trailing hallucination.
        if final_match.start() < action_match.start():
            action_match = None
        else:
            final_match = None

    if final_match:
        final_answer = _truncate_hallucination(final_match.group(1)).strip()
        if not final_answer:
            raise ParseError("empty 'Final Answer:' section", text)
        return ParsedStep(thought=thought, final_answer=final_answer)

    if action_match:
        tool = action_match.group(1).strip()
        if not tool:
            raise ParseError("empty 'Action:' tool name", text)
        input_match = _ACTION_INPUT_RE.search(text)
        if not input_match:
            raise ParseError("missing 'Action Input:' section", text)
        tool_input = _truncate_hallucination(input_match.group(1)).strip()
        return ParsedStep(thought=thought, action=Action(tool=tool, tool_input=tool_input))

    raise ParseError("missing both 'Action:' and 'Final Answer:' section", text)
