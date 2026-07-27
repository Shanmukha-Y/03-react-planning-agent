import pytest

from react_agent.parser import ParseError, parse_model_output


def test_parses_action_step():
    text = "Thought: I should compute this.\nAction: calculator\nAction Input: 2 + 2"
    step = parse_model_output(text)
    assert step.thought == "I should compute this."
    assert step.action is not None
    assert step.action.tool == "calculator"
    assert step.action.tool_input == "2 + 2"
    assert step.final_answer is None
    assert not step.is_final


def test_parses_final_answer_step():
    text = "Thought: I now know the answer.\nFinal Answer: 42"
    step = parse_model_output(text)
    assert step.thought == "I now know the answer."
    assert step.final_answer == "42"
    assert step.action is None
    assert step.is_final


def test_multiline_thought_and_action_input():
    text = (
        "Thought: This requires\nmultiple lines\nof reasoning.\n"
        "Action: web_search\n"
        "Action Input: {\n  \"query\": \"population of France\"\n}"
    )
    step = parse_model_output(text)
    assert "multiple lines" in step.thought
    assert step.action.tool == "web_search"
    assert '"query"' in step.action.tool_input


def test_missing_thought_raises():
    with pytest.raises(ParseError):
        parse_model_output("Action: calculator\nAction Input: 1+1")


def test_empty_thought_raises():
    with pytest.raises(ParseError):
        parse_model_output("Thought:   \nAction: calculator\nAction Input: 1+1")


def test_missing_action_input_raises():
    with pytest.raises(ParseError):
        parse_model_output("Thought: do it\nAction: calculator")


def test_missing_action_and_final_answer_raises():
    with pytest.raises(ParseError):
        parse_model_output("Thought: I am thinking about it and nothing else.")


def test_empty_final_answer_raises():
    with pytest.raises(ParseError):
        parse_model_output("Thought: done\nFinal Answer:   ")


def test_garbage_input_raises():
    with pytest.raises(ParseError):
        parse_model_output("lorem ipsum dolor sit amet")


def test_truncates_hallucinated_observation_in_action_input():
    text = (
        "Thought: search it\n"
        "Action: web_search\n"
        "Action Input: Acme X-9000 price\n"
        "Observation: (hallucinated result the model made up)\n"
        "Thought: great, done"
    )
    step = parse_model_output(text)
    assert step.action.tool_input == "Acme X-9000 price"
    assert "hallucinated" not in step.action.tool_input


def test_truncates_hallucinated_content_in_final_answer():
    text = (
        "Thought: I know it now\n"
        "Final Answer: The answer is 7.\n"
        "Observation: this should not be here"
    )
    step = parse_model_output(text)
    assert step.final_answer == "The answer is 7."


def test_prefers_earlier_label_when_both_action_and_final_answer_present():
    # Final Answer appears first in the text, so it wins; the trailing
    # "Action:" is treated as hallucinated trailing content.
    text = "Thought: done\nFinal Answer: 10\nAction: calculator\nAction Input: 1+1"
    step = parse_model_output(text)
    assert step.is_final
    assert step.final_answer.startswith("10")
