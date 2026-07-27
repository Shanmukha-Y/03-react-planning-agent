from pathlib import Path

from react_agent.tools.calculator import CalculatorTool
from react_agent.tools.file_search import FileSearchTool
from react_agent.tools.units import UnitsTool
from react_agent.tools.web_search import WebSearchTool


# ---- calculator ----


def test_calculator_basic_ops():
    calc = CalculatorTool()
    assert calc.run("2 + 3") == "5"
    assert calc.run("2 + 3 * 4") == "14"
    assert calc.run("(2 + 3) * 4") == "20"
    assert calc.run("2 ** 10") == "1024"
    assert calc.run("-5 + 2") == "-3"


def test_calculator_division_by_zero_is_a_safe_error_not_a_crash():
    result = CalculatorTool().run("1 / 0")
    assert result.startswith("ERROR:")


def test_calculator_rejects_non_arithmetic_code():
    # Must never fall back to real eval(); attempted code execution is an
    # ERROR observation, not a crash and not actual execution.
    result = CalculatorTool().run("__import__('os').system('echo hi')")
    assert result.startswith("ERROR:")


def test_calculator_rejects_garbage_expression():
    result = CalculatorTool().run("this is not math")
    assert result.startswith("ERROR:")


def test_calculator_rejects_empty_input():
    result = CalculatorTool().run("")
    assert result.startswith("ERROR:")


# ---- file_search ----


def test_file_search_finds_content_match(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("the population figure is here", encoding="utf-8")
    (tmp_path / "other.txt").write_text("irrelevant content", encoding="utf-8")
    tool = FileSearchTool(root=tmp_path)
    result = tool.run("population")
    assert "notes.txt" in result
    assert "other.txt" not in result


def test_file_search_finds_filename_match(tmp_path: Path):
    (tmp_path / "population_data.csv").write_text("1,2,3", encoding="utf-8")
    tool = FileSearchTool(root=tmp_path)
    result = tool.run("population_data")
    assert "population_data.csv" in result


def test_file_search_no_match_returns_message_not_error(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("nothing relevant", encoding="utf-8")
    tool = FileSearchTool(root=tmp_path)
    result = tool.run("zzz_nonexistent_query")
    assert "No files found" in result
    assert not result.startswith("ERROR:")


def test_file_search_empty_query_is_error(tmp_path: Path):
    tool = FileSearchTool(root=tmp_path)
    assert tool.run("").startswith("ERROR:")


def test_file_search_skips_hidden_and_venv_dirs(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "secret.txt").write_text("population", encoding="utf-8")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "lib.txt").write_text("population", encoding="utf-8")
    tool = FileSearchTool(root=tmp_path)
    result = tool.run("population")
    assert "No files found" in result


# ---- units ----


def test_units_length_conversion():
    result = UnitsTool().run("10 km to miles")
    assert "6.21371" in result


def test_units_temperature_conversion():
    result = UnitsTool().run("98.6 fahrenheit to celsius")
    assert "37" in result


def test_units_mass_conversion():
    result = UnitsTool().run("1 kg to lbs")
    assert "2.20462" in result


def test_units_mismatched_dimensions_is_error():
    result = UnitsTool().run("10 km to celsius")
    assert result.startswith("ERROR:")


def test_units_unparsable_input_is_error():
    result = UnitsTool().run("ten kilometers please")
    assert result.startswith("ERROR:")


# ---- web_search ----


def test_web_search_empty_query_is_error_without_network_call():
    # The empty-query ValueError fires before ddgs is ever imported/called,
    # so this test needs no network access.
    result = WebSearchTool().run("   ")
    assert result.startswith("ERROR:")


def test_tools_never_raise_on_bad_input():
    # Contract check across all tools: run() must always return a string,
    # never propagate an exception, regardless of how malformed the input is.
    tools = [CalculatorTool(), FileSearchTool(), UnitsTool()]
    for tool in tools:
        result = tool.run("!!! not a valid input for anything !!!")
        assert isinstance(result, str)
