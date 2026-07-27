"""Live integration tests against a real local Ollama server.

Excluded from the default `uv run pytest` run (see the `addopts` in
pyproject.toml); run explicitly with:

    uv run pytest -m integration -q

Kept deliberately small (2 simple tasks) and with a generous timeout,
since the Ollama server may be shared with other concurrent builds.
"""

from __future__ import annotations

import urllib.error
import urllib.request

import pytest

from react_agent.config import CONFIG
from react_agent.llm import OllamaClient
from react_agent.loop import run

pytestmark = pytest.mark.integration


def _ollama_available() -> bool:
    try:
        urllib.request.urlopen(f"{CONFIG.ollama_host}/api/tags", timeout=3)
        return True
    except (urllib.error.URLError, OSError):
        return False


@pytest.fixture(scope="module")
def llm():
    if not _ollama_available():
        pytest.skip(f"Ollama not reachable at {CONFIG.ollama_host}")
    return OllamaClient(timeout_s=180.0)


def test_live_calculator_task(llm):
    result = run(
        "What is 47 times 12? Use the calculator tool.",
        llm=llm,
        max_iterations=6,
    )
    assert "564" in result.answer


def test_live_units_task(llm):
    result = run(
        "Convert 100 degrees Fahrenheit to Celsius using the units tool.",
        llm=llm,
        max_iterations=6,
    )
    assert "37" in result.answer or "38" in result.answer
