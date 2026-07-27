"""Tool registry."""

from __future__ import annotations

from react_agent.tools.base import Tool
from react_agent.tools.calculator import CalculatorTool
from react_agent.tools.file_search import FileSearchTool
from react_agent.tools.units import UnitsTool
from react_agent.tools.web_search import WebSearchTool


def default_toolbox() -> dict[str, Tool]:
    """The 4 tools available to the agent, keyed by tool name."""
    tools: list[Tool] = [
        CalculatorTool(),
        FileSearchTool(),
        WebSearchTool(),
        UnitsTool(),
    ]
    return {tool.name: tool for tool in tools}


__all__ = [
    "Tool",
    "CalculatorTool",
    "FileSearchTool",
    "WebSearchTool",
    "UnitsTool",
    "default_toolbox",
]
