"""Web search via DuckDuckGo (through the `ddgs` package)."""

from __future__ import annotations

from react_agent.tools.base import Tool

_MAX_RESULTS = 5


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the public web via DuckDuckGo. Input: a search query. "
        "Returns up to 5 result titles with snippets and URLs."
    )

    def _run(self, tool_input: str) -> str:
        query = tool_input.strip()
        if not query:
            raise ValueError("empty search query")

        # Imported lazily so importing the tools package never requires a
        # live network stack, and so tests that never call web_search don't
        # pay for it.
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=_MAX_RESULTS))

        if not results:
            return f"No web results found for '{query}'"

        lines = []
        for i, result in enumerate(results, start=1):
            title = result.get("title", "").strip()
            body = result.get("body", "").strip()
            href = result.get("href", "").strip()
            lines.append(f"{i}. {title} — {body} ({href})")
        return "\n".join(lines)
