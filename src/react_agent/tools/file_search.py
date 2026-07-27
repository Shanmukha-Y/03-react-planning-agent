"""Local file search: filename and content substring matching under a root."""

from __future__ import annotations

import os
from pathlib import Path

from react_agent.tools.base import Tool

_SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".uv"}
_MAX_RESULTS = 10
_MAX_FILE_BYTES = 1_000_000
_SNIPPET_RADIUS = 40


class FileSearchTool(Tool):
    name = "file_search"
    description = (
        "Search local files under the project directory for a keyword. "
        "Input: a search term. Returns matching filenames with a snippet "
        "of surrounding context, or a 'no matches' message."
    )

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else Path.cwd()

    def _run(self, tool_input: str) -> str:
        query = tool_input.strip()
        if not query:
            raise ValueError("empty search query")

        matches: list[str] = []
        for path in self._candidate_files():
            name_hit = query.lower() in path.name.lower()
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                text = ""
            idx = text.lower().find(query.lower()) if text else -1
            if idx == -1 and not name_hit:
                continue

            snippet = ""
            if idx != -1:
                start = max(0, idx - _SNIPPET_RADIUS)
                end = min(len(text), idx + len(query) + _SNIPPET_RADIUS)
                snippet = " ".join(text[start:end].split())
            rel = path.relative_to(self.root) if path.is_relative_to(self.root) else path
            matches.append(f"{rel}: {snippet}" if snippet else str(rel))
            if len(matches) >= _MAX_RESULTS:
                break

        if not matches:
            return f"No files found matching '{query}' under {self.root}"
        return "\n".join(matches)

    def _candidate_files(self):
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [
                d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")
            ]
            for filename in filenames:
                path = Path(dirpath) / filename
                try:
                    if path.stat().st_size > _MAX_FILE_BYTES:
                        continue
                except OSError:
                    continue
                yield path
