"""Shared tool interface.

Every tool is a name + description (both shown to the model in the system
prompt) plus a ``run`` that can never raise: exceptions and timeouts are
converted into ``ERROR: ...`` observation strings so a broken tool degrades
the plan instead of crashing the loop.
"""

from __future__ import annotations

import concurrent.futures
from abc import ABC, abstractmethod

from react_agent.config import CONFIG


class Tool(ABC):
    name: str
    description: str
    timeout_s: float = CONFIG.tool_timeout_s

    @abstractmethod
    def _run(self, tool_input: str) -> str:
        """Do the actual work. May raise; ``run`` handles safety."""

    def run(self, tool_input: str) -> str:
        """Execute the tool and return an observation string. Never raises.

        A daemon thread runs ``_run`` so a hung tool (e.g. a stalled network
        call) can be time-boxed without blocking the loop forever. Python
        cannot forcibly kill a thread, so a timed-out call is abandoned
        rather than terminated — acceptable here because the *loop* moves
        on regardless of what the orphaned thread eventually does.
        """
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self._run, tool_input)
            try:
                return future.result(timeout=self.timeout_s)
            except concurrent.futures.TimeoutError:
                return f"ERROR: tool '{self.name}' timed out after {self.timeout_s:g}s"
            except Exception as exc:  # noqa: BLE001 - deliberate safety boundary
                return f"ERROR: tool '{self.name}' failed: {exc}"
