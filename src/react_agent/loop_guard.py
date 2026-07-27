"""Loop detection with zero LLM involvement.

Two independent, purely-mechanical checks:

1. **Repeated action** — SHA-256 hash of ``(tool, normalized_input)``. The
   2nd identical action gets a warning injected into context as an
   observation; the 3rd forces a degrade. This is the guard that catches an
   agent that keeps re-issuing the exact same tool call.
2. **Stale observation** — if the tool result text is identical twice in a
   row (even if the action nominally varied), that's also "no progress" and
   gets a nudge.

Neither check requires a model call, which is exactly why they are testable
without one and why they exist alongside (not instead of) the critic: they
catch the loop shape itself, cheaply and deterministically, while the critic
catches semantic non-progress that varies its wording each time.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from react_agent.config import CONFIG


def normalize_input(text: str) -> str:
    """Lowercase + collapse whitespace so trivial formatting differences
    don't defeat repeat detection."""
    return re.sub(r"\s+", " ", text.strip().lower())


def action_hash(tool: str, tool_input: str) -> str:
    payload = f"{tool.strip().lower()}::{normalize_input(tool_input)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class GuardVerdict:
    """The loop guard's judgment on the action about to be executed."""

    action_hash: str
    repeat_count: int
    should_warn: bool
    should_abort: bool
    message: str | None = None


@dataclass
class LoopGuard:
    warn_at: int = CONFIG.repeat_warn_at
    abort_at: int = CONFIG.repeat_abort_at
    stale_observation_warn_at: int = CONFIG.stale_observation_warn_at

    _action_counts: dict[str, int] = field(default_factory=dict, repr=False)
    _last_observation: str | None = field(default=None, repr=False)
    _stale_observation_count: int = field(default=0, repr=False)

    @property
    def stale_observation_count(self) -> int:
        return self._stale_observation_count

    def check_action(self, tool: str, tool_input: str) -> GuardVerdict:
        """Record this action and report whether it's a repeat worth acting on."""
        h = action_hash(tool, tool_input)
        count = self._action_counts.get(h, 0) + 1
        self._action_counts[h] = count

        should_abort = count >= self.abort_at
        should_warn = count >= self.warn_at and not should_abort

        message: str | None = None
        if should_abort:
            message = (
                f"Action '{tool}' with this exact input has now been attempted "
                f"{count} times with no new outcome. This line of action is not "
                "working — stopping it here."
            )
        elif should_warn:
            message = (
                f"Action '{tool}' with this exact input has already been tried "
                f"{count - 1} time(s) before. Repeating it is unlikely to produce "
                "new information — try a different tool or a materially "
                "different input."
            )
        return GuardVerdict(
            action_hash=h,
            repeat_count=count,
            should_warn=should_warn,
            should_abort=should_abort,
            message=message,
        )

    def check_observation(self, observation: str) -> str | None:
        """Return a nudge message if this observation repeats the previous one."""
        normalized = normalize_input(observation)
        if normalized == self._last_observation:
            self._stale_observation_count += 1
        else:
            self._last_observation = normalized
            self._stale_observation_count = 1

        if self._stale_observation_count >= self.stale_observation_warn_at:
            return (
                "This observation is identical to the previous one — the last "
                "action produced no new information. Consider a materially "
                "different approach."
            )
        return None
