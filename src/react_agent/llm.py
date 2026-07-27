"""Thin LLM client wrapper.

The rest of the codebase depends only on the ``LLMClient`` protocol, never
on Ollama directly. That is what makes the scripted-fake-LLM tests possible:
``tests/test_loop_scripted.py`` swaps in a deterministic fake that implements
the same three-method surface and drives the real loop code end to end,
with zero network calls.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol

from react_agent.config import CONFIG


class LLMError(RuntimeError):
    """Raised when the LLM backend cannot produce a completion."""


class LLMClient(Protocol):
    """Everything the agent needs from a language model."""

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        """Return a single completion for ``prompt``."""
        ...


class OllamaClient:
    """Raw-HTTP client for a local Ollama server (stdlib only, no SDK)."""

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout_s: float | None = None,
        temperature: float | None = None,
    ) -> None:
        self.model = model or CONFIG.ollama_model
        self.host = (host or CONFIG.ollama_host).rstrip("/")
        self.timeout_s = timeout_s if timeout_s is not None else CONFIG.request_timeout_s
        self.temperature = temperature if temperature is not None else CONFIG.temperature

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if system:
            payload["system"] = system

        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            # A read timeout on a busy shared server surfaces as a bare
            # TimeoutError/OSError, not a urllib.error.URLError — both are
            # caught here so a slow backend degrades the agent run instead
            # of crashing the process with a raw traceback.
            raise LLMError(
                f"Could not reach Ollama at {self.host} (model={self.model}): {exc}"
            ) from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Ollama returned non-JSON response: {body[:200]!r}") from exc

        text = parsed.get("response")
        if not isinstance(text, str):
            raise LLMError(f"Ollama response missing 'response' field: {parsed!r}")
        return text
