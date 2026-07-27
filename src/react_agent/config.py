"""Central configuration. The model name lives here and nowhere else."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Runtime configuration for the agent.

    Every field can be overridden by an environment variable of the same
    name (upper-cased, ``REACT_AGENT_`` prefixed) so the demo can be tuned
    without editing source, but the *defaults* are the single source of
    truth for "what model does this project use".
    """

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:9b"

    # Generation. Generous by default: a shared local Ollama server under
    # concurrent load can take well over a minute per call.
    request_timeout_s: float = 240.0
    temperature: float = 0.2

    # Loop behavior
    max_iterations: int = 10
    critic_every_n_steps: int = 3

    # Loop guard thresholds
    repeat_warn_at: int = 2
    repeat_abort_at: int = 3
    stale_observation_warn_at: int = 2

    # Tool behavior
    tool_timeout_s: float = 15.0


def load_config() -> Config:
    """Build a Config, applying REACT_AGENT_* environment overrides."""
    defaults = Config()
    overrides: dict[str, object] = {}
    for field_name, default_value in defaults.__dict__.items():
        env_key = f"REACT_AGENT_{field_name.upper()}"
        raw = os.environ.get(env_key)
        if raw is None:
            continue
        if isinstance(default_value, bool):
            overrides[field_name] = raw.lower() in {"1", "true", "yes"}
        elif isinstance(default_value, int):
            overrides[field_name] = int(raw)
        elif isinstance(default_value, float):
            overrides[field_name] = float(raw)
        else:
            overrides[field_name] = raw
    return Config(**{**defaults.__dict__, **overrides})


CONFIG = load_config()
