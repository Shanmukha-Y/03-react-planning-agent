# react-agent

Project 03 in a production-agent engineering series: a from-scratch ReAct loop—no agent framework—with independent mechanisms for bounding iterations, detecting exact action repetition, and identifying semantic non-progress.

## What it does

- Implements the classic think → act → observe cycle against a local `qwen3.5:9b` model.
- Uses a raw-HTTP Ollama client behind a swappable `LLMClient` protocol, so fast tests run against scripted fakes without network calls.
- Parses `Thought`, `Action`, and `FinalAnswer` text with one corrective re-prompt for malformed output.
- Exposes four tools—calculator, file search, web search, and unit conversion—and returns tool failures as observations the model can reason over instead of crashing the loop.
- Applies three complementary stopping layers: a hard `max_iterations` cap; a deterministic SHA-256 guard over tool name and input for exact repeats; and a periodic critic that can identify semantically repeated behavior even when the strings differ.
- Produces a trace-grounded partial response when a guard fires rather than returning a bare failure.
- Includes six solvable tasks and four adversarial traps, scored for solve rate, mean iterations, and trap survival.
- Supports `react run`, `react replay`, and `--no-guard`, where the latter disables both soft guards while retaining the hard cap.

## Quick start

```bash
ollama pull qwen3.5:9b
uv sync

# Fast unit and scripted-model suite
uv run pytest

uv run react run "What is 47 * 12 + 8?" --verbose
uv run react replay traces/trap_run.json

# Slow live-model tests
uv run pytest -m integration
```

The evaluation harness is kept outside pytest because a full pass can make up to ten times `max_iterations` live model calls:

```bash
uv run python tasks/run_eval.py
```

## Termination and safety boundary

The hard iteration cap establishes a bound on **loop steps**, not an unconditional wall-clock proof. End-to-end termination still depends on model and tool calls returning or enforcing their own timeouts. The implementation applies request timeouts and handles known backend failures, but a production system should impose a parent deadline and cancellation budget across the entire run rather than relying only on per-call limits.

The tools are demonstrations, not a security boundary. Web pages, local files, and tool errors are untrusted observations that can contain indirect prompt injection. This project does not sanitize tool output, authenticate users, restrict filesystem paths through an OS sandbox, or apply least-privilege credentials. Do not attach consequential tools without independent authorization, data isolation, and adversarial evaluation.

## Learnings

- **The hash guard and semantic critic catch different failures.** In the captured “Zephyrion Falls” trap, the model issued three differently worded searches. Their hashes differed, so exact-repeat detection could not fire; the critic recognized semantic non-progress on step three and aborted.
- **The unguarded live baseline happened to recover, but had no soft guarantee.** In one run the model stopped itself at step four with a correct “no such town” answer. The guarded run stopped at step three through an explicit critic verdict. A scripted fake that never volunteers a final answer demonstrates the worst case: without soft guards, the loop reaches the hard cap.
- **`--no-guard` originally disabled only the hash guard, not the critic.** That made the supposed baseline still guarded. The flag now disables both soft layers.
- **Backend timeout types differed from the original assumption.** A bare `TimeoutError` from a contended Ollama server was not caught by the `urllib.error.URLError` handler. The client now wraps `URLError`, `OSError`, and `TimeoutError`; think-step and critic failures degrade differently.
- **Tool errors can be recoverable observations.** A real calculator call failed because the model quoted the expression as a string. The error entered the trace, and the next action corrected it.

See [`readme.html`](readme.html) for the state diagram and the complete guarded-versus-unguarded traces.
