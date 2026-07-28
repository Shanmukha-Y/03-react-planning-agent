# react-agent

Project 03 in a production-agent skills series: a from-scratch ReAct (Reason+Act) planning loop — no agent framework — with three independent, hand-built mechanisms that make the loop provably stop instead of trusting the model to decide when it's done.

## What it does

- **ReAct loop** (`loop.py`): the classic think → act → observe cycle against a local Ollama model (`qwen3.5:9b`), implemented directly rather than via a framework.
- **LLM client + parser**: a raw-HTTP Ollama client behind a swappable `LLMClient` protocol (so tests run against scripted fakes, zero network calls), and a Thought/Action/FinalAnswer text parser with one-reprompt recovery.
- **Toolbox**: 4 tools (calculator, file_search, web_search, units), each returning tool errors as observations the model can read and recover from, not crashes.
- **Three termination guarantees, each catching what the others structurally can't**: a hard `max_iterations` cap; an action-hash loop guard (`loop_guard.py`, SHA-256 of tool+input, deterministic, zero LLM calls) that catches exact repeats; and a periodic self-critique (`critic.py`) with an abort vote that catches *semantic* non-progress — the model rephrasing without making progress.
- **Graceful degradation** (`degrade.py`): trace-grounded partial-answer synthesis instead of a bare failure when a guard fires.
- **Trap-task eval suite** (`tasks/`): 6 solvable + 4 adversarial trap tasks (an always-erroring tool call, an unanswerable question, a circular-research prompt, a repeated-identical-search trap), scored by `tasks/run_eval.py` for solve rate, mean iterations, and trap-survival rate.
- **CLI** (`react run` / `react replay`) with `--no-guard` to disable both soft guards for a naive-agent baseline, and committed real traces in `traces/` for replay.

## Quick start

```bash
# prerequisite: a local Ollama server with qwen3.5:9b pulled
ollama pull qwen3.5:9b

uv sync
uv run pytest                      # 53 unit + scripted-fake-LLM tests, no network
uv run react run "What is 47 * 12 + 8?" --verbose
uv run react replay traces/trap_run.json
```

`uv run pytest` excludes the 2 live-model tests by default (`addopts = "-m 'not integration'"` in `pyproject.toml`). Running `uv run pytest -m integration` requires a local Ollama instance with `qwen3.5:9b` pulled and reachable — those tests are capped at 180s each out of consideration for a shared inference server.

The eval harness (`uv run python tasks/run_eval.py`) is kept out of pytest entirely: a full pass makes up to 10 × `max-iter` live model calls.

## Learnings

- **The action-hash guard and the critic catch genuinely different failures — this was demonstrated live, not just argued in theory.** In the captured "Zephyrion Falls" trap run (a nonexistent town, no correct numeric answer possible), the model issued three different web searches — `'Zephyrion Falls current population'`, `'Zephyrion Falls population'`, `'"Zephyrion Falls" population census'` — three different strings, three different SHA-256 hashes. The exact-match loop guard never fired because nothing was byte-identical. It was the critic, on step 3, that correctly diagnosed "stuck in a loop of repeated web searches" from the *content* of the trace and voted ABORT. Neither guard alone would have caught this; together with the hard iteration cap they did.
- **The unguarded baseline didn't blow up in this particular run — and that itself is a finding worth stating plainly.** With `--no-guard` (disabling both the action-hash guard and the critic, leaving only the hard 10-iteration cap), `qwen3.5:9b` happened to talk itself out of the loop unprompted at step 4 with a correct "no such town exists" answer. Guarded: 3 iterations, stopped by an explicit, auditable critic vote. Unguarded: 4 iterations, stopped by the model's own unmonitored judgment. Same correct outcome, different guarantee — the guarded run stops deterministically on re-run; the unguarded run stopped because this model, this time, happened to cooperate. `tests/test_loop_scripted.py::test_no_guard_mode_burns_the_full_iteration_budget_on_a_trap` proves the worst case directly with a scripted fake LLM that never volunteers a final answer: no guard, no critic, the loop always runs to the hard cap.
- **`--no-guard` originally had a real bug: it only disabled the loop guard, not the critic**, which undermined the entire guarded-vs-unguarded comparison the flag exists for — an "unguarded" run could still be cut short by the critic's abort vote. Fixed so `--no-guard` disables both soft guards, leaving only the hard cap as the true naive-agent baseline.
- **A bare `TimeoutError` on a busy/contended Ollama server is not a subclass of `urllib.error.URLError`**, so a narrow `except` clause let a slow live call crash the CLI with a raw traceback instead of degrading gracefully. Found while running the demo against a real, contended shared server. Fixed by broadening the catch (URLError, OSError, TimeoutError) and raising the default request timeout to 240s; `loop.py` now separately wraps the think-step call (fails → degrade immediately, no point burning budget retrying a dead backend) and the critic call (fails → log and skip, don't take down an otherwise-healthy run) in distinct `LLMError` handling.
- **A real tool-error-and-recovery is captured, not staged**: in `traces/demo_arithmetic.json`, the model's first calculator call failed with `unsupported constant` because it quoted its own input as a string literal instead of a bare expression — the error became an observation the model read and corrected on the next step, rather than a crash.

See [readme.html](readme.html) for the full write-up with the state-diagram, guard/critic callouts, and the complete captured guarded-vs-unguarded transcripts.
