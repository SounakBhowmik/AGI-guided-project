# AGI Guided Project — Tiny Transformer to Tiny Agent

A one-week, hands-on build that goes from "how does a transformer actually
work" to "here's an agent I wired together with the same four patterns
Andrew Ng talks about, and here's what broke." It exists to prepare for an
Agentic AI summit: not by reading more, but by having a built thing to
discuss.

The build has four phases, each in its own directory, each runnable
independently:

| Phase | Directory | What it is |
|---|---|---|
| 1. Transformer internals | `tiny_gpt/` | A from-scratch, character-level GPT (PyTorch). No HuggingFace, no nanoGPT import — every line of attention is typed out and commented. |
| 2. Raw agent loop | `agent/loop.py`, `agent/tools.py` | A hand-written Thought → Action → Observation loop over the Anthropic API's native tool-use, with three tools (calculator, file reader, web-search stub). No LangChain. |
| 3. Agentic patterns | `agent/patterns.py` | Ng's four patterns — Tool Use, Planning, Reflection, Multi-agent collaboration — as four separate, swappable functions on top of the Phase 2 loop. |
| 4. Evaluation | `eval/` | A small varied task set plus a harness that runs it through every pattern and records completion rate, step count, and tool calls, so you can see what each pattern actually changes. |

Why two different "brains" (tiny_gpt vs. Claude)? A character-level model
trained on a laptop in a few minutes is nowhere near strong enough to
follow instructions or call tools reliably — that's not a bug, it's the
whole reason Phase 1 exists: to feel the size of the gap between "a
transformer that predicts the next character" and "a model that can be an
agent." Phase 2 onward switches to a real hosted model (Claude) so what
you're building yourself is the *loop and the patterns around the model*,
which is where agentic-AI engineering actually happens.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Phase 2+ needs a real model to drive the agent loop
export ANTHROPIC_API_KEY=sk-...
```

## Phase 1 — train and sample the tiny transformer

```bash
python -m data.get_dataset          # downloads tiny-Shakespeare (~1MB) into data/input.txt
python -m tiny_gpt.train            # trains for ~3000 steps, a few minutes on CPU
python -m tiny_gpt.generate --prompt "ROMEO:" --tokens 300
```

`tiny_gpt/train.py` writes `out/tiny_gpt.pt` (checkpoint) and
`out/loss_curve.png` (train/val loss) — the loss curve is worth keeping
for the Phase 4 build log. Read `tiny_gpt/model.py` top to bottom before
training; the comments walk through *why* each piece exists (causal
masking, the attention scale factor, pre-norm residuals), not just what
the code does.

Expect recognizable Shakespeare-*shape* text — character names, line
breaks, archaic words — with broken grammar and invented words mixed in.
That gap between shape and meaning at small scale is a miniature version
of what Karpathy calls the "jaggedness" of much larger models.

## Phase 2 — the raw agent loop

```bash
python -m agent.cli "Read eval/sample_data.txt and report the average reading."
```

`agent/loop.py` is the whole mechanism: ask the model for its next step,
check whether it requested a tool call, run the tool if so, feed the
result back in, repeat until the model stops asking for tools or a step
cap is hit. `agent/tools.py` defines three tools (`calculator`,
`read_file`, `web_search` — the last is a stub; swapping in a real search
API is a ~10 line change documented in that file).

## Phase 3 — the four agentic patterns

```bash
python -m agent.cli --pattern planning "Read eval/sample_data.txt, compute the average, then say how far above 800 it is."
python -m agent.cli --pattern reflection "Summarize the plot of Hamlet in one sentence."
python -m agent.cli --pattern multi_agent "Is 91 a prime number?"
```

Each pattern in `agent/patterns.py` is a standalone function so you can
read exactly what it adds on top of the base loop:

- **`with_tool_use`** — the Phase 2 loop itself, included for a consistent interface.
- **`with_planning`** — asks for a short numbered plan before acting, injects it into the system prompt.
- **`with_reflection`** — gets a draft answer, then makes one more call asking the model to critique and, if needed, revise its own draft.
- **`with_multi_agent`** — gets a draft, then hands it to a second, independently-prompted "critic" call whose only job is to find flaws; the original agent revises if any are found.

## Phase 4 — evaluate and write the build log

```bash
python -m eval.run_eval                              # all 4 patterns x all tasks
python -m eval.run_eval --pattern tool_use reflection # just these two, for a faster comparison
```

Writes `eval/results.json` with, per task per pattern: completion status,
step count, tool-call count, and the final answer. There's no automatic
correctness grader — these tasks (`eval/tasks.py`) don't have single
canonical answers, so read the transcripts yourself and note where a
pattern visibly changed the outcome.

Then fill in `BUILD_LOG_TEMPLATE.md` (copy it to `BUILD_LOG.md`, which is
gitignored, or keep it wherever you're taking summit notes). The template
asks for the loss curve, a before/after table pulled from
`eval/results.json`, the one failure mode nothing fixed, and a 90-second
spoken version — that last one is the actual deliverable of this whole
project.

## Layout

```
tiny_gpt/
  model.py       GPT architecture: attention, blocks, generation
  train.py       training loop, writes out/tiny_gpt.pt + out/loss_curve.png
  generate.py    sample text from a checkpoint
data/
  get_dataset.py fetches tiny-Shakespeare (falls back to a bundled excerpt offline)
agent/
  llm_client.py  Anthropic client wrapper (reads ANTHROPIC_API_KEY)
  tools.py       calculator / read_file / web_search + their tool-use schemas
  loop.py        the Thought/Action/Observation loop (Phase 2)
  patterns.py    the four Ng patterns as separate functions (Phase 3)
  cli.py         `python -m agent.cli "task" [--pattern ...]`
eval/
  tasks.py       the fixed task set
  run_eval.py    runs every pattern x task, writes results.json
BUILD_LOG_TEMPLATE.md   fill in after eval — the actual thing to bring to the summit
```

## Notes

- Python 3.9 — the codebase uses `from __future__ import annotations` for
  modern type-hint syntax (`str | None`, `list[str]`) without requiring 3.10+.
- `tiny_gpt/` has zero dependency on `agent/` and vice versa — you can do
  Phase 1 entirely offline with no API key.
- `agent/tools.py`'s `calculator` evaluates expressions through an AST
  whitelist rather than Python's `eval()` — worth reading if you want a
  concrete, small example of why "the model will just call a Python eval
  tool" is a real security smell.
