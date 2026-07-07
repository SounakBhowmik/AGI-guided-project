# Build Log

Fill this in after running `eval/run_eval.py`. This is the artifact from
the prep dossier's Phase 4 -- the thing you actually bring to the summit,
condensed into a 90-second version you can say out loud.

## What I built

<!-- One paragraph: tiny GPT from scratch, wired into a hand-written agent
loop, extended with Ng's four patterns. -->

## Loss curve

<!-- Paste or describe out/loss_curve.png. What did train/val loss look
like? Did it overfit (val loss rising while train falls)? -->

## Before / after: which pattern fixed what

<!-- Pull 2-3 concrete examples from eval/results.json. For each: the task,
the tool_use-only answer, and the answer once a pattern was added. Be
specific about *why* it changed, not just that it did. -->

| Task | tool_use only | + pattern | What changed |
|---|---|---|---|
|  |  |  |  |

## The failure mode nothing fixed

<!-- Per the dossier: this is the sentence worth having ready. Look through
eval/results.json for a task where every pattern still struggled, and
name the actual mechanism -- not "the model was wrong" but *why*. -->

## 90-second version

<!-- Write the actual spoken version here, then read it out loud and time
it. Aim for 3-4 sentences. -->
