"""Phase 4: run the task set through one or more patterns and record what
happens.

Run:
    python -m eval.run_eval                          # all patterns
    python -m eval.run_eval --pattern tool_use reflection

Produces eval/results.json with, per task per pattern: whether the agent
completed within the step budget, how many steps/tool calls it took, and
the final answer -- enough to eyeball where each pattern actually changed
the outcome, which is the evidence behind the "before/after" story Phase 4
asks you to write up.

This does NOT auto-grade correctness -- these tasks don't have single
canonical answers, and a fragile string-match grader would be more
misleading than useful at this scale. Read the transcripts yourself; the
build-log template below has a place for what you found.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from eval.tasks import TASKS
from agent.patterns import PATTERNS

OUT_PATH = pathlib.Path(__file__).parent / "results.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", nargs="+", choices=sorted(PATTERNS), default=sorted(PATTERNS))
    parser.add_argument("--task", nargs="*", help="restrict to these task ids (default: all)")
    args = parser.parse_args()

    tasks = [t for t in TASKS if not args.task or t.id in args.task]

    results = []
    for pattern_name in args.pattern:
        run = PATTERNS[pattern_name]
        for task in tasks:
            print(f"[{pattern_name}] {task.id} ... ", end="", flush=True)
            start = time.time()
            try:
                result = run(task.prompt)
                status = "completed" if result.completed else "hit_step_limit"
                answer = result.final_answer
                n_steps = len(result.steps)
                n_tool_calls = sum(len(s.tool_calls) for s in result.steps)
            except Exception as e:  # noqa: BLE001 -- eval harness must not crash mid-run
                status, answer, n_steps, n_tool_calls = "error", str(e), 0, 0
            elapsed = time.time() - start
            print(f"{status} in {elapsed:.1f}s, {n_steps} steps, {n_tool_calls} tool calls")

            results.append({
                "pattern": pattern_name,
                "task_id": task.id,
                "task_note": task.note,
                "status": status,
                "steps": n_steps,
                "tool_calls": n_tool_calls,
                "elapsed_sec": round(elapsed, 2),
                "final_answer": answer,
            })

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {len(results)} results to {OUT_PATH}")

    completion_rate = sum(r["status"] == "completed" for r in results) / len(results)
    print(f"Overall completion rate: {completion_rate:.0%}")


if __name__ == "__main__":
    main()
