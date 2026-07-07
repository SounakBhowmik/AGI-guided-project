"""Run the agent from the command line.

Examples:
    python -m agent.cli "What is furnace_temps.txt's average value, doubled?"
    python -m agent.cli --pattern reflection "Summarize the plot of Hamlet in one sentence."
    python -m agent.cli --pattern multi_agent "Is 91 a prime number?"

--pattern selects which Phase 3 wrapper runs the task (see agent/patterns.py).
Defaults to 'tool_use', i.e. the plain Phase 2 loop with no extra pattern.
"""

from __future__ import annotations

import argparse

from agent.patterns import PATTERNS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", help="the task to give the agent")
    parser.add_argument("--pattern", choices=sorted(PATTERNS), default="tool_use")
    args = parser.parse_args()

    run = PATTERNS[args.pattern]
    result = run(args.task)

    print(f"\n=== pattern: {args.pattern} | completed: {result.completed} | steps: {len(result.steps)} ===\n")
    for step in result.steps:
        print(f"--- step {step.step} ({step.stop_reason}) ---")
        if step.tool_calls:
            print("tool calls:", ", ".join(step.tool_calls))
        if step.text:
            print(step.text)
        print()

    print("=== final answer ===")
    print(result.final_answer)


if __name__ == "__main__":
    main()
