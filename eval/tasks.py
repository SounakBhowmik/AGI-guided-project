"""A small, varied task set for Phase 4 evaluation.

Deliberately mixes:
  - pure reasoning (no tool needed -- tests whether the agent over-calls tools)
  - single-tool tasks (calculator or read_file alone)
  - multi-step tasks that chain read_file -> calculator, the kind of task
    that most clearly separates "has a tool loop" from "has a good agent"
  - a couple of trick/ambiguous tasks where Reflection or a critic tends
    to catch something the first pass misses

Edit freely -- swap in tasks relevant to your own domain once you're
comfortable with the harness.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Task:
    id: str
    prompt: str
    note: str = ""  # what this task is meant to probe


TASKS: list[Task] = [
    Task("arith-1", "What is (438 * 12) - 501?", "pure calculator use"),
    Task("arith-2", "Is 91 a prime number? Show your reasoning.", "reasoning that LOOKS like it needs a tool but doesn't -- checks for unnecessary tool calls"),
    Task("file-1", "Read eval/sample_data.txt and report the highest reading.", "single read_file call, no calculator needed"),
    Task(
        "file-calc-1",
        "Read eval/sample_data.txt, compute the average of the four readings, "
        "then tell me how many degrees above 800 the average is.",
        "chains read_file -> calculator -> calculator; tests multi-step planning",
    ),
    Task(
        "ambiguous-1",
        "A model scored 0.91 on one benchmark and 0.89 on another. Is it 'good'?",
        "genuinely ambiguous -- good target for Reflection/critic to flag the missing context",
    ),
    Task(
        "trick-1",
        "What is the sum of all even numbers between 1 and 10, inclusive?",
        "off-by-one trap (is 10 inclusive as even? yes) -- checks calculation care",
    ),
    Task(
        "search-1",
        "What's the latest stable version of PyTorch? Use web search if you need to.",
        "exercises the web_search stub -- expect an honest 'I don't have live search' style answer",
    ),
    Task(
        "multi-file",
        "Read eval/sample_data.txt. If the average reading is above 800, say 'RUN HOT', "
        "otherwise say 'NORMAL', and show the average you computed.",
        "conditional logic gated on a computed value -- tests whether the agent verifies before concluding",
    ),
]
