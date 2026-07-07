"""Phase 3: Andrew Ng's four agentic design patterns, implemented as
distinct, nameable functions on top of the base loop in agent/loop.py.

The point of keeping them separate (rather than one blurred "smart agent")
is that you can turn each one on or off independently and see exactly
which failure mode it fixes -- that before/after comparison is the
Phase 3 deliverable.

Patterns:
  1. Tool Use       -- already the base loop (agent/loop.py). Included here
                        only as a no-op wrapper so all four patterns have a
                        matching call signature.
  2. Planning       -- decompose the task into steps before acting.
  3. Reflection     -- critique the draft answer, revise if needed.
  4. Multi-agent    -- a second "critic" model instance debates the first.
"""

from __future__ import annotations

from agent.llm_client import DEFAULT_MODEL, get_client
from agent.loop import AgentResult, StepLog, run_agent


def with_tool_use(task: str) -> AgentResult:
    """Pattern 1: Tool Use. This *is* the base loop -- included for symmetry
    so eval/run_eval.py can toggle all four patterns through one interface."""
    return run_agent(task)


def with_planning(task: str) -> AgentResult:
    """Pattern 2: Planning. Ask the model to decompose the task into an
    explicit numbered plan first, then run the base loop with that plan
    injected into the system prompt. This tends to help most on tasks with
    several dependent sub-goals, where jumping straight to tool calls
    causes the agent to lose track of what it still needs to do."""
    client = get_client()
    plan_response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": (
                f"Break the following task into a short numbered plan (3-6 steps). "
                f"Only output the plan, no commentary.\n\nTask: {task}"
            ),
        }],
    )
    plan = "\n".join(b.text for b in plan_response.content if b.type == "text")

    system_prompt = (
        "You are a careful task-solving agent. You have tools available. "
        "Follow this plan, adapting if a step turns out to be wrong:\n"
        f"{plan}\n"
        "When you have the final answer, respond with plain text and no further tool calls."
    )
    result = run_agent(task, system_prompt=system_prompt)
    # Surface the plan in the first step's log so it shows up in eval output.
    if result.steps:
        result.steps[0].text = f"[PLAN]\n{plan}\n\n[RESPONSE]\n{result.steps[0].text}"
    return result


def with_reflection(task: str) -> AgentResult:
    """Pattern 3: Reflection. Run the base loop to get a draft answer, then
    make a second call asking the model to critique its own draft against
    the original task and revise if it finds a problem. Cheap (one extra
    call) and, per Ng's talks, often underused relative to how much it
    catches -- e.g. an answer that technically ran but didn't fully address
    the task."""
    draft = run_agent(task)

    client = get_client()
    critique_response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Original task: {task}\n\n"
                f"Draft answer: {draft.final_answer}\n\n"
                "Critique this draft against the original task. If it's correct and "
                "complete, respond with exactly 'OK'. Otherwise, respond with a "
                "corrected final answer only."
            ),
        }],
    )
    critique_text = "\n".join(b.text for b in critique_response.content if b.type == "text").strip()

    revised = draft.final_answer if critique_text == "OK" else critique_text
    draft.steps.append(StepLog(step=len(draft.steps) + 1, stop_reason="reflection", text=f"[CRITIQUE]\n{critique_text}"))
    return AgentResult(final_answer=revised, steps=draft.steps, completed=draft.completed)


def with_multi_agent(task: str) -> AgentResult:
    """Pattern 4: Multi-agent collaboration. Run the base loop to get a
    draft (the "solver"), then have a second, independent model call act
    as a skeptical "critic" whose only job is to find problems -- not to
    solve the task itself. This is the cheapest possible version of
    multi-agent debate: two roles, one round, no shared memory beyond the
    draft and critique."""
    draft = run_agent(task)

    client = get_client()
    critic_response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=512,
        system=(
            "You are a skeptical critic agent. You do not solve tasks yourself. "
            "Your only job is to find concrete flaws in another agent's answer."
        ),
        messages=[{
            "role": "user",
            "content": f"Task: {task}\n\nAnother agent's answer: {draft.final_answer}\n\nList concrete flaws, or say 'no flaws found'.",
        }],
    )
    critic_text = "\n".join(b.text for b in critic_response.content if b.type == "text").strip()

    if "no flaws found" in critic_text.lower():
        final = draft.final_answer
    else:
        solver_response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": (
                    f"Task: {task}\n\nYour previous answer: {draft.final_answer}\n\n"
                    f"A critic raised these flaws:\n{critic_text}\n\n"
                    "Provide a corrected final answer only."
                ),
            }],
        )
        final = "\n".join(b.text for b in solver_response.content if b.type == "text")

    draft.steps.append(StepLog(step=len(draft.steps) + 1, stop_reason="critic", text=f"[CRITIC]\n{critic_text}"))
    return AgentResult(final_answer=final, steps=draft.steps, completed=draft.completed)


PATTERNS = {
    "tool_use": with_tool_use,
    "planning": with_planning,
    "reflection": with_reflection,
    "multi_agent": with_multi_agent,
}
