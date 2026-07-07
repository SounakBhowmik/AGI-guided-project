"""The agent loop itself -- Phase 2 of the guided project.

This is the ReAct pattern (Reason + Act, Yao et al. 2022) written out by
hand: repeatedly ask the model for its next step, let it either respond
with tool_use requests or a final answer, execute any tool calls, feed the
results back in, and repeat. Every "agent framework" you'll hear about at
the summit is this loop with different scaffolding -- naming, retries,
parallel tool calls, memory -- wrapped around it.

No LangChain, no LlamaIndex: just the Anthropic SDK's tool-use API and a
plain while loop, so the mechanism stays visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.llm_client import DEFAULT_MODEL, get_client
from agent.tools import TOOL_FUNCTIONS, TOOL_SPECS

MAX_STEPS = 8  # hard cap so a confused model can't loop forever and burn budget


@dataclass
class StepLog:
    """One iteration of the loop, kept for Phase 4's evaluation/build-log."""
    step: int
    stop_reason: str
    tool_calls: list[str] = field(default_factory=list)
    text: str = ""


@dataclass
class AgentResult:
    final_answer: str
    steps: list[StepLog]
    completed: bool  # False if we hit MAX_STEPS without a final answer


def run_agent(task: str, system_prompt: str | None = None, max_steps: int = MAX_STEPS) -> AgentResult:
    """Run the Thought -> Action -> Observation loop until the model stops
    requesting tools, or we hit max_steps."""
    client = get_client()
    system_prompt = system_prompt or (
        "You are a careful task-solving agent. You have tools available. "
        "Use them when they help; when you have the final answer, respond "
        "with plain text and no further tool calls."
    )

    messages: list[dict] = [{"role": "user", "content": task}]
    steps: list[StepLog] = []

    for step_num in range(1, max_steps + 1):
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=1024,
            system=system_prompt,
            tools=TOOL_SPECS,
            messages=messages,
        )

        tool_uses = [block for block in response.content if block.type == "tool_use"]
        text_blocks = [block.text for block in response.content if block.type == "text"]
        log = StepLog(step=step_num, stop_reason=response.stop_reason, text="\n".join(text_blocks))

        # stop_reason == "tool_use" means the model wants to act, not answer yet.
        if response.stop_reason != "tool_use":
            steps.append(log)
            return AgentResult(final_answer=log.text, steps=steps, completed=True)

        # Append the assistant's turn (including its tool_use requests) so the
        # conversation stays coherent, then run each requested tool and feed
        # the observation back as a user turn -- this is the "Observation"
        # half of Thought/Action/Observation.
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for call in tool_uses:
            log.tool_calls.append(f"{call.name}({call.input})")
            fn = TOOL_FUNCTIONS.get(call.name)
            result = fn(**call.input) if fn else f"error: unknown tool '{call.name}'"
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": str(result),
            })
        messages.append({"role": "user", "content": tool_results})
        steps.append(log)

    return AgentResult(
        final_answer="[agent did not finish within max_steps]",
        steps=steps,
        completed=False,
    )
