"""Thin wrapper around the Anthropic API.

TinyGPT (Phase 1) is too small and undertrained to reliably follow
instructions or call tools -- that's expected, it was never the point.
From here on the agent's "brain" is a real hosted model; what you're
building yourself is the *loop* and the *patterns* around it, which is
where the actual agentic-AI engineering lives.

Requires the ANTHROPIC_API_KEY environment variable to be set.
"""

from __future__ import annotations

import os

import anthropic

DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5")


def get_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Get a key from console.anthropic.com "
            "and run `export ANTHROPIC_API_KEY=sk-...` before using the agent."
        )
    return anthropic.Anthropic(api_key=api_key)
