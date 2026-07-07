"""Tools the agent can call.

Each tool is a plain Python function plus a JSON-schema description that
gets handed to Claude's native tool-use API. This is the real mechanism
production agent frameworks (LangChain, LlamaIndex, etc.) build on top of
-- there's no magic underneath "function calling," just the model being
trained to emit structured tool_use blocks instead of free text when it
decides a tool would help.
"""

from __future__ import annotations

import ast
import operator
import pathlib

# Only these operators are allowed in `calculator`. Never pass user/model
# text to Python's real eval() -- arbitrary eval is arbitrary code
# execution. Restricting to an AST whitelist is what keeps this safe even
# though the *input* originates from a model's output.
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"disallowed expression: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '(12 + 8) * 3'."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_safe_eval(tree.body))
    except Exception as e:
        return f"error: could not evaluate '{expression}': {e}"


def read_file(path: str) -> str:
    """Read a text file from disk (relative to the current working directory)."""
    p = pathlib.Path(path)
    try:
        text = p.read_text()
    except OSError as e:
        return f"error: could not read '{path}': {e}"
    # Truncate defensively -- a real agent loop feeds this straight back
    # into the model's context window, so an unbounded file read can blow
    # the budget on one tool call.
    max_chars = 4000
    if len(text) > max_chars:
        return text[:max_chars] + f"\n...[truncated, {len(text) - max_chars} more chars]"
    return text


def web_search(query: str) -> str:
    """Stub web-search tool.

    Wiring in a real search API (Brave Search, Tavily, SerpAPI, ...) is a
    ~10 line change: call the API here and return the top results as text.
    Left as a stub so the scaffold has zero required external
    dependencies beyond the Anthropic API itself.
    """
    return (
        f"[web_search is a stub] Would have searched for: {query!r}. "
        "Wire in a real search API in agent/tools.py to make this live."
    )


# JSON schemas describing each tool to the model. Names must match the
# function names above -- agent/loop.py dispatches on this mapping.
TOOL_SPECS = [
    {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression and return the numeric result.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. '(12 + 8) * 3'"}},
            "required": ["expression"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the contents of a text file from the local filesystem.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to the file, relative to cwd."}},
            "required": ["path"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web for a query. (Stub in this scaffold -- returns a placeholder.)",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]

TOOL_FUNCTIONS = {
    "calculator": calculator,
    "read_file": read_file,
    "web_search": web_search,
}
