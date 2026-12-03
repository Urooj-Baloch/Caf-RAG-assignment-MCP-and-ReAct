"""
Test doubles (NEW). Used by the unit tests and by the *offline* demo scripts.

ScriptedLLM replays a fixed list of decisions. It lets us verify the agent's
loop logic (history, MAX_STEPS, error handling, stopping) without a model.
It is NOT evidence that a real LLM chooses good tools — that must be shown
with the real Ollama model (scripts/part_d_react_challenge.py).
"""

from typing import Any, Callable

from agent.llm import LLMDecision, LLMError, ToolCallRequest
from agent.mcp_tools import ToolResult, ToolSpec


def call(name: str, arguments: Any, thought: str = "") -> LLMDecision:
    """Shortcut: a decision that requests one tool call."""
    return LLMDecision(content=thought, tool_calls=[ToolCallRequest(name, arguments)])


def final(text: str) -> LLMDecision:
    """Shortcut: a decision that is a final answer."""
    return LLMDecision(content=text)


class ScriptedLLM:
    def __init__(self, decisions: list[LLMDecision]) -> None:
        self._decisions = list(decisions)
        self.seen_messages: list[list[dict]] = []   # snapshot of the history at each call

    async def decide(self, messages, tools):
        self.seen_messages.append([dict(m) for m in messages])
        if not self._decisions:
            raise LLMError("scripted LLM ran out of decisions")
        return self._decisions.pop(0)


class FakeToolbox:
    """Same surface as MCPToolbox (tools + call) but with in-memory handlers."""

    def __init__(self, handlers: dict[str, Callable[[dict], str]]) -> None:
        schema_search = {"type": "object",
                         "properties": {"query": {"type": "string"},
                                        "top_k": {"type": "integer"},
                                        "topic": {"type": "string"}},
                         "required": ["query"]}
        schema_doc = {"type": "object", "properties": {"name": {"type": "string"}},
                      "required": ["name"]}
        self.tools = [ToolSpec("search", "search docs", schema_search),
                      ToolSpec("get_document", "get a doc", schema_doc),
                      ToolSpec("list_documents", "list docs",
                               {"type": "object", "properties": {}})]
        self.handlers = handlers
        self.calls: list[tuple[str, dict]] = []

    async def call(self, name: str, arguments: dict) -> ToolResult:
        self.calls.append((name, arguments))
        return ToolResult(ok=True, text=self.handlers[name](arguments))
