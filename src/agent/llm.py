"""
LLM access (Parts C and D).

The agent only depends on the tiny interface below:

    await llm.decide(messages, tools) -> LLMDecision

so the real Ollama model can be swapped for a scripted fake in unit tests.
The starter project uses Ollama (local, no API key), so that is what we use.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from server.config import CONFIG


class LLMError(RuntimeError):
    """The LLM could not be reached or refused the request."""


@dataclass
class ToolCallRequest:
    """A tool call the LLM *asked for*. Nothing has been executed yet."""
    name: str
    arguments: Any  # usually a dict, but a small model may return a string


@dataclass
class LLMDecision:
    content: str = ""                 # free text (final answer, or a "Thought:")
    thinking: str = ""                # separate reasoning channel, if the model has one
    tool_calls: list[ToolCallRequest] = field(default_factory=list)


class LLM(Protocol):
    async def decide(self, messages: list[dict], tools: list[dict] | None) -> LLMDecision: ...


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class OllamaLLM:
    """Chat with a local Ollama model, with native tool calling."""

    def __init__(self, model: str | None = None, host: str | None = None,
                 think: bool | None = None, temperature: float = 0.0) -> None:
        import ollama  # imported here so unit tests do not need a server

        self._ollama = ollama
        self.model = model or CONFIG["ollama_model"]
        self.think = CONFIG["ollama_think"] if think is None else think
        self.temperature = temperature
        # host=None -> the library falls back to OLLAMA_HOST or localhost:11434
        self._client = ollama.AsyncClient(host=host)

    async def decide(self, messages: list[dict], tools: list[dict] | None) -> LLMDecision:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": {"temperature": self.temperature},
        }
        if tools:
            kwargs["tools"] = tools
        if self.think:
            kwargs["think"] = True

        try:
            try:
                response = await self._client.chat(**kwargs)
            except self._ollama.ResponseError as exc:
                # Models without a thinking mode reject think=True: retry once without it.
                if "think" in kwargs and "think" in str(exc).lower():
                    kwargs.pop("think")
                    response = await self._client.chat(**kwargs)
                else:
                    raise
        except self._ollama.ResponseError as exc:
            hint = (f" Pull it first with: ollama pull {self.model}"
                    if getattr(exc, "status_code", None) == 404 else "")
            raise LLMError(f"Ollama error: {exc}.{hint}") from exc
        except Exception as exc:  # connection refused, timeouts, ...
            raise LLMError(
                f"Cannot reach Ollama ({type(exc).__name__}: {exc}). "
                "Is `ollama serve` running and OLLAMA_HOST correct?"
            ) from exc

        message = response.message
        content = message.content or ""
        thinking = getattr(message, "thinking", None) or ""
        # Some models inline <think>...</think> in the content: separate it.
        for block in _THINK_RE.findall(content):
            thinking += block.strip()
        content = _THINK_RE.sub("", content).strip()

        calls = [
            ToolCallRequest(name=c.function.name, arguments=c.function.arguments)
            for c in (message.tool_calls or [])
        ]
        return LLMDecision(content=content, thinking=thinking.strip(), tool_calls=calls)
