"""
OllamaLLM + the real `ollama` library against a fake Ollama server (wire-level).
Verifies request shape, response parsing, message formats, the think fallback
and error handling. It does not verify real model behaviour.
"""

import pytest

from agent.llm import LLMError, OllamaLLM
from agent.react_agent import ReActAgent
from agent.testing import FakeToolbox
from fake_ollama import FakeOllama


@pytest.fixture()
def fake():
    f = FakeOllama(calls=3).start()
    yield f
    f.stop()


async def test_tool_call_and_thinking_are_parsed(fake):
    llm = OllamaLLM(model="qwen3:1.7b", host=fake.url, think=True)
    tools = [{"type": "function", "function": {"name": "search", "description": "d",
              "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}]
    d = await llm.decide([{"role": "user", "content": "hi"}], tools)
    assert d.tool_calls[0].name == "search"
    assert d.tool_calls[0].arguments["topic"] == "faq"            # arguments arrive as a dict
    assert d.thinking == "reasoning text from the thinking channel"
    sent = fake.requests[0]
    assert sent["tools"] and sent["think"] is True and sent["options"]["temperature"] == 0.0


async def test_think_is_dropped_for_models_without_thinking_mode(fake):
    llm = OllamaLLM(model="nothink", host=fake.url, think=True)
    d = await llm.decide([{"role": "user", "content": "hi"}], None)
    assert d.content
    assert "think" in fake.requests[0] and "think" not in fake.requests[1]   # retried without it


async def test_inline_think_tags_are_separated(fake):
    d = await OllamaLLM(model="inline-think", host=fake.url, think=False).decide(
        [{"role": "user", "content": "hi"}], None)
    assert d.thinking == "hidden reasoning" and d.content == "Visible answer"


async def test_unknown_model_gives_actionable_error(fake):
    with pytest.raises(LLMError, match="ollama pull missing-model"):
        await OllamaLLM(model="missing-model", host=fake.url, think=False).decide(
            [{"role": "user", "content": "hi"}], None)


async def test_unreachable_server_gives_actionable_error():
    with pytest.raises(LLMError, match="ollama serve"):
        await OllamaLLM(model="x", host="http://127.0.0.1:9", think=False).decide(
            [{"role": "user", "content": "hi"}], None)


async def test_full_react_loop_over_the_real_ollama_client(fake):
    """The library must accept our assistant(tool_calls) and tool messages across iterations."""
    tb = FakeToolbox({"search": lambda a: "[1] source: faq.txt (distance: 0.1)\nDogs are welcome on the terrace.",
                      "get_document": lambda a: "", "list_documents": lambda a: ""})
    result = await ReActAgent(OllamaLLM(model="qwen3:1.7b", host=fake.url), tb, max_steps=6).run("q?")
    assert result.stop_reason == "final_answer"
    assert [s.kind for s in result.steps] == ["tool_calls"] * 3 + ["final_answer"]
    assert result.steps[0].thought                                  # reasoning text was captured
    last = fake.requests[-1]["messages"]
    assert [m["role"] for m in last].count("tool") == 3             # history grew across iterations
    assert last[-1]["role"] == "tool" and last[-1]["tool_name"] == "search"
