"""
End-to-end test of the REAL MCP server over stdio, with the offline test
embedder (RAG_EMBEDDING_BACKEND=offline-test) so no model download is needed.

What this proves: MCP handshake, tools/list, tools/call, input validation,
metadata filtering, and the ReAct agent driving the real server.
What it does NOT prove: retrieval quality of the real E5 model.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent.mcp_tools import MCPToolbox
from agent.react_agent import ReActAgent
from agent.testing import ScriptedLLM, call, final

SRC = Path(__file__).resolve().parent.parent / "src"


@pytest.fixture(scope="module")
def server_env(tmp_path_factory):
    chroma = tmp_path_factory.mktemp("chroma")
    env = dict(os.environ, RAG_EMBEDDING_BACKEND="offline-test",
               RAG_CHROMA_PATH=str(chroma), PYTHONPATH=str(SRC))
    subprocess.run([sys.executable, "-m", "server.indexer"], env=env, check=True,
                   capture_output=True)
    return env


async def test_tools_are_discovered(server_env):
    async with MCPToolbox(env=server_env) as tb:
        names = {t.name for t in tb.tools}
        assert {"search", "list_documents", "get_document"} <= names
        search = next(t for t in tb.tools if t.name == "search")
        assert "query" in search.input_schema["required"]
        assert "topic" in search.input_schema["properties"]       # Part A metadata filter


async def test_search_returns_source_section_and_distance(server_env):
    async with MCPToolbox(env=server_env) as tb:
        r = await tb.call("search", {"query": "dogs terrace", "top_k": 2})
        assert r.ok and "source: faq.txt, section: Animals" in r.text and "distance:" in r.text
        assert "Dogs are welcome" in r.text


async def test_topic_filter_restricts_results(server_env):
    async with MCPToolbox(env=server_env) as tb:
        r = await tb.call("search", {"query": "coffee", "top_k": 5, "topic": "staff"})
        sources = {line.split("source: ")[1].split(",")[0].split(" ")[0]
                   for line in r.text.splitlines() if line.startswith("[")}
        assert sources == {"staff_handbook.txt"}


async def test_tool_side_validation(server_env):
    async with MCPToolbox(env=server_env) as tb:
        assert "must not be empty" in (await tb.call("search", {"query": "  "})).text
        assert "unknown topic" in (await tb.call("search", {"query": "x", "topic": "pizza"})).text


async def test_get_document_and_list_documents(server_env):
    async with MCPToolbox(env=server_env) as tb:
        docs = (await tb.call("list_documents", {})).text.splitlines()
        assert len(docs) == 7 and "faq.txt" in docs
        assert "Dogs are welcome" in (await tb.call("get_document", {"name": "faq.txt"})).text
        assert "There is no document named nope.txt" in (await tb.call("get_document", {"name": "nope.txt"})).text


async def test_react_agent_drives_the_real_server(server_env):
    answer = ("CONFIRMED:\n- Dogs are welcome on the terrace [source: faq.txt]\n"
              "NOT CONFIRMED:\n- Cats are not mentioned")
    llm = ScriptedLLM([
        call("search", {"query": "terrace animals", "topic": "faq"}),
        call("search", {"query": "nuts peanuts", "topic": "allergy"}),
        final(answer)])
    async with MCPToolbox(env=server_env) as tb:
        result = await ReActAgent(llm, tb, max_steps=5).run("q")
    assert result.stop_reason == "final_answer" and result.tool_calls_executed == 2
    assert {"faq.txt", "allergens.txt"} <= set(result.sources_retrieved)
    assert result.citation_problems == []
