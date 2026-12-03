"""
PART D - offline loop demonstration: SCRIPTED LLM + REAL MCP server.

    RAG_EMBEDDING_BACKEND=offline-test python scripts/part_d_offline_demo.py

Purpose: prove the agent LOOP works against the real MCP server (history, tool
execution by the application, error handling, duplicate suppression, MAX_STEPS,
stopping) on a machine without Ollama or the E5 model.

LIMITS OF THIS EVIDENCE: the "LLM" here replays decisions written by us, and the
retrieval uses the keyword-hash test embedder. It does NOT show that a real LLM
chooses good tools. Use scripts/part_d_react_challenge.py for that.
"""

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, Report

from agent.mcp_tools import MCPToolbox
from agent.react_agent import ReActAgent
from agent.testing import ScriptedLLM, call, final
from agent.trace import format_result
from eval_data import CHALLENGE_QUESTION, SINGLE_CALL_QUESTION

BANNER = ("!! OFFLINE DEMO: scripted LLM decisions + keyword-hash test embedder. This verifies the agent loop "
          "and MCP plumbing only; it is NOT evidence of real LLM behaviour or real retrieval quality. !!")

ANSWER = """CONFIRMED:
- Dogs are welcome on the small terrace (not inside); assistance animals are welcome anywhere. [source: faq.txt]
- Food: plates, sandwiches and pastries are on the menu. [source: menu_food.txt]
- Allergy notes: tell the register before ordering; the kitchen cannot rule out traces. [source: allergens.txt]
NOT CONFIRMED:
- Whether cats are allowed. The documents mention dogs and assistance animals only.
- Whether the terrace has seating for guests."""


def prepare_env() -> dict:
    chroma = tempfile.mkdtemp(prefix="chroma_offline_")
    env = dict(os.environ, RAG_EMBEDDING_BACKEND="offline-test", RAG_CHROMA_PATH=chroma,
               PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, "-m", "server.indexer"], env=env, check=True, capture_output=True)
    return env


async def scenario(r: Report, title: str, question: str, decisions, env, max_steps: int) -> None:
    r.say("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
    async with MCPToolbox(env=env) as tb:
        agent = ReActAgent(ScriptedLLM(decisions), tb, max_steps=max_steps)
        result = await agent.run(question)
    r.say(format_result(result, obs_chars=220))


async def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "sandbox_offline"
    r = Report(BANNER)
    env = prepare_env()

    await scenario(r, "SCENARIO 1 - challenge question, three dependent/complementary tool calls, then stop",
                   CHALLENGE_QUESTION, [
        call("search", {"query": "outdoor terrace pets animals", "topic": "faq"},
             "Thought: first find out whether there is outdoor seating and what the pet rules are."),
        call("search", {"query": "food options menu sandwiches pastries"},
             "Thought: the animal rules are known; next I need the food options."),
        call("search", {"query": "allergy nuts dairy gluten", "topic": "allergy"},
             "Thought: finally the allergy considerations."),
        final(ANSWER)], env, max_steps=6)

    await scenario(r, "SCENARIO 2 - robustness: invalid tool, malformed JSON, missing argument, duplicate call, then recovery",
                   CHALLENGE_QUESTION, [
        call("searh", {"query": "terrace"}, "Thought: look for the terrace."),          # typo in tool name
        call("search", "{query: terrace", "Thought: retry."),                          # malformed JSON string
        call("search", {"top_k": 3}, "Thought: retry again."),                         # missing required argument
        call("search", {"query": "terrace animals", "top_k": "2"}, "Thought: valid call ('2' is coerced to 2)."),
        call("search", {"query": "Terrace animals", "top_k": 2}, "Thought: (duplicate of the previous call)."),
        call("search", {"query": "allergy", "topic": "allergy"}, "Thought: now allergies."),
        call("search", {"query": "food menu", "topic": "menu"}, "Thought: and the food options."),
        final(ANSWER)], env, max_steps=9)

    await scenario(r, "SCENARIO 3 - MAX_STEPS=2: the loop must stop with a safe message, not guess",
                   CHALLENGE_QUESTION, [
        call("search", {"query": "terrace"}), call("search", {"query": "menu"}),
        call("search", {"query": "allergens"}), final(ANSWER)], env, max_steps=2)

    await scenario(r, "SCENARIO 4 - single question: one tool call is enough, the agent stops and answers",
                   SINGLE_CALL_QUESTION, [
        call("search", {"query": "Friday closing time opening hours", "topic": "hours"},
             "Thought: opening hours are in the hours document."),
        final("CONFIRMED:\n- Friday: open 8:00 to 22:00 (last order 15 minutes before closing). [source: hours_access.txt]\n"
              "NOT CONFIRMED:\n- nothing; all parts were found in the documents")], env, max_steps=6)

    r.save(out / "part_d_offline_demo.txt")
    r.say(f"\nSaved to {out}")


if __name__ == "__main__":
    asyncio.run(main())
