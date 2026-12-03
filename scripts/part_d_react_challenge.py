"""
PART D - Iterative ReAct agent on the challenge request (real Ollama LLM + real MCP server).

    python scripts/part_d_react_challenge.py                  # the assignment's challenge question
    python scripts/part_d_react_challenge.py --scenario single   # one call is enough -> agent stops
    python scripts/part_d_react_challenge.py --scenario maxsteps # MAX_STEPS=2 -> safe stop message
    python scripts/part_d_react_challenge.py --scenario all
    python scripts/part_d_react_challenge.py --question "..." --max-steps 8

Each iteration prints: the LLM's reasoning/decision, the tool + arguments it chose,
the observation returned by the MCP tool, and what the agent did next.
The trace is saved to results/local/ for the report.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, Report, warn_if_chunked_missing

from agent.llm import OllamaLLM
from agent.mcp_tools import MCPToolbox
from agent.react_agent import ReActAgent
from agent.trace import format_result, format_step, result_to_dict
from eval_data import CHALLENGE_QUESTION, SINGLE_CALL_QUESTION
from server.config import CONFIG


async def run_one(name: str, question: str, max_steps: int, model: str | None, out: Path) -> None:
    r = Report("=" * 78 + f"\nPART D - ReAct agent - scenario '{name}' (MAX_STEPS={max_steps})\n" + "=" * 78)
    llm = OllamaLLM(model=model)
    r.say(f"LLM: {llm.model}   embedding backend: {CONFIG['embedding_backend']}")
    warn_if_chunked_missing(r)
    r.say(f"QUESTION: {question}\n")
    async with MCPToolbox() as toolbox:
        r.say(f"Step 0 - agent inspects MCP tools: {[t.name for t in toolbox.tools]}\n")
        agent = ReActAgent(llm, toolbox, max_steps=max_steps,
                           on_step=lambda s: print(format_step(s) + "\n", flush=True))
        result = await agent.run(question)
    # print()/save the full formatted trace once more as the evidence file
    text = format_result(result, obs_chars=600)
    r.lines.append(text)
    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    print("STOP REASON:" + text.split("STOP REASON:")[1])
    r.save(out / f"part_d_{name}.txt")
    (out / f"part_d_{name}.json").write_text(
        json.dumps(result_to_dict(result), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["challenge", "single", "maxsteps", "all"], default="challenge")
    ap.add_argument("--question")
    ap.add_argument("--max-steps", type=int, default=CONFIG["max_steps"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "local"))
    args = ap.parse_args()
    out = Path(args.out)

    if args.question:
        await run_one("custom", args.question, args.max_steps, args.model, out)
        return
    plan = {"challenge": [("challenge", CHALLENGE_QUESTION, args.max_steps)],
            "single": [("single", SINGLE_CALL_QUESTION, args.max_steps)],
            "maxsteps": [("maxsteps", CHALLENGE_QUESTION, 2)]}
    plan["all"] = plan["challenge"] + plan["single"] + plan["maxsteps"]
    for name, q, steps in plan[args.scenario]:
        await run_one(name, q, steps, args.model, out)


if __name__ == "__main__":
    asyncio.run(main())
