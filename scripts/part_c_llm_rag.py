"""
PART C - LLM + RAG through MCP (one retrieval round).

    python scripts/part_c_llm_rag.py                 # all questions
    python scripts/part_c_llm_rag.py --ids C1 C6     # selected questions
    python scripts/part_c_llm_rag.py --question "Do you sell cheesecake?"

Needs Ollama running with the model pulled (see README). For each question it
prints the sequence the assignment asks about:

  user question -> LLM tool decision -> MCP tool invocation -> retrieved context -> LLM answer

and checks whether the assistant says the information is unavailable when the
documents do not contain it (C6, C7).
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, Report, warn_if_chunked_missing

from agent.llm import LLMError, OllamaLLM
from agent.llm_rag import answer_with_rag
from agent.mcp_tools import MCPToolbox
from agent.prompts import UNAVAILABLE_PHRASE
from eval_data import LLM_RAG_QUESTIONS, MISSING_INFO_QUESTIONS
from agent.react_agent import _SOURCE_RE
from server.config import CONFIG


def clip(text, n=240):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--question")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "local"))
    args = ap.parse_args()

    everything = LLM_RAG_QUESTIONS + MISSING_INFO_QUESTIONS
    if args.question:
        items = [{"id": "custom", "topic": "custom", "question": args.question}]
    elif args.ids:
        items = [q for q in everything if q["id"] in args.ids]
    else:
        items = everything

    r = Report("=" * 78 + "\nPART C - LLM + RAG via MCP\n" + "=" * 78)
    llm = OllamaLLM(model=args.model)
    r.say(f"LLM: {llm.model} (Ollama)   embedding backend: {CONFIG['embedding_backend']}")
    warn_if_chunked_missing(r)
    records = []
    try:
        async with MCPToolbox() as toolbox:
            r.say(f"MCP tools discovered via tools/list: {[t.name for t in toolbox.tools]}")
            for q in items:
                res = await answer_with_rag(q["question"], llm, toolbox)
                sources = sorted(set(_SOURCE_RE.findall(res.action.observation)))
                says_unavailable = UNAVAILABLE_PHRASE.lower() in res.answer.lower()
                r.say("\n" + "-" * 78)
                r.say(f"{q['id']} [{q['topic']}]  QUESTION: {q['question']}")
                decision = ("none - the application FORCED a search (LLM skipped or botched the tool call)"
                            if res.retrieval_forced else
                            f"{res.action.tool}({json.dumps(res.action.arguments, ensure_ascii=False)})")
                r.say(f"  1. LLM tool decision : {decision}")
                r.say(f"  2. MCP tool call     : status={res.action.status}")
                r.say(f"  3. Retrieved context : sources={sources}  | {clip(res.action.observation, 200)}")
                r.say(f"  4. LLM answer        : {res.answer}")
                r.say(f"  Citation check       : {'ok' if not res.citation_problems else res.citation_problems}")
                r.say(f"  Says 'unavailable'   : {says_unavailable}   <- judge this yourself for C6/C7")
                records.append({"id": q["id"], "question": q["question"], "tool": res.action.tool,
                                "arguments": res.action.arguments, "forced": res.retrieval_forced,
                                "sources": sources, "answer": res.answer,
                                "citation_problems": res.citation_problems,
                                "says_unavailable": says_unavailable})
    except LLMError as exc:
        r.say(f"\nERROR: {exc}")
        sys.exit(1)

    out = Path(args.out)
    r.save(out / "part_c_llm_rag.txt")
    (out / "part_c_llm_rag.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    r.say(f"\nSaved to {out}")


if __name__ == "__main__":
    asyncio.run(main())
