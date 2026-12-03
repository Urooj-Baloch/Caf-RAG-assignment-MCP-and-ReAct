"""Human-readable and JSON traces of an agent run (for the report and the video)."""

import json
from dataclasses import asdict

from agent.react_agent import AgentResult, StepRecord


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def format_step(step: StepRecord, obs_chars: int = 400) -> str:
    lines = [f"--- Iteration {step.index} [{step.kind}] ---"]
    lines.append(f"THOUGHT/DECISION : {_clip(step.thought, 500) if step.thought else '(model emitted no reasoning text)'}")
    if step.kind == "tool_calls":
        for a in step.actions:
            lines.append(f"ACTION           : {a.tool}({json.dumps(a.arguments, ensure_ascii=False, default=str)})  -> status={a.status}")
            lines.append(f"OBSERVATION      : {_clip(a.observation, obs_chars)}")
    else:
        if step.final_text:
            lines.append(f"LLM REPLY        : {_clip(step.final_text, obs_chars)}")
        if step.note:
            lines.append(f"APPLICATION NOTE : {step.note}")
    return "\n".join(lines)


def format_result(result: AgentResult, obs_chars: int = 400) -> str:
    out = [f"QUESTION: {result.question}", ""]
    for i, step in enumerate(result.steps):
        out.append(format_step(step, obs_chars))
        nxt = result.steps[i + 1] if i + 1 < len(result.steps) else None
        if step.kind == "tool_calls":
            if nxt is None:
                out.append("NEXT             : (loop ended: MAX_STEPS reached)")
            elif nxt.kind == "tool_calls":
                out.append("NEXT             : LLM requests another tool call (information still missing)")
            elif nxt.kind == "rejected_final":
                out.append("NEXT             : LLM tried to answer; the application rejected it (see note) and the loop continues")
            elif nxt.kind == "final_answer":
                out.append("NEXT             : LLM stops and answers (evidence judged sufficient)")
        out.append("")
    out.append(f"STOP REASON: {result.stop_reason}   steps used: {len(result.steps)}   "
               f"successful tool calls: {result.tool_calls_executed}")
    out.append(f"SOURCES RETRIEVED: {', '.join(result.sources_retrieved) or 'none'}")
    out.append(f"ANSWER FORMAT OK (CONFIRMED/NOT CONFIRMED): {result.format_ok}")
    out.append("CITATION CHECK: " + ("all cited files were retrieved" if not result.citation_problems
                                     else "; ".join(result.citation_problems)))
    out.append("")
    out.append("FINAL ANSWER:")
    out.append(result.answer)
    return "\n".join(out)


def result_to_dict(result: AgentResult) -> dict:
    d = asdict(result)
    d.pop("messages", None)   # full history is large; keep the structured steps
    return d
