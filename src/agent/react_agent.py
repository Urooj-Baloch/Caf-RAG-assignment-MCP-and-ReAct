"""
The ReAct agent loop (Part D) — written by hand, no agent framework.

    Thought  : the LLM looks at the history and says what is still missing
    Action   : the LLM requests a tool call (name + arguments) or gives a final answer
    Observation: the APPLICATION validates and executes the tool through MCP and
                 appends the result to the history; then the loop repeats.

Where each piece lives in this file:
    Reasoning/decision -> `await self.llm.decide(messages, tools)`
    Action             -> `await self.executor.execute(...)`   (run by Python, not the LLM)
    Observation        -> the {"role": "tool"} message appended to `messages`

Safeguards implemented here (not just in the prompt):
    * MAX_STEPS limit, then a safe stop message instead of a guess
    * invalid tool names / malformed or invalid arguments / tool errors become
      observations the LLM can recover from
    * identical repeated calls are not re-executed
    * a final answer is refused until at least one evidence tool succeeded
    * the final answer must have CONFIRMED / NOT CONFIRMED sections (one retry)
    * every [source: x.txt] citation is checked against what was really retrieved
      (one retry if it cites a file that never appeared in any tool result)
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.executor import (ActionRecord, DUPLICATE, OK, SKIPPED, ToolExecutor)
from agent.llm import LLM, LLMDecision, LLMError
from agent.mcp_tools import to_ollama_tools
from agent.prompts import (NUDGE_CITATION, NUDGE_EMPTY, NUDGE_FORMAT, NUDGE_NO_EVIDENCE,
                           REACT_SYSTEM_PROMPT)

EVIDENCE_TOOLS = {"search", "get_document"}
MAX_CALLS_PER_STEP = 3   # a model may emit several calls at once; cap them
MAX_NUDGES = 2           # how often we push back on a premature/empty answer

_SOURCE_RE = re.compile(r"source:\s*([\w\-]+\.txt)")
_CITE_RE = re.compile(r"\[source:\s*([^\]]+)\]", re.IGNORECASE)
_FILE_RE = re.compile(r"[\w\-]+\.txt")
_CONFIRMED_RE = re.compile(r"(?im)^[\W_]*confirmed\b")
_NOT_CONFIRMED_RE = re.compile(r"(?im)^[\W_]*not confirmed\b")


@dataclass
class StepRecord:
    index: int
    kind: str                      # tool_calls | final_answer | rejected_final | empty_reply
    thought: str = ""              # the LLM's own reasoning text (may be empty)
    actions: list[ActionRecord] = field(default_factory=list)
    note: str = ""                 # application-side comment (e.g. why a reply was rejected)
    final_text: str = ""


@dataclass
class AgentResult:
    question: str
    answer: str
    stop_reason: str               # final_answer | max_steps | no_evidence | llm_error
    steps: list[StepRecord]
    messages: list[dict]
    sources_retrieved: list[str]
    citation_problems: list[str]
    format_ok: bool

    @property
    def tool_calls_executed(self) -> int:
        return sum(1 for s in self.steps for a in s.actions if a.status == OK)


def has_required_sections(answer: str) -> bool:
    return bool(_CONFIRMED_RE.search(answer) and _NOT_CONFIRMED_RE.search(answer))


def find_citation_problems(answer: str, retrieved: set[str]) -> list[str]:
    """Return cited files that were never actually retrieved (possible fabrication)."""
    problems = []
    for cite in _CITE_RE.findall(answer):
        for name in _FILE_RE.findall(cite):
            if name not in retrieved:
                problems.append(f"cited {name} but it was never retrieved")
    return sorted(set(problems))


class ReActAgent:
    def __init__(self, llm: LLM, toolbox, max_steps: int = 6,
                 system_prompt: str = REACT_SYSTEM_PROMPT,
                 executor: ToolExecutor | None = None,
                 require_evidence: bool = True,
                 on_step: Callable[[StepRecord], None] | None = None) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.executor = executor or ToolExecutor(toolbox)
        self.require_evidence = require_evidence
        self.on_step = on_step

    async def run(self, question: str) -> AgentResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")

        # (req. 16/17) Inspect the available MCP tools; they are handed to the LLM.
        tools = to_ollama_tools(self.toolbox.tools)

        # (req. 19) Conversation + tool-call history, kept across iterations.
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        steps: list[StepRecord] = []
        seen_calls: set[str] = set()
        retrieved_sources: set[str] = set()
        evidence_calls = nudges = 0
        format_retried = citation_retried = False

        def record(step: StepRecord) -> StepRecord:
            steps.append(step)
            if self.on_step:
                self.on_step(step)
            return step

        for step_no in range(1, self.max_steps + 1):          # while steps < MAX_STEPS
            # ---- REASONING / DECISION (the LLM) -------------------------------
            try:
                decision: LLMDecision = await self.llm.decide(messages, tools)
            except LLMError as exc:
                return self._finish(question, f"I could not reach the language model: {exc}",
                                    "llm_error", steps, messages, retrieved_sources, False)

            thought = (decision.thinking or "").strip()
            content = (decision.content or "").strip()

            # ---- the LLM chose a FINAL ANSWER (no tool call) --------------------
            if not decision.tool_calls:
                if not content:
                    nudges += 1
                    record(StepRecord(step_no, "empty_reply", thought,
                                      note="empty reply; asked the model to act"))
                    if nudges > MAX_NUDGES:
                        break
                    messages.append({"role": "user", "content": NUDGE_EMPTY})
                    continue

                if self.require_evidence and evidence_calls == 0:
                    nudges += 1
                    record(StepRecord(step_no, "rejected_final", thought, final_text=content,
                                      note="answer rejected: no evidence retrieved yet"))
                    if nudges > MAX_NUDGES:
                        return self._finish(
                            question,
                            "I could not retrieve any evidence from the café documents, "
                            "so I will not answer from memory.",
                            "no_evidence", steps, messages, retrieved_sources, False)
                    messages += [{"role": "assistant", "content": content},
                                 {"role": "user", "content": NUDGE_NO_EVIDENCE}]
                    continue

                if not has_required_sections(content) and not format_retried:
                    format_retried = True
                    record(StepRecord(step_no, "rejected_final", thought, final_text=content,
                                      note="answer rejected once: missing CONFIRMED / NOT CONFIRMED sections"))
                    messages += [{"role": "assistant", "content": content},
                                 {"role": "user", "content": NUDGE_FORMAT}]
                    continue

                problems = find_citation_problems(content, retrieved_sources)
                if problems and not citation_retried:
                    citation_retried = True
                    record(StepRecord(step_no, "rejected_final", thought, final_text=content,
                                      note="answer rejected once: " + "; ".join(problems)))
                    messages += [{"role": "assistant", "content": content},
                                 {"role": "user", "content": NUDGE_CITATION.format(detail="; ".join(problems))}]
                    continue

                record(StepRecord(step_no, "final_answer", thought, final_text=content,
                                  note="LLM judged the evidence sufficient and stopped"))
                messages.append({"role": "assistant", "content": content})
                return self._finish(question, content, "final_answer", steps, messages,
                                    retrieved_sources, has_required_sections(content))

            # ---- the LLM chose TOOL CALL(S): the application executes them ------
            requested = decision.tool_calls
            messages.append({
                "role": "assistant", "content": content,
                "tool_calls": [{"function": {
                    "name": c.name,
                    "arguments": c.arguments if isinstance(c.arguments, dict) else {}}}
                    for c in requested],
            })
            actions: list[ActionRecord] = []
            for i, call in enumerate(requested):
                if i >= MAX_CALLS_PER_STEP:
                    action = ActionRecord(call.name, call.arguments, SKIPPED,
                                          f"ERROR: at most {MAX_CALLS_PER_STEP} tool calls per step.")
                else:
                    key = self.executor.call_key(call.name, call.arguments)
                    if key in seen_calls:
                        action = ActionRecord(
                            call.name, call.arguments, DUPLICATE,
                            "NOTE: you already made this exact call and the result is above. "
                            "Use a different query, or give the final answer if you have enough.")
                    else:
                        seen_calls.add(key)
                        # ---- ACTION (executed by Python through MCP) ------------
                        action = await self.executor.execute(call.name, call.arguments)

                # ---- OBSERVATION (goes back into the history for the LLM) ------
                messages.append({"role": "tool", "tool_name": call.name,
                                 "content": action.observation})
                actions.append(action)

                if action.status == OK and call.name in EVIDENCE_TOOLS:
                    if not action.observation.startswith(("No matching", "No sufficiently",
                                                          "There is no document")):
                        evidence_calls += 1
                        retrieved_sources.update(_SOURCE_RE.findall(action.observation))
                        if call.name == "get_document" and isinstance(action.arguments, dict):
                            name = action.arguments.get("name")
                            if name:
                                retrieved_sources.add(name)

            record(StepRecord(step_no, "tool_calls", thought or content, actions))

        # ---- loop ended without a final answer: MAX_STEPS reached --------------
        return self._finish(question, self._safe_stop_message(retrieved_sources),
                            "max_steps", steps, messages, retrieved_sources, False)

    def _safe_stop_message(self, sources: set[str]) -> str:
        seen = ", ".join(sorted(sources)) if sources else "none"
        return (f"I stopped after {self.max_steps} steps without reaching a reliable answer, "
                f"so I am not going to guess. Documents consulted so far: {seen}. "
                "Anything not shown in those documents is NOT CONFIRMED. "
                "Please ask about one topic at a time.")

    def _finish(self, question, answer, reason, steps, messages, sources, format_ok):
        problems = find_citation_problems(answer, sources) if reason == "final_answer" else []
        return AgentResult(question, answer, reason, steps, messages,
                           sorted(sources), problems, format_ok)
