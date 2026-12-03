"""
Part C: LLM + RAG through MCP — ONE retrieval round (no loop).

    user question -> LLM decides to call a tool -> app calls the MCP tool ->
    retrieved context goes back to the LLM -> grounded answer

This is the "one-shot tool call" that Part D's ReAct loop is contrasted with.

Application-level safeguards on top of the system prompt:
    * if the LLM answers a café question WITHOUT calling a tool, or asks for an
      invalid call, the application forces a `search` with the user's question
      (flagged as retrieval_forced so it is visible in the output)
    * the tool result is fed back with an explicit "answer ONLY from this" reminder
    * citations in the answer are checked against what was retrieved
"""

from dataclasses import dataclass

from agent.executor import ActionRecord, OK, ToolExecutor
from agent.llm import LLM
from agent.mcp_tools import to_ollama_tools
from agent.prompts import RAG_SYSTEM_PROMPT
from agent.react_agent import _SOURCE_RE, find_citation_problems

REMINDER = ("Answer the user's question using ONLY the tool result above. "
            "If it does not contain the answer, say so instead of guessing.")


@dataclass
class RagResult:
    question: str
    answer: str
    action: ActionRecord            # the single tool call that was executed
    retrieval_forced: bool          # True if the application, not the LLM, triggered retrieval
    citation_problems: list[str]


async def answer_with_rag(question: str, llm: LLM, toolbox,
                          system_prompt: str = RAG_SYSTEM_PROMPT,
                          executor: ToolExecutor | None = None) -> RagResult:
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")
    executor = executor or ToolExecutor(toolbox)
    tools = to_ollama_tools(toolbox.tools)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question}]

    # 1. LLM tool decision
    decision = await llm.decide(messages, tools)
    forced = False
    action = None
    if decision.tool_calls:
        call = decision.tool_calls[0]
        # 2. MCP tool invocation (validated; executed by the application)
        action = await executor.execute(call.name, call.arguments)
    if action is None or action.status != OK:
        forced = True
        call_args = {"query": question}
        action = await executor.execute("search", call_args)
        tool_call_msg = {"function": {"name": "search", "arguments": call_args}}
        tool_name = "search"
    else:
        tool_call_msg = {"function": {"name": call.name, "arguments": action.arguments}}
        tool_name = call.name

    # 3. retrieved context goes back to the LLM
    messages += [
        {"role": "assistant", "content": "", "tool_calls": [tool_call_msg]},
        {"role": "tool", "tool_name": tool_name, "content": action.observation},
        {"role": "user", "content": REMINDER},
    ]
    # 4. grounded answer (tools withheld: this is a one-shot flow)
    final = await llm.decide(messages, None)
    answer = final.content.strip()
    problems = find_citation_problems(answer, set(_SOURCE_RE.findall(action.observation)))
    return RagResult(question, answer, action, forced, problems)
