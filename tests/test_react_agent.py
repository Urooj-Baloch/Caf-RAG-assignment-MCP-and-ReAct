"""
ReAct loop logic, tested with a scripted LLM and an in-memory toolbox.

These tests prove the LOOP (history, MAX_STEPS, error handling, stopping,
safeguards). They do not prove that a real LLM picks good tools.
"""

import pytest

from agent.executor import (DUPLICATE, INVALID_ARGS, INVALID_TOOL, MALFORMED_ARGS,
                            OK, TOOL_ERROR, ToolExecutor)
from agent.llm import LLMDecision, ToolCallRequest
from agent.react_agent import ReActAgent, find_citation_problems, has_required_sections
from agent.testing import FakeToolbox, ScriptedLLM, call, final

GOOD_ANSWER = ("CONFIRMED:\n- Dogs are welcome on the terrace [source: faq.txt]\n"
               "NOT CONFIRMED:\n- Whether cats are allowed")


def toolbox():
    return FakeToolbox({
        "search": lambda a: f"[1] source: faq.txt (distance: 0.1)\nresult for {a['query']}",
        "get_document": lambda a: "full text",
        "list_documents": lambda a: "faq.txt",
    })


async def run(decisions, max_steps=6, tb=None, **kw):
    tb = tb or toolbox()
    llm = ScriptedLLM(decisions)
    agent = ReActAgent(llm, tb, max_steps=max_steps, **kw)
    return await agent.run("q?"), llm, tb


async def test_multiple_dependent_calls_then_final_answer():
    result, llm, tb = await run([
        call("search", {"query": "terrace", "topic": "faq"}, "Thought: need outdoor info"),
        call("search", {"query": "food menu"}, "Thought: now food"),
        call("search", {"query": "allergens"}, "Thought: now allergies"),
        final(GOOD_ANSWER),
    ])
    assert result.stop_reason == "final_answer"
    assert [s.kind for s in result.steps] == ["tool_calls"] * 3 + ["final_answer"]
    assert [c[1]["query"] for c in tb.calls] == ["terrace", "food menu", "allergens"]
    assert result.format_ok and result.citation_problems == []
    assert result.sources_retrieved == ["faq.txt"]


async def test_history_accumulates_and_is_sent_back_to_the_llm():
    _, llm, _ = await run([call("search", {"query": "a"}), call("search", {"query": "b"}),
                           final(GOOD_ANSWER)])
    roles = [[m["role"] for m in snap] for snap in llm.seen_messages]
    assert roles[0] == ["system", "user"]
    assert roles[1] == ["system", "user", "assistant", "tool"]
    assert roles[2] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    # the second decision could see the first observation
    assert "result for a" in llm.seen_messages[1][-1]["content"]


async def test_invalid_tool_name_is_reported_and_agent_recovers():
    result, _, tb = await run([call("delete_everything", {}), call("search", {"query": "x"}),
                               final(GOOD_ANSWER)])
    assert result.steps[0].actions[0].status == INVALID_TOOL
    assert "Available tools" in result.steps[0].actions[0].observation
    assert result.stop_reason == "final_answer" and len(tb.calls) == 1


async def test_malformed_and_invalid_arguments_never_reach_the_tool():
    result, _, tb = await run([
        call("search", "{not json"),          # malformed
        call("search", {"top_k": 3}),         # missing required 'query'
        call("search", {"query": "x"}),       # fine
        final(GOOD_ANSWER)])
    assert [a.status for s in result.steps[:3] for a in s.actions] == [MALFORMED_ARGS, INVALID_ARGS, OK]
    assert len(tb.calls) == 1


async def test_tool_exception_becomes_an_observation():
    def boom(args):
        raise RuntimeError("chroma exploded")
    tb = FakeToolbox({"search": boom, "get_document": lambda a: "", "list_documents": lambda a: ""})
    result, _, _ = await run([call("search", {"query": "x"}), final(GOOD_ANSWER)], tb=tb)
    action = result.steps[0].actions[0]
    assert action.status == TOOL_ERROR and "chroma exploded" in action.observation
    # no evidence was retrieved, so the answer is not accepted blindly
    assert result.stop_reason != "final_answer" or result.sources_retrieved == []


async def test_max_steps_stops_with_safe_message():
    decisions = [call("search", {"query": f"q{i}"}) for i in range(20)]
    result, llm, tb = await run(decisions, max_steps=3)
    assert result.stop_reason == "max_steps"
    assert len(result.steps) == 3 and len(tb.calls) == 3
    assert "not going to guess" in result.answer
    assert len(llm.seen_messages) == 3          # the LLM is not called a 4th time


async def test_identical_repeat_call_is_not_executed_twice():
    result, _, tb = await run([call("search", {"query": "Dogs"}), call("search", {"query": " dogs "}),
                               final(GOOD_ANSWER)])
    assert result.steps[1].actions[0].status == DUPLICATE
    assert len(tb.calls) == 1


async def test_answer_without_evidence_is_rejected_then_accepted_after_retrieval():
    result, _, tb = await run([final("Cats are fine!"), call("search", {"query": "pets"}),
                               final(GOOD_ANSWER)])
    assert result.steps[0].kind == "rejected_final"
    assert result.stop_reason == "final_answer" and len(tb.calls) == 1


async def test_never_returns_an_ungrounded_answer():
    result, _, tb = await run([final("Cats are fine!")] * 5)
    assert result.stop_reason == "no_evidence" and tb.calls == []
    assert "Cats are fine" not in result.answer


async def test_wrong_format_gets_one_retry():
    result, _, _ = await run([call("search", {"query": "x"}), final("Yes, dogs are allowed."),
                              final(GOOD_ANSWER)])
    assert result.steps[1].kind == "rejected_final"
    assert result.format_ok and result.stop_reason == "final_answer"


async def test_format_failure_after_retry_is_flagged_not_hidden():
    result, _, _ = await run([call("search", {"query": "x"}), final("plain"), final("plain again")])
    assert result.stop_reason == "final_answer" and result.format_ok is False


async def test_llm_unreachable_is_reported():
    result, _, _ = await run([])           # scripted LLM has no decisions -> LLMError
    assert result.stop_reason == "llm_error"


async def test_multiple_calls_in_one_decision_are_all_answered():
    decision = LLMDecision(tool_calls=[ToolCallRequest("search", {"query": "a"}),
                                       ToolCallRequest("search", {"query": "b"})])
    result, llm, tb = await run([decision, final(GOOD_ANSWER)])
    assert len(tb.calls) == 2
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 2          # every requested call got an observation


async def test_invalid_construction_and_input():
    with pytest.raises(ValueError):
        ReActAgent(ScriptedLLM([]), toolbox(), max_steps=0)
    with pytest.raises(ValueError):
        await ReActAgent(ScriptedLLM([]), toolbox()).run("   ")


def test_citation_and_format_helpers():
    assert has_required_sections(GOOD_ANSWER)
    assert not has_required_sections("CONFIRMED: yes")
    assert find_citation_problems("x [source: faq.txt]", {"faq.txt"}) == []
    assert find_citation_problems("x [source: menu_food.txt]", {"faq.txt"}) != []


async def test_relevance_gate_blocks_far_results():
    tb = FakeToolbox({"search": lambda a: "[1] source: faq.txt (distance: 0.80)\nirrelevant",
                      "get_document": lambda a: "", "list_documents": lambda a: ""})
    action = await ToolExecutor(tb, max_distance=0.5).execute("search", {"query": "x"})
    assert action.observation.startswith("No sufficiently relevant")


async def test_duplicate_is_detected_after_argument_coercion():
    result, _, tb = await run([call("search", {"query": "Dogs", "top_k": "2"}),
                               call("search", {"query": " dogs ", "top_k": 2}),
                               final(GOOD_ANSWER)])
    assert result.steps[1].actions[0].status == DUPLICATE and len(tb.calls) == 1


async def test_citation_of_unretrieved_file_is_challenged_once():
    bad = GOOD_ANSWER.replace("faq.txt", "menu_food.txt")
    result, llm, tb = await run([call("search", {"query": "x"}), final(bad), final(GOOD_ANSWER)])
    assert result.steps[1].kind == "rejected_final" and "menu_food.txt" in result.steps[1].note
    assert result.stop_reason == "final_answer" and result.citation_problems == []
    # if the model insists, the problem is reported rather than hidden
    result2, _, _ = await run([call("search", {"query": "x"}), final(bad), final(bad)])
    assert result2.citation_problems
