"""Part C one-shot flow, with a scripted LLM."""

from agent.llm_rag import answer_with_rag
from agent.testing import FakeToolbox, ScriptedLLM, call, final


def tb():
    return FakeToolbox({"search": lambda a: "[1] source: faq.txt (distance: 0.1)\nDogs are welcome on the terrace",
                        "get_document": lambda a: "", "list_documents": lambda a: ""})


async def test_llm_chosen_tool_then_grounded_answer():
    llm = ScriptedLLM([call("search", {"query": "dog"}), final("Yes, on the terrace [source: faq.txt]")])
    result = await answer_with_rag("Can I bring a dog?", llm, tb())
    assert not result.retrieval_forced and result.citation_problems == []
    # the second LLM call received the retrieved context
    assert "Dogs are welcome" in llm.seen_messages[1][-2]["content"]


async def test_retrieval_is_forced_when_llm_skips_the_tool():
    llm = ScriptedLLM([final("Sure, cats are welcome!"), final("I don't have that information in the café's documents.")])
    toolbox = tb()
    result = await answer_with_rag("Are cats welcome?", llm, toolbox)
    assert result.retrieval_forced and toolbox.calls == [("search", {"query": "Are cats welcome?"})]


async def test_retrieval_is_forced_when_llm_requests_an_invalid_call():
    llm = ScriptedLLM([call("nope", {}), final("answer")])
    result = await answer_with_rag("q", llm, tb())
    assert result.retrieval_forced


async def test_fabricated_citation_is_flagged():
    llm = ScriptedLLM([call("search", {"query": "x"}), final("Yes [source: staff_handbook.txt]")])
    result = await answer_with_rag("q", llm, tb())
    assert result.citation_problems
