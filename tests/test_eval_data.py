"""The ground truth used for retrieval scoring must really be in the data."""

import pytest

from eval_data import RETRIEVAL_QUESTIONS, SEMANTIC_EXAMPLES
from server.config import CONFIG


def _norm(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("q", RETRIEVAL_QUESTIONS + SEMANTIC_EXAMPLES, ids=lambda q: q["id"])
def test_expected_text_is_in_expected_source(q):
    text = _norm((CONFIG["documents_path"] / q["expected_source"]).read_text(encoding="utf-8"))
    assert _norm(q["expected_text"]) in text


def test_at_least_five_retrieval_questions():
    assert len(RETRIEVAL_QUESTIONS) >= 5
