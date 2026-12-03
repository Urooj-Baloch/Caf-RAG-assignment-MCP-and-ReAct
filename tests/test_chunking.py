"""Chunking (Part A improvement). Pure Python: no model, no ChromaDB."""

from server.chunking import VALID_TOPICS, chunk_document, is_heading
from server.config import CONFIG


def test_heading_detection():
    assert is_heading("ANIMALS")
    assert is_heading("CAN I STAY AND WORK?")
    assert not is_heading("Dogs are welcome on the small terrace")
    assert not is_heading("The Wandering Kettle - Questions We Get Asked")
    assert not is_heading("")


def test_faq_is_split_by_section_and_keeps_metadata():
    text = (CONFIG["documents_path"] / "faq.txt").read_text(encoding="utf-8")
    chunks = chunk_document("faq.txt", text)
    sections = [c["metadata"]["section"] for c in chunks]
    assert "Animals" in sections and "Payment" in sections
    animals = next(c for c in chunks if c["metadata"]["section"] == "Animals")
    assert "Dogs are welcome" in animals["document"]
    assert "payment" not in animals["document"].lower()      # the point of chunking
    assert animals["metadata"]["source"] == "faq.txt"
    assert animals["metadata"]["topic"] == "faq"
    assert animals["document"].startswith("The Wandering Kettle")  # title kept for context


def test_every_document_yields_chunks_with_unique_ids():
    seen = set()
    for path in sorted(CONFIG["documents_path"].glob("*.txt")):
        chunks = chunk_document(path.name, path.read_text(encoding="utf-8"))
        assert chunks, path.name
        for c in chunks:
            assert c["id"] not in seen
            seen.add(c["id"])
            assert c["metadata"]["topic"] in VALID_TOPICS


def test_text_is_not_lost():
    for path in sorted(CONFIG["documents_path"].glob("*.txt")):
        raw = " ".join(path.read_text(encoding="utf-8").split())
        joined = " ".join(" ".join(c["document"].split()) for c in
                          chunk_document(path.name, path.read_text(encoding="utf-8")))
        # every sentence-ish line of the original appears in some chunk
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not is_heading(line):
                assert " ".join(line.split()) in joined, (path.name, line)


def test_long_sections_are_split():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(6))
    chunks = chunk_document("x.txt", f"Title\n\nBIG SECTION\n\n{body}", max_chars=500)
    assert len(chunks) > 1
    assert all(len(c["document"]) < 900 for c in chunks)


def test_empty_text():
    assert chunk_document("x.txt", "   \n\n") == []
