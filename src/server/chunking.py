"""
Section-aware chunking and metadata (NEW, assignment: Part A improvement).

The starter stores one whole file per document. That means a question about
"dogs" retrieves the entire FAQ (payments, Wi-Fi, children, ...) and the
embedding of that file is an average of many unrelated topics.

The café files are already organised into sections with ALL-CAPS headings, so
the natural chunk is one section. Each chunk keeps metadata (source file,
topic, section title, position) which also enables metadata filtering.

This module is pure Python (no ChromaDB, no model) so it is easy to unit test.
"""

import re

# Coarse topic label per file, used for metadata filtering in the search tool.
TOPIC_BY_FILE = {
    "menu_drinks.txt": "menu",
    "menu_food.txt": "menu",
    "allergens.txt": "allergy",
    "hours_access.txt": "hours",
    "faq.txt": "faq",
    "staff_handbook.txt": "staff",
    "story.txt": "story",
}
VALID_TOPICS = sorted(set(TOPIC_BY_FILE.values()))

# A heading is a short line with letters, none of them lowercase.
_HEADING_RE = re.compile(r"^[A-Z0-9][A-Z0-9 ,&'/\-?]{2,}$")


def is_heading(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and bool(_HEADING_RE.match(stripped)) and any(c.isalpha() for c in stripped)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _split_body(body: str, max_chars: int) -> list[str]:
    """Split an over-long section on paragraph boundaries."""
    if len(body) <= max_chars:
        return [body]
    pieces, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = para
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def chunk_document(filename: str, text: str, max_chars: int = 900) -> list[dict]:
    """
    Split one café file into section chunks.

    Returns a list of dicts: {"id", "document", "metadata"}.
    "document" starts with the file title and section heading so that the
    embedding of a small chunk still knows which document it belongs to.
    """
    lines = text.splitlines()
    first = next((i for i, l in enumerate(lines) if l.strip()), None)
    if first is None:
        return []
    title = lines[first].strip()
    topic = TOPIC_BY_FILE.get(filename, "general")

    sections: list[tuple[str, list[str]]] = []
    heading, buf = "Introduction", []
    for line in lines[first + 1:]:
        if is_heading(line):
            sections.append((heading, buf))
            heading, buf = line.strip(), []
        else:
            buf.append(line)
    sections.append((heading, buf))

    chunks = []
    for heading, buf in sections:
        body = "\n".join(buf).strip()
        if not body:
            continue
        for piece in _split_body(body, max_chars):
            index = len(chunks)
            chunks.append({
                "id": f"{filename}#{index:02d}-{_slug(heading)}",
                "document": f"{title}\n{heading}\n\n{piece}",
                "metadata": {
                    "source": filename,
                    "topic": topic,
                    "section": heading.title(),
                    "title": title,
                    "chunk_index": index,
                },
            })
    return chunks
