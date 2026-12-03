"""
Embedding function factory (NEW, assignment).

The starter built SentenceTransformerEmbeddingFunction at import time in two
different files. This module puts that choice in one place and adds a tiny
offline backend so the MCP server / agent can be tested on a machine that cannot
download the 470MB E5 model.

IMPORTANT: the offline backend is a keyword-hashing embedder. It is a TEST
DOUBLE. Retrieval-quality conclusions in the report must come from the real
"e5" backend.
"""

import hashlib
import math
import re

from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function

from server.config import CONFIG

E5_QUERY_PREFIX = "query: "
E5_DOCUMENT_PREFIX = "passage: "

_STOPWORDS = {
    "the", "a", "an", "of", "to", "and", "or", "is", "are", "in", "on", "at",
    "for", "do", "does", "you", "we", "i", "my", "me", "can", "it", "be", "by",
    # the E5 markers must not influence a hashing embedder
    "passage", "query",
}


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in _STOPWORDS:
            continue
        # crude plural folding so "dogs" and "dog" collide
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out


@register_embedding_function
class OfflineTestEmbeddingFunction(EmbeddingFunction[Documents]):
    """Hashes words into a 384-d bag-of-words vector. Purely lexical."""

    DIM = 384

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = [0.0] * self.DIM
            for tok in _tokens(text):
                idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.DIM
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @staticmethod
    def name() -> str:
        return "offline-hash-test"

    # Match the real E5 function: rank by cosine distance (smaller = closer).
    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "OfflineTestEmbeddingFunction":
        return OfflineTestEmbeddingFunction()


def get_embedding_function():
    """Return the embedding function selected by RAG_EMBEDDING_BACKEND."""
    backend = CONFIG["embedding_backend"]
    if backend == "offline-test":
        return OfflineTestEmbeddingFunction()
    if backend == "e5":
        # Imported lazily: loading sentence-transformers is slow and needs torch.
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        return SentenceTransformerEmbeddingFunction(model_name=CONFIG["embedding_model"])
    raise ValueError(
        f"Unknown RAG_EMBEDDING_BACKEND {backend!r}; use 'e5' or 'offline-test'."
    )
