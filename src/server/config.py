"""
Settings

Read from the environment when set, otherwise fall back to a default.
Kept as one plain dictionary.

ASSIGNMENT CHANGES (marked "NEW"): embedding backend switch, collection names,
and agent settings (MAX_STEPS etc.). A local .env file is loaded if python-dotenv
is installed; real environment variables always win over .env values.
"""

import os
from pathlib import Path

# The project root, two levels above this file.
PROJECT_ROOT = Path(__file__).parent.parent.parent

# NEW: optional .env support (never overrides variables that are already set).
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:  # python-dotenv is optional
    pass


def _int_env(name: str, default: int) -> int:
    """Read an integer from the environment, failing with a clear message."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}")


CONFIG = {
    # Where the text files live
    "documents_path": Path(os.environ.get(
        "RAG_DOCUMENTS_PATH",
        PROJECT_ROOT / "data" / "documents"
    )),

    # Where ChromaDB keeps its data
    "chroma_path": Path(os.environ.get(
        "RAG_CHROMA_PATH",
        PROJECT_ROOT / "chroma_db"
    )),

    # Which model Ollama should run
    "ollama_model": os.environ.get("OLLAMA_MODEL", "qwen3:1.7b"),

    # The embedding model. Downloaded from Hugging Face on first use, ~470MB.
    "embedding_model": "intfloat/multilingual-e5-small",

    # ---- NEW (assignment) -------------------------------------------------
    # "e5"           : the real multilingual-e5-small model (default, use this
    #                  for everything you submit).
    # "offline-test" : a tiny keyword-hashing embedder used ONLY so the MCP/agent
    #                  plumbing can be tested on machines that cannot download
    #                  the model. Its retrieval quality is NOT meaningful.
    "embedding_backend": os.environ.get("RAG_EMBEDDING_BACKEND", "e5"),

    # Baseline = starter behaviour (one document per file).
    # Chunked  = Part A improvement (one chunk per section + metadata).
    "baseline_collection": "documents",
    "chunked_collection": "documents_chunked",
    # Which collection the MCP server searches: "auto" (chunked if it exists,
    # otherwise baseline), or an explicit collection name.
    "collection": os.environ.get("RAG_COLLECTION", "auto"),

    # Agent settings (Part C/D)
    "max_steps": _int_env("MAX_STEPS", 6),
    "tool_timeout_s": _int_env("TOOL_TIMEOUT_S", 60),
    "max_observation_chars": _int_env("MAX_OBSERVATION_CHARS", 6000),
    "ollama_think": os.environ.get("OLLAMA_THINK", "1").lower() in ("1", "true", "yes"),
}
