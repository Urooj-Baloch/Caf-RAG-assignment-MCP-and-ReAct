"""Shared helpers for the assignment scripts (NEW)."""

import sys
from pathlib import Path

# Windows consoles default to cp1252 and crash on characters a model may emit
# (emoji, curly quotes...). Make output safe so nobody has to set PYTHONUTF8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))   # lets `import server`, `import agent` work without installing


class Report:
    """Print to the terminal AND collect lines so the output can be saved as evidence."""

    def __init__(self, banner: str = "") -> None:
        self.lines: list[str] = []
        if banner:
            self.say(banner)

    def say(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return path


def backend_banner() -> str:
    from server.config import CONFIG
    backend = CONFIG["embedding_backend"]
    if backend == "offline-test":
        return ("!! EMBEDDING BACKEND = offline-test (keyword-hash TEST DOUBLE). Retrieval "
                "numbers below are NOT evidence about the real E5 model. !!")
    return f"Embedding backend: {backend} ({CONFIG['embedding_model']})"


def warn_if_chunked_missing(report: "Report") -> None:
    """The MCP server silently falls back to the baseline collection if the chunked one is absent."""
    import chromadb
    from server.config import CONFIG
    try:
        names = [c.name for c in chromadb.PersistentClient(path=str(CONFIG["chroma_path"])).list_collections()]
    except Exception as exc:
        report.say(f"WARNING: could not open ChromaDB at {CONFIG['chroma_path']}: {exc}")
        return
    served = CONFIG["collection"] if CONFIG["collection"] != "auto" else (
        CONFIG["chunked_collection"] if CONFIG["chunked_collection"] in names else CONFIG["baseline_collection"])
    report.say(f"MCP server will search collection: '{served}' (available: {names})")
    if served not in names:
        report.say("WARNING: no index found. Run: python scripts/build_index.py")
    elif served == CONFIG["baseline_collection"]:
        report.say("WARNING: serving the BASELINE (whole-file) collection, not the improved chunked one. "
                   "Run: python scripts/build_index.py")
