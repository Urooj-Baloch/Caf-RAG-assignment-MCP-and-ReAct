"""
Preflight check: tells you exactly what is missing before you run the parts.

    python scripts/check_setup.py                 # everything
    python scripts/check_setup.py --pre-index     # only Python + packages + documents
    python scripts/check_setup.py --skip-llm      # everything except Ollama
"""

import argparse

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT

from server.config import CONFIG

_ap = argparse.ArgumentParser()
_ap.add_argument("--pre-index", action="store_true", help="skip the index and Ollama checks")
_ap.add_argument("--skip-llm", action="store_true", help="skip the Ollama checks")
ARGS = _ap.parse_args()

ok = True


def line(flag: bool, text: str, fix: str = "") -> None:
    global ok
    ok &= flag
    print(f"[{'OK' if flag else 'FAIL'}] {text}" + (f"\n       fix: {fix}" if not flag and fix else ""))


line(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]} (need 3.11+)", "install Python 3.11 or newer")
_needed = [("mcp", "mcp"), ("chromadb", "chromadb"), ("ollama", "ollama")]
if CONFIG["embedding_backend"] == "e5":   # the test-double backend needs no torch
    _needed += [("sentence_transformers", "sentence-transformers"), ("torch", "torch")]
for mod, pkg in _needed:
    try:
        importlib.import_module(mod)
        line(True, f"import {mod}")
    except Exception as exc:
        line(False, f"import {mod} ({type(exc).__name__})", f"pip install -r requirements.txt  (package: {pkg})")

docs = sorted(CONFIG["documents_path"].glob("*.txt"))
line(len(docs) == 7, f"{len(docs)} café documents in {CONFIG['documents_path']}")
print(f"[--] .env file {'present' if (ROOT / '.env').exists() else 'not present (optional; defaults are used)'}")
print(f"[..] embedding backend = {CONFIG['embedding_backend']}")

if ARGS.pre_index:
    print("\n" + ("Packages OK." if ok else "Fix the FAIL lines above, then re-run."))
    sys.exit(0 if ok else 1)

try:
    import chromadb
    client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
    names = [c.name for c in client.list_collections()]
    line(CONFIG["baseline_collection"] in names and CONFIG["chunked_collection"] in names,
         f"ChromaDB collections at {CONFIG['chroma_path']}: {names}",
         "python scripts/build_index.py")
except Exception as exc:
    line(False, f"ChromaDB: {exc}")

if ARGS.skip_llm:
    print("[--] Ollama checks skipped (--skip-llm)")
    print("\n" + ("All good." if ok else "Fix the FAIL lines above, then re-run."))
    sys.exit(0 if ok else 1)

try:
    import ollama
    models = [m.model for m in ollama.Client(host=os.environ.get("OLLAMA_HOST")).list().models]
    want = CONFIG["ollama_model"]
    line(True, f"Ollama reachable; models: {models}")
    line(any(m == want or m.startswith(want + ":") or m.split(":")[0] == want for m in models),
         f"model '{want}' is pulled", f"ollama pull {want}")
except Exception as exc:
    line(False, f"Ollama not reachable ({type(exc).__name__}: {exc})",
         "install Ollama, run `ollama serve`, set OLLAMA_HOST if it is not localhost:11434")

print("\nAll good." if ok else "\nFix the FAIL lines above, then re-run.")
sys.exit(0 if ok else 1)
