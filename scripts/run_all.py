"""
Run the whole assignment evidence pipeline in order, saving everything to
results/local/.

    python scripts/run_all.py              # everything (needs Ollama for Parts C and D)
    python scripts/run_all.py --skip-llm   # Parts A and B + tests only

Stops at the first failing step so you can fix it before recording.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))


def step(title: str, *cmd: str, env: dict | None = None) -> None:
    print("\n" + "#" * 78 + f"\n# {title}\n" + "#" * 78, flush=True)
    code = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env or ENV).returncode
    if code != 0:
        sys.exit(f"\nSTEP FAILED: {title} (exit code {code}). Fix this before continuing.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm", action="store_true", help="Parts A and B + tests only (no Ollama needed)")
    ap.add_argument("--with-starter-tests", action="store_true",
                    help="also run the starter's own tests (they need `uv` and the E5 model)")
    args = ap.parse_args()

    step("0. Preflight: Python, packages, documents", "scripts/check_setup.py", "--pre-index")
    step("1. Build both ChromaDB collections (baseline + chunked); downloads the E5 model on first run",
         "scripts/build_index.py")
    step("2. Preflight: index" + ("" if args.skip_llm else " and Ollama"), "scripts/check_setup.py",
         *(["--skip-llm"] if args.skip_llm else []))
    # The starter's conftest.py wipes and rebuilds the ChromaDB folder it is pointed at,
    # so the tests get their OWN folder and never touch the real index built above.
    test_env = dict(ENV, RAG_CHROMA_PATH=str(ROOT / ".pytest_chroma"))
    mine = ["tests/test_chunking.py", "tests/test_eval_data.py", "tests/test_validation.py",
            "tests/test_react_agent.py", "tests/test_llm_rag.py", "tests/test_mcp_offline.py",
            "tests/test_ollama_client.py"]
    step("3. My unit + integration tests (separate ChromaDB folder)", "-m", "pytest", "-q",
         "-p", "no:cacheprovider", *mine, env=test_env)
    if args.with_starter_tests:
        step("3b. Starter tests", "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "tests/test_chromadb.py", "tests/test_client.py", "tests/test_indexer.py",
             "tests/test_integration.py", "tests/test_mcp_server.py", env=test_env)
    step("4. PART A - retrieval evaluation", "scripts/part_a_retrieval_eval.py")
    step("5. PART B - raw JSON-RPC and SDK", "scripts/part_b_mcp_demo.py", "both")
    if args.skip_llm:
        print("\n--skip-llm given: Parts C and D not run.")
        return
    step("6. PART C - LLM + RAG", "scripts/part_c_llm_rag.py")
    step("7. PART D - ReAct agent (challenge, single, maxsteps)", "scripts/part_d_react_challenge.py", "--scenario", "all")
    print("\nDone. Evidence is in results/local/.")


if __name__ == "__main__":
    main()
