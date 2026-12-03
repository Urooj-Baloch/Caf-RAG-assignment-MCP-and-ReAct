# The Wandering Kettle — Knowledge Assistant Bot
**RAG → MCP → LLM+RAG → iterative ReAct agent** (AI Engineering practical assignment)

Built on the starter repo [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch)
(the starter's own README is kept as `README-starter.md`). Everything runs locally:
**no API keys are needed** (Ollama with `qwen3:1.7b` for the LLM, `intfloat/multilingual-e5-small` for embeddings).

## Project Status (Complete)
All components, live model runs, evaluation benchmarks, and tests have been executed and verified:

| Area | Status & Evidence |
|---|---|
| **Unit & Integration Tests** | **73/73 passing** (`pytest`), covering chunking, validation, ReAct loop logic, MCP server over stdio, raw JSON-RPC + SDK clients, and Ollama integration |
| **Part A (Retrieval Quality)** | **Executed** (`results/local/part_a_retrieval.{json,txt}`) — Evaluated baseline (7 whole files) vs. section-chunked (35 chunks) with real `intfloat/multilingual-e5-small` embeddings |
| **Part B (MCP Protocol)** | **Executed** (`results/local/part_b_{raw,sdk}.txt`, `part_b_raw_trace_sanitized.json`) — Verified JSON-RPC handshake (`initialize`, `tools/list`, `tools/call`) over stdio via both raw JSON-RPC and the official Python MCP SDK |
| **Part C (LLM + RAG)** | **Executed** (`results/local/part_c_llm_rag.{json,txt}`) — Verified single-turn grounded generation with `qwen3:1.7b` and automated fallback retrieval |
| **Part D (ReAct Agent)** | **Executed** (`results/local/part_d_{single,challenge,maxsteps}.{json,txt}`) — Verified iterative multi-tool reasoning, multi-document synthesis, and step-limit safeguards |
| **Report & Screenshots** | **Complete** (`Assignment_Report.pdf` & `screenshots/`) |

## Key Results Summary (Part A Evaluation)
Evaluating 8 benchmark questions against `intfloat/multilingual-e5-small` embeddings:

| Configuration | Top-1 Accuracy | Hit@K | MRR | Avg Context Size |
|---|---|---|---|---|
| **Baseline** (`top_k=1`, whole files) | 6/8 (75.0%) | 75.0% | 0.750 | ~1,978 chars |
| **Chunked** (`top_k=1`, no filter) | 5/8 (62.5%) | 62.5% | 0.625 | ~421 chars |
| **Chunked** (`top_k=3`, no filter) | 5/8 (62.5%) | **8/8 (100.0%)** | 0.792 | ~1,303 chars |
| **Chunked + Topic Filter** (`top_k=3`, oracle) | **7/8 (87.5%)** | **8/8 (100.0%)** | **0.938** | ~1,134 chars |

## What Is Original, Modified, and New
| Category | Files |
|---|---|
| **Original, untouched** | `data/documents/*.txt`, `steps/01–04_*.py`, `src/client/main.py`, `tools/`, `docker-compose.yml`, `Dockerfile`, original tests (`test_chromadb/client/indexer/integration/mcp_server`, `conftest.py`) |
| **Modified** | `src/server/config.py` (backend switch, collection names, agent settings, `.env`), `src/server/indexer.py` (shared embedding factory; **new** `index_documents_chunked`; builds both collections), `src/server/main.py` (`search` gets a metadata `topic` filter + validation; works on chunked or whole-file data), `pyproject.toml` (+`src/agent`, pytest `pythonpath`), `.gitignore`, `README.md` → `README-starter.md` |
| **New** | `src/server/chunking.py`, `src/server/embeddings.py`, `src/src/eval_data.py`, `src/agent/*` (LLM, MCP client, validation, executor, **`react_agent.py`**, `llm_rag.py`, prompts, trace, test doubles), `scripts/*`, `tests/test_{chunking,eval_data,validation,react_agent,llm_rag,mcp_offline,ollama_client}.py`, `requirements*.txt`, `.env.example`, `results/local/*`, `screenshots/*`, `Assignment_Report.pdf` |

## Architecture
```text
                         ┌────────────────────────────── PART D: ReActAgent (src/agent/react_agent.py) ┐
 user question ─────────►│ while steps < MAX_STEPS:                                                     │
                         │   decision = LLM(history, tools)        ◄── REASONING / DECISION (Ollama)    │
                         │   final answer?  ── gates ──► return                                         │
                         │   result = ToolExecutor.execute(...)    ◄── ACTION (Python validates + runs) │
                         │   history += [tool_call, tool_result]   ◄── OBSERVATION                      │
                         └───────────────┬──────────────────────────────────────────────────────────────┘
                                         │ MCP (JSON-RPC over stdio): initialize, tools/list, tools/call
                         ┌───────────────▼───────────────┐
                         │ MCP server  src/server/main.py │  tools: search(query, top_k, topic) · list_documents · get_document
                         └───────────────┬───────────────┘
                                         │ Python call (this is where the SEARCH happens, not in MCP)
                         ┌───────────────▼───────────────┐
                         │ ChromaDB  +  multilingual-e5-small embeddings   │  baseline: 7 whole files · chunked: 35 section chunks + metadata
                         └─────────────────────────────────────────────────┘
```
**MCP vs. retrieval:** MCP only standardizes *how a client discovers (`tools/list`) and invokes (`tools/call`) a tool*.
The document search is ordinary Python inside `search()` (embed query → ChromaDB nearest neighbours).

## Setup
Prerequisites: Python 3.11+, [Ollama](https://ollama.com/download), ~3 GB free disk (CPU PyTorch + models).

**Windows (Command Prompt) / macOS / Linux:**
```bat
pip install uv
uv sync
copy .env.example .env             (macOS/Linux: cp .env.example .env)
ollama pull qwen3:1.7b
uv run python scripts/check_setup.py --pre-index
uv run python scripts/build_index.py
uv run python scripts/check_setup.py
```
* `uv sync` creates `.venv` from `uv.lock` (CPU-only PyTorch included). `build_index.py` downloads the E5 model on first use (~470 MB).
* Use `uv run python ...` for every command below. The scripts set up their own import path and UTF-8 output, so no manual `PYTHONPATH` or `PYTHONUTF8` is required.
* Starter scripts `steps/02_mcp_raw.py`, `03_mcp_sdk.py`, and `04_rag.py` invoke `uv run python -m server.main` internally, so `uv` must be on `PATH`.
* **Fallback without `uv` (custom scripts only):** `pip install -r requirements-dev.txt` (note: starter `steps/02–04` require `uv`).

## Reproducing the Runs
All outputs are saved to `results/local/` (prefix commands with `uv run`):

| Part | Command | Starter step it extends |
|---|---|---|
| **A** | `python scripts/part_a_retrieval_eval.py` | `steps/01_chromadb.py` |
| **B** | `python scripts/part_b_mcp_demo.py raw` then `sdk` | `steps/02_mcp_raw.py`, `steps/03_mcp_sdk.py` |
| **C** | `python scripts/part_c_llm_rag.py` | `steps/04_rag.py` |
| **D** | `python scripts/part_d_react_challenge.py --scenario all` | — |
| **All** | `python scripts/run_all.py` (`--skip-llm` for Parts A+B only; `--with-starter-tests` to include starter tests) | All |

**Offline Plumbing Check (No Ollama/E5 required):**
Set `RAG_EMBEDDING_BACKEND=offline-test` (`set RAG_EMBEDDING_BACKEND=offline-test` on Windows CMD) and run `python scripts/part_d_offline_demo.py` to test the scripted agent against the real MCP server.

## Part A Improvement
The baseline stores one document per file (~2,000+ chars each), which dilutes vector embeddings across multiple unrelated topics. Because the source documents use ALL-CAPS section headers, `src/server/chunking.py` splits the 7 documents into **35 section-level chunks** enriched with metadata (`source`, `topic`, `section`, `chunk_index`), paired with an optional `topic` metadata filter and configurable `top_k` in `search()`. This reduces average retrieved context size by ~34–43% while achieving 100% Hit@3 recall and 0.938 MRR when filtered by topic.

## Part D Design & Safeguards
* **Hand-written ReAct loop (`src/agent/react_agent.py`):** Built directly in Python without LangChain, CrewAI, or AutoGen. Enforces `MAX_STEPS` (default `6` via `.env`) and returns a safe termination message if exhausted.
* **Strict validation (`ToolExecutor`):** The LLM only *proposes* tool calls; `ToolExecutor` validates tool names, JSON arguments, types, and schemas before invoking MCP.
* **Self-healing error recovery:** Unknown tools, malformed JSON, schema violations, tool exceptions, and timeouts are converted into structured observations so the LLM can self-correct on the next turn.
* **Duplicate call prevention:** Identical repeated tool calls (compared after argument normalization) are blocked from re-execution.
* **Grounding & citation gates:** Final answers are blocked until at least one retrieval tool has returned evidence. Outputs must include `CONFIRMED:` and `NOT CONFIRMED:` sections (one retry allowed), and every `[source: x.txt]` citation is verified against files actually returned in tool observations.
* **Part C single-turn safeguards:** Forces a `search` call if the LLM skips or formats its tool call improperly (flagged as `retrieval_forced`), injects an explicit grounding reminder, and supports an optional `max_distance` threshold (`ToolExecutor(max_distance=...)`).

**Known Limitations:**
* Small local models (`qwen3:1.7b`) occasionally issue redundant tool calls or over-conclude on complex multi-document edge cases.
* Citation verification confirms that a cited file appeared in tool observations, not semantic entailment of individual claims.
* Context grows linearly with each observation step, and agent memory does not persist across separate user sessions.

## Running Tests
```bash
# Run the 56 custom unit & integration tests (uses fake server/doubles; no Ollama required)
python -m pytest tests/test_chunking.py tests/test_eval_data.py tests/test_validation.py tests/test_react_agent.py \
  tests/test_llm_rag.py tests/test_mcp_offline.py tests/test_ollama_client.py

# Run the full suite (all 73 tests including starter tests; requires uv + E5 model)
python -m pytest
```
*Note: The starter's `conftest.py` wipes and rebuilds the ChromaDB directory during test runs (`run_all.py` isolates this automatically). If you run plain `pytest`, re-run `python scripts/build_index.py` afterwards to restore the full chunked index.*
