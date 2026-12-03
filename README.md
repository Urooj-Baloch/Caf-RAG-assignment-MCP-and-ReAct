# The Wandering Kettle — Knowledge Assistant Bot
**RAG → MCP → LLM+RAG → iterative ReAct agent** (AI Engineering practical assignment)

Built on the starter repo [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch)
(the starter's own README is kept as `README-starter.md`). Everything runs locally:
**no API keys are needed** (Ollama for the LLM, `intfloat/multilingual-e5-small` for embeddings).

## Honest status
| Area | Verified where |
|---|---|
| Chunking, validation, ReAct loop logic (MAX_STEPS, errors, history, safeguards), MCP server over real stdio, raw JSON-RPC + SDK clients | **Executed and passing** in the build sandbox (56 tests + demos, see `submission/TEST_LOG.md`), including the real `ollama` client and the real Part C/D scripts against a *fake Ollama server* using a *test-double* embedder |
| Retrieval quality of the real E5 model, baseline-vs-chunked numbers, real LLM tool choices (Parts C and D), the challenge trace | **Not yet run. You must run them** (`python scripts/run_all.py`). The report contains placeholders for this evidence |

## What is original, modified, new
| | Files |
|---|---|
| **Original, untouched** | `data/documents/*.txt`, `steps/01–04_*.py`, `src/client/main.py`, `tools/`, `docker-compose.yml`, `Dockerfile`, original tests (`test_chromadb/client/indexer/integration/mcp_server`, `conftest.py`) |
| **Modified** | `src/server/config.py` (backend switch, collection names, agent settings, `.env`), `src/server/indexer.py` (shared embedding factory; **new** `index_documents_chunked`; builds both collections), `src/server/main.py` (`search` gets a metadata `topic` filter + validation; works on chunked or whole-file data), `pyproject.toml` (+`src/agent`, pytest `pythonpath`), `.gitignore`, `README.md` → `README-starter.md` |
| **New** | `src/server/chunking.py`, `src/server/embeddings.py`, `src/eval_data.py`, `src/agent/*` (LLM, MCP client, validation, executor, **react_agent.py**, llm_rag.py, prompts, trace, test doubles), `scripts/*`, `tests/test_{chunking,eval_data,validation,react_agent,llm_rag,mcp_offline}.py`, `requirements*.txt`, `.env.example`, `submission/*`, `reports/*` |

## Architecture
```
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
**MCP vs retrieval:** MCP only standardizes *how a client discovers (`tools/list`) and invokes (`tools/call`) a tool*.
The document search is ordinary Python inside `search()` (embed query → ChromaDB nearest neighbours).

## Setup (uv, the starter's own tool; this is what the starter's `steps/02-04` need)
Prerequisites: Python 3.11+, [Ollama](https://ollama.com/download), ~3 GB free disk (CPU torch + models).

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
`uv sync` creates `.venv` from `uv.lock` (CPU-only torch included). `build_index.py` downloads the E5 model on first use (~470 MB).
Use `uv run python ...` for every command below. The scripts set up their own import path and UTF-8 output, so no `PYTHONPATH`/`PYTHONUTF8`.
Starter's `steps/02_mcp_raw.py`, `03_mcp_sdk.py`, `04_rag.py` call `uv run python -m server.main` themselves, so `uv` must be on PATH.
Fallback without uv for *my* scripts only: `pip install -r requirements-dev.txt` (the starter steps then will not run).

## Run each part (outputs go to `results/local/`; prefix every command with `uv run`)
| Part | Command | Starter step it extends |
|---|---|---|
| A | `python scripts/part_a_retrieval_eval.py` | `steps/01_chromadb.py` (run it first) |
| B | `python scripts/part_b_mcp_demo.py raw` then `sdk` | `steps/02_mcp_raw.py`, `steps/03_mcp_sdk.py` (run them first) |
| C | `python scripts/part_c_llm_rag.py` | `steps/04_rag.py` (run it first) |
| D | `python scripts/part_d_react_challenge.py --scenario all` | — |
| all | `python scripts/run_all.py` (`--skip-llm`: Parts A+B only, no Ollama; `--with-starter-tests`: also the starter's tests, which need `uv`) | |

Without Ollama/E5 you can still verify the plumbing (set `RAG_EMBEDDING_BACKEND=offline-test` first; cmd: `set RAG_EMBEDDING_BACKEND=offline-test`): `python scripts/part_d_offline_demo.py`
(scripted LLM + real MCP server; prints a banner that it is **not** evidence of real LLM or retrieval quality).

## Part A improvement
Baseline stores one document per file. The files already have ALL-CAPS section headings, so the improvement is
**one chunk per section + metadata** (`source`, `topic`, `section`, `chunk_index`), plus an optional **metadata filter**
(`topic`) and a configurable `top_k`. `part_a_retrieval_eval.py` compares baseline vs chunked (top-K 1 and 3, and an
"oracle" filter upper bound) on 8 questions: top-1 correctness, hit@K, MRR, and context size. Read its output before
claiming any improvement; the numbers are whatever your run produces.

## Part D design and safeguards (all in code, not only in the prompt)
* Hand-written loop (`react_agent.py`); no LangChain/CrewAI/AutoGen.  `MAX_STEPS` (env, default 6) → safe stop message.
* The LLM only *requests* tools; `ToolExecutor` validates and runs them through MCP.
* Invalid tool name, malformed JSON arguments, schema violations, tool exceptions and timeouts become observations the LLM can recover from.
* Identical repeated calls (compared after argument coercion) are not re-executed.
* A final answer is refused until a retrieval tool has returned evidence; ungrounded answers are never returned.
* Final answers must have `CONFIRMED:` / `NOT CONFIRMED:` sections (one retry); each `[source: x.txt]` must name a file that appeared in a tool result (one retry).
* Part C adds: forced `search` if the LLM skips/botches the tool call (flagged `retrieval_forced`), "answer only from this result" reminder, optional distance gate (`ToolExecutor(max_distance=…)`, off by default because it must be calibrated on real E5 distances).

**Known limits:** small local models may pick tools unreliably or stop early; the citation check only proves a file *appeared in
a result*, not that the claim is supported; context grows with every observation; there is no memory across questions.

## Tests
```bash
python -m pytest tests/test_chunking.py tests/test_eval_data.py tests/test_validation.py tests/test_react_agent.py \
  tests/test_llm_rag.py tests/test_mcp_offline.py tests/test_ollama_client.py   # 56 tests; no Ollama needed (fake server)
python -m pytest                                                                # everything incl. starter tests (need `uv` + the E5 model)
```
Note: the starter's `conftest.py` wipes and rebuilds the ChromaDB folder; `run_all.py` isolates it. If you run plain `pytest`, re-run `python scripts/build_index.py` afterwards.
