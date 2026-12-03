# Test log

Legend: **RAN** = executed in the build sandbox (no Ollama, no Hugging Face access, keyword-hash *test-double* embedder).
**TO RUN** = must be executed on your machine with the real E5 model and Ollama; the Actual/Status columns are blank on purpose.

## 1. Tests actually executed (sandbox)
| ID | Input | Expected | Actual | Status |
|---|---|---|---|---|
| S1 | `pytest` on chunking, eval_data, validation, react_agent, llm_rag, mcp_offline, ollama_client (56 tests) | all pass | 56 passed | **PASS** |
| S2 | Mutation check: off-by-one in MAX_STEPS loop + validation disabled | tests fail | 2 tests failed; code restored, 16 pass | **PASS** (tests are not vacuous) |
| S3 | Chunking of the 7 files | 35 chunks, no text lost, unique ids | 7→35 chunks (faq 9, allergens 7, hours 4, drinks 3, food 3, staff 5, story 4); text-preservation test passes | **PASS** |
| S4 | Ground-truth phrases in `eval_data.py` vs the files | every phrase occurs in its source | 11/11 present | **PASS** |
| S5 | Real MCP server over stdio: handshake, `tools/list` | 3 tools; `search` has `query`, `top_k`, `topic` | as expected | **PASS** |
| S6 | `tools/call search` with/without `topic`, empty query, bad topic | filtered results; clear error text | `topic=staff` returned only `staff_handbook.txt`; errors returned as text | **PASS** |
| S7 | `get_document("faq.txt")`, `get_document("nope.txt")`, `list_documents` | full text / "There is no document…" / 7 names | as expected | **PASS** |
| S8 | Raw JSON-RPC client (`part_b_mcp_demo.py raw`) | initialize, initialized notification, tools/list, 2 tools/call, error call | all steps completed; unknown tool → `result.isError: true` (not a JSON-RPC `error`); raw run negotiated protocol 2025-06-18, SDK 2025-11-25 | **PASS** |
| S9 | SDK client (`part_b_mcp_demo.py sdk`) | 3 tools listed, calls succeed | as expected | **PASS** |
| S10 | ReAct loop, scripted LLM + real MCP: 3 dependent calls then answer | 4 steps, answer accepted | 4 steps, 3 OK calls, citation check clean | **PASS** (loop only) |
| S11 | Invalid tool name, malformed JSON, missing arg, string `"2"` for integer, duplicate call | each reported as observation; agent recovers | `invalid_tool`, `malformed_arguments`, `invalid_arguments`, coerced `ok`, `duplicate` (after coercion fix); final answer reached in 8 steps | **PASS** (loop only) |
| S12 | MAX_STEPS=2 with a model that keeps calling tools | stop, safe message, 3rd LLM call never made | `stop_reason=max_steps`, 2 steps | **PASS** |
| S13 | Answer before any retrieval | rejected; never returned ungrounded | `rejected_final`, then `no_evidence` stop if model insists | **PASS** |
| S14 | Citation of a file never retrieved | challenged once, then flagged | as expected | **PASS** |
| S15 | Part C with scripted LLM: LLM-chosen tool / skipped tool / invalid call / fabricated citation | grounded flow; forced retrieval flagged; citation problem reported | as expected | **PASS** |
| S16 | Part C/D scripts with Ollama not running | clear error, no stack trace | "Cannot reach Ollama… Is `ollama serve` running?" ; Part D `stop_reason=llm_error` | **PASS** |
| S17 | `check_setup.py` in the sandbox | reports missing torch/sentence-transformers/index/Ollama | reported all four; found and fixed a bug where `.env` could mask failures | **PASS** |
| S18 | Starter tests under the test embedder | structural ones pass | 10 pass, 7 fail: 3 need network (Chroma default model download), 2 integration tests spawn `uv run` (torch index unreachable), 2 assert semantic matches a lexical test-double cannot make | **Not conclusive** — re-run locally |
| S19 | Real `ollama` Python library + `OllamaLLM` against a fake Ollama HTTP server (`tests/fake_ollama.py`) | tool calls/thinking parsed; our assistant/tool message dicts accepted; `think` dropped for models without it; 404 → "ollama pull"; no server → "ollama serve" | 6 tests pass | **PASS** |
| S20 | Real `scripts/part_d_react_challenge.py` (challenge + maxsteps) and `part_c_llm_rag.py` and `check_setup.py` against the fake Ollama + real MCP server + ChromaDB | 3 tool iterations then answer; MAX_STEPS=2 safe stop; Part C 4-stage output; preflight OK | all as expected | **PASS** (scripts + client path only) |
| S21 | `run_all.py --skip-llm` from a fresh state (no index, no Ollama) | index built, tests pass, Parts A+B run | works after fixing a step-0 bug (see below) | **PASS** |
| S22 | Output under a cp1252 (Windows-style) console | no crash | passes; scripts now also force UTF-8 with replacement | **PASS** |
| S23 | `uv lock --check` and `uv build --wheel` after my pyproject edits | lock valid; wheel includes `agent/` | lock resolved (119 packages), wheel built with 10 agent files | **PASS** |

Bugs found by this testing and fixed: duplicate detection compared raw rather than coerced arguments; unretrieved citations were flagged but not challenged; `check_setup.py` `ok` masking; `run_all.py` order would have let the starter `conftest.py` wipe the chunked index (pytest now uses its own folder); test embedder used L2 instead of cosine.

Also fixed after your challenge: `run_all.py --skip-llm` aborted at its own preflight on a fresh machine (it demanded an index and Ollama before building the index); `PYTHONPATH`/`PYTHONUTF8` are no longer needed.

**NOT verified anywhere in this build (no access):** `uv sync` itself (the PyTorch download index is blocked here; only the lock/build were checked), Windows itself (paths, the MCP stdio subprocess on Windows), the real E5 model, real Ollama/qwen3 behaviour.

**What S10–S15 do NOT show:** that a real LLM chooses sensible tools, or that real E5 retrieval is good.

## 2. Tests you must run (real model + Ollama)
| ID | Command / input | Expected behaviour | Actual | Status |
|---|---|---|---|---|
| L0 | `python scripts/run_all.py --skip-llm` on your Windows machine | all steps complete | | |
| L1 | `python -m pytest` (all, incl. starter tests; those need `uv`) | all pass | | |
| L2 | `scripts/part_a_retrieval_eval.py` | 8 questions with retrieved passages and relevance; baseline vs chunked table; semantic-vs-keyword examples | | |
| L3 | `scripts/part_b_mcp_demo.py raw` / `sdk` | as S8/S9 with real distances | | |
| L4 | `scripts/part_c_llm_rag.py` (C1–C5) | each answered from retrieved text with `[source: …]` | | |
| L5 | same, C6 `Do you offer home delivery?` | assistant says it lacks the information; no invented answer | | |
| L6 | same, C7 `Is the café wheelchair accessible?` | no confirmed accessibility claim (documents never mention it) | | |
| L7 | `part_d_react_challenge.py` (challenge) | ≥3 iterations over different sources (faq/animals, food menu, allergens); **cats reported NOT CONFIRMED** (docs mention dogs and assistance animals only); no invented terrace seating | | |
| L8 | `--scenario single` | one tool call, then answer | | |
| L9 | `--scenario maxsteps` | safe stop message after 2 steps | | |
| L10 | repeat L7 three times | note variability across runs (record whether tool choices and the CONFIRMED/NOT CONFIRMED split stay stable) | | |
