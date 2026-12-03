# Requirement → implementation → evidence
Evidence: **S#** = executed in sandbox (see TEST_LOG §1); **L#** = you must run (TEST_LOG §2); **R** = report section; **V** = video section (DEMO_SCRIPT).

| # | Requirement | Implemented in | Evidence |
|---|---|---|---|
| 1 | Run the vector DB example | `steps/01_chromadb.py` (starter), `scripts/part_a_retrieval_eval.py` | L2, V1 |
| 2 | Explain load → embed → store → search | `eval` script steps [1-3]; `indexer.py`; `chunking.py` | R§A, V1 |
| 3 | ≥5 questions, record retrieved text, assess relevance | `eval_data.RETRIEVAL_QUESTIONS` (8), eval script [4] | L2, V1 |
| 4 | Explain embedding model, vector DB, similarity, top-K + semantic-vs-keyword example | eval script [7] (`SEMANTIC_EXAMPLES`) | L2, R§A, V1 |
| 5 | Propose + implement ≥1 improvement, compare | chunking + metadata + `topic` filter + top-K; eval script [5-6] | L2, R§A, V1 |
| 6 | Study raw JSON-RPC | `steps/02_mcp_raw.py` (starter), `part_b_mcp_demo.py raw` | S8, L3, V2 |
| 7 | Identify initialize; explain `tools/list`, `tools/call` | same | S8, R§B, V2 |
| 8 | Run MCP SDK implementation | `steps/03_mcp_sdk.py`, `part_b_mcp_demo.py sdk` | S9, V2 |
| 9 | Identify server, client, ≥2 tools | `src/server/main.py` (search, list_documents, get_document); `ClientSession` | S5, S9, R§B, V2 |
| 10 | Trace one call; sanitized example | `part_b_mcp_demo.py` → `results/*/part_b_raw_trace_sanitized.json` | S8, R§B, V2 |
| 11 | MCP ≠ the search itself | README, report, narration | R§B, V2 |
| 12 | Run LLM-enabled RAG example | `steps/04_rag.py` (starter), `src/agent/llm_rag.py`, `part_c_llm_rag.py` | L4, V3 |
| 13 | ≥5 questions on different topics | `LLM_RAG_QUESTIONS` C1–C5 | L4, V3 |
| 14 | Describe the sequence | printed per question (steps 1-4) | L4, R§C, V3 |
| 15 | Missing-info test + safeguard | C6/C7; `prompts.py`, forced retrieval, citation check, optional distance gate | S15, L5, L6, R§C, V3 |
| 16 | Hand-written ReAct loop | `src/agent/react_agent.py` | S10–S14, V4 |
| 17 | LLM chooses; application executes | `llm.decide` vs `ToolExecutor.execute` | S10, V4 |
| 18 | Results back to LLM; multiple calls | `messages` history; tool messages | S10, L7, V4 |
| 19 | History, MAX_STEPS, invalid tool/args/errors | `react_agent.py`, `executor.py`, `validation.py` | S11, S12, L9, V4 |
| 20 | Final answer: evidence, confirmed vs missing, no inventions | prompt format + CONFIRMED/NOT CONFIRMED check + citation check | S13, S14, L7, R§D, V4 |
| D+ | Trace ≥3 iterations (tool, args, result, next decision) | `agent/trace.py`, `part_d_react_challenge.py` | **L7** (real trace needed), R§D |
| D+ | Multi-call case and stop case | `--scenario challenge` / `single` | L7, L8, V4 |
| D+ | One-shot vs ReAct; where reason/act/observe happen | `llm_rag.py` vs `react_agent.py` (comments mark each) | R§D, V4 |
| D+ | One limitation + fix | README "Known limits", report | R§D |
| Rpt | 2–4 page report with RAG, MCP, ReAct outputs | `reports/Assignment_Report.docx` (+PDF) | fill placeholders from `results/local/` |
| Vid | Demo video | `submission/DEMO_SCRIPT.md` | you record |
| Sub | Code + setup instructions + report + video | repo, README, `requirements.txt`, `.env.example` | — |
