# Video demonstration script (~14 min)
**Before recording:** run everything once (`python scripts/run_all.py`), read `results/local/*`, and only present claims your own output supports.
Have two terminals open in the repo root, Ollama running, font size large. Prefix every `python` command below with `uv run`. Keep VS Code open on the files named below.
If a live LLM answer is unlucky, say so and show the saved trace in `results/local/` — do not hide it.

## V0 — Intro (0:45)
Show `README.md` architecture diagram. Say: "Fictional café, 7 documents. Four parts: RAG, MCP, LLM+RAG, and a hand-written ReAct agent. I extended the starter repo; here are the files I added/modified" → show the table in the README.

## V1 — Part A: RAG pipeline (3:00)  [Req 1–5]
1. Open `steps/01_chromadb.py` (briefly), run `python steps/01_chromadb.py` **[1]**. Say: files are loaded, the E5 model turns each text into a 384-number vector, ChromaDB stores vectors + text, a query is embedded the same way and the nearest vectors (cosine distance, smaller = closer) come back; **top-K** = how many neighbours are returned.
2. Run `python scripts/part_a_retrieval_eval.py`. Scroll to **[4]**: for each of the **5+ questions** (A1–A8) read the question, the retrieved file/section, and your relevance verdict **[3]**.
3. Scroll to **[6] before/after table**. Explain the improvement: *chunk per section + metadata (+ topic filter, top-K)*. Quote only the numbers on screen (top-1, hit@K, MRR, context size) and say honestly what improved and what did not **[5]**.
4. Scroll to **[7] semantic vs keyword**. Pick a query where the output shows keyword search wrong/empty and vector search right; point at "words shared: none" **[4]**. If none held up, say so and use the starter's step-1 example ("something warm… freezing outside").
5. Explain roles: embedding model = meaning → numbers; vector DB = stores/indexes them; similarity search = nearest vectors; top-K = recall vs noise trade-off **[4]**.

## V2 — Part B: MCP (3:00)  [Req 6–11]
1. Open `steps/02_mcp_raw.py`; run `python scripts/part_b_mcp_demo.py raw`. Point out, in order: **initialize** (version + capabilities) → **notifications/initialized** (no id, no reply) → **tools/list** (names + JSON Schemas = discovery) → **tools/call** (invocation by name+arguments) → the unknown-tool call returning `isError: true` **[6,7]**.
2. Run `python scripts/part_b_mcp_demo.py sdk` (or `steps/03_mcp_sdk.py`). Identify **server** (`src/server/main.py`, `MCPServer`, three `@mcp.tool` functions: `search`, `list_documents`, `get_document`) and **client** (`ClientSession`) **[8,9]**.
3. Narrate the trace block "client → server → client" for `search` **[10]**; show `results/local/part_b_raw_trace_sanitized.json` (the sanitized example for the report).
4. Say in your own words: **MCP standardizes how a client discovers and invokes a tool. It does not search anything.** The search is the Python function `search()` calling ChromaDB; swap the database and the MCP interface stays the same **[11]**.

## V3 — Part C: LLM + RAG (3:00)  [Req 12–15]
1. Run `python steps/04_rag.py` **[12]**, then `python scripts/part_c_llm_rag.py`.
2. For C1–C5 (menu/prices, dairy-free, Saturday hours, dog, payment **[13]**) point at the four printed stages: **LLM tool decision → MCP tool call → retrieved context → LLM answer** **[14]**. Highlight `[source: …]` citations and the "Citation check" line.
3. **Missing information (C6 delivery, C7 wheelchair)**: show whether the assistant said it lacks the information **[15]**. If it fabricated, show it honestly and name the safeguard (prompt rule, forced retrieval, citation check, optional distance gate). Mention `retrieval_forced` if it appears.
4. Open `src/agent/prompts.py` (rules) and `llm_rag.py` (safeguards) for 30 s.

## V4 — Part D: ReAct agent (4:30)  [Req 16–20] — spend your time here
1. Open `src/agent/react_agent.py`. Show the loop and the three comments: **reasoning/decision** (`llm.decide`), **action** (`executor.execute`, run by Python, not the LLM), **observation** (tool message appended to history). No framework **[16,17,18]**.
2. Run `python scripts/part_d_react_challenge.py` (challenge question). For each iteration read: THOUGHT, tool + arguments, OBSERVATION, what happened next **(≥3 iterations)**. Show it using *different* sources (animals/terrace → food → allergens): the **multi-call case**.
3. Read the final answer: CONFIRMED vs NOT CONFIRMED. Stress: **documents mention dogs and assistance animals only, so the cat policy is NOT CONFIRMED**, and nothing says the terrace has seating, so outdoor seating must not be claimed beyond the text **[20]**. Check each claim against the cited file on screen.
4. Run `--scenario single` (stops after one call = **stop case**) and `--scenario maxsteps` (safe stop message, MAX_STEPS) **[19]**.
5. Robustness: `set RAG_EMBEDDING_BACKEND=offline-test` then `python scripts/part_d_offline_demo.py` (afterwards `set RAG_EMBEDDING_BACKEND=e5`) → scenario 2 shows invalid tool / malformed JSON / missing argument / duplicate / recovery. Say clearly: *this uses a scripted LLM to test the loop*, not to show model quality.
6. **One-shot vs ReAct:** one-shot (`llm_rag.py`) = one retrieval, one answer, can't notice a gap; ReAct = observe the result, decide what is still missing, call again, stop when evidence suffices.
7. **Limitation + fix** (pick what you actually observed), e.g. small model picks poor queries / stops early → use a larger model, per-sub-question planning, stronger stop check; or context growth → summarise old observations; or the citation check only proves a file was retrieved, not that it supports the claim → add an LLM/entailment verification pass.

## V5 — Wrap-up (0:30)
Show `submission/REQUIREMENTS_CHECKLIST.md` and `TEST_LOG.md`. State what was tested automatically (56 tests) and what you ran live. Be explicit about anything that did not work.
