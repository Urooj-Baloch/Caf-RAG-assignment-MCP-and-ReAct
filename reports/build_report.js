const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
        BorderStyle, AlignmentType, LevelFormat, HeadingLevel } = require('docx');

const W = 9602;                       // A4 content width in DXA with 0.8in margins
const F = "Arial";
const border = { style: BorderStyle.SINGLE, size: 4, color: "B0B0B0" };
const borders = { top: border, bottom: border, left: border, right: border };

const t = (text, o = {}) => new TextRun({ text, font: F, size: o.size || 21, bold: o.bold, italics: o.italics, color: o.color });
const p = (runs, o = {}) => new Paragraph({ spacing: { after: o.after ?? 90, line: 252 }, alignment: o.align,
  keepNext: o.keepNext, children: Array.isArray(runs) ? runs : [t(runs)] });
const h1 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: s, font: F })] });
const h2 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: s, font: F })] });
const bullet = (runs) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 40, line: 252 },
  children: Array.isArray(runs) ? runs : [t(runs)] });

function cell(text, width, o = {}) {
  const runs = Array.isArray(text) ? text : [new TextRun({ text, font: o.mono ? "Courier New" : F, size: o.size || 19, bold: o.bold })];
  return new TableCell({ width: { size: width, type: WidthType.DXA }, borders,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ spacing: { after: 0 }, children: runs })] });
}
function table(widths, rows, headerFill = "E8EEF4") {
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({ tableHeader: i === 0,
      children: r.map((c, j) => cell(c, widths[j], { bold: i === 0, fill: i === 0 ? headerFill : undefined })) })) });
}
// placeholder box for evidence the student must paste in (never pre-filled with invented output)
function box(text) {
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [
    new TableCell({ width: { size: W, type: WidthType.DXA }, borders,
      shading: { fill: "FFF6D6", type: ShadingType.CLEAR, color: "auto" }, margins: { top: 60, bottom: 60, left: 110, right: 110 },
      children: [new Paragraph({ spacing: { after: 0 }, children: [new TextRun({ text, font: F, size: 19, italics: true })] })] })] })] });
}
function code(lines) {
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [
    new TableCell({ width: { size: W, type: WidthType.DXA }, borders,
      shading: { fill: "F4F4F4", type: ShadingType.CLEAR, color: "auto" }, margins: { top: 60, bottom: 60, left: 110, right: 110 },
      children: lines.map(l => new Paragraph({ spacing: { after: 0 }, children: [new TextRun({ text: l, font: "Courier New", size: 17 })] })) })] })] });
}
const gap = () => new Paragraph({ spacing: { after: 60 }, children: [] });

const kids = [
  new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: "Building a Knowledge Assistant Bot", font: F, size: 36, bold: true })] }),
  p([t("MCP \u2022 RAG \u2022 ReAct Agents \u2014 \u201CThe Wandering Kettle\u201D caf\u00E9    ", { color: "555555" }),
     t("Urooj Baloch  |  [roll number]  |  AI Engineering practical assignment", { color: "555555" })], { after: 120 }),

  h1("1. Overview and architecture"),
  p("The assistant answers questions about a fictional caf\u00E9 from seven text documents. It extends the starter repository t-ishii66/mcp-rag-from-scratch: documents are embedded into ChromaDB (Part A), retrieval is exposed as MCP tools (Part B), a local LLM calls those tools (Part C), and a hand-written ReAct loop lets the LLM use several tools before answering (Part D). Everything runs locally: Ollama (LLM, default qwen3:1.7b), intfloat/multilingual-e5-small (embeddings), ChromaDB, MCP Python SDK v2, no API keys."),
  code(["question -> ReAct loop (LLM decides) -> MCP client --JSON-RPC/stdio--> MCP server",
        "MCP server tools: search | list_documents | get_document -> ChromaDB + E5 (the search happens here)",
        "tool result (observation) -> back into the loop history -> next LLM decision or final answer"]),
  gap(),
  p([t("Files: ", { bold: true }), t("original starter code is unchanged except config.py, indexer.py and server/main.py (embedding factory, chunked indexing, search topic filter). New: chunking.py, embeddings.py, src/agent/* (react_agent.py is the loop), scripts/*, tests, README. Full list in README.md.")]),

  h1("2. Part A \u2014 RAG pipeline"),
  p([t("Pipeline. ", { bold: true }), t("Source files are read from data/documents; the E5 model converts each text to a 384-dimensional vector (documents get the \u201Cpassage:\u201D prefix, queries \u201Cquery:\u201D); ChromaDB stores vector + text + metadata; a question is embedded the same way and ChromaDB returns the K nearest vectors by cosine distance (smaller = closer).")]),
  p([t("Roles. ", { bold: true }), t("The embedding model maps meaning to numbers; the vector database stores and indexes them; similarity search finds nearest vectors; top-K sets how many passages are returned (low K misses answers, high K adds noise and cost).")]),
  p([t("Semantic vs keyword. ", { bold: true }), t("Query: \u201C[query from your run]\u201D shares no words with the answer text, so exact keyword matching returns [result], while vector search returns [result].")]),
  box("[INSERT from results/local/part_a_retrieval.txt, section [7]: the semantic-vs-keyword example. Use only an example your run supports.]"),
  gap(),
  p([t("Retrieval tests (8 questions, baseline = one document per file, top-K 3). ", { bold: true }), t("Each question, the retrieved file(s) and a one-line relevance verdict:")]),
  box("[INSERT screenshot/terminal output: section [4] of part_a_retrieval_eval.py, plus your relevance assessment for A1\u2013A8.]"),
  gap(),
  p([t("Improvement. ", { bold: true }), t("The baseline embeds a whole file, so one vector averages unrelated topics and the LLM receives ~1.5 kB of mostly irrelevant text. The files have ALL-CAPS section headings, so I index one chunk per section (35 chunks) with metadata (source, topic, section, position), add a metadata filter (topic) to the search tool, and compare top-K 1 and 3.")]),
  table([3600, 1500, 1500, 1500, 1502], [
    ["Configuration (8 questions)", "Top-1 correct", "Hit@K", "MRR", "Avg context chars"],
    ["Baseline, whole file, K=3", "[ ]", "[ ]", "[ ]", "[ ]"],
    ["Chunked, K=3", "[ ]", "[ ]", "[ ]", "[ ]"],
    ["Chunked, K=1", "[ ]", "[ ]", "[ ]", "[ ]"],
    ["Chunked, K=3 + topic filter (upper bound*)", "[ ]", "[ ]", "[ ]", "[ ]"]]),
  p([t("*filter chosen from the known answer; in the agent the LLM must choose it. Fill the table from section [6] of the script output and state honestly what improved and what did not.", { italics: true, size: 18 })], { after: 60 }),

  h1("3. Part B \u2014 Retrieval through MCP"),
  p([t("Raw JSON-RPC (stdio, one JSON object per line). ", { bold: true }), t("(1) initialize: the client sends its protocol version and capabilities; the server replies with its version, capabilities (tools) and serverInfo; (2) notifications/initialized: a notification (no id, no reply) completing the handshake; (3) tools/list: the client discovers each tool\u2019s name, description and JSON-Schema inputSchema; (4) tools/call: the client invokes a tool by name with arguments. Server = src/server/main.py (MCPServer with tools search, list_documents, get_document); client = ClientSession in the SDK version, or my hand-written reader/writer in scripts/part_b_mcp_demo.py.")]),
  p([t("Traced call (sanitized; text shortened). ", { bold: true }), t("client \u2192 server, then server \u2192 client; the SDK performs the same exchange behind session.call_tool():")], { keepNext: true }),
  code(['{"jsonrpc":"2.0","id":3,"method":"tools/call",',
        ' "params":{"name":"search","arguments":{"query":"Can I bring my dog?","top_k":2}}}',
        '{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text",',
        ' "text":"[1] source: faq.txt, section: \u2026 (distance: \u2026)\\n\u2026"}],"isError":false}}']),
  gap(),
  box("[INSERT screenshot: raw JSON-RPC run (initialize \u2192 tools/list \u2192 tools/call) and the SDK run listing three tools.]"),
  gap(),
  p([t("MCP is not the search. ", { bold: true }), t("MCP only standardizes how a client discovers and invokes a tool: any MCP client can list these tools and call them without knowing about ChromaDB. The document search is the Python function search() (embed query, nearest-neighbour query, format text). Replacing ChromaDB would not change the MCP interface. Observed detail: an unknown tool name returns a normal result with isError:true, not a JSON-RPC error object, so the agent treats isError as a tool failure.")]),

  h1("4. Part C \u2014 LLM + RAG"),
  p([t("Sequence: ", { bold: true }), t("user question \u2192 LLM sees the tool list and decides to call search(query) \u2192 the application validates the call and sends tools/call over MCP \u2192 ChromaDB passages come back as text \u2192 the passages are appended to the conversation with an \u201Canswer ONLY from this result\u201D reminder \u2192 the LLM writes an answer with [source: file] citations.")]),
  p([t("Hallucination safeguards. ", { bold: true }), t("System prompt (no outside knowledge; fixed sentence when the answer is absent); if the LLM skips or botches the tool call the application forces a search (flagged); citations are checked against what was actually retrieved; an optional distance gate exists but is off until calibrated on real distances.")]),
  box("[INSERT: 5 questions C1\u2013C5 (menu/prices, allergies, hours, FAQ/animals, FAQ/payment) with tool decision, sources and answer; then C6 \u201CDo you offer home delivery?\u201D and C7 \u201CIs the caf\u00E9 wheelchair accessible?\u201D \u2014 state whether the assistant said the information is unavailable. If it fabricated, name the safeguard you would add.]"),
  gap(),

  h1("5. Part D \u2014 Iterative ReAct agent"),
  p([t("Design. ", { bold: true }), t("react_agent.py implements the loop by hand (no agent framework): while steps < MAX_STEPS (env, default 6): the LLM sees the full history and either requests a tool call or answers; the application \u2014 not the LLM \u2014 validates and executes the call over MCP; the result is appended to the history and the loop repeats. ")]),
  bullet([t("Reasoning/decision: ", { bold: true }), t("llm.decide(messages, tools) (the model\u2019s reasoning text is recorded in the trace).")]),
  bullet([t("Action: ", { bold: true }), t("ToolExecutor.execute() \u2014 JSON/schema validation, then MCP tools/call.")]),
  bullet([t("Observation: ", { bold: true }), t("the tool result (or error text) appended as a tool message, read by the LLM on the next iteration.")]),
  p([t("Safeguards in code: ", { bold: true }), t("MAX_STEPS then a safe-stop message; invalid tool names, malformed or invalid arguments, tool exceptions and timeouts return as observations so the model can recover; identical repeated calls are not re-executed; an answer is refused until retrieval returned evidence; the answer must have CONFIRMED / NOT CONFIRMED sections; cited files must have appeared in a tool result.")], { after: 80 }),
  p([t("One-shot vs ReAct. ", { bold: true }), t("A one-shot call (Part C) retrieves once and answers; if the single query missed part of a multi-part question it cannot notice. In ReAct each observation feeds the next decision, so the agent can retrieve for outdoor seating/animals, then food, then allergies, and stop only when the evidence covers the question.")]),
  p([t("Challenge trace. ", { bold: true }), t("\u201CI\u2019m planning to visit the caf\u00E9 with my cat\u2026\u201D \u2014 the documents mention dogs on the terrace and assistance animals only; the cat policy must therefore be reported as NOT CONFIRMED.")], { keepNext: true }),
  table([700, 2300, 2400, 2300, 1902], [
    ["Iter.", "LLM-selected tool + arguments", "Tool result (summary)", "Reasoning / next decision", "Why another call / stop"],
    ["1", "[ ]", "[ ]", "[ ]", "[ ]"],
    ["2", "[ ]", "[ ]", "[ ]", "[ ]"],
    ["3", "[ ]", "[ ]", "[ ]", "[ ]"],
    ["\u2026", "[ ]", "[ ]", "[ ]", "[ ]"]]),
  gap(),
  box("[INSERT screenshot: results/local/part_d_challenge.txt (full trace and final answer with CONFIRMED vs NOT CONFIRMED). Also the single-question run (stops after one call) and the MAX_STEPS=2 safe stop.]"),
  gap(),
  p([t("Limitation and improvement. ", { bold: true }), t("[Choose one you observed.] Example: a small local model may choose poor queries or stop before covering every sub-question. Mitigation: use a larger model, have the agent first list the sub-questions and tick them off before answering, and verify each cited claim against its source. Also: the citation check proves a file appeared in a result, not that it supports the claim; context grows with each observation (summarise older observations).")]),

  h1("6. Testing summary"),
  p("Automated: 56 tests (chunking, validation, ReAct logic with a scripted LLM, the real MCP server over stdio with a test-double embedder, one-shot RAG flow, and the real Ollama client against a fake Ollama server) pass; a mutation check confirmed the tests detect a broken MAX_STEPS and disabled validation. These verify plumbing and loop logic only. Results from the real E5 model and the real LLM are the screenshots above; anything not shown there was not tested."),
  table([1300, 3900, 2600, 1802], [
    ["Test", "Input", "Expected", "Result"],
    ["Challenge", "cat / terrace / food / allergy request", "\u22653 iterations, cat policy NOT CONFIRMED", "[ ]"],
    ["Missing info", "Do you offer home delivery?", "states information unavailable", "[ ]"],
    ["MAX_STEPS", "challenge with MAX_STEPS=2", "safe stop message", "[ ]"],
    ["Bad tool / args", "scripted LLM (offline demo)", "reported as observation; agent recovers", "verified (offline)"]]),
];

const doc = new Document({
  styles: { default: { document: { run: { font: F, size: 21 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: F, size: 26, bold: true, color: "1F3A5F" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: F, size: 23, bold: true }, paragraph: { spacing: { before: 120, after: 60 }, keepNext: true, outlineLevel: 1 } }] },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1080, bottom: 1080, left: 1152, right: 1152 } } }, children: kids }]
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync("Assignment_Report.docx", b); console.log("written"); });
