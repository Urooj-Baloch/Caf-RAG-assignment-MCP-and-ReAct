"""
PART B - MCP over raw JSON-RPC, and with the official SDK.

    python scripts/part_b_mcp_demo.py raw     # hand-written JSON-RPC over stdio (no SDK)
    python scripts/part_b_mcp_demo.py sdk     # the same server through the official SDK client
    python scripts/part_b_mcp_demo.py both

What this shows (assignment items 6-11):
  * the initialize exchange, then notifications/initialized
  * tools/list  -> the client DISCOVERS what the server offers (names + JSON Schemas)
  * tools/call  -> the client INVOKES a tool by name with arguments
  * three tools exposed by the server: search, list_documents, get_document
  * the JSON-RPC error shape for a bad call
  * a sanitized copy of the trace is saved for the report

Remember: MCP only standardizes discovery and invocation. The vector search
itself happens inside the server's `search` function (ChromaDB + embeddings).
"""

import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, Report, backend_banner

PROTOCOL_VERSION = "2025-06-18"   # same version the starter's step 02 announces
STARTUP_TIMEOUT = 180             # the first start loads the embedding model


def server_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def sanitize(obj, limit: int = 160):
    """Shorten long strings so a trace fits in a report. Structure is untouched."""
    if isinstance(obj, str):
        return obj if len(obj) <= limit else obj[:limit] + f"…[{len(obj) - limit} more chars]"
    if isinstance(obj, dict):
        return {k: sanitize(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v, limit) for v in obj]
    return obj


class RawClient:
    """The whole MCP stdio transport: one JSON object per line, in each direction."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "server.main"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=server_env())
        self._lines: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.trace: list[dict] = []
        self._next_id = 0

    def _pump(self) -> None:
        for line in self.proc.stdout:
            self._lines.put(line)

    def send(self, message: dict, label: str) -> None:
        self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        self.trace.append({"direction": "client -> server", "label": label, "message": message})

    def request(self, method: str, params: dict | None, label: str, timeout: float = 60) -> dict:
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg, label)
        while True:                      # skip anything that is not our response
            raw = self._lines.get(timeout=timeout)
            reply = json.loads(raw)
            if reply.get("id") == self._next_id:
                self.trace.append({"direction": "server -> client", "label": label, "message": reply})
                return reply

    def notify(self, method: str, label: str) -> None:
        self.send({"jsonrpc": "2.0", "method": method}, label)   # no id => no response

    def close(self) -> None:
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def run_raw(r: Report) -> list[dict]:
    r.say("\n" + "=" * 78 + "\nRAW JSON-RPC (no SDK): every line below really crosses the pipe\n" + "=" * 78)
    c = RawClient()
    try:
        def show(label):
            for t in c.trace[-2:] if label else []:
                pass

        steps = [
            ("1. initialize (handshake: agree on protocol version + capabilities)",
             lambda: c.request("initialize", {
                 "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                 "clientInfo": {"name": "raw-client", "version": "0.1"}},
                 "initialize", timeout=STARTUP_TIMEOUT)),
            ("2. notifications/initialized (a notification: no id, no reply)",
             lambda: c.notify("notifications/initialized", "initialized")),
            ("3. tools/list (DISCOVERY: what can this server do?)",
             lambda: c.request("tools/list", {}, "tools/list")),
            ("4. tools/call search (INVOCATION: run a tool by name)",
             lambda: c.request("tools/call", {"name": "search", "arguments": {
                 "query": "Can I bring my dog?", "top_k": 2}}, "tools/call search", timeout=120)),
            ("5. tools/call list_documents (a second tool, no arguments)",
             lambda: c.request("tools/call", {"name": "list_documents", "arguments": {}}, "tools/call list_documents")),
            ("6. tools/call with an unknown tool name (what an error looks like)",
             lambda: c.request("tools/call", {"name": "no_such_tool", "arguments": {}}, "tools/call error")),
        ]
        for title, action in steps:
            before = len(c.trace)
            action()
            r.say(f"\n{title}")
            for t in c.trace[before:]:
                r.say(f"  {t['direction']}: {json.dumps(sanitize(t['message']), ensure_ascii=False)}")
        return c.trace
    finally:
        c.close()


async def run_sdk(r: Report) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    r.say("\n" + "=" * 78 + "\nMCP SDK client (official `mcp` package)\n" + "=" * 78)
    params = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=server_env())
    # SERVER = the child process running src/server/main.py (an MCPServer with 3 @mcp.tool functions)
    # CLIENT = this code: ClientSession speaks JSON-RPC for us
    async with stdio_client(params, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            r.say(f"initialize -> server '{init.server_info.name}', protocol {init.protocol_version}")

            tools = (await session.list_tools()).tools
            r.say(f"tools/list -> {len(tools)} tools exposed by the server:")
            for t in tools:
                first = (t.description or "").strip().splitlines()[0]
                r.say(f"  - {t.name}: {first}")
                r.say(f"      inputSchema: {json.dumps(t.input_schema, ensure_ascii=False)}")

            r.say("\nTRACE of one tool call (client -> server -> client):")
            args = {"query": "Can I bring my dog?", "top_k": 2}
            r.say(f"  [client] session.call_tool('search', {args})")
            r.say("  [client] SDK serialises this to JSON-RPC 'tools/call' and writes a line to the server's stdin")
            r.say("  [server] MCPServer routes the request to the Python function search(query, top_k, topic)")
            r.say("  [server] search() embeds the query, asks ChromaDB for the nearest passages, formats text")
            result = await session.call_tool("search", args)
            r.say("  [server] returns the text as JSON-RPC result.content[0].text")
            text = result.content[0].text
            r.say(f"  [client] is_error={result.is_error}; text ({len(text)} chars) begins:")
            for line in text.splitlines()[:6]:
                r.say(f"      {line}")

            r.say("\nSecond tool:")
            docs = await session.call_tool("list_documents", {})
            r.say(f"  list_documents -> {docs.content[0].text.splitlines()}")
            doc = await session.call_tool("get_document", {"name": "faq.txt"})
            r.say(f"  get_document('faq.txt') -> {len(doc.content[0].text)} chars, starts: {doc.content[0].text[:60]!r}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "local"
    r = Report(backend_banner())
    if mode in ("raw", "both"):
        trace = run_raw(r)
        out.mkdir(parents=True, exist_ok=True)
        (out / "part_b_raw_trace_sanitized.json").write_text(
            json.dumps(sanitize(trace), indent=2, ensure_ascii=False), encoding="utf-8")
    if mode in ("sdk", "both"):
        asyncio.run(run_sdk(r))
    r.save(out / f"part_b_{mode}.txt")
    r.say(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
