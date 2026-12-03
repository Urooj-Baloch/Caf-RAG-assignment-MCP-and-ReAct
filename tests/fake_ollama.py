"""
A fake Ollama HTTP server speaking the real /api/chat and /api/tags wire format.

It lets the REAL `ollama` Python library, OllamaLLM and the real scripts run
without a model. It scripts the "LLM": it asks for N tool calls, then answers.
It proves the client side works (request/response shapes, message formats,
think fallback, error handling). It says nothing about real model quality.

Standalone:  python tests/fake_ollama.py --port 11500 --calls 3
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALL_PLAN = [
    {"query": "outdoor terrace animals pets", "topic": "faq"},
    {"query": "food menu sandwiches", "topic": "menu"},
    {"query": "allergy nuts dairy", "topic": "allergy"},
]
FINAL_AGENT = ("CONFIRMED:\n- Dogs are welcome on the terrace [source: faq.txt]\n"
               "NOT CONFIRMED:\n- Whether cats are allowed")
FINAL_RAG = "Dogs are welcome on the terrace [source: faq.txt]"


class FakeOllama:
    def __init__(self, calls: int = 3, port: int = 0, final: str | None = None) -> None:
        self.calls, self.final, self.requests = calls, final, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep test output quiet
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith("/api/tags"):
                    self._send(200, {"models": [{"model": "qwen3:1.7b", "name": "qwen3:1.7b"}]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                model = body.get("model", "")
                if model == "missing-model":
                    return self._send(404, {"error": f"model '{model}' not found"})
                if model == "nothink" and body.get("think"):
                    return self._send(400, {"error": '"nothink" does not support thinking'})
                tools = body.get("tools")
                n_tool_msgs = sum(1 for m in body["messages"] if m["role"] == "tool")
                if tools and n_tool_msgs < outer.calls:
                    args = CALL_PLAN[n_tool_msgs % len(CALL_PLAN)]
                    msg = {"role": "assistant", "content": f"Thought: I still need information (step {n_tool_msgs + 1}).",
                           "thinking": "reasoning text from the thinking channel",
                           "tool_calls": [{"function": {"name": "search", "arguments": args}}]}
                elif model == "inline-think":
                    msg = {"role": "assistant", "content": "<think>hidden reasoning</think>Visible answer"}
                else:
                    text = outer.final or (FINAL_AGENT if tools else FINAL_RAG)
                    msg = {"role": "assistant", "content": text}
                self._send(200, {"model": model, "created_at": "2026-01-01T00:00:00Z",
                                 "message": msg, "done": True, "done_reason": "stop"})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def start(self) -> "FakeOllama":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--calls", type=int, default=3)
    a = ap.parse_args()
    f = FakeOllama(a.calls, a.port).start()
    print(f"fake Ollama on {f.url} (asks for {a.calls} tool calls, then answers)", flush=True)
    threading.Event().wait()
