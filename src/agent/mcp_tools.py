"""
MCP client wrapper (Parts C and D).

Starts the MCP server as a child process (stdio transport), performs the MCP
initialize handshake, discovers tools with tools/list, and exposes
`call(name, arguments)` which sends tools/call. This is the ONLY place in the
agent code that speaks MCP.
"""

import asyncio
import os
import subprocess
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SRC_DIR = Path(__file__).resolve().parent.parent


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict


@dataclass
class ToolResult:
    ok: bool
    text: str


def to_ollama_tools(specs: list[ToolSpec]) -> list[dict]:
    """Repack MCP tool definitions into the shape Ollama expects."""
    return [
        {"type": "function",
         "function": {"name": s.name, "description": s.description,
                      "parameters": s.input_schema}}
        for s in specs
    ]


class MCPToolbox:
    """An open connection to the café MCP server."""

    def __init__(self, command: str | None = None, args: list[str] | None = None,
                 env: dict | None = None, timeout_s: float = 60.0) -> None:
        # Run with the current interpreter so no `uv` is required, and put src/ on
        # PYTHONPATH so `python -m server.main` works without installing the package.
        env = dict(env if env is not None else os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(SRC_DIR)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        self._params = StdioServerParameters(
            command=command or sys.executable,
            args=args or ["-m", "server.main"],
            env=env,
        )
        self.timeout_s = timeout_s
        self.tools: list[ToolSpec] = []
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None

    async def __aenter__(self) -> "MCPToolbox":
        # Server logs go to stderr; hide them unless debugging.
        errlog = sys.stderr if os.environ.get("RAG_DEBUG") else subprocess.DEVNULL
        read, write = await self._stack.enter_async_context(
            stdio_client(self._params, errlog=errlog)
        )
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()                       # MCP initialize handshake
        listed = await self._session.list_tools()              # tools/list
        self.tools = [
            ToolSpec(t.name, t.description or "", t.input_schema) for t in listed.tools
        ]
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def call(self, name: str, arguments: dict) -> ToolResult:
        """Send tools/call. Raises on transport errors/timeouts; flags tool errors."""
        assert self._session is not None, "use `async with MCPToolbox()`"
        result = await asyncio.wait_for(
            self._session.call_tool(name, arguments), timeout=self.timeout_s
        )
        text = "\n".join(
            getattr(block, "text", "") for block in result.content
        ).strip()
        return ToolResult(ok=not result.is_error, text=text)
