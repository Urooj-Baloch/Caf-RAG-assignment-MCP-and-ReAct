"""
Tool execution with validation and error classification (Part D, req. 17 + 19).

The LLM only *requests* a tool call. This executor is the application code that
validates the request and, only if it is valid, actually runs the tool through
MCP. Every failure becomes an ActionRecord whose text is fed back to the LLM as
an observation, so the model can recover instead of the program crashing.
"""

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

from agent.validation import parse_arguments, validate_arguments

# status values
OK = "ok"
TOOL_ERROR = "tool_error"
INVALID_TOOL = "invalid_tool"
MALFORMED_ARGS = "malformed_arguments"
INVALID_ARGS = "invalid_arguments"
DUPLICATE = "duplicate"
SKIPPED = "skipped"

_DISTANCE_RE = re.compile(r"\(distance:\s*([0-9.]+)\)")


@dataclass
class ActionRecord:
    tool: str
    arguments: Any
    status: str
    observation: str  # exactly what the LLM will see


class ToolExecutor:
    def __init__(self, toolbox, max_observation_chars: int = 6000,
                 max_distance: float | None = None) -> None:
        self.toolbox = toolbox
        self.max_chars = max_observation_chars
        # Optional relevance gate for search results (see README: must be calibrated
        # with the real embedding model; disabled by default).
        self.max_distance = max_distance

    def _spec(self, name: str):
        return next((t for t in self.toolbox.tools if t.name == name), None)

    def call_key(self, name: str, raw_arguments: Any) -> str:
        """
        Canonical identity of a call, used to detect identical repeats. Computed
        from the *validated* arguments so {"top_k": "2"} and {"top_k": 2}, or
        "Dogs" and " dogs ", count as the same call.
        """
        args, err = parse_arguments(raw_arguments)
        spec = self._spec(name)
        if args is not None and spec is not None:
            cleaned, errors = validate_arguments(spec.input_schema, args)
            if not errors:
                args = cleaned
        if args is None:
            return f"{name}:{raw_arguments!r}"
        norm = {k: (v.strip().lower() if isinstance(v, str) else v) for k, v in args.items()}
        return f"{name}:{json.dumps(norm, sort_keys=True, default=str)}"

    async def execute(self, name: str, raw_arguments: Any) -> ActionRecord:
        spec = self._spec(name)
        if spec is None:
            valid = ", ".join(t.name for t in self.toolbox.tools)
            return ActionRecord(name, raw_arguments, INVALID_TOOL,
                                f"ERROR: there is no tool named '{name}'. "
                                f"Available tools: {valid}.")

        arguments, parse_err = parse_arguments(raw_arguments)
        if parse_err:
            return ActionRecord(name, raw_arguments, MALFORMED_ARGS,
                                f"ERROR: could not use the arguments for '{name}': "
                                f"{parse_err}. Call it again with a valid JSON object.")

        cleaned, errors = validate_arguments(spec.input_schema, arguments)
        if errors:
            required = spec.input_schema.get("required", [])
            return ActionRecord(name, arguments, INVALID_ARGS,
                                f"ERROR: invalid arguments for '{name}': "
                                f"{'; '.join(errors)}. Required: {required}. "
                                "Fix the arguments and call it again.")

        try:
            result = await self.toolbox.call(name, cleaned)
        except asyncio.TimeoutError:
            return ActionRecord(name, cleaned, TOOL_ERROR,
                                f"ERROR: tool '{name}' timed out.")
        except Exception as exc:  # transport failure, server crash, ...
            return ActionRecord(name, cleaned, TOOL_ERROR,
                                f"ERROR: tool '{name}' failed: {type(exc).__name__}: {exc}")

        if not result.ok:
            return ActionRecord(name, cleaned, TOOL_ERROR,
                                f"ERROR: tool '{name}' reported an error: {result.text}")

        text = result.text
        if name == "search" and self.max_distance is not None:
            distances = [float(d) for d in _DISTANCE_RE.findall(text)]
            if distances and min(distances) > self.max_distance:
                text = ("No sufficiently relevant passages were found for this query "
                        f"(closest distance {min(distances):.2f} > {self.max_distance}).")
        if len(text) > self.max_chars:
            text = text[: self.max_chars] + "\n[... truncated ...]"
        return ActionRecord(name, cleaned, OK, text)
