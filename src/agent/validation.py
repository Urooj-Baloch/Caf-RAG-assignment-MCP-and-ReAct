"""
Argument validation for tool calls (Part D, requirement 19).

The LLM proposes tool arguments; the application must not trust them.
These helpers turn whatever the model produced into a clean dict or a list of
human-readable errors that can be fed back to the model as an observation.

Pure Python, no MCP or model needed, so it is unit tested directly.
"""

import json
from typing import Any

_JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def parse_arguments(raw: Any) -> tuple[dict | None, str | None]:
    """
    Accept what an LLM may return for `arguments`: a dict, a JSON string, or None.
    Returns (arguments, error). Exactly one of them is None.
    """
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, f"arguments are not valid JSON ({exc.msg})"
        if not isinstance(parsed, dict):
            return None, "arguments must be a JSON object"
        return parsed, None
    return None, f"arguments must be an object, got {type(raw).__name__}"


def _coerce(value: Any, expected: str | None) -> tuple[Any, str | None]:
    """Coerce obvious near-misses (e.g. "3" for an integer); reject the rest."""
    if expected is None or expected not in _JSON_TYPES:
        return value, None  # no usable type information: let the tool decide
    if expected == "integer":
        if isinstance(value, bool):
            return value, "expected an integer, got a boolean"
        if isinstance(value, int):
            return value, None
        if isinstance(value, float) and value.is_integer():
            return int(value), None
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip()), None
        return value, f"expected an integer, got {value!r}"
    if expected == "number":
        if isinstance(value, bool):
            return value, "expected a number, got a boolean"
        if isinstance(value, (int, float)):
            return value, None
        try:
            return float(value), None
        except (TypeError, ValueError):
            return value, f"expected a number, got {value!r}"
    if expected == "boolean":
        if isinstance(value, bool):
            return value, None
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true", None
        return value, f"expected a boolean, got {value!r}"
    if not isinstance(value, _JSON_TYPES[expected]):
        return value, f"expected {expected}, got {type(value).__name__}"
    return value, None


def validate_arguments(schema: dict, arguments: dict) -> tuple[dict, list[str]]:
    """
    Check `arguments` against a tool's JSON Schema (the MCP inputSchema).

    Returns (cleaned_arguments, errors). If errors is non-empty the call must
    not be executed.
    """
    properties = schema.get("properties", {}) or {}
    required = schema.get("required", []) or []
    errors: list[str] = []
    cleaned: dict = {}

    for name in required:
        if name not in arguments:
            errors.append(f"missing required argument '{name}'")

    for name, value in arguments.items():
        if name not in properties:
            errors.append(
                f"unknown argument '{name}' (allowed: {', '.join(properties) or 'none'})"
            )
            continue
        coerced, err = _coerce(value, properties[name].get("type"))
        if err:
            errors.append(f"argument '{name}': {err}")
        else:
            cleaned[name] = coerced

    return cleaned, errors
