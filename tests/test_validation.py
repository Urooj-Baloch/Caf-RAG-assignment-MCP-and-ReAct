"""Argument validation (Part D req. 19)."""

from agent.validation import parse_arguments, validate_arguments

SCHEMA = {"type": "object",
          "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
          "required": ["query"]}


def test_parse_dict_json_string_and_garbage():
    assert parse_arguments({"a": 1}) == ({"a": 1}, None)
    assert parse_arguments('{"a": 1}') == ({"a": 1}, None)
    assert parse_arguments(None) == ({}, None)
    args, err = parse_arguments("{not json")
    assert args is None and "not valid JSON" in err
    args, err = parse_arguments("[1, 2]")
    assert args is None
    args, err = parse_arguments(42)
    assert args is None


def test_valid_call():
    cleaned, errors = validate_arguments(SCHEMA, {"query": "dogs", "top_k": 3})
    assert errors == [] and cleaned == {"query": "dogs", "top_k": 3}


def test_missing_required_and_unknown_argument():
    _, errors = validate_arguments(SCHEMA, {"top_k": 3, "colour": "red"})
    assert any("missing required argument 'query'" in e for e in errors)
    assert any("unknown argument 'colour'" in e for e in errors)


def test_safe_coercion_and_rejection():
    cleaned, errors = validate_arguments(SCHEMA, {"query": "x", "top_k": "3"})
    assert errors == [] and cleaned["top_k"] == 3
    _, errors = validate_arguments(SCHEMA, {"query": "x", "top_k": "many"})
    assert errors
    _, errors = validate_arguments(SCHEMA, {"query": ["not", "a", "string"]})
    assert errors
    _, errors = validate_arguments(SCHEMA, {"query": "x", "top_k": True})
    assert errors      # a boolean is not an integer
