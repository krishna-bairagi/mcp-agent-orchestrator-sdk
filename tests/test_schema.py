"""Tests for zero-dependency JSON Schema validation of MCP tool arguments."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from mcp_orchestrator.schema import (
    SchemaValidationError,
    collect_validation_errors,
    extract_json_schema,
    validate_tool_arguments,
)


def test_bool_rejected_as_integer_and_number() -> None:
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
        },
        "required": ["count", "ratio", "flag"],
    }

    assert validate_tool_arguments({"count": 3, "ratio": 1.5, "flag": True}, schema) == {
        "count": 3,
        "ratio": 1.5,
        "flag": True,
    }

    with pytest.raises(SchemaValidationError) as exc_info:
        validate_tool_arguments({"count": True, "ratio": False, "flag": True}, schema)

    paths = {e.path for e in exc_info.value.errors}
    assert paths == {"$.count", "$.ratio"}
    assert all(e.keyword == "type" for e in exc_info.value.errors)


def test_union_types_and_non_finite_floats() -> None:
    schema = {
        "type": "object",
        "properties": {
            "cursor": {"type": ["string", "null"]},
            "score": {"type": "number"},
        },
    }
    assert validate_tool_arguments({"cursor": None, "score": 0.9}, schema)["cursor"] is None
    assert validate_tool_arguments({"cursor": "abc", "score": 1}, schema)["cursor"] == "abc"

    errs = collect_validation_errors({"cursor": 123, "score": math.nan}, schema)
    assert {(e.path, e.keyword) for e in errs} == {("$.cursor", "type"), ("$.score", "type")}

    inf_errs = collect_validation_errors({"score": math.inf}, schema)
    assert len(inf_errs) == 1 and inf_errs[0].path == "$.score"


def test_enum_and_const_type_awareness() -> None:
    schema = {
        "type": "object",
        "properties": {
            "mode": {"enum": ["fast", 1, False]},
            "version": {"const": 1},
        },
    }
    assert validate_tool_arguments({"mode": 1, "version": 1}, schema)["mode"] == 1
    assert validate_tool_arguments({"mode": False, "version": 1}, schema)["mode"] is False

    # True must NOT match 1 in enum or const; 0 must NOT match False in enum
    errs = collect_validation_errors({"mode": 0, "version": True}, schema)
    assert {(e.path, e.keyword) for e in errs} == {("$.mode", "enum"), ("$.version", "const")}


def test_numeric_bounds_and_multiple_of() -> None:
    schema = {
        "type": "object",
        "properties": {
            "inclusive": {"type": "number", "minimum": 0, "maximum": 10},
            "exclusive": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 10},
            "step": {"type": "number", "multipleOf": 0.5},
        },
    }
    validate_tool_arguments({"inclusive": 0, "exclusive": 0.1, "step": 2.5}, schema)
    validate_tool_arguments({"inclusive": 10, "exclusive": 9.9, "step": 3.0}, schema)

    errs = collect_validation_errors({"inclusive": -0.1, "exclusive": 0, "step": 2.3}, schema)
    assert {(e.path, e.keyword) for e in errs} == {
        ("$.inclusive", "minimum"),
        ("$.exclusive", "exclusiveMinimum"),
        ("$.step", "multipleOf"),
    }

    errs_hi = collect_validation_errors({"inclusive": 10.1, "exclusive": 10}, schema)
    assert {(e.path, e.keyword) for e in errs_hi} == {
        ("$.inclusive", "maximum"),
        ("$.exclusive", "exclusiveMaximum"),
    }


def test_string_array_and_additional_properties() -> None:
    schema = {
        "type": "object",
        "required": ["code", "tags"],
        "additionalProperties": False,
        "properties": {
            "code": {"type": "string", "minLength": 3, "maxLength": 8, "pattern": r"^[A-Z]+_[0-9]+$"},
            "tags": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "uniqueItems": True,
                "items": {"type": "string", "minLength": 2},
            },
            "labels": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
        },
    }

    validate_tool_arguments(
        {"code": "AB_12", "tags": ["ml", "ops"], "labels": {"env": "prod"}},
        schema,
    )

    errs = collect_validation_errors(
        {
            "code": "a",
            "tags": ["ok", "ok", "x", "extra"],
            "labels": {"env": 42},
            "unexpected": True,
        },
        schema,
    )
    found = {(e.path, e.keyword) for e in errs}
    assert ("$.code", "minLength") in found
    assert ("$.code", "pattern") in found
    assert ("$.tags", "maxItems") in found
    assert ("$.tags[1]", "uniqueItems") in found
    assert ("$.tags[2]", "minLength") in found
    assert ("$.labels.env", "type") in found
    assert ("$.unexpected", "additionalProperties") in found


def test_combinators_anyof_oneof_allof_and_nested_paths() -> None:
    schema = {
        "type": "object",
        "properties": {
            "target": {
                "anyOf": [
                    {"type": "string", "pattern": r"^https://"},
                    {"type": "integer", "minimum": 1},
                ]
            },
            "selector": {
                "oneOf": [
                    {"type": "integer", "multipleOf": 3},
                    {"type": "integer", "multipleOf": 5},
                ]
            },
            "orders": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["amount"],
                    "properties": {"amount": {"type": "number", "exclusiveMinimum": 0}},
                },
            },
        },
    }

    validate_tool_arguments(
        {"target": "https://example.com", "selector": 9, "orders": [{"amount": 10}]}, schema
    )

    # 15 matches BOTH oneOf branches -> fails oneOf; orders[1] fails nested required & orders[0].amount fails bound
    errs = collect_validation_errors(
        {"target": "http://bad", "selector": 15, "orders": [{"amount": 0}, {}]},
        schema,
    )
    found = {(e.path, e.keyword) for e in errs}
    assert ("$.target", "anyOf") in found
    assert ("$.selector", "oneOf") in found
    assert ("$.orders[0].amount", "exclusiveMinimum") in found
    assert ("$.orders[1].amount", "required") in found


def test_dataclass_and_optional_pydantic_compat() -> None:
    @dataclass
    class QueryArgs:
        query: str
        limit: int

    schema = {
        "type": "object",
        "required": ["query", "limit"],
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
    }
    assert validate_tool_arguments(QueryArgs(query="agents", limit=5), schema) == {
        "query": "agents",
        "limit": 5,
    }

    pydantic = pytest.importorskip("pydantic")

    class SearchModel(pydantic.BaseModel):
        query: str
        limit: int

    extracted = extract_json_schema(SearchModel)
    assert extracted["type"] == "object"
    result = validate_tool_arguments(SearchModel(query="mcp", limit=3), extracted)
    assert result == {"query": "mcp", "limit": 3}


def test_allof_object_property_counts_and_tuple_items() -> None:
    schema = {
        "type": "object",
        "minProperties": 1,
        "maxProperties": 2,
        "properties": {
            "score": {
                "allOf": [
                    {"type": "number", "minimum": 0},
                    {"type": "number", "maximum": 1},
                ]
            },
            "pair": {
                "type": "array",
                "items": [{"type": "string"}, {"type": "integer"}],
            },
        },
    }
    validate_tool_arguments({"score": 0.75, "pair": ["id", 7]}, schema)

    errs_empty = collect_validation_errors({}, schema)
    assert [(e.path, e.keyword) for e in errs_empty] == [("$", "minProperties")]

    errs_bad = collect_validation_errors({"score": 1.5, "pair": [123, "nope"], "extra": 1}, schema)
    found = {(e.path, e.keyword) for e in errs_bad}
    assert ("$", "maxProperties") in found
    assert ("$.score", "maximum") in found
    assert ("$.pair[0]", "type") in found
    assert ("$.pair[1]", "type") in found
