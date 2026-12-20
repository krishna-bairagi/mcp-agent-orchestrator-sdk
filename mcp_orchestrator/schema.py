"""Zero-dependency JSON Schema validator for MCP tool arguments.

Implements a strict subset of JSON Schema Draft 2020-12 focused on safe,
deterministic validation of LLM tool-call payloads. Notably, Python ``bool``
instances are never accepted as ``integer`` or ``number`` (avoiding Python's
``isinstance(True, int) == True`` pitfall), and ``enum``/``const`` comparisons
are JSON-type-aware so ``True != 1`` and ``False != 0``.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SchemaValidationErrorDetail:
    """Structured single validation failure with JSONPath location."""

    path: str
    message: str
    keyword: str
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "message": self.message,
            "keyword": self.keyword,
        }


class SchemaValidationError(ValueError):
    """Raised when tool arguments fail JSON Schema validation."""

    def __init__(self, errors: list[SchemaValidationErrorDetail]) -> None:
        self.errors: tuple[SchemaValidationErrorDetail, ...] = tuple(errors)
        summary = "; ".join(f"{err.path}: {err.message} [{err.keyword}]" for err in self.errors)
        super().__init__(f"Tool argument schema validation failed ({len(self.errors)} error(s)): {summary}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": "schema_validation_failed",
            "count": len(self.errors),
            "details": [err.to_dict() for err in self.errors],
        }


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        if isinstance(value, float):
            return math.isfinite(value)
        return False
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, Mapping)
    return False


def _is_json_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _json_equal(left: Any, right: Any) -> bool:
    """JSON-type-aware deep equality (prevents ``True == 1`` and ``False == 0``)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if _is_json_number(left) and _is_json_number(right):
        return float(left) == float(right)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left.keys()) != set(right.keys()):
            return False
        return all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and bool(left == right)


def _join_property_path(base: str, key: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        return f"{base}.{key}"
    escaped = key.replace("'", "\\'")
    return f"{base}['{escaped}']"


def _join_index_path(base: str, index: int) -> str:
    return f"{base}[{index}]"


def _validate_node(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
    errors: list[SchemaValidationErrorDetail],
) -> None:
    if not isinstance(schema, Mapping):
        return

    # 1. type
    if "type" in schema:
        expected_type = schema["type"]
        allowed = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        if not any(_matches_type(value, t) for t in allowed):
            actual = _json_type_name(value)
            expected_str = allowed[0] if len(allowed) == 1 else " | ".join(allowed)
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Expected type {expected_str}, got {actual}",
                    keyword="type",
                    value=value,
                )
            )
            # If the fundamental type is wrong, skip type-specific checks to avoid noisy errors,
            # while still checking combinators if explicitly present.
            _validate_combinators(value, schema, path, errors)
            return

    # 2. const
    if "const" in schema and not _json_equal(value, schema["const"]):
        errors.append(
            SchemaValidationErrorDetail(
                path=path,
                message=f"Value must equal constant {schema['const']!r}",
                keyword="const",
                value=value,
            )
        )

    # 3. enum
    if "enum" in schema:
        enum_values = schema["enum"]
        if not any(_json_equal(value, candidate) for candidate in enum_values):
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Value {value!r} is not one of allowed values {list(enum_values)!r}",
                    keyword="enum",
                    value=value,
                )
            )

    # 4. numeric constraints
    if _is_json_number(value):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Value {value} is less than minimum {schema['minimum']}",
                    keyword="minimum",
                    value=value,
                )
            )
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Value {value} is greater than maximum {schema['maximum']}",
                    keyword="maximum",
                    value=value,
                )
            )
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Value {value} must be strictly greater than {schema['exclusiveMinimum']}",
                    keyword="exclusiveMinimum",
                    value=value,
                )
            )
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Value {value} must be strictly less than {schema['exclusiveMaximum']}",
                    keyword="exclusiveMaximum",
                    value=value,
                )
            )
        if "multipleOf" in schema:
            divisor = schema["multipleOf"]
            if _is_json_number(divisor) and divisor > 0:
                ratio = value / divisor
                if not math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9):
                    errors.append(
                        SchemaValidationErrorDetail(
                            path=path,
                            message=f"Value {value} is not a multiple of {divisor}",
                            keyword="multipleOf",
                            value=value,
                        )
                    )

    # 5. string constraints
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"String length {len(value)} is less than minLength {schema['minLength']}",
                    keyword="minLength",
                    value=value,
                )
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"String length {len(value)} exceeds maxLength {schema['maxLength']}",
                    keyword="maxLength",
                    value=value,
                )
            )
        if "pattern" in schema:
            pattern = schema["pattern"]
            if re.search(pattern, value) is None:
                errors.append(
                    SchemaValidationErrorDetail(
                        path=path,
                        message=f"String does not match pattern {pattern!r}",
                        keyword="pattern",
                        value=value,
                    )
                )

    # 6. array constraints
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Array length {len(value)} is less than minItems {schema['minItems']}",
                    keyword="minItems",
                    value=value,
                )
            )
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Array length {len(value)} exceeds maxItems {schema['maxItems']}",
                    keyword="maxItems",
                    value=value,
                )
            )
        if schema.get("uniqueItems") is True:
            seen: list[Any] = []
            for idx, item in enumerate(value):
                if any(_json_equal(item, prev) for prev in seen):
                    errors.append(
                        SchemaValidationErrorDetail(
                            path=_join_index_path(path, idx),
                            message="Array items must be unique",
                            keyword="uniqueItems",
                            value=item,
                        )
                    )
                    break
                seen.append(item)
        if "items" in schema:
            items_schema = schema["items"]
            if isinstance(items_schema, Mapping):
                for idx, item in enumerate(value):
                    _validate_node(item, items_schema, _join_index_path(path, idx), errors)
            elif isinstance(items_schema, list):
                for idx, item in enumerate(value):
                    if idx < len(items_schema) and isinstance(items_schema[idx], Mapping):
                        _validate_node(item, items_schema[idx], _join_index_path(path, idx), errors)

    # 7. object constraints
    if isinstance(value, Mapping):
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Object has {len(value)} properties, fewer than minProperties {schema['minProperties']}",
                    keyword="minProperties",
                    value=value,
                )
            )
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Object has {len(value)} properties, exceeding maxProperties {schema['maxProperties']}",
                    keyword="maxProperties",
                    value=value,
                )
            )
        required_fields = schema.get("required", ())
        for req_key in required_fields:
            if req_key not in value:
                errors.append(
                    SchemaValidationErrorDetail(
                        path=_join_property_path(path, req_key),
                        message=f"Missing required property {req_key!r}",
                        keyword="required",
                    )
                )

        properties = schema.get("properties", {})
        for key, prop_val in value.items():
            prop_path = _join_property_path(path, str(key))
            if key in properties:
                _validate_node(prop_val, properties[key], prop_path, errors)
            elif "additionalProperties" in schema:
                addl = schema["additionalProperties"]
                if addl is False:
                    errors.append(
                        SchemaValidationErrorDetail(
                            path=prop_path,
                            message=f"Additional property {key!r} is not allowed",
                            keyword="additionalProperties",
                            value=prop_val,
                        )
                    )
                elif isinstance(addl, Mapping):
                    _validate_node(prop_val, addl, prop_path, errors)

    # 8. combinators
    _validate_combinators(value, schema, path, errors)


def _validate_combinators(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
    errors: list[SchemaValidationErrorDetail],
) -> None:
    if "allOf" in schema:
        for subschema in schema["allOf"]:
            _validate_node(value, subschema, path, errors)

    if "anyOf" in schema:
        subschemas = schema["anyOf"]
        matched = False
        for subschema in subschemas:
            sub_errors: list[SchemaValidationErrorDetail] = []
            _validate_node(value, subschema, path, sub_errors)
            if not sub_errors:
                matched = True
                break
        if not matched:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Value did not match any of the {len(subschemas)} schemas in anyOf",
                    keyword="anyOf",
                    value=value,
                )
            )

    if "oneOf" in schema:
        subschemas = schema["oneOf"]
        match_count = 0
        for subschema in subschemas:
            sub_errors = []
            _validate_node(value, subschema, path, sub_errors)
            if not sub_errors:
                match_count += 1
        if match_count != 1:
            errors.append(
                SchemaValidationErrorDetail(
                    path=path,
                    message=f"Value must match exactly one schema in oneOf, matched {match_count}",
                    keyword="oneOf",
                    value=value,
                )
            )


def normalize_arguments(arguments: Any) -> dict[str, Any]:
    """Normalize dict, Pydantic v2 model, or dataclass into a plain dict."""
    if hasattr(arguments, "model_dump") and callable(arguments.model_dump):
        dumped = arguments.model_dump()
        if isinstance(dumped, dict):
            return dumped
    if dataclasses.is_dataclass(arguments) and not isinstance(arguments, type):
        return dataclasses.asdict(arguments)
    if isinstance(arguments, Mapping):
        return dict(arguments)
    raise SchemaValidationError(
        [
            SchemaValidationErrorDetail(
                path="$",
                message=f"Expected object/dict for tool arguments, got {_json_type_name(arguments)}",
                keyword="type",
                value=arguments,
            )
        ]
    )


def extract_json_schema(schema_or_model: Any) -> dict[str, Any]:
    """Extract a JSON Schema dict from a raw dict or Pydantic v2 model class."""
    if isinstance(schema_or_model, Mapping):
        return dict(schema_or_model)
    if hasattr(schema_or_model, "model_json_schema") and callable(schema_or_model.model_json_schema):
        result = schema_or_model.model_json_schema()
        if isinstance(result, dict):
            return result
    raise TypeError(f"Unsupported schema object: {type(schema_or_model).__name__}")


def collect_validation_errors(
    value: Any,
    schema: Mapping[str, Any],
    *,
    root_path: str = "$",
) -> list[SchemaValidationErrorDetail]:
    """Return all schema validation errors without raising."""
    errors: list[SchemaValidationErrorDetail] = []
    _validate_node(value, schema, root_path, errors)
    return errors


def validate_tool_arguments(
    arguments: Any,
    schema: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate MCP tool arguments against a JSON Schema.

    Accepts a plain mapping, Pydantic v2 model instance, or dataclass instance.
    Returns the normalized argument dict if valid; otherwise raises
    :class:`SchemaValidationError` with structured path-aware error details.
    """
    normalized = normalize_arguments(arguments)
    resolved_schema = extract_json_schema(schema)
    errors = collect_validation_errors(normalized, resolved_schema, root_path="$")
    if errors:
        raise SchemaValidationError(errors)
    return normalized
