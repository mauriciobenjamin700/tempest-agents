"""Check a tool call's arguments against the tool's JSON-schema subset.

:class:`~tempest_agents.genai.AIChatPipeline` shows the model each
:class:`~tempest_agents.genai.Tool`'s ``parameters`` and runs the handler
only when the arguments the model wrote satisfy them. The model's output is
steerable by whoever writes the prompt (and by web-search text), so the
schema is the last point where the pipeline still decides what reaches a
handler that may spend money or mutate state.

This is a deliberately small validator, not a full JSON Schema
implementation. It enforces the keywords tool schemas use: ``type``,
``enum``, ``const``, ``properties``, ``required``, ``additionalProperties``,
``minimum``, ``maximum``, ``exclusiveMinimum``, ``exclusiveMaximum``,
``minLength``, ``maxLength``, ``pattern``, ``items``, ``minItems``,
``maxItems``, ``allOf``, ``anyOf`` and ``oneOf``. Any other keyword
(``$ref``, ``format``, ``not``, ``if``...) is ignored, so a schema that
relies on one of them is not enforced on that point.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_JSON_TYPES: frozenset[str] = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)

_BOUNDS: tuple[tuple[str, str, Callable[[float, float], bool]], ...] = (
    ("minimum", ">=", operator.ge),
    ("maximum", "<=", operator.le),
    ("exclusiveMinimum", ">", operator.gt),
    ("exclusiveMaximum", "<", operator.lt),
)


def check_tool_arguments(value: object, schema: Mapping[str, Any]) -> str | None:
    """Return the first way ``value`` breaks ``schema``, or ``None``.

    Args:
        value (object): The parsed arguments of one tool call.
        schema (Mapping[str, Any]): The tool's ``parameters``.

    Returns:
        str | None: A short description naming the offending path (never
        the offending value), or ``None`` when ``value`` satisfies every
        supported keyword.
    """
    return _check(value, schema, "arguments")


def _matches_type(value: object, name: str) -> bool:
    """Tell whether ``value`` is a JSON value of type ``name``.

    ``bool`` is not a number here, as in JSON; a float with no fractional
    part counts as an integer, as JSON Schema says.

    Args:
        value (object): The value.
        name (str): A JSON Schema type name.

    Returns:
        bool: ``True`` when it matches; an unknown name matches anything.
    """
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    if isinstance(value, bool):
        return False
    if name == "integer":
        return isinstance(value, int) or (
            isinstance(value, float) and value.is_integer()
        )
    if name == "number":
        return isinstance(value, int | float)
    return name not in _JSON_TYPES


def _same(left: object, right: object) -> bool:
    """Compare two JSON values without letting ``True`` equal ``1``.

    Args:
        left (object): One value.
        right (object): The other.

    Returns:
        bool: ``True`` when they are equal as JSON values.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    return left == right


def _check(value: object, schema: object, path: str) -> str | None:
    """Validate ``value`` against one (sub)schema.

    Args:
        value (object): The value at ``path``.
        schema (object): The schema for it; a non-mapping imposes nothing.
        path (str): Where ``value`` sits, for the message.

    Returns:
        str | None: The first problem found, or ``None``.
    """
    if not isinstance(schema, Mapping):
        return None
    expected = schema.get("type")
    if isinstance(expected, str):
        expected = [expected]
    if (
        isinstance(expected, list)
        and expected
        and not any(_matches_type(value, str(name)) for name in expected)
    ):
        return f"{path} must be of type {' or '.join(map(str, expected))}"
    options = schema.get("enum")
    if isinstance(options, list) and not any(_same(value, item) for item in options):
        return f"{path} is not one of the allowed values"
    if "const" in schema and not _same(value, schema["const"]):
        return f"{path} is not the allowed value"
    for problem in (
        _check_number(value, schema, path),
        _check_string(value, schema, path),
        _check_object(value, schema, path),
        _check_array(value, schema, path),
        _check_combinators(value, schema, path),
    ):
        if problem is not None:
            return problem
    return None


def _check_number(value: object, schema: Mapping[str, Any], path: str) -> str | None:
    """Apply the numeric bounds to a number.

    Args:
        value (object): The value.
        schema (Mapping[str, Any]): Its schema.
        path (str): Its path.

    Returns:
        str | None: The problem, or ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    for keyword, symbol, holds in _BOUNDS:
        limit = schema.get(keyword)
        if isinstance(limit, bool) or not isinstance(limit, int | float):
            continue
        if not holds(value, limit):
            return f"{path} must be {symbol} {limit}"
    return None


def _check_string(value: object, schema: Mapping[str, Any], path: str) -> str | None:
    """Apply the length bounds and ``pattern`` to a string.

    Args:
        value (object): The value.
        schema (Mapping[str, Any]): Its schema.
        path (str): Its path.

    Returns:
        str | None: The problem, or ``None``. A ``pattern`` that is not a
        valid regular expression rejects the value: the schema cannot be
        honored, so the handler does not run.
    """
    if not isinstance(value, str):
        return None
    shortest = schema.get("minLength")
    if isinstance(shortest, int) and len(value) < shortest:
        return f"{path} must have at least {shortest} characters"
    longest = schema.get("maxLength")
    if isinstance(longest, int) and len(value) > longest:
        return f"{path} must have at most {longest} characters"
    pattern = schema.get("pattern")
    if isinstance(pattern, str):
        try:
            found = re.search(pattern, value) is not None
        except re.error:
            return f"{path} has an invalid pattern in the tool schema"
        if not found:
            return f"{path} does not match the required pattern"
    return None


def _check_object(value: object, schema: Mapping[str, Any], path: str) -> str | None:
    """Apply ``required``, ``properties`` and ``additionalProperties``.

    Args:
        value (object): The value.
        schema (Mapping[str, Any]): Its schema.
        path (str): Its path.

    Returns:
        str | None: The problem, or ``None``.
    """
    if not isinstance(value, dict):
        return None
    required = schema.get("required")
    if isinstance(required, list):
        for key in required:
            if key not in value:
                return f"{path} is missing the required key {key!r}"
    properties = schema.get("properties")
    known: Mapping[str, Any] = properties if isinstance(properties, Mapping) else {}
    extra = schema.get("additionalProperties", True)
    for key, item in value.items():
        child = f"{path}.{key}"
        if key in known:
            problem = _check(item, known[key], child)
        elif extra is False:
            problem = f"{path} has the unexpected key {str(key)!r}"
        else:
            problem = _check(item, extra, child)
        if problem is not None:
            return problem
    return None


def _check_array(value: object, schema: Mapping[str, Any], path: str) -> str | None:
    """Apply ``minItems``, ``maxItems`` and ``items``.

    Args:
        value (object): The value.
        schema (Mapping[str, Any]): Its schema.
        path (str): Its path.

    Returns:
        str | None: The problem, or ``None``.
    """
    if not isinstance(value, list):
        return None
    fewest = schema.get("minItems")
    if isinstance(fewest, int) and len(value) < fewest:
        return f"{path} must have at least {fewest} items"
    most = schema.get("maxItems")
    if isinstance(most, int) and len(value) > most:
        return f"{path} must have at most {most} items"
    for index, item in enumerate(value):
        problem = _check(item, schema.get("items"), f"{path}[{index}]")
        if problem is not None:
            return problem
    return None


def _check_combinators(
    value: object, schema: Mapping[str, Any], path: str
) -> str | None:
    """Apply ``allOf``, ``anyOf`` and ``oneOf``.

    Args:
        value (object): The value.
        schema (Mapping[str, Any]): Its schema.
        path (str): Its path.

    Returns:
        str | None: The problem, or ``None``.
    """
    every = schema.get("allOf")
    if isinstance(every, Sequence) and not isinstance(every, str):
        for branch in every:
            problem = _check(value, branch, path)
            if problem is not None:
                return problem
    some = schema.get("anyOf")
    if (
        isinstance(some, Sequence)
        and not isinstance(some, str)
        and some
        and all(_check(value, branch, path) is not None for branch in some)
    ):
        return f"{path} matches none of the allowed shapes"
    exactly = schema.get("oneOf")
    if isinstance(exactly, Sequence) and not isinstance(exactly, str) and exactly:
        hits = sum(1 for branch in exactly if _check(value, branch, path) is None)
        if hits != 1:
            return f"{path} must match exactly one of the allowed shapes"
    return None


__all__: list[str] = ["check_tool_arguments"]
