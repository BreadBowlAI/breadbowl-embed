"""Metadata filters with the BreadBowl Embed API's grammar and semantics.

A filter is a condition `{"field": ..., "op": ..., "value": ...}` or `{"and": [...]}`,
`{"or": [...]}`, `{"not": filter}` over filters:

* `eq`, `ne`: `value` is a scalar (string, number or boolean).
* `in`, `nin`: `value` is an array of 1 to 100 scalars.
* `gt`, `gte`, `lt`, `lte`: `value` is a number; only numeric metadata values can match.
* `exists`: `value` is a boolean; `true` matches entries that have the field.

Numbers compare by value (2025 equals 2025.0), strings exactly (no case or Unicode
normalisation), and booleans only equal booleans (`true` is not `1`). An entry without the field
(or whose value is null) matches only `ne`, `nin` and `exists: false`; a value of another type
than the filter's does not match `eq`/`in`, so it matches `ne`/`nin`. Field names are 1 to 64
letters, digits, `_` or `-`; strings are at most 1024 characters; and/or take 1 to 64 filters;
and/or/not nest at most 4 deep; a filter holds at most 64 conditions.

Invalid filters raise `FilterError` (a ValueError) whose `path` locates the offending part, as
the API's `UnsupportedFilterDetails.path` does: keys and array positions from the filter's root,
e.g. ("and", 1, "value"). Structure is checked depth-first in document order; the condition count
is checked last.
"""
from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Mapping

OPERATORS = ("eq", "ne", "in", "nin", "gt", "gte", "lt", "lte", "exists")
LOGICAL_OPERATORS = ("and", "or", "not")
MAX_DEPTH = 4
MAX_CONDITIONS = 64
MAX_LOGICAL_ITEMS = 64
MAX_LIST_VALUES = 100
MAX_STRING_LENGTH = 1024
_FIELD = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CONDITION_KEYS = frozenset({"field", "op", "value"})
_RANGE = {"gt": lambda a, b: a > b, "gte": lambda a, b: a >= b, "lt": lambda a, b: a < b, "lte": lambda a, b: a <= b}


class FilterError(ValueError):
    """An invalid filter. `path` locates the problem from the filter's root; `reason` says what."""

    def __init__(self, path, reason: str):
        self.path = tuple(path)
        self.reason = reason
        super().__init__(f"Invalid filter at {format_path(self.path)}: {reason}")


def format_path(path) -> str:
    """("and", 1, "value") -> "filter.and[1].value"."""
    out = "filter"
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else f".{part}"
    return out


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _typed(value):
    """A comparison key: numbers by value, strings exactly, booleans apart from numbers."""
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    if isinstance(value, str):
        return ("string", value)
    return None


def _check_scalar(value, path) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, str):
        if len(value) > MAX_STRING_LENGTH:
            raise FilterError(path, f"strings are at most {MAX_STRING_LENGTH} characters, got {len(value)}")
        return
    if _number(value):
        if not math.isfinite(value):
            raise FilterError(path, "numbers must be finite")
        return
    raise FilterError(path, f"expected a string, number or boolean, got {_type_name(value)}")


def _type_name(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, Mapping):
        return "an object"
    if isinstance(value, (list, tuple)):
        return "an array"
    return type(value).__name__


def _sequence(value) -> bool:
    return isinstance(value, (list, tuple))


_MISSING = object()


def _lookup(metadata: Mapping, field: str):
    value = metadata.get(field, _MISSING)
    return _MISSING if value is None else value


def _condition(node: Mapping, path) -> Callable[[Mapping], bool]:
    keys = set(node)
    if keys != _CONDITION_KEYS:
        missing, unknown = sorted(_CONDITION_KEYS - keys), sorted(keys - _CONDITION_KEYS)
        detail = "; ".join(part for part in (missing and f"missing {missing}", unknown and f"unknown {unknown}")
                           if part)
        raise FilterError(path, f"a condition has exactly the keys field, op and value ({detail})")
    field, op, value = node["field"], node["op"], node["value"]
    if not isinstance(field, str) or not _FIELD.fullmatch(field):
        raise FilterError((*path, "field"), "field names are 1 to 64 letters, digits, '_' or '-'")
    if not isinstance(op, str) or op not in OPERATORS:
        raise FilterError((*path, "op"), f"unknown operator {op!r}; expected one of {', '.join(OPERATORS)}")
    where = (*path, "value")
    if op in ("eq", "ne"):
        _check_scalar(value, where)
        key = _typed(value)

        def equal(metadata):
            present = _lookup(metadata, field)
            return present is not _MISSING and _typed(present) == key
        return equal if op == "eq" else (lambda metadata: not equal(metadata))
    if op in ("in", "nin"):
        if not _sequence(value):
            raise FilterError(where, f"{op} takes an array of 1 to {MAX_LIST_VALUES} values, got {_type_name(value)}")
        if not 1 <= len(value) <= MAX_LIST_VALUES:
            raise FilterError(where, f"{op} takes 1 to {MAX_LIST_VALUES} values, got {len(value)}")
        for i, item in enumerate(value):
            _check_scalar(item, (*where, i))
        allowed = frozenset(_typed(item) for item in value)

        def contained(metadata):
            present = _lookup(metadata, field)
            return present is not _MISSING and _typed(present) in allowed
        return contained if op == "in" else (lambda metadata: not contained(metadata))
    if op in _RANGE:
        if not _number(value) or not math.isfinite(value):
            raise FilterError(where, f"{op} takes a finite number, got {_type_name(value)}")
        compare = _RANGE[op]

        def in_range(metadata):
            present = _lookup(metadata, field)
            return _number(present) and compare(present, value)
        return in_range
    if not isinstance(value, bool):  # exists
        raise FilterError(where, f"exists takes a boolean, got {_type_name(value)}")
    return lambda metadata: (_lookup(metadata, field) is not _MISSING) == value


class _Compiler:
    def __init__(self, max_depth: int):
        self.max_depth = max_depth
        self.conditions = 0
        self.depth = 0

    def compile(self, node, path, depth: int) -> Callable[[Mapping], bool]:
        if not isinstance(node, Mapping):
            raise FilterError(path, f"a filter is an object (a condition, and, or or not), got {_type_name(node)}")
        keys = set(node)
        logical = keys & set(LOGICAL_OPERATORS)
        if keys & _CONDITION_KEYS or not logical:
            if not keys & _CONDITION_KEYS:
                raise FilterError(path, "expected a condition {field, op, value} or one of and, or, not; "
                                        f"got keys {sorted(map(str, keys))}")
            self.conditions += 1
            self.depth = max(self.depth, depth)
            return _condition(node, path)
        if len(keys) != 1:
            raise FilterError(path, f"a logical filter has exactly one key (and, or or not), got {sorted(map(str, keys))}")
        (op,) = logical
        if depth + 1 > self.max_depth:
            raise FilterError(path, f"and/or/not nest at most {self.max_depth} deep")
        if op == "not":
            inner = self.compile(node["not"], (*path, "not"), depth + 1)
            return lambda metadata: not inner(metadata)
        items = node[op]
        if not _sequence(items):
            raise FilterError((*path, op), f"{op} takes an array of filters, got {_type_name(items)}")
        if not 1 <= len(items) <= MAX_LOGICAL_ITEMS:
            raise FilterError((*path, op), f"{op} takes 1 to {MAX_LOGICAL_ITEMS} filters, got {len(items)}")
        parts = [self.compile(item, (*path, op, i), depth + 1) for i, item in enumerate(items)]
        if op == "and":
            return lambda metadata: all(part(metadata) for part in parts)
        return lambda metadata: any(part(metadata) for part in parts)


class Filter:
    """A validated metadata filter; call it (or `matches`) with an entry's metadata.

    `Filter(spec)` raises FilterError for an invalid spec. `conditions` counts its conditions;
    `depth` is how deeply and/or/not nest (0 for a single condition).
    """

    def __init__(self, spec, *, max_conditions: int = MAX_CONDITIONS, max_depth: int = MAX_DEPTH):
        if isinstance(spec, Filter):
            spec = spec.spec
        compiler = _Compiler(max_depth)
        self._predicate = compiler.compile(spec, (), 0)
        if compiler.conditions > max_conditions:
            raise FilterError((), f"a filter holds at most {max_conditions} conditions, got {compiler.conditions}")
        self.spec = copy.deepcopy(spec)
        self.conditions = compiler.conditions
        self.depth = compiler.depth

    def matches(self, metadata: Mapping) -> bool:
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping.")
        return bool(self._predicate(metadata))

    __call__ = matches

    def to_dict(self):
        return copy.deepcopy(self.spec)

    def __repr__(self) -> str:
        return f"Filter({self.spec!r})"


def as_filter(spec) -> Filter:
    """A Filter from a spec (or a Filter)."""
    return spec if isinstance(spec, Filter) else Filter(spec)


def validate_filter(spec) -> None:
    """Raise FilterError (a ValueError naming the path) unless `spec` is a valid filter."""
    as_filter(spec)


def matches(spec, metadata: Mapping) -> bool:
    """Whether `metadata` (one entry's) satisfies the filter `spec`."""
    return as_filter(spec).matches(metadata)
