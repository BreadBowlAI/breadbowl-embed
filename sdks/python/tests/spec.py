"""The OpenAPI contract for tests: schema lookup, validators and schema-valid sample bodies."""

from __future__ import annotations

import copy
import re
from functools import cache
from typing import Any

import pytest

from tests.conftest import FIXTURES, SPEC_PATH

yaml = pytest.importorskip("yaml")
jsonschema = pytest.importorskip("jsonschema")
referencing = pytest.importorskip("referencing")

from referencing.jsonschema import DRAFT202012  # noqa: E402

if not SPEC_PATH.exists():  # pragma: no cover - e.g. running from an sdist
    pytest.skip("contract not available outside the repository", allow_module_level=True)

SPEC_BYTES = SPEC_PATH.read_bytes()
SPEC: dict[str, Any] = yaml.safe_load(SPEC_BYTES)
SPEC_URI = "urn:bb-embed:v1"
REGISTRY = referencing.Registry().with_resource(SPEC_URI, DRAFT202012.create_resource(SPEC))
SCHEMAS: dict[str, Any] = SPEC["components"]["schemas"]
EXAMPLES: dict[str, Any] = SPEC["components"].get("examples", {})


def validator(pointer: str) -> Any:
    return jsonschema.Draft202012Validator(
        {"$ref": f"{SPEC_URI}#{pointer}"},
        registry=REGISTRY,
        format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
    )


def schema_validator(name: str) -> Any:
    return validator(f"/components/schemas/{name}")


def resolve(pointer: str) -> dict[str, Any]:
    node: Any = SPEC
    for part in pointer.strip("/").split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    while isinstance(node, dict) and "$ref" in node:
        node = resolve(node["$ref"].lstrip("#"))
    return dict(node)


def deref(schema: dict[str, Any]) -> dict[str, Any]:
    while "$ref" in schema:
        schema = resolve(schema["$ref"].lstrip("#"))
    return schema


def flatten(schema: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    """Properties and required names, merging allOf parts."""
    schema = deref(schema)
    props: dict[str, Any] = dict(schema.get("properties") or {})
    required = set(schema.get("required") or [])
    for part in schema.get("allOf") or []:
        p, r = flatten(part)
        props.update(p)
        required |= r
    return props, required


def drop_nones(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: drop_nones(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [drop_nones(v) for v in value]
    return value


def _component_example(name: str) -> Any:
    ex = EXAMPLES.get(f"{name}Example")
    return copy.deepcopy(ex["value"]) if ex is not None else None


def sample(schema: dict[str, Any], *, use_examples: bool = True) -> Any:
    """A value valid against ``schema``: component examples where the contract has them, else
    the first ``examples`` entry, else a minimal value with every property present."""
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        if use_examples:
            ex = _component_example(name)
            if ex is not None:
                return ex
        return sample(resolve(schema["$ref"].lstrip("#")), use_examples=use_examples)
    if "allOf" in schema:
        out: dict[str, Any] = {}
        for part in schema["allOf"]:
            out.update(sample(part, use_examples=use_examples))
        rest = {k: v for k, v in schema.items() if k != "allOf"}
        if rest.get("properties"):
            out.update(sample(rest, use_examples=use_examples))
        return out
    if "const" in schema:
        return schema["const"]
    for key in ("oneOf", "anyOf"):
        if key in schema:
            options = [o for o in schema[key] if deref(o).get("type") != "null"] or schema[key]
            return sample(options[0], use_examples=use_examples)
    if "enum" in schema:
        return next(v for v in schema["enum"] if v is not None)
    if schema.get("examples"):
        return copy.deepcopy(schema["examples"][0])
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next(k for k in kind if k != "null")
    if kind == "string":
        fmt = schema.get("format")
        if fmt == "date-time":
            return "2026-12-03T10:00:00Z"
        if fmt == "date":
            return "2026-12-03"
        pattern = schema.get("pattern", "")
        if pattern.startswith("^sha256:"):
            return "sha256:" + "0" * 64
        if pattern.startswith("^[0-9]"):
            return "0"
        if "A-Za-z0-9+/" in pattern:
            return ""
        text = "x" * max(1, schema.get("minLength", 1))
        if pattern and not re.search(pattern, text) and re.search(pattern, "0"):
            return "0"  # a numeric string, such as a decimal amount
        return text
    if kind == "integer":
        return max(schema.get("minimum", 1), 1) if schema.get("maximum", 1) >= 1 else schema["minimum"]
    if kind == "number":
        return 0.5
    if kind == "boolean":
        return False
    if kind == "array":
        return [
            sample(schema["items"], use_examples=use_examples)
            for _ in range(max(1, schema.get("minItems", 1)))
        ]
    if kind == "object" or "properties" in schema:
        return {k: sample(v, use_examples=use_examples) for k, v in (schema.get("properties") or {}).items()}
    if not schema:
        return {}
    raise AssertionError(f"cannot sample {schema}")


@cache
def _response_schema(operation_id: str, status: str) -> dict[str, Any] | None:
    ref = FIXTURES["operations"][operation_id]["responses"][status]["schema"]
    return {"$ref": ref} if ref else None


def response_body(operation_id: str, status: int | str = 200) -> Any:
    """A body for a response: the contract's example if it has one, else a schema-valid sample."""
    r = FIXTURES["operations"][operation_id]["responses"][str(status)]
    expanded = {k: v for k, v in FIXTURES["expanded"].items() if k.startswith(f"{operation_id}/{status}/")}
    if expanded:
        return copy.deepcopy(next(iter(expanded.values())))
    if r["examples"]:
        return copy.deepcopy(next(iter(r["examples"].values())))
    schema = _response_schema(operation_id, str(status))
    assert schema is not None, (operation_id, status)
    return sample(schema)
