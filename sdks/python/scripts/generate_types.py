#!/usr/bin/env python3
"""Generate ``src/breadbowl/_generated.py`` from the public OpenAPI contract.

    python scripts/generate_types.py          # write
    python scripts/generate_types.py --check  # exit 1 if the file is stale

Generates what can be derived mechanically: ``Literal`` aliases for every enum, request
``TypedDict``s (for callers who build payloads themselves) and everything they reference,
``TypedDict``s for the typed error ``details`` (``x-error-details``), the endpoint table (method,
path, scopes, path and query parameters, whether ``Idempotency-Key`` and ``Prefer`` are accepted,
``x-error-codes``), the error codes per HTTP status, the default server URL and the documented
model limits. The response dataclasses in ``_models.py`` are handwritten for ergonomics;
``tests/test_contract.py`` proves they agree with the same schemas.

Needs PyYAML (``pip install -e ".[dev]"``).
"""

from __future__ import annotations

import hashlib
import keyword
import re
import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
SPEC_PATH = REPO_ROOT / "sdks" / "openapi" / "bb-embed.v2.yaml"
OUT_PATH = HERE.parent / "src" / "breadbowl" / "_generated.py"

METHODS = ("get", "post", "put", "patch", "delete")
REF = re.compile(r"#/components/schemas/(\w+)")


def deref(spec: dict[str, Any], node: Any) -> Any:
    while isinstance(node, dict) and "$ref" in node:
        cur: Any = spec
        for part in node["$ref"].lstrip("#/").split("/"):
            cur = cur[part]
        node = cur
    return node


def pascal(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in re.split(r"[_\-\s]+", name) if p)


def refs(node: Any) -> list[str]:
    return REF.findall(repr(node))


class Gen:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.schemas: dict[str, Any] = spec["components"]["schemas"]
        self.literals: dict[str, list[Any]] = {}
        self.typeddicts: list[str] = []
        self.aliases: list[str] = []

    # ------------------------------------------------------------------ classification
    def kind(self, name: str) -> str:
        """``literal``, ``typeddict``, ``alias`` (scalar, array, map or union) or ``skip``."""
        schema = self.schemas[name]
        if "enum" in schema:
            return "literal"
        if schema.get("properties"):
            return "typeddict"
        if "allOf" in schema:
            return "skip"
        return "alias"

    def collect_literals(self) -> None:
        for name, schema in self.schemas.items():
            if "enum" in schema:
                self.literals[name] = schema["enum"]
            for prop, sub in (schema.get("properties") or {}).items():
                if "enum" in sub and sub["enum"]:
                    self.literals.setdefault(name + pascal(prop), sub["enum"])

    def request_schemas(self) -> list[str]:
        # Strict request objects are the ones with additionalProperties: false.
        return [n for n, s in self.schemas.items() if s.get("additionalProperties") is False]

    def error_details(self) -> dict[str, str]:
        return dict(self.schemas["Error"].get("x-error-details") or {})

    def collect(self) -> None:
        """Request objects, error details and everything they reference, transitively."""
        seen: list[str] = []

        def visit(name: str) -> None:
            if name in seen:
                return
            seen.append(name)
            for ref in refs(self.schemas[name]):
                visit(ref)

        for name in self.request_schemas() + list(self.error_details().values()):
            visit(name)
        for name in seen:
            kind = self.kind(name)
            if kind == "typeddict":
                self.typeddicts.append(name)
            elif kind == "alias":
                self.aliases.append(name)

    # ------------------------------------------------------------------ types
    @staticmethod
    def literal(values: list[Any]) -> str:
        return "Literal[" + ", ".join(repr(v) for v in values) + "]"

    def py_type(self, schema: Any) -> str:
        if "$ref" in schema:
            name = schema["$ref"].split("/")[-1]
            if name in self.literals or name in self.typeddicts or name in self.aliases:
                return name
            return "Any"
        if "enum" in schema:
            return self.literal(schema["enum"])
        if "const" in schema:
            return self.literal([schema["const"]])
        for key in ("oneOf", "anyOf"):
            if key in schema and "type" not in schema:
                parts = list(dict.fromkeys(self.py_type(s) for s in schema[key]))
                if "Any" in parts:
                    return "Any"
                return parts[0] if len(parts) == 1 else "Union[" + ", ".join(parts) + "]"
        typ = schema.get("type")
        if isinstance(typ, list):
            parts = list(dict.fromkeys(self.py_type({**schema, "type": t}) for t in typ))
            if parts[-1] == "None" and len(parts) == 2:
                return f"Optional[{parts[0]}]"
            return "Union[" + ", ".join(parts) + "]" if len(parts) > 1 else parts[0]
        if typ == "string":
            return "str"
        if typ == "integer":
            return "int"
        if typ == "number":
            return "float"
        if typ == "boolean":
            return "bool"
        if typ == "null":
            return "None"
        if typ == "array":
            return "List[" + self.py_type(schema.get("items", {})) + "]"
        if typ == "object":
            extra = schema.get("additionalProperties")
            if isinstance(extra, dict):
                return "Dict[str, " + self.py_type(extra) + "]"
        return "Any"

    def typeddict(self, name: str) -> str:
        schema = self.schemas[name]
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        doc = " ".join((schema.get("description") or "").split())
        if not doc or len(doc) > 300:
            doc = f"The contract's ``{name}`` schema."

        def field_type(key: str, sub: Any) -> str:
            # The type is quoted so references to later definitions (and recursion) resolve
            # lazily, while NotRequired stays visible at runtime (__required_keys__).
            typ = repr(self.py_type(sub))
            return typ if key in required else f"NotRequired[{typ}]"

        if all(k.isidentifier() and not keyword.iskeyword(k) for k in props):
            lines = [f"class {name}(TypedDict):", f'    """{doc}"""', ""]
            lines.extend(f"    {k}: {field_type(k, v)}" for k, v in props.items())
            return "\n".join(lines)
        # Keys such as ``and``/``or``/``not`` need the functional syntax.
        fields = ", ".join(f"{k!r}: {field_type(k, v)}" for k, v in props.items())
        return f"{name} = TypedDict({name!r}, {{{fields}}})\n{name}.__doc__ = {doc!r}"

    def alias_lines(self) -> list[str]:
        ordered: list[str] = []

        def visit(n: str) -> None:
            if n in ordered:
                return
            for ref in refs(self.schemas[n]):
                if ref in self.aliases:
                    visit(ref)
            ordered.append(n)

        for n in self.aliases:
            visit(n)
        return [f"{n} = {self.py_type(self.schemas[n])}" for n in ordered]

    # ------------------------------------------------------------------ tables
    def endpoints(self) -> list[str]:
        rows = []
        for path, item in self.spec["paths"].items():
            shared = [deref(self.spec, p) for p in item.get("parameters", [])]
            for method in METHODS:
                op = item.get(method)
                if not op:
                    continue
                params = shared + [deref(self.spec, p) for p in op.get("parameters", [])]
                security = op.get("security", self.spec.get("security", []))
                scopes = tuple(s for req in security for v in req.values() for s in v)
                headers = {p["name"] for p in params if p["in"] == "header"}
                path_params = tuple(p["name"] for p in params if p["in"] == "path")
                query_params = tuple(p["name"] for p in params if p["in"] == "query")
                codes = {str(k): tuple(v) for k, v in (op.get("x-error-codes") or {}).items()}
                rows.append(
                    f"    {op['operationId']!r}: Endpoint({method.upper()!r}, {path!r}, "
                    f"authenticated={bool(security)!r}, scopes={scopes!r}, "
                    f"idempotency_key={'Idempotency-Key' in headers!r}, prefer={'Prefer' in headers!r}, "
                    f"path_params={path_params!r}, query_params={query_params!r}, error_codes={codes!r}),"
                )
        return rows

    def error_codes(self) -> dict[int, list[str]]:
        """Union of every operation's x-error-codes, per status."""
        table: dict[int, list[str]] = {}
        for item in self.spec["paths"].values():
            for method in METHODS:
                for status, codes in ((item.get(method) or {}).get("x-error-codes") or {}).items():
                    merged = table.setdefault(int(status), [])
                    merged.extend(c for c in codes if c not in merged)
        return dict(sorted(table.items()))

    def server_url(self) -> str:
        server = (self.spec.get("servers") or [{}])[0]
        url = str(server.get("url", ""))
        for var, conf in (server.get("variables") or {}).items():
            url = url.replace("{" + var + "}", str(conf.get("default", "")))
        return url

    def model_limits(self) -> dict[str, Any]:
        """The limits of the contract's model example: what a client assumes before it has
        fetched the model (every key of ``ModelLimits``)."""
        limits = dict(self.spec["components"]["examples"]["ModelExample"]["value"]["limits"])
        expected = set(self.schemas["ModelLimits"]["required"])
        assert set(limits) == expected, sorted(expected ^ set(limits))
        return limits

    # ------------------------------------------------------------------ render
    def render(self, sha256: str) -> str:
        self.collect_literals()
        self.collect()
        info = self.spec["info"]
        license_info = info.get("license") or {}
        page = deref(self.spec, self.spec["components"]["parameters"]["Limit"])["schema"]
        out: list[str] = [
            f'"""GENERATED by scripts/generate_types.py from {SPEC_PATH.relative_to(REPO_ROOT)}.',
            "",
            "Do not edit by hand; run ``python scripts/generate_types.py``.",
            '"""',
            "",
            "from typing import Any, Dict, List, Literal, NamedTuple, NotRequired, Optional, Tuple, "
            "TypedDict, Union",
            "",
            f"SPEC_VERSION = {info['version']!r}",
            f"SPEC_SHA256 = {sha256!r}",
            f"SPEC_LICENSE = {license_info.get('identifier') or license_info.get('name')!r}",
            f"DEFAULT_BASE_URL = {self.server_url()!r}",
            "",
            "# " + "-" * 66 + " enums",
        ]
        out.extend(f"{name} = {self.literal(values)}" for name, values in sorted(self.literals.items()))
        out.append("")
        out.append("# " + "-" * 66 + " request objects, what they reference, and error details")
        for name in self.typeddicts:
            out.extend(["", "", self.typeddict(name)])
        out.extend(["", "", "# " + "-" * 66 + " scalar, array, map and union aliases"])
        out.extend(self.alias_lines())
        out.extend(
            [
                "",
                "",
                "# " + "-" * 66 + " endpoints",
                "class Endpoint(NamedTuple):",
                "    method: str",
                "    path: str",
                "    authenticated: bool",
                "    scopes: Tuple[str, ...]",
                "    idempotency_key: bool",
                "    prefer: bool",
                "    path_params: Tuple[str, ...]",
                "    query_params: Tuple[str, ...]",
                "    error_codes: Dict[str, Tuple[str, ...]]",
                "",
                "",
                "OPERATIONS: Dict[str, Endpoint] = {",
            ]
        )
        out.extend(self.endpoints())
        out.append("}")
        out.append("")
        out.append("# Error codes per HTTP status: the union of every operation's x-error-codes.")
        out.append("ERROR_CODES: Dict[int, Tuple[str, ...]] = {")
        out.extend(f"    {status}: {tuple(codes)!r}," for status, codes in self.error_codes().items())
        out.append("}")
        out.append("")
        out.append("# x-error-details: error code -> TypedDict of its `details`.")
        out.append("ERROR_DETAILS: Dict[str, Any] = {")
        out.extend(f"    {code!r}: {name}," for code, name in self.error_details().items())
        out.append("}")
        out.append("")
        out.append(
            "# The limits of the contract's model example (ModelLimits), used until a model is fetched."
        )
        out.append("DEFAULT_MODEL_LIMITS: Dict[str, Optional[int]] = {")
        out.extend(f"    {k!r}: {v!r}," for k, v in self.model_limits().items())
        out.append("}")
        out.append(f"MAX_PAGE_SIZE = {page['maximum']!r}")
        out.append(f"DEFAULT_PAGE_SIZE = {page['default']!r}")
        text = "\n".join(out) + "\n"
        for kw in keyword.kwlist:  # sanity: keywords only ever appear as quoted keys
            assert f"\n    {kw}:" not in text, kw
        return text


def main() -> int:
    raw = SPEC_PATH.read_bytes()
    text = Gen(yaml.safe_load(raw.decode("utf-8"))).render(hashlib.sha256(raw).hexdigest())
    if "--check" in sys.argv:
        current = OUT_PATH.read_text(encoding="utf-8") if OUT_PATH.exists() else None
        if current != text:
            print(
                f"stale: {OUT_PATH.relative_to(REPO_ROOT)}; run python scripts/generate_types.py",
                file=sys.stderr,
            )
            return 1
        print("generated types up to date")
        return 0
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {OUT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
