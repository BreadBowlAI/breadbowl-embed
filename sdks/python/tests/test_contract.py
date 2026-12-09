"""The SDK agrees with the OpenAPI contract.

* The fixtures and the generated module come from the current contract.
* Every response schema has a model whose fields are the schema's properties (same
  required/optional split); every response example and a schema-valid sample of every success
  response parses into it and serializes back unchanged.
* Every operation sends the method, path, query, headers and body the contract describes; the
  contract's request examples are exactly what the equivalent SDK call sends, and SDK requests
  with every option set validate against the request schemas (``additionalProperties: false``)
  and cover every property.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

import httpx
import pytest

import breadbowl
from breadbowl import _generated, _models
from breadbowl._models import BaseModel
from breadbowl._pagination import SyncPage
from tests.conftest import (
    BASE_URL,
    FIXTURES,
    INDEX_ID,
    OPERATION_ID,
    SIBLING_FIXTURE,
    MockAPI,
    request_example,
)
from tests.spec import (
    REGISTRY,
    SPEC,
    SPEC_BYTES,
    flatten,
    jsonschema,
    resolve,
    response_body,
    sample,
    schema_validator,
    validator,
)

np = pytest.importorskip("numpy")

REPRESENTATION_ID = "sha256:93153068f8158c80d43e99ec2861fc54cac5e47976e6cd85d79ab729a090db97"
KEY_ID = "key_01JDZ3K6Q8R9S0T1V2W3X4Y5Z6"


def _client(api: MockAPI) -> breadbowl.BreadBowl:
    c = breadbowl.BreadBowl(
        "k", base_url=BASE_URL, http_client=httpx.Client(transport=httpx.MockTransport(api.handler))
    )
    c._sleep = api.sleeps.append
    return c


def success_status(op_id: str) -> int:
    return min(int(s) for s in FIXTURES["operations"][op_id]["responses"] if int(s) < 300)


def validate_value(schema: dict[str, Any], value: Any) -> None:
    if "$ref" in schema:
        validator(schema["$ref"].lstrip("#")).validate(value)
        return
    jsonschema.Draft202012Validator(
        schema, registry=REGISTRY, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    ).validate(value)


# ---------------------------------------------------------------------------- freshness


def test_validation_is_not_vacuous() -> None:
    encode = schema_validator("EncodeRequest")
    assert encode.is_valid({"input": "x", "input_type": "query"})
    assert not encode.is_valid({"input": "x", "input_type": "query", "return": ["routing"]})
    assert not encode.is_valid({"input": "x", "input_type": "passage"})
    body = response_body("getUsage")
    assert schema_validator("UsageSummary").is_valid(body)
    body["meters"]["input_tokens"] = 1834221  # counters are strings
    assert not schema_validator("UsageSummary").is_valid(body)


def test_fixtures_were_generated_from_this_contract() -> None:
    assert FIXTURES["spec"]["sha256"] == hashlib.sha256(SPEC_BYTES).hexdigest(), (
        "fixtures are stale: regenerate them from the contract"
    )


def test_generated_module_is_from_this_contract() -> None:
    assert hashlib.sha256(SPEC_BYTES).hexdigest() == _generated.SPEC_SHA256, (
        "src/breadbowl/_generated.py is stale: run `python scripts/generate_types.py`"
    )
    assert SPEC["info"]["version"] == breadbowl.SPEC_VERSION
    assert SPEC["servers"][0]["url"] == breadbowl.DEFAULT_BASE_URL


def test_both_sdks_share_identical_fixtures() -> None:
    if not SIBLING_FIXTURE.exists():
        pytest.skip("TypeScript package not present")
    here = (SIBLING_FIXTURE.parents[4] / "sdks/python/tests/fixtures/contract.json").read_bytes()
    assert SIBLING_FIXTURE.read_bytes() == here


def test_operation_table_matches_the_fixtures() -> None:
    ops = FIXTURES["operations"]
    assert set(ops) == set(_generated.OPERATIONS)
    for op_id, op in _generated.OPERATIONS.items():
        f = ops[op_id]
        assert (op.method, op.path, op.idempotency_key, op.authenticated) == (
            f["method"],
            f["path"],
            f["idempotency_key"],
            f["authenticated"],
        ), op_id
        assert list(op.scopes) == f["scopes"], op_id
        assert list(op.path_params) == f["path_params"], op_id
        names = [q if isinstance(q, str) else q["name"] for q in f["query_params"]]
        assert list(op.query_params) == names, op_id
        assert {k: list(v) for k, v in op.error_codes.items()} == f["error_codes"], op_id


def test_prefer_wait_is_offered_exactly_where_the_contract_has_it() -> None:
    for op_id, op in _generated.OPERATIONS.items():
        spec_op = SPEC["paths"][op.path][op.method.lower()]
        names = {
            resolve(p["$ref"].lstrip("#"))["name"] if "$ref" in p else p["name"]
            for p in spec_op.get("parameters", [])
        }
        assert op.prefer == ("Prefer" in names), op_id
    with_prefer = {k for k, v in _generated.OPERATIONS.items() if v.prefer}
    assert with_prefer == {"upsertDocuments", "deleteDocuments", "putDocument", "getOperation"}


def test_default_model_limits_are_the_contracts() -> None:
    model = resolve("/components/examples/ModelExample")["value"]
    assert model["limits"] == _generated.DEFAULT_MODEL_LIMITS
    assert _generated.MAX_PAGE_SIZE == 100 and _generated.DEFAULT_PAGE_SIZE == 20


# ---------------------------------------------------------------------------- errors


def test_error_codes_are_the_contracts() -> None:
    assert {str(k): list(v) for k, v in _generated.ERROR_CODES.items()} == FIXTURES["error_codes"]
    for op_id, op in _generated.OPERATIONS.items():
        spec_op = SPEC["paths"][op.path][op.method.lower()]
        for status, codes in op.error_codes.items():
            assert status in spec_op["responses"], (op_id, status)
            assert set(codes) <= set(_generated.ERROR_CODES[int(status)])


def test_x_error_details_have_typed_accessors() -> None:
    from breadbowl._errors import error_class_for

    details_map = SPEC["components"]["schemas"]["Error"]["x-error-details"]
    assert set(details_map) == set(_generated.ERROR_DETAILS) == set(FIXTURES["error_details"])
    status_of = {code: int(st) for st, codes in _generated.ERROR_CODES.items() for code in codes}
    for code, schema_name in details_map.items():
        typed = _generated.ERROR_DETAILS[code]
        assert typed.__name__ == schema_name
        props, required = flatten(resolve(f"/components/schemas/{schema_name}"))
        assert set(typed.__annotations__) == set(props), schema_name
        assert set(typed.__required_keys__) == required, schema_name
        details = sample({"$ref": f"#/components/schemas/{schema_name}"}, use_examples=False)
        schema_validator(schema_name).validate(details)
        cls = error_class_for(status_of[code], code)
        assert cls.__name__ != "APIStatusError", code
        err = cls("m", status_code=status_of[code], code=code, request_id=None, details=details)
        assert err.details_for(code) == details
        for field, value in details.items():
            assert getattr(err, field) == value, (cls.__name__, field)
    plain = breadbowl.APIStatusError("m", status_code=422, code="validation_error", request_id=None)
    assert plain.details_for("validation_error") is None


def test_error_envelope_schema_matches_sdk_fields() -> None:
    props, required = flatten(resolve("/components/schemas/Error"))
    err = breadbowl.APIStatusError("m", status_code=400, code="bad_request", request_id="r")
    for name in props:
        assert hasattr(err, name), name
    assert required == {"code", "message"}


# ---------------------------------------------------------------------------- response models

# (model class, JSON pointer of its schema). Inline objects are addressed by their path.
MODEL_SCHEMAS: list[tuple[type[BaseModel], str]] = [
    (_models.HealthStatus, "/components/schemas/HealthStatus"),
    (_models.ModelRef, "/components/schemas/ModelRef"),
    (_models.Model, "/components/schemas/Model"),
    (_models.ModelDeprecation, "/components/schemas/ModelDeprecation"),
    (_models.ModelIdentity, "/components/schemas/ModelIdentity"),
    (_models.HuggingFaceRef, "/components/schemas/ModelIdentity/properties/huggingface"),
    (_models.Representation, "/components/schemas/Representation"),
    (_models.ModelDimensions, "/components/schemas/ModelDimensions"),
    (_models.TokenLimits, "/components/schemas/TokenLimits"),
    (_models.TextFormats, "/components/schemas/TextFormats"),
    (_models.ScoringParameters, "/components/schemas/ScoringParameters"),
    (_models.SearchProfile, "/components/schemas/SearchProfile"),
    (_models.ModelCapabilities, "/components/schemas/ModelCapabilities"),
    (_models.ModelLimits, "/components/schemas/ModelLimits"),
    (_models.Usage, "/components/schemas/Usage"),
    (_models.Token, "/components/schemas/Token"),
    (_models.TextEncoding, "/components/schemas/TextEncoding"),
    (_models.EncodedText, "/components/schemas/EncodedText"),
    (_models.Explanation, "/components/schemas/Explanation"),
    (_models.SlotVectors, "/components/schemas/SlotVectors"),
    (_models.EncodeResponse, "/components/schemas/EncodeResponse"),
    (_models.RerankResult, "/components/schemas/RerankResult"),
    (_models.RerankResultDocument, "/components/schemas/RerankResult/properties/document"),
    (_models.RerankResponse, "/components/schemas/RerankResponse"),
    (_models.TokenizedText, "/components/schemas/TokenizeResponse/properties/data/items"),
    (_models.TokenizeResponse, "/components/schemas/TokenizeResponse"),
    (_models.ResolvedChunkingConfig, "/components/schemas/ResolvedChunkingConfig"),
    (_models.IndexStats, "/components/schemas/IndexStats"),
    (_models.Index, "/components/schemas/Index"),
    (_models.DeleteIndexResponse, "/components/schemas/DeleteIndexResponse"),
    (_models.StoredChunk, "/components/schemas/StoredChunk"),
    (_models.Document, "/components/schemas/Document"),
    (_models.DocumentSummary, "/components/schemas/DocumentSummary"),
    (_models.DeleteDocumentResponse, "/components/schemas/DeleteDocumentResponse"),
    (_models.ItemError, "/components/schemas/ItemError"),
    (_models.OperationItem, "/components/schemas/OperationItem"),
    (_models.OperationCounts, "/components/schemas/OperationCounts"),
    (_models.OperationUsage, "/components/schemas/Operation/properties/usage"),
    (_models.Operation, "/components/schemas/Operation"),
    (_models.AsyncOperation, "/components/schemas/Operation"),
    (_models.SearchResult, "/components/schemas/SearchResult"),
    (_models.SearchResponse, "/components/schemas/SearchResponse"),
    (_models.OrganizationLimits, "/components/schemas/OrganizationLimits"),
    (_models.Organization, "/components/schemas/Organization"),
    (_models.UsageMeters, "/components/schemas/UsageMeters"),
    (_models.StorageTotals, "/components/schemas/StorageTotals"),
    (_models.UsagePeriod, "/components/schemas/UsageSummary/properties/period"),
    (_models.UsageRemaining, "/components/schemas/UsageSummary/properties/remaining"),
    (_models.UsageSummary, "/components/schemas/UsageSummary"),
    (_models.DailyUsageRow, "/components/schemas/DailyUsageRow"),
    (_models.DailyUsage, "/components/schemas/DailyUsage"),
    (_models.ApiKeyRateLimits, "/components/schemas/ApiKeyRateLimits"),
    (_models.ApiKey, "/components/schemas/ApiKey"),
    (_models.CreatedApiKey, "/components/schemas/CreatedApiKey"),
]


def test_every_response_schema_has_a_model() -> None:
    covered = {p.split("/")[3] for _, p in MODEL_SCHEMAS}
    response_schemas = {
        r["schema"].split("/")[-1]
        for op in FIXTURES["operations"].values()
        for status, r in op["responses"].items()
        if r["schema"] and int(status) < 300
    }
    lists = {"ModelList", "IndexList", "DocumentList", "OperationList", "OperationItemList", "ApiKeyList"}
    # Lists are SyncPage/AsyncPage; ReadinessStatus is checked separately.
    assert response_schemas - covered == lists | {"ReadinessStatus"}


@pytest.mark.parametrize("cls, pointer", MODEL_SCHEMAS, ids=[c.__name__ for c, _ in MODEL_SCHEMAS])
def test_model_fields_match_schema(cls: type[BaseModel], pointer: str) -> None:
    props, required = flatten(resolve(pointer))
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    assert set(fields) == set(props), f"{cls.__name__}: fields differ from {pointer}"
    for name, f in fields.items():
        has_default = f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
        assert has_default == (name not in required), f"{cls.__name__}.{name}: required-ness differs"


def test_readiness_model_covers_the_schema() -> None:
    names = {f.name for f in dataclasses.fields(_models.ReadinessStatus)}
    props, _ = flatten(resolve("/components/schemas/ReadinessStatus"))
    assert names == set(props)


def response_examples() -> list[tuple[str, str, str, Any]]:
    out = []
    for op_id, op in FIXTURES["operations"].items():
        for status, r in op["responses"].items():
            for name, body in r["examples"].items():
                out.append((op_id, status, name, body))
    return out


@pytest.mark.parametrize("op_id, status, name, body", response_examples(), ids=lambda v: str(v)[:24])
def test_response_examples_validate_against_their_schema(
    op_id: str, status: str, name: str, body: Any
) -> None:
    schema = FIXTURES["operations"][op_id]["responses"][status]["schema"]
    validator(schema.lstrip("#")).validate(body)


def test_expanded_examples_still_validate() -> None:
    for key, body in FIXTURES["expanded"].items():
        op_id, status, _ = key.split("/")
        schema = FIXTURES["operations"][op_id]["responses"][status]["schema"]
        validator(schema.lstrip("#")).validate(body)


def _keep_sent(out: Any, ref: Any) -> Any:
    """``to_dict`` omits optional fields that are ``None``; compare on the keys that were sent."""
    if isinstance(out, dict) and isinstance(ref, dict):
        return {k: _keep_sent(v, ref[k]) for k, v in out.items() if k in ref}
    if isinstance(out, list) and isinstance(ref, list):
        return [_keep_sent(a, b) for a, b in zip(out, ref)]
    return out


def _drop_optional_nulls(body: Any, out: Any) -> Any:
    if isinstance(body, dict) and isinstance(out, dict):
        return {k: _drop_optional_nulls(v, out[k]) for k, v in body.items() if k in out}
    if isinstance(body, list) and isinstance(out, list):
        return [_drop_optional_nulls(a, b) for a, b in zip(body, out)]
    return body


def success_responses() -> list[tuple[str, int]]:
    return [
        (op_id, int(status))
        for op_id, op in FIXTURES["operations"].items()
        for status in op["responses"]
        if int(status) < 300
    ]


@pytest.mark.parametrize("op_id, status", success_responses(), ids=str)
def test_success_bodies_validate_and_round_trip(op_id: str, status: int) -> None:
    """The contract's example, or a schema-valid sample, parses and serializes back unchanged."""
    body = response_body(op_id, status)
    schema = FIXTURES["operations"][op_id]["responses"][str(status)]["schema"]
    validator(schema.lstrip("#")).validate(body)
    item_cls = RESULT_TYPES[op_id][1]
    objects = body["data"] if op_id in LISTS else [body]
    assert objects
    for obj in objects:
        model = item_cls.from_dict(obj)
        assert model.raw == obj
        out = model.to_dict()
        assert _keep_sent(out, obj) == _drop_optional_nulls(obj, out)
        # Required fields are always serialized, even when null.
        _, required = flatten(
            resolve(schema.lstrip("#")) if op_id not in LISTS else {"$ref": _item_ref(op_id)}
        )
        assert required <= set(out), (op_id, required - set(out))


def _item_ref(op_id: str) -> str:
    list_schema = resolve(FIXTURES["operations"][op_id]["responses"]["200"]["schema"].lstrip("#"))
    return list_schema["properties"]["data"]["items"]["$ref"]  # type: ignore[no-any-return]


def test_readiness_503_body_parses(api: MockAPI, client: breadbowl.BreadBowl) -> None:
    body = response_body("getReadiness")
    body = {**body, "ok": False}
    schema_validator("ReadinessStatus").validate(body)
    api.add(body, 503)
    status = client.health.ready()
    assert status.ok is False and status.meta is not None and status.meta.status_code == 503


# ---------------------------------------------------------------------------- requests

LISTS = {"listModels", "listIndexes", "listDocuments", "listOperations", "listOperationItems", "listApiKeys"}

# The SDK result type of each operation, and the model of its items for lists.
RESULT_TYPES: dict[str, tuple[type, type[BaseModel]]] = {
    "getHealth": (_models.HealthStatus, _models.HealthStatus),
    "getReadiness": (_models.ReadinessStatus, _models.ReadinessStatus),
    "listModels": (SyncPage, _models.Model),
    "getModel": (_models.Model, _models.Model),
    "encode": (_models.EncodeResponse, _models.EncodeResponse),
    "rerank": (_models.RerankResponse, _models.RerankResponse),
    "tokenize": (_models.TokenizeResponse, _models.TokenizeResponse),
    "listIndexes": (SyncPage, _models.Index),
    "createIndex": (_models.Index, _models.Index),
    "getIndex": (_models.Index, _models.Index),
    "updateIndex": (_models.Index, _models.Index),
    "deleteIndex": (_models.DeleteIndexResponse, _models.DeleteIndexResponse),
    "listDocuments": (SyncPage, _models.DocumentSummary),
    "upsertDocuments": (_models.Operation, _models.Operation),
    "deleteDocuments": (_models.Operation, _models.Operation),
    "getDocument": (_models.Document, _models.Document),
    "putDocument": (_models.Operation, _models.Operation),
    "updateDocument": (_models.Document, _models.Document),
    "deleteDocument": (_models.DeleteDocumentResponse, _models.DeleteDocumentResponse),
    "searchIndex": (_models.SearchResponse, _models.SearchResponse),
    "listOperations": (SyncPage, _models.Operation),
    "getOperation": (_models.Operation, _models.Operation),
    "listOperationItems": (SyncPage, _models.OperationItem),
    "cancelOperation": (_models.Operation, _models.Operation),
    "getOrganization": (_models.Organization, _models.Organization),
    "getUsage": (_models.UsageSummary, _models.UsageSummary),
    "getDailyUsage": (_models.DailyUsage, _models.DailyUsage),
    "listApiKeys": (SyncPage, _models.ApiKey),
    "createApiKey": (_models.CreatedApiKey, _models.CreatedApiKey),
    "getApiKey": (_models.ApiKey, _models.ApiKey),
    "updateApiKey": (_models.ApiKey, _models.ApiKey),
    "revokeApiKey": (_models.ApiKey, _models.ApiKey),
    "rotateApiKey": (_models.CreatedApiKey, _models.CreatedApiKey),
}


def _slots(n: int = 16, dim: int = 256) -> Any:
    routing = np.zeros((n, dim), dtype=np.float32)
    routing[:, 0] = 1.0
    value = np.full((n, dim), 0.25, dtype=np.float32)
    return routing, value


SEARCH_FILTER = {
    "and": [
        {"field": "source", "op": "eq", "value": "docs"},
        {"not": {"field": "draft", "op": "exists", "value": True}},
        {
            "or": [
                {"field": "year", "op": "gte", "value": 2025},
                {"field": "tag", "op": "in", "value": ["a", "b"]},
            ]
        },
    ]
}

# Every call of every operation, with every option the SDK exposes. Several calls per operation
# where options exclude each other.
CALLS: dict[str, list[Callable[[breadbowl.BreadBowl], Any]]] = {
    "getHealth": [lambda c: c.health.live()],
    "getReadiness": [lambda c: c.health.ready()],
    "listModels": [lambda c: c.models.list(limit=5)],
    "getModel": [lambda c: c.models.get("breadbowl-embed")],
    "encode": [
        lambda c: c.encode(
            ["a", "b"],
            input_type="document",
            model="breadbowl-embed",
            instruction="Find it.",
            include=["routing", "value", "attention", "tokens"],
            encoding_format="float",
            dtype="float32",
            attention_heads="all",
        ),
    ],
    "rerank": [
        lambda c: c.rerank(
            "q",
            ["plain text", {"id": "d2", "text": "t", "metadata": {"year": 2026, "ok": True, "s": "x"}}],
            model="breadbowl-embed",
            instruction="Find it.",
            top_n=1,
            return_documents=True,
            explain=True,
            include_attention=True,
            attention_heads="mean",
            encoding_format="base64",
            dtype="float16",
        ),
    ],
    "tokenize": [
        lambda c: c.tokenize(
            ["a", "b"],
            input_type="query",
            model="breadbowl-embed",
            instruction="Find it.",
            include_tokens=True,
        )
    ],
    "listIndexes": [lambda c: c.indexes.list(name="support-articles", limit=10)],
    "createIndex": [
        lambda c: c.indexes.create(
            "support-articles",
            description="Help-center articles",
            labels={"team": "support"},
            model="breadbowl-embed",
            search_profile="default",
            chunking={
                "strategy": "token_window",
                "max_tokens": 256,
                "overlap_tokens": 32,
                "minimum_chunk_tokens": 8,
            },
            metadata_schema={"source": "string", "year": "number", "public": "boolean"},
            text_retention="store",
            idempotency_key="create-1",
        )
    ],
    "getIndex": [lambda c: c.indexes.get("support-articles")],
    "updateIndex": [
        lambda c: c.indexes.update("support-articles", name="kb", description="d", labels={"team": "kb"})
    ],
    "deleteIndex": [lambda c: c.indexes.delete("support-articles")],
    "listDocuments": [lambda c: c.indexes.documents.list(INDEX_ID, doc_id_prefix="doc-", limit=50)],
    "upsertDocuments": [
        lambda c: c.indexes.documents.upsert(
            INDEX_ID,
            [{"doc_id": "doc-1", "text": "Keys rotate.", "metadata": {"source": "docs", "year": 2026}}],
            force=True,
            wait=10,
        ),
        lambda c: c.indexes.documents.upsert(
            INDEX_ID,
            [
                {
                    "doc_id": "doc-2",
                    "text": "Rotation.",
                    "chunks": [
                        {
                            "routing": _slots()[0],
                            "value": _slots()[1],
                            "char_start": 0,
                            "char_end": 9,
                            "token_count": 3,
                        }
                    ],
                }
            ],
            representation_id=REPRESENTATION_ID,
        ),
    ],
    "deleteDocuments": [
        lambda c: c.indexes.documents.delete_many(INDEX_ID, doc_ids=["doc-1", "doc-2"], wait=5),
        lambda c: c.indexes.documents.delete_many(
            INDEX_ID, filter={"field": "source", "op": "eq", "value": "old"}
        ),
    ],
    "getDocument": [
        lambda c: c.indexes.documents.get(
            INDEX_ID, "doc-1", include=["chunks", "text", "vectors"], encoding_format="float", dtype="float32"
        )
    ],
    "putDocument": [
        lambda c: c.indexes.documents.put(
            INDEX_ID, "doc/1", text="Keys rotate.", metadata={"year": 2026}, force=True, wait=20
        ),
        lambda c: c.indexes.documents.put(
            INDEX_ID,
            "doc-2",
            chunks=[{"routing": _slots()[0], "value": _slots()[1]}],
            representation_id=REPRESENTATION_ID,
        ),
    ],
    "updateDocument": [
        lambda c: c.indexes.documents.update(INDEX_ID, "doc-1", metadata={"year": 2027}, remove=["draft"]),
        lambda c: c.indexes.documents.update(INDEX_ID, "doc-1", metadata={"year": 2027}, mode="replace"),
    ],
    "deleteDocument": [lambda c: c.indexes.documents.delete(INDEX_ID, "doc-1")],
    "searchIndex": [
        lambda c: c.search(
            INDEX_ID,
            "how to rotate keys",
            instruction="Find it.",
            top_k=5,
            candidate_k=100,
            filter=SEARCH_FILTER,
            group_by="document",
            include=["metadata", "text", "explanation", "vectors", "attention"],
            attention_heads="all",
            encoding_format="float",
            dtype="float32",
        ),
        lambda c: c.search(INDEX_ID, vectors=_slots(), representation_id=REPRESENTATION_ID, top_k=3),
    ],
    "listOperations": [lambda c: c.operations.list(index=INDEX_ID, status="running", limit=3)],
    "getOperation": [lambda c: c.operations.get(OPERATION_ID, wait=30)],
    "listOperationItems": [lambda c: c.operations.list_items(OPERATION_ID, status="failed", limit=100)],
    "cancelOperation": [lambda c: c.operations.cancel(OPERATION_ID)],
    "getOrganization": [lambda c: c.organization.get()],
    "getUsage": [lambda c: c.usage.summary()],
    "getDailyUsage": [lambda c: c.usage.daily("2026-12-01", "2026-12-31", group_by="model")],
    "listApiKeys": [lambda c: c.api_keys.list(status="active", limit=10)],
    "createApiKey": [
        lambda c: c.api_keys.create(
            "ci",
            scopes=["encode", "indexes:read"],
            expires_at="2027-01-01T00:00:00Z",
            rate_limits={"requests_per_minute": 60, "max_concurrent_requests": 2},
        )
    ],
    "getApiKey": [lambda c: c.api_keys.get(KEY_ID)],
    "updateApiKey": [
        lambda c: c.api_keys.update(
            KEY_ID, name="ci-2", scopes=["encode"], rate_limits={"requests_per_minute": 30}
        )
    ],
    "revokeApiKey": [lambda c: c.api_keys.revoke(KEY_ID)],
    "rotateApiKey": [lambda c: c.api_keys.rotate(KEY_ID, grace_period_seconds=3600)],
}


def test_every_operation_has_a_call() -> None:
    assert set(CALLS) == set(_generated.OPERATIONS) == set(RESULT_TYPES)


def _path_pattern(template: str) -> re.Pattern[str]:
    return re.compile("^" + re.sub(r"\\\{[a-z_]+\\\}", "[^/]+", re.escape(template)) + "$")


def _query_schema(op_id: str, name: str) -> dict[str, Any]:
    op = _generated.OPERATIONS[op_id]
    for p in SPEC["paths"][op.path][op.method.lower()].get("parameters", []):
        p = resolve(p["$ref"].lstrip("#")) if "$ref" in p else p
        if p["in"] == "query" and p["name"] == name:
            return p["schema"]  # type: ignore[no-any-return]
    raise AssertionError((op_id, name))


def _typed(schema: dict[str, Any], value: str) -> Any:
    target = resolve(schema["$ref"].lstrip("#")) if "$ref" in schema else schema
    if target.get("type") == "integer":
        return int(value)
    if target.get("type") == "boolean":
        return {"true": True, "false": False}[value]
    return value


def _run_calls(op_id: str) -> tuple[MockAPI, list[Any]]:
    api = MockAPI()
    results = []
    for call in CALLS[op_id]:
        status = success_status(op_id)
        api.add(response_body(op_id, status), status)
        results.append(call(_client(api)))
    return api, results


@pytest.mark.parametrize("op_id", sorted(CALLS))
def test_request_shape(op_id: str) -> None:
    """Method, path, query, headers and body of every call match the contract."""
    fixture = FIXTURES["operations"][op_id]
    endpoint = _generated.OPERATIONS[op_id]
    api, results = _run_calls(op_id)
    for result in results:
        assert isinstance(result, RESULT_TYPES[op_id][0]), (op_id, type(result))
        if isinstance(result, SyncPage):
            assert all(isinstance(x, RESULT_TYPES[op_id][1]) for x in result.data)
    for req in api.requests:
        assert req.method == fixture["method"]
        assert _path_pattern(fixture["path"]).match(req.raw_path), (req.raw_path, fixture["path"])
        allowed = {q if isinstance(q, str) else q["name"] for q in fixture["query_params"]}
        assert set(req.params) <= allowed, (op_id, set(req.params) - allowed)
        for name, value in req.params.items():
            schema = _query_schema(op_id, name)
            validate_value(schema, _typed(schema, value))
        h = req.headers
        assert ("authorization" in h) == fixture["authenticated"]
        if fixture["authenticated"]:
            assert h["authorization"] == "Bearer k"
        assert ("idempotency-key" in h) == fixture["idempotency_key"], op_id
        if "idempotency-key" in h:
            validate_value(resolve("/components/parameters/IdempotencyKey")["schema"], h["idempotency-key"])
        if "prefer" in h:
            assert endpoint.prefer and re.fullmatch(r"wait=(\d|[1-5]\d|60)", h["prefer"]), h["prefer"]
        assert h["accept"] == "application/json"
        assert h["user-agent"].startswith("breadbowl-python/")
        if fixture["request_schema"]:
            assert h["content-type"] == "application/json"
            validator(fixture["request_schema"].lstrip("#")).validate(req.body)
        else:
            assert req.body is None and "content-type" not in h


@pytest.mark.parametrize(
    "op_id", sorted(op for op, f in FIXTURES["operations"].items() if f["request_schema"]), ids=str
)
def test_sdk_requests_cover_every_request_property(op_id: str) -> None:
    api, _ = _run_calls(op_id)
    props, _ = flatten({"$ref": FIXTURES["operations"][op_id]["request_schema"]})
    sent = set().union(*(set(r.body) for r in api.requests))
    assert sent == set(props), (op_id, set(props) - sent)


def test_query_parameters_are_all_exercised() -> None:
    for op_id, fixture in FIXTURES["operations"].items():
        api, _ = _run_calls(op_id)
        sent = set().union(*(set(r.params) for r in api.requests))
        names = {q if isinstance(q, str) else q["name"] for q in fixture["query_params"]}
        assert sent == names - {"cursor"}, (op_id, names - sent)


def test_prefer_header_is_sent_where_asked() -> None:
    sent = {op_id for op_id in CALLS if any("prefer" in r.headers for r in _run_calls(op_id)[0].requests)}
    assert sent == {k for k, v in _generated.OPERATIONS.items() if v.prefer}


def _sdk_call_for_example(client: breadbowl.BreadBowl, op_id: str, ex: dict[str, Any]) -> None:
    ex = dict(ex)
    if op_id == "encode":
        client.encode(ex.pop("input"), **ex)
    elif op_id == "rerank":
        client.rerank(ex.pop("query"), ex.pop("documents"), **ex)
    elif op_id == "createIndex":
        client.indexes.create(ex.pop("name"), **ex)
    elif op_id == "upsertDocuments":
        client.indexes.documents.upsert(INDEX_ID, ex.pop("documents"), **ex)
    elif op_id == "searchIndex":
        client.search(INDEX_ID, ex.pop("query"), **ex)
    else:  # pragma: no cover - a new request example needs a mapping here
        raise AssertionError(op_id)


def request_examples() -> list[tuple[str, str, Any]]:
    return [
        (op_id, name, ex)
        for op_id, op in FIXTURES["operations"].items()
        for name, ex in op["request_examples"].items()
    ]


@pytest.mark.parametrize("op_id, name, ex", request_examples(), ids=lambda v: str(v)[:24])
def test_contract_request_examples_are_what_the_sdk_sends(op_id: str, name: str, ex: dict[str, Any]) -> None:
    api = MockAPI()
    status = success_status(op_id)
    api.add(response_body(op_id, status), status)
    _sdk_call_for_example(_client(api), op_id, ex)
    assert api.last.body == request_example(op_id, name)
    validator(FIXTURES["operations"][op_id]["request_schema"].lstrip("#")).validate(api.last.body)


def test_path_parameters_are_one_escaped_segment(api: MockAPI, client: breadbowl.BreadBowl) -> None:
    api.add(response_body("getDocument"))
    client.indexes.documents.get("my index", "a/b?c#d%e")
    assert api.last.raw_path == "/v1/indexes/my%20index/documents/a%2Fb%3Fc%23d%25e"


def test_types_module_exports_every_generated_detail_and_request_type() -> None:
    import breadbowl.types as types

    for code, typed in _generated.ERROR_DETAILS.items():
        assert getattr(types, typed.__name__) is typed, code
    for op in FIXTURES["operations"].values():
        if op["request_schema"]:
            name = op["request_schema"].rsplit("/", 1)[-1]
            assert getattr(types, name) is getattr(_generated, name)


def test_json_bodies_are_compact_utf8(api: MockAPI, client: breadbowl.BreadBowl) -> None:
    api.add(response_body("encode"))
    client.encode("héllo", input_type="query")
    assert (
        api.last.content
        == json.dumps(
            {"input": "héllo", "input_type": "query"}, ensure_ascii=False, separators=(",", ":")
        ).encode()
    )


# ---------------------------------------------------------------------------- async parity


def _comparable(req: Any) -> tuple[Any, ...]:
    headers = {k: v for k, v in req.headers.items() if k not in ("idempotency-key", "content-length")}
    return (req.method, req.raw_path, req.params, headers, req.body)


@pytest.mark.anyio
@pytest.mark.parametrize("op_id", sorted(CALLS))
async def test_async_client_sends_the_same_requests(op_id: str) -> None:
    import inspect

    from breadbowl._pagination import AsyncPaginator

    sync_api, _ = _run_calls(op_id)
    api = MockAPI()
    aclient = breadbowl.AsyncBreadBowl(
        "k", base_url=BASE_URL, http_client=httpx.AsyncClient(transport=httpx.MockTransport(api.handler))
    )
    for call in CALLS[op_id]:
        status = success_status(op_id)
        api.add(response_body(op_id, status), status)
        result = call(aclient)  # type: ignore[arg-type]
        if isinstance(result, AsyncPaginator) or inspect.isawaitable(result):
            result = await result
        expected = RESULT_TYPES[op_id][0]
        if expected is SyncPage:
            from breadbowl._pagination import AsyncPage

            assert isinstance(result, AsyncPage)
        elif expected is _models.Operation:
            assert isinstance(result, _models.AsyncOperation)
        else:
            assert isinstance(result, expected)
    assert [_comparable(r) for r in api.requests] == [_comparable(r) for r in sync_api.requests]
