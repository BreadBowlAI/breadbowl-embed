"""Opt-in: the SDK against a running v2 API.

Set BREADBOWL_LIVE_BASE_URL and BREADBOWL_LIVE_API_KEY (a key with every scope, on an
organization you can write test indexes to). For a local API with a fake model worker, run
`pnpm dev:fake` in the service's services/api; it prints both values.
"""

from __future__ import annotations

import contextlib
import os
import uuid

import pytest

from breadbowl import BreadBowl
from breadbowl._errors import AuthenticationError, InsufficientScopeError, NotFoundError

BASE_URL = os.environ.get("BREADBOWL_LIVE_BASE_URL")
API_KEY = os.environ.get("BREADBOWL_LIVE_API_KEY")
pytestmark = pytest.mark.skipif(
    not (BASE_URL and API_KEY), reason="set BREADBOWL_LIVE_BASE_URL and BREADBOWL_LIVE_API_KEY"
)

DOCS = [
    {
        "doc_id": "rotate",
        "text": "Keys can be rotated from the dashboard.",
        "metadata": {"source": "docs", "year": 2026},
    },
    {
        "doc_id": "refunds",
        "text": "Refunds are available within 30 days.",
        "metadata": {"source": "policy", "year": 2025},
    },
    {
        "doc_id": "octopus",
        "text": "Octopuses have three hearts.",
        "metadata": {"source": "docs", "year": 2024},
    },
]


@pytest.fixture(scope="module")
def client():
    with BreadBowl(API_KEY, base_url=BASE_URL) as client:
        yield client


@pytest.fixture(scope="module")
def index(client):
    created = client.indexes.create(
        f"sdk-live-{uuid.uuid4().hex[:8]}",
        metadata_schema={"source": "string", "year": "number"},
        text_retention="store",
    )
    yield created
    with contextlib.suppress(NotFoundError):
        client.indexes.delete(created.id)


def test_service_and_models(client):
    assert client.health.ready().ok
    models = list(client.models.list())
    assert models, "no model is served"
    default = client.models.get(models[0].id)
    assert default.representation.id.startswith("sha256:")
    assert client.organization.get().id.startswith("org_")


def test_inference(client):
    encoded = client.encode("rotate an API key", input_type="query", include=["routing", "tokens"])
    item = encoded.data[0]
    assert item.routing is not None and item.token_count > 0
    tokens = client.tokenize("rotate an API key", input_type="query")
    assert tokens.data[0].token_count == item.token_count
    reranked = client.rerank("how do I rotate a key?", [doc["text"] for doc in DOCS], top_n=2)
    assert len(reranked.results) == 2
    assert reranked.results[0].score >= reranked.results[1].score


def test_documents_and_search(client, index):
    op = client.indexes.documents.upsert(index.id, DOCS, wait=30)
    op = op.wait().raise_for_failures()
    assert op.counts.upserted == 3

    hits = client.search(
        index.id,
        "rotate a key",
        top_k=5,
        filter={"field": "source", "op": "eq", "value": "docs"},
        include=["metadata", "text"],
    )
    assert {hit.doc_id for hit in hits.results} == {"rotate", "octopus"}
    assert all(hit.metadata["source"] == "docs" for hit in hits.results)
    assert hits.request_id

    newer = client.search(index.id, "anything", filter={"field": "year", "op": "gte", "value": 2025})
    assert {hit.doc_id for hit in newer.results} == {"rotate", "refunds"}

    stored = client.indexes.documents.get(index.id, "rotate", include="text")
    assert stored.text == DOCS[0]["text"]
    updated = client.indexes.documents.update(index.id, "rotate", metadata={"year": 2027})
    assert updated.metadata == {"source": "docs", "year": 2027}

    unchanged = client.indexes.documents.upsert(index.id, DOCS[1:], wait=30).wait()
    assert unchanged.counts.unchanged == 2

    deleted = client.indexes.documents.delete_many(
        index.id, filter={"field": "source", "op": "eq", "value": "policy"}, wait=30
    ).wait()
    assert deleted.counts.deleted == 1
    with pytest.raises(NotFoundError) as missing:
        client.indexes.documents.get(index.id, "refunds")
    assert missing.value.request_id


def test_ingest_many(client, index):
    documents = (
        {"doc_id": f"bulk-{n:03d}", "text": f"Bulk document number {n} about topic {n % 7}."}
        for n in range(120)
    )
    result = client.ingest(index.id, documents, batch_size=50).raise_for_failures()
    assert result.documents == 120 and result.upserted == 120 and result.batches == 3
    assert client.indexes.get(index.id).stats.document_count >= 120


def test_api_keys_and_scopes(client, index):
    created = client.api_keys.create(f"read-only-{uuid.uuid4().hex[:6]}", scopes=["indexes:read"])
    assert created.secret
    with BreadBowl(created.secret, base_url=BASE_URL, max_retries=0) as reader:
        assert reader.search(index.id, "rotate").results is not None
        with pytest.raises(InsufficientScopeError):
            reader.indexes.documents.upsert(index.id, DOCS[:1])
        client.api_keys.revoke(created.id)
        with pytest.raises(AuthenticationError):
            reader.search(index.id, "rotate")
    assert client.api_keys.get(created.id).status == "revoked"


def test_usage(client):
    summary = client.usage.summary()
    assert int(summary.meters.searches) > 0
    assert int(summary.meters.input_tokens) > 0
