"""The bridge to the open-source library: hosted vectors to ``breadbowl_embed.Embeddings``, and
locally computed vectors (library ``Embeddings``, numpy, torch) to searches and upserts.

The first part runs everywhere with a stand-in library; the second needs the real
``breadbowl_embed`` and torch and is skipped without them. To run it against the pinned
environment of the library::

    PYTHONPATH=src /path/to/library/.venv/bin/python -m pytest tests/test_bridge.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from breadbowl import AsyncBreadBowl, BreadBowl, BreadBowlError, EncodeResponse, Tensor
from breadbowl._bridge import representation_id_of
from tests.conftest import INDEX_ID, MockAPI, example, expanded

np = pytest.importorskip("numpy")

HAS_LIBRARY = (
    importlib.util.find_spec("breadbowl_embed") is not None and importlib.util.find_spec("torch") is not None
)
MODEL = example("getModel")
REPRESENTATION_ID = MODEL["representation"]["id"]
MODEL_REPRESENTATION_ID = MODEL["representation"]["model_representation_id"]


def unit_slots(n: int, slots: int = 16, dim: int = 256, seed: int = 0) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    routing = rng.standard_normal((n, slots, dim)).astype(np.float32)
    routing /= np.linalg.norm(routing, axis=-1, keepdims=True)
    value = rng.standard_normal((n, slots, dim)).astype(np.float32)
    return routing, value


def encode_body(
    n: int, input_type: str = "query", *, attention: bool = False, seed: int = 0
) -> dict[str, Any]:
    body = expanded("encode", 200, "example")
    routing, value = unit_slots(n, seed=seed)
    template = body["data"][0]
    body["input_type"] = input_type
    body["data"] = []
    for i in range(n):
        item = {
            **template,
            "index": i,
            "routing": Tensor.from_array(routing[i], axes=["slot", "dim"]).to_dict(),
            "value": Tensor.from_array(value[i], axes=["slot", "dim"]).to_dict(),
        }
        if attention:
            att = np.full((1, 16, template["token_count"]), 1.0 / template["token_count"], dtype=np.float32)
            item["attention"] = Tensor.from_array(att, axes=["head", "slot", "token"]).to_dict()
        body["data"].append(item)
    return body


@dataclass
class Vectors:
    routing: Any
    value: Any
    representation_id: str | None = None


@dataclass
class LibraryRepresentation:
    """Like library 0.3's ``breadbowl_embed.Representation``: ``.id`` plus the model's id."""

    id: str
    model_representation_id: str


# ---------------------------------------------------------------------------- stand-in library


@pytest.fixture
def fake_library(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    created: list[dict[str, Any]] = []

    class Embeddings:
        def __init__(self, routing: Any, value: Any, representation_id: str, kind: str, **extra: Any) -> None:
            created.append(
                {
                    "routing": routing,
                    "value": value,
                    "representation_id": representation_id,
                    "kind": kind,
                    **extra,
                }
            )
            self.routing, self.value, self.representation_id, self.kind = (
                routing,
                value,
                representation_id,
                kind,
            )
            self.attention = extra.get("attention")

    embed = types.ModuleType("breadbowl_embed")
    embed.Embeddings = Embeddings  # type: ignore[attr-defined]
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: a  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "breadbowl_embed", embed)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return types.SimpleNamespace(created=created, Embeddings=Embeddings)


def test_to_embeddings_with_an_explicit_model_representation_id(
    fake_library: Any, api: MockAPI, client: BreadBowl
) -> None:
    api.add(encode_body(2))
    emb = client.encode(["a", "b"], input_type="query").to_embeddings(model_representation_id="f" * 64)
    assert len(api.requests) == 1  # no model lookup
    made = fake_library.created[0]
    assert made["routing"].shape == (2, 16, 256) and made["routing"].dtype == np.float32
    assert made["kind"] == "query" and made["representation_id"] == "f" * 64
    assert "attention" not in made
    assert isinstance(emb, fake_library.Embeddings)


def test_to_embeddings_fetches_the_model_once_per_client(
    fake_library: Any, api: MockAPI, client: BreadBowl
) -> None:
    api.add(encode_body(1)).add(MODEL).add(encode_body(1, "document"))
    client.encode("q", input_type="query").to_embeddings()
    assert api.requests[1].path == f"/v1/models/{MODEL['id']}"
    client.encode("d", input_type="document").to_embeddings()
    assert len(api.requests) == 3
    assert [c["representation_id"] for c in fake_library.created] == [MODEL_REPRESENTATION_ID] * 2
    assert fake_library.created[1]["kind"] == "document"


def test_representations_learnt_from_indexes_are_reused(
    fake_library: Any, api: MockAPI, client: BreadBowl
) -> None:
    api.add(example("getIndex")).add(encode_body(1))
    client.indexes.get("kb")
    client.encode("q", input_type="query").to_embeddings()
    assert len(api.requests) == 2
    assert fake_library.created[0]["representation_id"] == MODEL_REPRESENTATION_ID


def test_attention_is_passed_through(fake_library: Any, api: MockAPI, client: BreadBowl) -> None:
    api.add(encode_body(2, attention=True))
    client.encode(["a", "b"], input_type="query", include=["routing", "value", "attention"]).to_embeddings(
        model_representation_id="f" * 64
    )
    attention = fake_library.created[0]["attention"]
    assert isinstance(attention, tuple) and len(attention) == 2 and attention[0].shape[0] == 1


def test_a_changed_model_representation_is_refused(
    fake_library: Any, api: MockAPI, client: BreadBowl
) -> None:
    changed = example("getModel")
    changed["representation"]["id"] = "sha256:" + "1" * 64
    api.add(encode_body(1)).add(changed)
    with pytest.raises(BreadBowlError, match="pass model_representation_id"):
        client.encode("q", input_type="query").to_embeddings()


def test_unbound_responses_need_the_id(fake_library: Any) -> None:
    response = EncodeResponse.from_dict(encode_body(1))
    with pytest.raises(BreadBowlError, match="model_representation_id"):
        response.to_embeddings()
    response.to_embeddings(model_representation_id="e" * 64)


def test_missing_vectors_are_explained(fake_library: Any) -> None:
    body = encode_body(1)
    del body["data"][0]["value"]
    with pytest.raises(ValueError, match='include=\\["routing", "value"\\]'):
        EncodeResponse.from_dict(body).to_embeddings(model_representation_id="e" * 64)


@pytest.mark.anyio
async def test_async_responses(fake_library: Any, api: MockAPI, aclient: AsyncBreadBowl) -> None:
    api.add(encode_body(1)).add(MODEL)
    response = await aclient.encode("q", input_type="query")
    with pytest.raises(BreadBowlError, match="ato_embeddings"):
        response.to_embeddings()
    await response.ato_embeddings()
    assert fake_library.created[0]["representation_id"] == MODEL_REPRESENTATION_ID
    await response.ato_embeddings()  # cached now
    response.to_embeddings()  # the sync path works once the representation is known
    assert len(api.requests) == 2


def test_missing_library_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "breadbowl_embed", None)
    response = EncodeResponse.from_dict(encode_body(1))
    with pytest.raises(ImportError, match=r"breadbowl\[embed\]"):
        response.to_embeddings(model_representation_id="e" * 64)


def test_to_numpy_without_the_library(api: MockAPI, client: BreadBowl) -> None:
    api.add(encode_body(3))
    routing, value = client.encode(["a", "b", "c"], input_type="query").to_numpy()
    assert routing.shape == value.shape == (3, 16, 256) and routing.dtype == np.float32


# ---------------------------------------------------------------------------- representation ids


def test_representation_id_of() -> None:
    assert representation_id_of(REPRESENTATION_ID) == REPRESENTATION_ID
    assert (
        representation_id_of(LibraryRepresentation(REPRESENTATION_ID, MODEL_REPRESENTATION_ID))
        == REPRESENTATION_ID
    )
    with pytest.raises(ValueError, match="model_representation_id"):
        representation_id_of(MODEL_REPRESENTATION_ID)
    with pytest.raises(ValueError, match="sha256"):
        representation_id_of("sha256:short")
    with pytest.raises(TypeError):
        representation_id_of(42)


# ---------------------------------------------------------------------------- local vectors -> API


def test_search_with_query_vectors(api: MockAPI, client: BreadBowl) -> None:
    routing, value = unit_slots(1)
    api.add(example("searchIndex")).add(example("searchIndex")).add(example("getIndex")).add(
        example("searchIndex")
    )
    client.search(INDEX_ID, vectors=Vectors(routing, value), representation_id=REPRESENTATION_ID, top_k=3)
    query = api.last.body["query"]
    assert set(query) == {"routing", "value", "representation_id"}
    assert query["routing"]["shape"] == [16, 256] and query["routing"]["dtype"] == "float16"
    assert query["routing"]["encoding"] == "base64" and query["routing"]["byte_order"] == "little"
    decoded = Tensor.from_dict(query["routing"]).to_numpy("float32")
    assert np.allclose(decoded, routing[0], atol=1e-3)
    # [slots, dim], a tuple, a mapping, float32 on the wire and the index's representation object
    client.search(INDEX_ID, vectors=(routing[0], value[0]), representation_id=REPRESENTATION_ID)
    index = client.indexes.get(INDEX_ID)
    client.search(
        index, vectors={"routing": routing[0], "value": value[0]}, representation_id=index.representation
    )
    assert api.last.body["query"]["representation_id"] == index.representation.id


def test_query_vectors_are_checked(client: BreadBowl) -> None:
    routing, value = unit_slots(2)
    with pytest.raises(ValueError, match="one query"):
        client.search(INDEX_ID, vectors=Vectors(routing, value), representation_id=REPRESENTATION_ID)
    with pytest.raises(ValueError, match="representation_id"):
        client.search(INDEX_ID, vectors=Vectors(routing[:1], value[:1]))
    with pytest.raises(ValueError, match="not both"):
        client.search(
            INDEX_ID, "q", vectors=Vectors(routing[:1], value[:1]), representation_id=REPRESENTATION_ID
        )
    with pytest.raises(ValueError, match="L2"):
        client.search(
            INDEX_ID, vectors=Vectors(routing[:1] * 3, value[:1]), representation_id=REPRESENTATION_ID
        )
    other = LibraryRepresentation(REPRESENTATION_ID, "b" * 64)
    with pytest.raises(ValueError, match="not comparable"):
        client.search(INDEX_ID, vectors=Vectors(routing[:1], value[:1], "a" * 64), representation_id=other)
    with pytest.raises(TypeError):
        client.search(INDEX_ID, vectors=[1, 2, 3], representation_id=REPRESENTATION_ID)


def test_upsert_vectors(api: MockAPI, client: BreadBowl) -> None:
    routing, value = unit_slots(3)
    api.add(example("upsertDocuments"))
    client.indexes.documents.upsert_vectors(
        INDEX_ID,
        ["a", "b", "c"],
        Vectors(routing, value),
        representation_id=LibraryRepresentation(REPRESENTATION_ID, MODEL_REPRESENTATION_ID),
        texts=["alpha", None, "gamma"],
        metadata=[{"n": 1}, None, {"n": 3}],
        vector_dtype="float32",
    )
    body = api.last.body
    assert body["representation_id"] == REPRESENTATION_ID
    docs = body["documents"]
    assert [d["doc_id"] for d in docs] == ["a", "b", "c"]
    assert (
        docs[0]["text"] == "alpha"
        and docs[0]["chunks"][0]["char_end"] == 5
        and docs[0]["metadata"] == {"n": 1}
    )
    assert "text" not in docs[1] and "metadata" not in docs[1]
    assert docs[2]["chunks"][0]["routing"]["dtype"] == "float32"
    assert all(len(d["chunks"]) == 1 for d in docs)
    with pytest.raises(ValueError, match="3 documents"):
        client.indexes.documents.upsert_vectors(
            INDEX_ID, ["a", "b", "c"], Vectors(routing[:2], value[:2]), representation_id=REPRESENTATION_ID
        )


def test_upsert_vectors_from_another_model_are_refused_before_sending(
    api: MockAPI, client: BreadBowl
) -> None:
    # Local vectors computed at another precision carry another model representation id (the
    # compute dtype is part of it): searching with them is refused, and so is storing them.
    routing, value = unit_slots(2)
    index = LibraryRepresentation(REPRESENTATION_ID, MODEL_REPRESENTATION_ID)
    other = Vectors(routing, value, "f" * 64)
    with pytest.raises(ValueError, match="not comparable"):
        client.indexes.documents.upsert_vectors(INDEX_ID, ["a", "b"], other, representation_id=index)
    with pytest.raises(ValueError, match="not comparable"):
        client.index(INDEX_ID).upsert_vectors(["a", "b"], other, representation_id=index)
    assert api.requests == []
    api.add(example("upsertDocuments"))
    client.indexes.documents.upsert_vectors(
        INDEX_ID, ["a", "b"], Vectors(routing, value, MODEL_REPRESENTATION_ID), representation_id=index
    )
    assert len(api.requests) == 1


@pytest.mark.anyio
async def test_async_upsert_vectors_from_another_model_are_refused_before_sending(
    api: MockAPI, aclient: AsyncBreadBowl
) -> None:
    routing, value = unit_slots(2)
    index = LibraryRepresentation(REPRESENTATION_ID, MODEL_REPRESENTATION_ID)
    with pytest.raises(ValueError, match="not comparable"):
        await aclient.indexes.documents.upsert_vectors(
            INDEX_ID, ["a", "b"], Vectors(routing, value, "f" * 64), representation_id=index
        )
    with pytest.raises(ValueError, match="not comparable"):
        await aclient.index(INDEX_ID).upsert_vectors(
            ["a", "b"], Vectors(routing, value, "f" * 64), representation_id=index
        )
    assert api.requests == []
    api.add(example("upsertDocuments"))
    await aclient.indexes.documents.upsert_vectors(
        INDEX_ID, ["a", "b"], Vectors(routing, value, MODEL_REPRESENTATION_ID), representation_id=index
    )
    assert len(api.requests) == 1


def test_upsert_with_precomputed_chunks_needs_the_representation(client: BreadBowl) -> None:
    routing, value = unit_slots(1)
    with pytest.raises(ValueError, match="representation_id"):
        client.indexes.documents.upsert(
            INDEX_ID, [{"doc_id": "a", "chunks": [{"routing": routing[0], "value": value[0]}]}]
        )


# ---------------------------------------------------------------------------- the real library

real = pytest.mark.skipif(not HAS_LIBRARY, reason="breadbowl_embed and torch are not installed")


@real
def test_real_library_embeddings_from_hosted_vectors(api: MockAPI, client: BreadBowl) -> None:
    import breadbowl_embed
    import torch

    api.add(encode_body(1, "query", seed=1)).add(MODEL).add(encode_body(2, "document", seed=2))
    queries = client.encode("q", input_type="query").to_embeddings()
    documents = client.encode(["a", "b"], input_type="document").to_embeddings()
    assert isinstance(queries, breadbowl_embed.Embeddings)
    assert queries.kind == "query" and documents.kind == "document"
    assert queries.representation_id == MODEL_REPRESENTATION_ID == documents.representation_id
    assert queries.routing.dtype == torch.float32 and tuple(documents.routing.shape) == (2, 16, 256)
    scores = breadbowl_embed.score(queries, documents)
    assert tuple(scores.combined.shape) == (1, 2) and torch.isfinite(scores.combined).all()


@real
def test_real_library_embeddings_with_attention(api: MockAPI, client: BreadBowl) -> None:
    api.add(encode_body(2, attention=True))
    emb = client.encode(["a", "b"], input_type="query").to_embeddings(
        model_representation_id=MODEL_REPRESENTATION_ID
    )
    assert emb.attention is not None and len(emb.attention) == 2 and emb.attention[0].ndim == 3


@real
def test_real_library_embeddings_as_query_and_document_vectors(api: MockAPI, client: BreadBowl) -> None:
    import breadbowl_embed
    import torch

    routing, value = unit_slots(3, seed=3)
    docs = breadbowl_embed.Embeddings(
        torch.from_numpy(routing), torch.from_numpy(value), MODEL_REPRESENTATION_ID, "document"
    )
    query = breadbowl_embed.Embeddings(
        torch.from_numpy(routing[:1]).to(torch.bfloat16).float(),
        torch.from_numpy(value[:1]),
        MODEL_REPRESENTATION_ID,
        "query",
    )
    rep = LibraryRepresentation(REPRESENTATION_ID, MODEL_REPRESENTATION_ID)
    api.add(example("upsertDocuments")).add(example("searchIndex"))
    client.index(INDEX_ID).upsert_vectors(["a", "b", "c"], docs, representation_id=rep)
    assert len(api.requests[0].body["documents"]) == 3
    client.index(INDEX_ID).search(vectors=query, representation_id=rep)
    sent = Tensor.from_dict(api.last.body["query"]["routing"]).to_numpy("float32")
    assert np.allclose(sent, routing[0], atol=1e-2)
    other = LibraryRepresentation(REPRESENTATION_ID, "0" * 64)
    with pytest.raises(ValueError, match="not comparable"):
        client.search(INDEX_ID, vectors=query, representation_id=other)
    with pytest.raises(ValueError, match="not comparable"):
        client.index(INDEX_ID).upsert_vectors(["a", "b", "c"], docs, representation_id=other)
