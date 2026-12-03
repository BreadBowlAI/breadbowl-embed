"""Hosted interoperability on the real v1.3 release; skipped unless BREADBOWL_TEST_MODEL is set.

  BREADBOWL_TEST_MODEL  the v1.3 release directory (or Hub repo id already in the local cache)

The chunking fixture needs only the tokenizer (seconds). The representation checks load the
model in bfloat16, as the hosted service does (about 1.6 GB of memory).
"""
import os

import pytest
import torch
from conftest import read_conformance

from breadbowl_embed import BreadBowl, BreadBowlTokenizer, Representation
from breadbowl_embed.chunking import chunk_texts

pytestmark = pytest.mark.real_model

CHUNKING = read_conformance("chunking.json")
REPRESENTATIONS = read_conformance("representation_ids.json")


def _source() -> str:
    source = os.environ.get("BREADBOWL_TEST_MODEL")
    if not source:
        pytest.skip("set BREADBOWL_TEST_MODEL to the v1.3 release directory to run the hosted interoperability checks")
    return source


@pytest.fixture(scope="module")
def light():
    tokenizer = BreadBowlTokenizer.from_pretrained(_source(), local_files_only=True)
    if CHUNKING is None:
        pytest.skip("conformance/chunking.json is not available")
    if tokenizer.release_id != CHUNKING["model"]["release_id"]:
        pytest.skip("BREADBOWL_TEST_MODEL is not the release conformance/chunking.json was written with")
    return tokenizer


@pytest.fixture(scope="module")
def hosted_model():
    model = BreadBowl.from_pretrained(_source(), dtype="bfloat16", local_files_only=True)
    if REPRESENTATIONS is None or model.release_id != REPRESENTATIONS["release_id"]:
        pytest.skip("BREADBOWL_TEST_MODEL is not the release of conformance/representation_ids.json")
    return model


def _check_fixture(model):
    for case in CHUNKING["cases"]:
        text = CHUNKING["texts"][case["text"]]
        (chunks,) = chunk_texts(model, [text], case["chunking"])
        assert [chunk.to_dict() for chunk in chunks] == case["chunks"], case["name"]
        assert (chunks[-1].token_end if chunks else 0) == case["token_count"], case["name"]
    for invalid in CHUNKING["invalid_configs"]:
        with pytest.raises(ValueError, match=f"chunking.{invalid['field']}"):
            model.chunk(["x"], invalid["chunking"])


def test_tokenizer_only_chunking_reproduces_the_fixture(light):
    """The hosted chunker's output (conformance/chunking.json) from the tokenizer files alone."""
    assert CHUNKING["model"]["document_max_tokens"] == light.config["preprocessing"]["max_document_length"]
    _check_fixture(light)


def test_hosted_representation_id(hosted_model):
    """bfloat16 compute + float16 storage is the hosted representation (the contract's first case)."""
    case = REPRESENTATIONS["cases"][0]
    assert case["fields"]["compute_dtype"] == "bfloat16" and case["fields"]["stored_dtype"] == "float16"
    assert hosted_model.representation_id == case["fields"]["model_representation_id"]
    hosted = Representation.hosted(hosted_model)
    assert hosted.id == case["id"]
    assert hosted.canonical_json() == case["canonical_json"]
    assert hosted == hosted_model.representation()
    assert hosted.to_dict() == {"id": case["id"], **{k: v for k, v in case["fields"].items() if k != "format"}}
    float32_storage = next(c for c in REPRESENTATIONS["cases"] if c["fields"]["compute_dtype"] == "bfloat16"
                           and c["fields"]["stored_dtype"] == "float32")
    assert hosted_model.representation("float32").id == float32_storage["id"]


def test_model_chunks_encode_as_hosted_vectors(hosted_model, light):
    """The full model chunks like the tokenizer-only loader, and its chunk vectors pass the API's checks."""
    _check_fixture(hosted_model)
    text = CHUNKING["texts"]["ascii-long"]
    chunks = hosted_model.chunk([text])[0]
    assert len(chunks) > 1 and chunks == light.chunk([text])[0]
    sample = [chunks[0].text, chunks[-1].text]
    encoded = hosted_model.encode_documents(sample, return_tokens=True)
    assert not any(encoded.truncated)  # every chunk encodes whole
    # What a hosted index stores and checks for precomputed chunks: float16, unit routing rows (1e-2).
    stored = encoded.routing.to(torch.float16).float()
    assert torch.allclose(stored.norm(dim=-1), torch.ones(stored.shape[:2]), atol=1e-2)
    index = hosted_model.index(encoded, ids=["first", "last"], storage="float16")
    assert index.representation.id == REPRESENTATIONS["cases"][0]["id"]
    for a, b in zip(hosted_model.tokenize(sample, "document"), light.tokenize(sample, "document")):
        assert a.input_ids.tolist() == b.input_ids.tolist() and a.offsets == b.offsets


def test_hosted_requires_bfloat16(hosted_model):
    native = BreadBowl.from_pretrained(_source(), local_files_only=True)
    assert native.representation().compute_dtype == "float32"
    with pytest.raises(ValueError, match=r'dtype="bfloat16"'):
        Representation.hosted(native)
    assert native.representation().id != Representation.hosted(hosted_model).id
