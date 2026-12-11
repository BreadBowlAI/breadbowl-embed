import base64
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import conformance_tool, read_conformance

from breadbowl_embed import Embeddings, Index, ScoringConfig, explain, score, score_routing
from breadbowl_embed.retrieval import quantize


@pytest.mark.parametrize("batches", [(8, 128), (1, 3), (2, 1)])
def test_score_routing_is_bit_identical_to_score(batches):
    torch.manual_seed(9)
    q = Embeddings(torch.randn(5, 4, 6), torch.randn(5, 4, 3), "test", "query")
    d = Embeddings(torch.randn(7, 4, 6), torch.randn(7, 4, 3), "test", "document")
    query_batch, document_batch = batches
    full = score(q, d, query_batch_size=query_batch, document_batch_size=document_batch)
    routing = score_routing(q, d, query_batch_size=query_batch, document_batch_size=document_batch)
    assert torch.equal(routing, full.routing)
    assert torch.equal(score_routing(q, d.routing, query_batch_size=query_batch, document_batch_size=document_batch),
                       full.routing)  # documents stored without value slots
    assert score_routing(q, d.routing[:0]).shape == (5, 0)
    with pytest.raises(ValueError, match="Incompatible"):
        score_routing(q, Embeddings(d.routing, d.value, "other", "document"))
    with pytest.raises(ValueError, match="dimensions"):
        score_routing(q, torch.randn(2, 4, 5))


def test_attention_readout_matches_independent_equations_and_gradients():
    torch.manual_seed(12)
    tensors = [torch.randn(*shape, dtype=torch.float64, requires_grad=True) for shape in
               [(2, 3, 4), (5, 3, 4), (2, 3, 6), (5, 3, 6)]]
    q, d, qv, dv = tensors
    queries = Embeddings(q, qv, "test", "query")
    docs = Embeddings(d, dv, "test", "document")
    result = score(queries, docs, query_batch_size=1, document_batch_size=2)
    sim = torch.einsum("bmd,cnd->bcmn", F.normalize(q, dim=-1), F.normalize(d, dim=-1))
    routing = (0.02 * (torch.logsumexp(sim / 0.02, dim=-1) - math.log(3))).mean(-1)
    readout = torch.einsum("bcmn,cnv->bcmv", (sim / 0.1).softmax(-1), dv)
    value = (F.normalize(qv, dim=-1)[:, None] * F.normalize(readout, dim=-1)).sum(-1).mean(-1)
    expected = 0.75 * routing + 0.25 * value
    torch.testing.assert_close(result.combined, expected)
    for actual, reference in zip(torch.autograd.grad(result.combined.sum(), tensors, retain_graph=True),
                                 torch.autograd.grad(expected.sum(), tensors)):
        torch.testing.assert_close(actual, reference)


def test_raw_document_value_norms_are_not_discarded():
    q = Embeddings(torch.tensor([[[1., 0.]]]), torch.tensor([[[1., 0.]]]), "test", "query")
    d = Embeddings(torch.tensor([[[1., 0.], [1., 0.]]]), torch.tensor([[[10., 0.], [0., 1.]]]), "test", "document")
    value = score(q, d).value.item()
    assert value == pytest.approx(10 / math.sqrt(101))
    assert value > 0.99


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cancellation_and_empty_batches(dtype):
    q = Embeddings(torch.zeros(1, 2, 2, dtype=dtype), torch.ones(1, 2, 2, dtype=dtype), "test", "query")
    d = Embeddings(torch.zeros(1, 2, 2, dtype=dtype), torch.tensor([[[1., 1.], [-1., -1.]]], dtype=dtype), "test", "document")
    assert score(q, d).combined.item() == 0
    assert score(q, d.select([])).combined.shape == (1, 0)


@pytest.mark.parametrize("mode", ["logmeanexp", "max"])
def test_explain_identities_and_shapes(mode):
    torch.manual_seed(5)
    q = Embeddings(torch.randn(2, 4, 6), torch.randn(2, 4, 5), "test", "query")
    d = Embeddings(torch.randn(3, 4, 6), 3 * torch.randn(3, 4, 5), "test", "document")
    config = ScoringConfig(qk_mode=mode)
    scores = score(q, d, config=config)
    explanations = explain(q, d, config=config)
    assert len(explanations) == 2 and all(len(row) == 3 for row in explanations)
    for i in range(2):
        for j in range(3):
            e = explanations[i][j]
            assert (e.query_index, e.document_index) == (i, j)
            assert e.slot_similarity.shape == e.value_attention.shape == (4, 4)
            assert e.routing_contribution.shape == e.value_slot_cosine.shape == (4,)
            assert e.score == pytest.approx(0.75 * e.routing_score + 0.25 * e.value_score, abs=1e-6)
            assert float(e.routing_contribution.mean()) == pytest.approx(e.routing_score, abs=1e-6)
            assert float(e.value_slot_cosine.mean()) == pytest.approx(e.value_score, abs=1e-6)
            assert e.routing_score == pytest.approx(float(scores.routing[i, j]), abs=1e-6)
            assert e.value_score == pytest.approx(float(scores.value[i, j]), abs=1e-6)
            assert e.score == pytest.approx(float(scores.final[i, j]), abs=1e-6)
            torch.testing.assert_close(e.value_attention.sum(-1), torch.ones(4))
            cosine = F.normalize(q.routing[i], dim=-1) @ F.normalize(d.routing[j], dim=-1).T
            torch.testing.assert_close(e.slot_similarity, cosine)
            if mode == "max":
                torch.testing.assert_close(e.routing_contribution, cosine.max(-1).values)
            else:  # each term lies between the mean and the max cosine of its row
                assert bool((e.routing_contribution <= cosine.max(-1).values + 1e-6).all())
                assert bool((e.routing_contribution >= cosine.mean(-1) - 1e-6).all())
            matches = e.slot_matches()
            assert [m["document_slot"] for m in matches] == cosine.argmax(-1).tolist()
            assert e.to_dict()["settings"]["qk_mode"] == mode


def test_explain_reads_raw_document_values():
    q = Embeddings(torch.tensor([[[1., 0.]]]), torch.tensor([[[1., 0.]]]), "test", "query")
    d = Embeddings(torch.tensor([[[1., 0.], [1., 0.]]]), torch.tensor([[[10., 0.], [0., 1.]]]), "test", "document")
    e = explain(q, d)[0][0]
    assert e.value_score == pytest.approx(10 / math.sqrt(101))
    torch.testing.assert_close(e.value_attention, torch.tensor([[0.5, 0.5]]))


def test_incompatible_representations_fail():
    q = Embeddings(torch.ones(1, 2, 3), torch.ones(1, 2, 3), "old", "query")
    d = Embeddings(torch.ones(1, 2, 3), torch.ones(1, 2, 3), "new", "document")
    with pytest.raises(ValueError, match="Incompatible"):
        score(q, d)
    with pytest.raises(ValueError):
        ScoringConfig(tau_v=float("nan"))


# ---- conformance/scoring.json (shared with the SDKs, the hosted service and IMX) -------------------
SCORING = read_conformance("scoring.json")
needs_scoring = pytest.mark.skipif(SCORING is None, reason="conformance/scoring.json is not available")
SCORE_NAMES = {"routing_score": "routing", "value_score": "value", "score": "combined"}  # contract -> Scores
CASES = [(s, c) for s in SCORING["sets"] for c in s["cases"]] if SCORING else []


def _array(tensor: dict) -> np.ndarray:
    """A little-endian base64 tensor of the fixture (float32 or float16, or int8 in the same form)."""
    assert tensor["encoding"] == "base64" and tensor["byte_order"] == "little"
    dtype = {"float32": "<f4", "float16": "<f2", "int8": "<i1"}[tensor["dtype"]]
    raw = base64.b64decode(tensor["data"], validate=True)
    return np.frombuffer(raw, dtype=dtype).reshape(tensor["shape"]).astype(tensor["dtype"])


def _embeddings(items: list, kind: str) -> Embeddings:
    return Embeddings(torch.from_numpy(np.stack([_array(item["routing"]) for item in items]).astype(np.float32)),
                      torch.from_numpy(np.stack([_array(item["value"]) for item in items]).astype(np.float32)),
                      "conformance", kind)


def _documents(fixture_set: dict, storage: str) -> Embeddings:
    """A set's documents as `storage` holds them, read back as the library reads them."""
    documents = _embeddings(fixture_set["documents"], "document")
    if storage == "float16":
        return _embeddings([d["float16"] for d in fixture_set["documents"]], "document")
    if storage == "int8":
        index = Index(documents, [str(i) for i in range(len(documents))], storage="int8")
        positions = range(len(documents))
        return Embeddings(index.routing_vectors(positions), index.value_vectors(positions),
                          documents.representation_id, "document")
    assert storage == "float32"
    return documents


def _config(parameters: dict) -> ScoringConfig:
    assert parameters["routing_weight"] + parameters["value_weight"] == 1
    return ScoringConfig(qk_mode=parameters["routing_aggregation"], tau_k=parameters["tau_k"],
                         tau_v=parameters["tau_v"], value_mix=parameters["value_weight"])


@needs_scoring
def test_scoring_fixture_is_current():
    """conformance/scoring.json is what tools/make_conformance.py writes from the vectors it holds."""
    tool = conformance_tool()
    assert tool.fixture_matches(SCORING, tool.build_scoring())


@needs_scoring
def test_storage_reproduces_the_fixture_byte_for_byte():
    """float16 and int8 storage of the v1.3 set, from its float32 vectors, as an Index stores them."""
    fixture_set = SCORING["sets"][0]
    documents = _embeddings(fixture_set["documents"], "document")
    stored = quantize(documents, "int8")
    for i, document in enumerate(fixture_set["documents"]):
        for name in ("routing", "value", "value_scale"):
            expected = _array(document["int8"][name])
            assert stored[name][i].dtype == expected.dtype
            assert stored[name][i].tobytes() == expected.tobytes(), (i, name)
        for name in ("routing", "value"):
            expected = _array(document["float16"][name])
            assert getattr(documents, name)[i].numpy().astype(np.float16).tobytes() == expected.tobytes(), (i, name)
    index = Index(documents, [str(i) for i in range(len(documents))], storage="int8")
    positions = range(len(documents))
    assert np.array_equal(index.routing_vectors(positions).numpy(), stored["routing"].astype(np.float32))
    assert np.array_equal(index.value_vectors(positions).numpy(),
                          stored["value"].astype(np.float32) * stored["value_scale"][..., None])


@needs_scoring
@pytest.mark.parametrize(("fixture_set", "case"), CASES, ids=[f"{s['name']} | {c['name']}" for s, c in CASES])
def test_scoring_reproduces_the_fixture(fixture_set, case):
    """The library's float32 scoring, routing-only scoring and explanations agree within the fixture's tolerance."""
    queries, documents = _embeddings(fixture_set["queries"], "query"), _documents(fixture_set, case["storage"])
    config, tolerance = _config(SCORING["scoring"][case["scoring"]]), SCORING["tolerance"]["score"]
    scores = score(queries, documents, config=config)
    for name, field in SCORE_NAMES.items():
        expected = torch.tensor(case[name], dtype=torch.float64)
        assert expected.shape == (len(queries), len(documents))
        torch.testing.assert_close(getattr(scores, field).double(), expected, rtol=0, atol=tolerance)
    torch.testing.assert_close(score_routing(queries, documents, config=config).double(),
                               torch.tensor(case["routing_score"], dtype=torch.float64), rtol=0, atol=tolerance)
    for i, row in enumerate(explain(queries, documents, config=config)):
        for j, e in enumerate(row):
            for name in SCORE_NAMES:
                assert getattr(e, name) == pytest.approx(case[name][i][j], abs=tolerance)


@needs_scoring
def test_scoring_fixture_names_what_it_pins():
    from breadbowl_embed import Representation
    assert SCORING["version"] == 1 and SCORING["tolerance"] == {"score": 1e-5}
    assert set(SCORING["scoring"]) == {"logmeanexp", "max"}
    for name, parameters in SCORING["scoring"].items():
        assert parameters["routing_aggregation"] == name
        _config(parameters)  # valid for the library
    assert SCORING["int8_layout"]["name"] == "int8"
    assert set(SCORING["storages"]) == {"float32", "float16", "int8"}
    real, *synthetic = SCORING["sets"]
    assert real["name"] == real["model"]["id"] == "breadbowl-embed-v1.3"
    assert real["representation"]["model_representation_id"] == real["model"]["model_representation_id"]
    assert Representation.from_dict(real["representation"]).stored_dtype == "float32"
    assert {(c["scoring"], c["storage"]) for c in real["cases"]} == {
        (a, s) for a in ("logmeanexp", "max") for s in ("float32", "float16", "int8")}
    assert len(synthetic) == 4
    for fixture_set in synthetic:
        assert fixture_set["model"] is None and fixture_set["representation"] is None
        assert {(c["scoring"], c["storage"]) for c in fixture_set["cases"]} == {
            ("logmeanexp", "float32"), ("max", "float32")}
        for document in fixture_set["documents"]:  # float16-exact, so float16 storage changes no score
            for name in ("routing", "value"):
                values = _array(document[name])
                assert np.array_equal(values.astype(np.float16).astype(np.float32), values)
