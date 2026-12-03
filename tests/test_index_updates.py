"""Index: metadata filters, upsert and remove; search over a changed index equals a fresh build."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from breadbowl_embed import Embeddings, FilterError, Index, SearchProfile
from breadbowl_embed.retrieval import INDEX_FORMAT

PROFILES = ["default", "paper", "exact",
            SearchProfile("narrow", "slot-shortlist", slot_hits=5, shortlist=6, rerank=4)]
YEARS = [2019, 2020, 2021, 2022, 2023]


def corpus(n=60, slots=4, d_k=8, d_v=6, queries=4, seed=5, rid="test"):
    generator = torch.Generator().manual_seed(seed)
    docs = Embeddings(F.normalize(torch.randn(n, slots, d_k, generator=generator), dim=-1),
                      2 * torch.randn(n, slots, d_v, generator=generator), rid, "document")
    q = Embeddings(F.normalize(torch.randn(queries, slots, d_k, generator=generator), dim=-1),
                   torch.randn(queries, slots, d_v, generator=generator), rid, "query")
    ids = [f"d{i:03d}" for i in range(n)]
    metadata = [{"year": YEARS[i % 5], "source": "docs" if i % 3 else "blog", "public": i % 2 == 0} for i in range(n)]
    return docs, q, ids, metadata


def strip(results):
    """Results without the (position-dependent) document_index."""
    return [[(r.id, r.score, r.routing_score, r.value_score, r.metadata, r.explanation, r.profile) for r in row]
            for row in results]


FILTERS = [{"field": "year", "op": "gte", "value": 2021},
           {"and": [{"field": "source", "op": "eq", "value": "docs"}, {"field": "public", "op": "eq", "value": True}]},
           {"field": "year", "op": "in", "value": [2019]},
           {"not": {"field": "source", "op": "exists", "value": True}}]


@pytest.mark.parametrize("storage", ["float32", "float16", "int8"])
@pytest.mark.parametrize("profile", PROFILES, ids=lambda p: p if isinstance(p, str) else p.name)
def test_filtered_search_equals_an_index_of_the_matching_documents(storage, profile):
    docs, q, ids, metadata = corpus()
    index = Index(docs, ids, metadata=metadata, storage=storage)
    for spec in FILTERS:
        keep = [i for i, m in enumerate(metadata) if index.ids_matching(spec).count(ids[i])]
        got = index.search(q, top_k=4, profile=profile, filter=spec, explain=True)
        if not keep:
            assert got == [[] for _ in range(len(q))]
            continue
        sub = Index(docs.select(keep), [ids[i] for i in keep], metadata=[metadata[i] for i in keep], storage=storage)
        expected = sub.search(q, top_k=4, profile=profile, explain=True)
        assert strip(got) == strip(expected)
        for row in got:  # positions refer to this index; explanations name this index's slots
            for hit in row:
                assert ids[hit.document_index] == hit.id and hit.id in keep_ids(keep, ids)
                for slot_hit in (hit.explanation or {}).get("slot_hits", []):
                    assert 0 <= slot_hit["document_slot"] < 4
    # Without the routing cache the same documents are searched from storage.
    index.cache_routing = False
    index._unit = None
    assert strip(index.search(q, top_k=4, profile=profile, filter=FILTERS[0])) == \
        strip(Index(docs, ids, metadata=metadata, storage=storage).search(q, top_k=4, profile=profile,
                                                                          filter=FILTERS[0]))


def keep_ids(keep, ids):
    return {ids[i] for i in keep}


def test_filter_matching_everything_is_the_unfiltered_search():
    docs, q, ids, metadata = corpus()
    index = Index(docs, ids, metadata=metadata)
    everything = {"field": "year", "op": "exists", "value": True}
    for profile in PROFILES:
        assert index.search(q, top_k=4, profile=profile, filter=everything) == index.search(q, top_k=4, profile=profile)
    assert index.search(q, filter={"field": "year", "op": "eq", "value": 1999}) == [[] for _ in range(len(q))]
    with pytest.raises(FilterError):
        index.search(q, filter={"field": "year", "op": "between", "value": [1, 2]})
    with pytest.raises(FilterError):  # validated even when the index is empty
        Index(docs.select([]), []).search(q, filter={"field": "year"})
    assert index.ids_matching({"field": "year", "op": "eq", "value": 2019}) == ids[::5]
    assert "d001" in index and "x" not in index


def test_filtered_faiss_search_matches_torch():
    pytest.importorskip("faiss")
    docs, q, ids, metadata = corpus(n=80)
    index = Index(docs, ids, metadata=metadata)
    for profile in ("paper", "default", PROFILES[3]):
        for spec in FILTERS[:3]:
            assert index.search(q, top_k=4, profile=profile, filter=spec, backend="faiss") == \
                index.search(q, top_k=4, profile=profile, filter=spec)
            # The same slot hits explain the results (their cosines differ by float rounding only).
            explained = [index.search(q, top_k=4, profile=profile, filter=spec, backend=backend, explain=True)
                         for backend in ("faiss", "torch")]
            hits = [[[(h["query_slot"], h["rank"], h["document_slot"]) for h in r.explanation["slot_hits"]]
                     for row in results for r in row] for results in explained]
            assert hits[0] == hits[1] and any(hits[0])


@pytest.mark.parametrize("storage", ["float32", "float16", "int8"])
def test_upsert_and_remove_equal_a_fresh_index(storage, tmp_path):
    docs, q, ids, metadata = corpus(n=40)
    replacement, _, _, _ = corpus(n=40, seed=9)
    index = Index(docs.select(range(30)), ids[:30], metadata=metadata[:30], storage=storage)
    index.search(q, top_k=3)  # builds the routing cache, which the changes must keep current
    outcome = index.upsert(ids[25:40], docs.select(range(25, 40)), metadata[25:40])
    assert outcome == {"inserted": ids[30:40], "replaced": ids[25:30]}
    # Replace some documents in place (vectors and metadata) and remove others.
    changed = [3, 17, 33]
    new_meta = [{"year": 1999, "source": "new"} for _ in changed]
    assert index.upsert([ids[i] for i in changed], replacement.select(changed), new_meta) == \
        {"inserted": [], "replaced": [ids[i] for i in changed]}
    assert index.remove(["d010", "missing", "d010", "d034"]) == ["d010", "d034"]
    assert index.remove(["missing"]) == []
    # The expected index, built from scratch in the same order.
    rows, expected_ids, expected_meta = [], [], []
    for i in range(40):
        if ids[i] in ("d010", "d034"):
            continue
        source = replacement if i in changed else docs
        rows.append(source.select([i]))
        expected_ids.append(ids[i])
        expected_meta.append(new_meta[changed.index(i)] if i in changed else metadata[i])
    expected = Index(Embeddings.concat(rows), expected_ids, metadata=expected_meta, storage=storage)
    assert index.ids == expected_ids and index.metadata == expected_meta and len(index) == 38
    for profile in PROFILES:
        for spec in (None, FILTERS[0]):
            assert index.search(q, top_k=4, profile=profile, filter=spec, explain=True) == \
                expected.search(q, top_k=4, profile=profile, filter=spec, explain=True)
    np.testing.assert_array_equal(index.routing_vectors(np.arange(38)), expected.routing_vectors(np.arange(38)))
    np.testing.assert_array_equal(index.value_vectors(np.arange(38)), expected.value_vectors(np.arange(38)))
    torch.testing.assert_close(index._cached_unit_routing(), expected._cached_unit_routing(), atol=0, rtol=0)
    # Saved and reloaded (also memory-mapped) it is the same index.
    index.save(tmp_path / "index")
    for mmap in (False, True):
        loaded = Index.load(tmp_path / "index", mmap=mmap)
        assert loaded.ids == expected_ids and loaded.metadata == expected_meta
        assert loaded.search(q, top_k=5) == expected.search(q, top_k=5)


def test_upsert_on_a_memory_mapped_index_does_not_touch_its_files(tmp_path):
    docs, q, ids, metadata = corpus(n=20)
    Index(docs, ids, metadata=metadata, storage="float16").save(tmp_path / "index")
    before = {p.name: p.read_bytes() for p in (tmp_path / "index").iterdir()}
    loaded = Index.load(tmp_path / "index", mmap=True)
    other, _, _, _ = corpus(n=20, seed=11)
    loaded.upsert(["d004", "new"], other.select([4, 5]))
    assert loaded.metadata[4] == {} and loaded.ids[-1] == "new"
    loaded.remove(["d000"])
    assert {p.name: p.read_bytes() for p in (tmp_path / "index").iterdir()} == before
    assert Index.load(tmp_path / "index").search(q) == Index(docs, ids, metadata=metadata, storage="float16").search(q)


def test_upsert_validation_changes_nothing():
    docs, _, ids, metadata = corpus(n=10)
    index = Index(docs, ids, metadata=metadata)
    snapshot = (list(index.ids), [dict(m) for m in index.metadata], index.routing_vectors(range(10)).clone())
    bad = [
        (["d001", "d001"], docs.select([1, 2]), None),  # duplicate ids in one call
        (["d001", ""], docs.select([1, 2]), None),
        (["d001"], docs.select([1, 2]), None),
        ("d001", docs.select([1]), None),
        (["d001"], docs.select([1]), [{"a": 1}, {"b": 2}]),
        (["d001"], Embeddings(docs.routing[:1], docs.value[:1], "other", "document"), None),
        (["d001"], Embeddings(docs.routing[:1], docs.value[:1], "test", "query"), None),
        (["d001"], Embeddings(docs.routing[:1, :2], docs.value[:1, :2], "test", "document"), None),
    ]
    for args in bad:
        with pytest.raises(ValueError):
            index.upsert(*args)
    with pytest.raises(TypeError):
        index.upsert(["d001"], docs.routing[:1])
    with pytest.raises(TypeError):
        index.remove("d001")
    with pytest.raises(ValueError):
        index.remove([1])
    assert (index.ids, index.metadata) == snapshot[:2]
    torch.testing.assert_close(index.routing_vectors(range(10)), snapshot[2], atol=0, rtol=0)
    with pytest.raises(ValueError, match="unique"):  # add still refuses existing ids
        index.add(docs.select([0]), ["d000"])


def test_remove_everything_and_add_again():
    docs, q, ids, metadata = corpus(n=8)
    index = Index(docs, ids, metadata=metadata)
    assert index.remove(ids) == ids
    assert len(index) == 0 and index.search(q) == [[] for _ in range(len(q))]
    index.upsert(ids[:2], docs.select([0, 1]))
    assert index.ids == ids[:2] and index.metadata == [{}, {}]
    assert index.search(q, top_k=2) == Index(docs.select([0, 1]), ids[:2]).search(q, top_k=2)


def test_saved_format_is_unchanged_and_old_indexes_load(tmp_path):
    docs, q, ids, metadata = corpus(n=12)
    index = Index(docs, ids, metadata=metadata)
    index.remove(["d002"])
    index.save(tmp_path / "index")
    manifest = json.loads((tmp_path / "index/index.json").read_text())
    assert manifest["format"] == INDEX_FORMAT == "breadbowl_index_v2"
    assert "representation_spec" not in manifest  # no model given: nothing recorded
    # An index written before 0.3 (no representation_spec) is the same format.
    assert Index.load(tmp_path / "index").search(q, filter={"field": "year", "op": "lt", "value": 2021}) == \
        index.search(q, filter={"field": "year", "op": "lt", "value": 2021})
