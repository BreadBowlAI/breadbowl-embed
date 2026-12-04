# Local and hosted: one representation

The library and the hosted BreadBowl Embed API (`bb-embed`, release 1.3) compute the same things in the same
way. Code written against either one can move to the other:

| | library (0.3) | hosted API (1.3) |
|---|---|---|
| representation identity | `Representation`, `BreadBowl.representation()` | `Representation` object, `representation_id` |
| splitting long documents | `BreadBowl.chunk`, `BreadBowlTokenizer.chunk`, `ChunkingConfig` | index `chunking` settings |
| metadata filters | `Filter`, `Index.search(filter=...)` | `filter` on `searchIndex` |
| changing an index | `Index.upsert`, `Index.remove` | `upsertDocuments`, `deleteDocuments` |

The shared cases in [`conformance/`](../conformance/README.md) pin these behaviours. The library's
tests, the SDKs and the service all check against them.

## The hosted representation

The service runs v1.3 in **bfloat16**, encodes **one text per forward pass** and stores slots as
**float16**. Load the model the same way and the library gives the same representation:

```python
from breadbowl_embed import BreadBowl, Representation

model = BreadBowl.from_pretrained("dotproductx/breadbowl-embed-v1.3", dtype="bfloat16")
representation = Representation.hosted(model)      # compute bfloat16, stored float16
representation.id                                  # 'sha256:93153068f8158c80…', as the API reports it
representation.to_dict()                           # the API's Representation object
```

`Representation.hosted(model)` refuses a model that was not loaded in bfloat16, and its error
says how to load it. `model.representation(stored_dtype="float16" | "float32")` and
`Representation.for_model(model, stored_dtype=...)` describe the representation of any load.
A native float32 load is a different representation, with a different id.

The id is `"sha256:"` followed by the SHA-256 of the canonical JSON (sorted keys, no
whitespace) of the representation's fields, plus `"format": "breadbowl_representation_v1"`.
`Representation.from_dict` parses an API object and refuses it when its `id` does not match its
fields. Two sets of vectors can be mixed only when their ids are equal: if the model release,
the compute dtype, the stored dtype or a dimension differs, the id differs.

The service accepts vectors you computed (precomputed query vectors on `searchIndex`, and
precomputed chunks on `upsertDocuments`) when the request's `representation_id` equals the
index's. The routing rows must be L2-normalised (within 1e-2). The library's routing slots are
unit vectors, and they stay within that tolerance after rounding to float16. The `breadbowl` SDK
([`sdks/python`](../sdks/python)) sends the vectors.

A local `Index` reports its representation as `index.representation` when the model is known
(`model.index(...)`, `model.load_index(...)`) and its storage is `float16` or `float32`. Saved
indexes record it in `index.json` as `representation_spec`, and loading checks it. `int8`
storage has no API representation, so its `representation` is `None`. To search like the
service, store as `float16`.

## Chunking

The hosted chunker is part of the library:

```python
from breadbowl_embed import BreadBowlTokenizer, ChunkingConfig

tokenizer = BreadBowlTokenizer.from_pretrained("dotproductx/breadbowl-embed-v1.3")  # no weights downloaded
chunks = tokenizer.chunk([long_text], ChunkingConfig(overlap_tokens=32))[0]
for chunk in chunks:
    print(chunk.chunk_index, chunk.token_start, chunk.token_end, chunk.char_start, chunk.char_end)
vectors = model.encode_documents([chunk.text for chunk in chunks])
```

`model.chunk(...)` gives the same chunks as `tokenizer.chunk(...)`. `BreadBowlTokenizer` loads
only a release's verified tokenizer and text formats, so it can plan chunking and count tokens
without the 3 GB weights. `chunk_text(model, text, config)` chunks a single text.

`ChunkingConfig` has the API's fields and defaults:

| field | default | rule |
|---|---|---|
| `max_tokens` | the model's document limit (384 for v1.3) | 1 to the document limit |
| `overlap_tokens` | 64 | 0 or more, and less than `max_tokens` |
| `minimum_chunk_tokens` | 32 | 0 to `max_tokens` |
| `strategy` | `"token_window"` | the only strategy |

The text's content tokens (the document template and special tokens excluded) are cut into
windows of `max_tokens` that overlap by `overlap_tokens`. Each window's text is the original
text between its first token's start offset and its last token's end offset. If a window's text
re-tokenises to more tokens than the document limit, which can happen at byte-level BPE merge
boundaries, the window is shortened until it fits. Every chunk therefore encodes without
truncation. A last chunk shorter than `minimum_chunk_tokens` is joined to the previous chunk,
but only if the joined text still fits. Offsets are Unicode code points, as everywhere in the API.
A text with no tokens (`""`) has no chunks; whitespace is tokens for v1.3, so it is chunked.

`max_tokens` above the document limit raises an error that names the field, as the API does,
instead of being capped silently.

## Metadata filters

`Index.search(..., filter=...)` takes a filter in the API's grammar:

```python
hits = index.search(queries, top_k=5, filter={"and": [
    {"field": "source", "op": "eq", "value": "docs"},
    {"field": "year", "op": "gte", "value": 2024},
    {"not": {"field": "draft", "op": "eq", "value": True}},
]})
```

A condition is `{"field", "op", "value"}`. The operators are `eq`, `ne`, `in`, `nin` (a list of
1 to 100 scalars), `gt`, `gte`, `lt`, `lte` (a finite number) and `exists` (a boolean).
Conditions combine with `{"and": [...]}`, `{"or": [...]}` (each 1 to 64 filters) and
`{"not": filter}`. Field names are 1 to 64 letters, digits, `_` or `-`, and strings are at most
1024 characters. `and`, `or` and `not` nest at most 4 deep, and a filter holds at most 64
conditions.

* Numbers compare by value (`2025 == 2025.0`), and strings compare exactly.
* Booleans equal only booleans: `true` is not `1`.
* `gt`, `gte`, `lt` and `lte` match numbers only.
* A document without the field (or with `null` in it) matches only `ne`, `nin` and
  `exists: false`.

An invalid filter raises `FilterError`, a `ValueError` whose `path` locates the problem as in the
API's `UnsupportedFilterDetails` (`("and", 1, "op")`), and its message says why. `Filter(spec)`
validates and compiles a filter once. `filter.matches(metadata)`, `index.ids_matching(filter)`
and `breadbowl_embed.filters.matches(spec, metadata)` evaluate it.

The filter restricts the documents **before** candidates are generated. Filtered results equal
the results of an index that holds only the matching documents, for every search profile and
storage type. A selective filter therefore does not leave the shortlist empty.

## Changing an index

```python
index.upsert(["doc-1#0", "doc-9#0"], vectors, metadata=[{"source": "docs"}, {"source": "blog"}])
# {"inserted": ["doc-9#0"], "replaced": ["doc-1#0"]}
index.remove(["doc-3#0", "doc-3#1"])          # the ids that were present
"doc-1#0" in index                            # True
```

`upsert(ids, embeddings, metadata=None)` replaces existing ids in place, keeping their
positions, and appends new ones. Replaced documents get the new metadata (`{}` when
`metadata` is `None`). `remove(ids)` ignores unknown ids and returns the ids it removed. Later
documents move up, so `SearchResult.document_index` refers to the index as it is now. After any
mix of `add`, `upsert` and `remove`, searches return the same results as an index built from
scratch with the same documents in the same order. Saving writes the same format
(`breadbowl_index_v2`). Changing a memory-mapped index never writes to its files: the changes
live in memory until you `save` the index to a new directory.

## Where local and hosted differ

* **Metadata.** The API accepts flat objects of at most 64 keys and 8 KiB, with string, number
  or boolean values. A local `Index` stores any JSON-serialisable mapping. Filters never match
  list or object values with `eq`, `in` or ranges, so those values match `ne` and `nin`. Keep
  metadata in the API's shape if you plan to upload it.
* **Declared metadata types.** A hosted index can declare field types (`metadata_schema`). They
  are checked on upsert and in filters. The local `Index` has no declared types.
* **Large integers.** Python compares integers exactly. The service compares JSON numbers as
  double-precision floats, so integers above 2^53 that differ only beyond that precision can
  compare equal there.
* **Results.** The service returns chunks of documents (`doc_id`, `chunk_index`, optionally
  grouped by document). A local `Index` holds whatever ids you give it, for example
  `f"{doc_id}#{chunk_index}"`. Final ties order by id in both.
* **Batching.** Encode with the default `batch_size=1`, as the service does. In bfloat16, padded
  batches change slots slightly (see [validation](validation.md)).
