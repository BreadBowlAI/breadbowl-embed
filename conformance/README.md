# Conformance fixtures

Cases that every implementation of BreadBowl Embed must reproduce exactly: the open-source
library (`src/breadbowl_embed`), the SDKs (`sdks/`) and the hosted service. A change here is a
change to the contract; bump `version` and regenerate, never edit a generated file by hand.

| File | What it pins | Written by |
| --- | --- | --- |
| `representation_ids.json` | `Representation.id` (`sha256:…`) from its fields, as specified by the `Representation` schema of `sdks/openapi/bb-embed.v1.yaml`. | by hand |
| `chunking.json` | Token-window chunking (`ChunkingConfig`, strategy `token_window`) with the v1.3 tokenizer: each chunk's token window, code-point offsets and text, and configs that must be rejected. | `python tools/make_conformance.py chunking --model <v1.3 release>` |
| `filters.json` | Metadata filters (`Filter`): which records each filter matches, and invalid filters with the location of the error. | `python tools/make_conformance.py filters` |
| `scoring.json` | Pair scoring (`ScoringParameters`): `routing_score`, `value_score` and `score` of v1.3 queries and documents (from float32, float16 and int8 storage) and of small synthetic sets, for the routing aggregations `logmeanexp` and `max`; and the float16 and int8 storage itself (layout `int8`), byte for byte. | `python tools/make_conformance.py scoring` |
| `shortlist.json` | The document shortlist of the `routing_slot_hits` search profile: from each query slot's hits, the best chunks by the mean of their best hit per query slot (a slot without a hit counts -1). | `python tools/make_conformance.py shortlist` |

`python tools/make_conformance.py <filters|chunking ...|scoring|shortlist> --check` fails when a file
differs from what the generator writes. The library's tests check all five files:
`tests/test_representation.py`, `tests/test_filters.py`, `tests/test_scoring.py`,
`tests/test_retrieval.py` for `shortlist.json`, and `tests/test_hosted_real_model.py` for
`chunking.json` (it runs when `BREADBOWL_TEST_MODEL` names the v1.3 release). The TypeScript SDK's
`test/scoring.test.ts` checks `scoring.json`. The hosted service copies `scoring.json` and
`shortlist.json` from `main` and checks its worker's scores and its shortlist against them.

## chunking.json

Each case chunks `texts[case.text]` with `configs[case.config]`. `case.chunking` is that config
resolved for the model, with `max_tokens` filled in as the document limit (384). For each case
the file gives `token_count` (the text's content tokens) and `chunks`. Each chunk has
`chunk_index`, `token_start`, `token_end`, `token_count`, `char_start`, `char_end` and `text`.

* Offsets count Unicode **code points** and are end-exclusive:
  `text == texts[case.text][char_start:char_end]`. JavaScript strings index UTF-16 code units,
  so convert them first (for example with `Array.from(text)`) before slicing.
* `model` names the release (`release_id`) and gives the checksums of the tokenizer files the
  cases were written with. The cases depend on the tokenizer, not on the weights.
* `coverage` shows that every rule of the algorithm is exercised. It counts the windows that were:
  * shrunk, because their text re-tokenises to more than the document limit;
  * merged, because a short last window was joined to the previous one;
  * left unmerged, because the merged text would not fit.
* `invalid_configs` must be rejected. `field` is the `ChunkingConfig` field the error names.
  A `max_tokens` above the model's document limit is rejected (the hosted worker caps it instead).
* The tokenizer's NFC normaliser composes some combining sequences. The composed token's
  offsets then end before the combining mark: in `"café x"` the token `fé` has offsets
  (2, 4). If a chunk boundary falls there, the mark is in neither chunk's `text`. The cases record
  this as it happens.
* `""` has no chunks (`token_count` 0). The API never sends an empty text (documents are
  non-empty), but implementations of the algorithm must handle it.

## filters.json

`records` are metadata objects with ids. Each entry in `cases` lists, in record order, the ids
its `filter` matches. Semantics (the `Filter` schema):

* Numbers compare by value: `2025` equals `2025.0`.
* Strings compare exactly, with no case folding or Unicode normalisation.
* Booleans equal only booleans: `true` is not `1`.
* `gt`, `gte`, `lt` and `lte` match only numeric values.
* A record without the field matches only `ne`, `nin` and `exists: false`.
* A value of a different type from the filter's value does not match `eq` or `in`, so it matches
  `ne` and `nin`.

Each entry in `invalid` must be rejected. Its `path` locates the error from the filter's root, as
object keys and array positions. This is the API's `UnsupportedFilterDetails.path`, relative to
`filter`. The error is located at:

* the node itself (`[]`, `["and", 0]`, ...) when it is not an object, has unknown or missing keys,
  or mixes a condition with `and`, `or` or `not`;
* `[..., "field"]`, `[..., "op"]` or `[..., "value"]` for a bad member of a condition, and
  `[..., "value", i]` for a bad element of an `in` or `nin` array;
* `[..., "and"]`, `[..., "or"]` or `[..., "not"]` when the operand has the wrong type (`and` and
  `or` take an array, `not` takes an object), or when the array is empty or holds more than 64 filters;
* the first logical node that would be a fifth level of nesting. `and`, `or` and `not` may nest
  at most 4 deep, counting each one on the way from the root to a condition (a bare condition has
  depth 0);
* `[]` (the root) when the whole filter holds more than 64 conditions.

Structure is checked depth-first in document order, and the condition count is checked last. A
filter with several problems therefore reports the first one found in that order. Each case has
one problem, except "or with 65 filters", which also has 65 conditions; the length of its array
is what gets reported. `limits` lists the bounds the cases assume.

## scoring.json

Sets of queries and documents. Each case scores every query of its set against every document
with `scoring[case.scoring]`, from the storage `case.storage`. `routing_score`, `value_score` and
`score` are `[query][document]`, named as the API names them (the library's `Scores` calls them
`routing`, `value` and `combined`).

* The first set, `breadbowl-embed-v1.3`, holds three queries and four documents encoded by that
  release, plus one constructed document. Its `model` names the release (`id`, `release_id`,
  Hugging Face repository and revision) and how the vectors were made: bfloat16 compute, as the
  hosted service computes, one text per forward pass. Its `representation` is the API's
  `Representation` of the vectors as stored here (float32). It is scored from all three storages.
* Four synthetic sets (`model` and `representation` null) pin corner cases at 4 slots of 8 or 6
  dimensions: random vectors with `value_dim` unlike `routing_dim`, the query itself and its
  negation as documents, routing and value slots far from unit length, and a single document.
  Their documents are float16-exact, so float16 storage gives the same scores; their cases are
  `float32`. They come from numpy's `RandomState(20261211)`.
* Vectors are contract `Base64Tensor`s (little-endian), one `[slots, dim]` tensor per text, the
  form `encode` returns. Each set's `dimensions` gives `slots`, `routing_dim` and `value_dim`.
* `scoring` holds the `ScoringParameters` of each routing aggregation public releases support:
  `logmeanexp` (the release's default, the Models API's `scoring_defaults`) and `max`, with the
  same temperatures and weights. Scoring follows the `ScoringParameters` description: routing
  slots are compared by cosine (both sides L2-normalised); the query's value slots are
  L2-normalised; the document's value slots are raw; a vector of zeros stays zero. In the
  library's `ScoringConfig`, `qk_mode` is `routing_aggregation`, `value_mix` is `value_weight`,
  and `routing_weight` is `1 - value_mix`.
* `storages` says what each storage scores:
  * `float32`: the documents' vectors as given;
  * `float16`: `documents[].float16`, the float32 vectors rounded to float16 (to nearest, ties to
    even), as the hosted service stores documents. Every implementation must reproduce these
    bytes exactly; they widen to float32 exactly;
  * `int8`: `documents[].int8` read back. Routing is read as the int8 numbers (direction only),
    and value as `float32(value_int8 * value_scale)`.
* `int8_layout` describes layout `int8`, the one the library's `Index(storage="int8")` and IMX
  feeds store: per vector, `scale = max|x| / 127` in float32 (1 for an all-zero vector) and
  `q = round_half_even(x / scale)` as int8; routing scales are dropped. Every implementation must
  reproduce each document's `int8` bytes and `value_scale` exactly from its float32 vectors. A
  different quantization is a new layout with a new name.
* The constructed document (`source: "constructed"`, `note`) adds the cases real vectors rarely
  hit: exact ties for round-half-even in both signs, an entry that quantizes to -127, and an
  all-zero routing and value slot.
* `tolerance.score` (1e-5, absolute) is how far an implementation's scores may be from the
  file's. The file's scores are the library's scoring evaluated in float64 from the stored
  inputs, to 12 significant digits. The library's own float32 scoring is within 1.2e-7 of them,
  and the TypeScript SDK (float32 inputs, float64 arithmetic) within 2e-8. Scores are in cosine
  units, so the tolerance allows any float32 or float64 summation order without hiding a wrong
  formula. On the v1.3 vectors, a temperature 5% off moves some score by more than 1e-3, and
  normalising the document's values (or not the query's) by more than 0.02. Storage moves v1.3
  scores by up to 9.5e-6 (float16) and 6.4e-4 (int8), so compare each storage's case with its
  own scores.
* `--check` recomputes everything from the vectors in the file, and allows numbers to move by
  1e-9 (float64 matrix products differ slightly between machines). `generated_with` records the
  versions that wrote the file and is not compared. `--vectors` reads new v1.3 vectors from the
  `vectors.safetensors` that IMX's `make_test_vectors.py` writes.

## shortlist.json

The `routing_slot_hits` search profile first finds each query slot's nearest document slots, then
shortlists documents from those hits before scoring them exactly. Each case gives the hits and the
shortlist they produce.

* `hits[q]` lists query slot `q`'s hits as `{chunk, score}` (a cosine). A chunk may have several
  hits in one query slot, where its best counts, and none in another.
* A chunk's `shortlist_score` is the mean over the `query_slots` of its best hit in each slot,
  counting -1 for a slot where it has no hit. `query_slots_hit` counts the slots where it has one.
* `expected` lists the best `shortlist` chunks by `shortlist_score`, best first. No two are within
  1e-6 of each other, because the library's order of ties is not part of the contract. There may
  be fewer than `shortlist` chunks.
* Three cases are written by hand. The fourth, `v1.3-query-0`, takes the first query of
  `scoring.json`'s v1.3 set and its four model-made documents: each query slot's 8 nearest
  document slots by cosine, computed in float64 and written as float32.
* `tolerance.shortlist_score` (1e-9) allows for summation order. The order and
  `query_slots_hit` must match exactly. The expected order comes from the library's
  `breadbowl_embed._search.rank_documents_from_slot_hits`.
