# Conformance fixtures

Cases that every implementation of BreadBowl Embed must reproduce exactly: the open-source
library (`src/breadbowl_embed`), the SDKs (`sdks/`) and the hosted service. A change here is a
change to the contract; bump `version` and regenerate, never edit a generated file by hand.

| File | What it pins | Written by |
| --- | --- | --- |
| `representation_ids.json` | `Representation.id` (`sha256:…`) from its fields, as specified by the `Representation` schema of `sdks/openapi/bb-embed.v2.yaml`. | by hand |
| `chunking.json` | Token-window chunking (`ChunkingConfig`, strategy `token_window`) with the v1.3 tokenizer: each chunk's token window, code-point offsets and text, and configs that must be rejected. | `python tools/make_conformance.py chunking --model <v1.3 release>` |
| `filters.json` | Metadata filters (`Filter`): which records each filter matches, and invalid filters with the location of the error. | `python tools/make_conformance.py filters` |

`python tools/make_conformance.py <filters|chunking ...> --check` fails when a file differs from
what the generator writes. The library's tests check all three files: `tests/test_representation.py`,
`tests/test_filters.py`, and `tests/test_hosted_real_model.py` for `chunking.json` (it runs when
`BREADBOWL_TEST_MODEL` names the v1.3 release).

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
