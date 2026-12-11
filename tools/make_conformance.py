"""Write (or check) the shared conformance fixtures in conformance/.

  python tools/make_conformance.py filters  [--check]
  python tools/make_conformance.py chunking --model PATH_OR_REPO [--revision REV] [--check]
  python tools/make_conformance.py scoring  [--vectors PATH] [--check]
  python tools/make_conformance.py shortlist [--check]

filters.json: metadata records, filters with the ids they must match, and invalid filters with
the path of the offending part. The expected results below are written by hand from the API's
`Filter` semantics; the library must agree before the file is written.

chunking.json: texts (ASCII, CJK, emoji and other multi-byte text, combining marks, whitespace,
empty, long multi-chunk documents) chunked under several configs with the v1.3 tokenizer. The
expected chunks come from breadbowl_embed.chunking; only the tokenizer is loaded (no weights).

scoring.json: sets of query and document slot vectors and the routing_score, value_score and
score of every pair under each public routing aggregation. The first set holds v1.3 vectors
with their float16 and int8 storage, scored from float32, float16 and int8; small synthetic sets
pin corner cases at other dimensions. The scores come from breadbowl_embed.scoring, evaluated in
float64. The v1.3 vectors were made once with the real model (IMX's make_test_vectors.py:
bfloat16 compute, one text per forward pass). `--vectors` reads them from that script's
vectors.safetensors; without it they are read from the scoring.json on disk, and everything else
is recomputed. The synthetic vectors come from numpy's RandomState, whose stream is frozen.

shortlist.json: per-query-slot hits and the chunks the routing_slot_hits search profile
shortlists from them (breadbowl_embed._search.rank_documents_from_slot_hits): hand-written cases,
and one from the slots of scoring.json's v1.3 set.

With --check nothing is written: the command fails if the file on disk differs from what it
would write (scores may differ by 1e-9, the noise of float64 matrix products across machines;
`generated_with` records what wrote the file and is not compared).
A changed case is a changed contract: bump `version` in the file when it changes.
"""
from __future__ import annotations

import argparse
import base64
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFORMANCE = ROOT / "conformance"
sys.path.insert(0, str(ROOT / "src"))

FILTERS_VERSION = 1
CHUNKING_VERSION = 1
SCORING_VERSION = 1
SHORTLIST_VERSION = 1

# ---- filters ------------------------------------------------------------------------------------
RECORDS = [
    ("a", {"source": "docs", "year": 2025, "public": True, "score": 0.5, "lang": "en"}),
    ("b", {"source": "blog", "year": 2024, "public": False, "score": 1, "lang": "de"}),
    ("c", {"source": "docs", "year": 2025.0, "public": True}),  # a float equal to 2025
    ("d", {"source": "Docs", "year": "2025", "public": "true", "lang": "en"}),  # strings, not number/boolean
    ("e", {"source": "faq", "year": 2026, "public": 1, "score": -3.25}),  # public is the number 1
    ("f", {}),
    ("g", {"source": "docs", "year": 2023, "public": False, "score": 0, "lang": "en"}),
    ("h", {"source": "", "year": 0, "public": False, "score": 0.0}),
    ("i", {"source": "docs ", "year": 2025.5, "lang": "EN"}),
    ("j", {"source": "naïve", "year": -1, "score": 1e-300, "lang": "fr"}),
]
ALL = sorted(name for name, _ in RECORDS)


def cond(field, op, value):
    return {"field": field, "op": op, "value": value}


def everything_but(*names):
    return [x for x in ALL if x not in names]


DOCS = cond("source", "eq", "docs")
# (name, filter, ids that must match), by hand from the semantics.
FILTER_CASES = [
    ("eq string is exact (case, whitespace)", DOCS, ["a", "c", "g"]),
    ("eq integer matches an equal float", cond("year", "eq", 2025), ["a", "c"]),
    ("eq float matches an equal integer", cond("year", "eq", 2025.0), ["a", "c"]),
    ("eq string does not match a number", cond("year", "eq", "2025"), ["d"]),
    ("eq true matches booleans only", cond("public", "eq", True), ["a", "c"]),
    ("eq 1 does not match true", cond("public", "eq", 1), ["e"]),
    ("eq false matches booleans only", cond("public", "eq", False), ["b", "g", "h"]),
    ("eq 0 does not match false", cond("public", "eq", 0), []),
    ("eq 0 matches 0 and 0.0", cond("score", "eq", 0), ["g", "h"]),
    ("eq empty string", cond("source", "eq", ""), ["h"]),
    ("eq non-ASCII string", cond("source", "eq", "naïve"), ["j"]),
    ("eq does not normalise Unicode", cond("source", "eq", "naïve"), []),
    ("ne matches missing fields and other values", cond("source", "ne", "docs"), everything_but("a", "c", "g")),
    ("ne matches values of another type", cond("year", "ne", 2025), everything_but("a", "c")),
    ("in over strings", cond("source", "in", ["docs", "faq"]), ["a", "c", "e", "g"]),
    ("in with mixed types", cond("year", "in", ["2025", 2024]), ["b", "d"]),
    ("in true", cond("public", "in", [True]), ["a", "c"]),
    ("in true and 1", cond("public", "in", [True, 1]), ["a", "c", "e"]),
    ("in integer matches an equal float", cond("score", "in", [1.0]), ["b"]),
    ("in with 100 values", cond("year", "in", list(range(1926, 2026))), ["a", "b", "c", "g"]),
    ("nin matches missing fields", cond("lang", "nin", ["en"]), ["b", "c", "e", "f", "h", "i", "j"]),
    ("gt matches numbers only", cond("year", "gt", 2024), ["a", "c", "e", "i"]),
    ("gte", cond("year", "gte", 2025), ["a", "c", "e", "i"]),
    ("lt", cond("year", "lt", 2024), ["g", "h", "j"]),
    ("lte with a float bound", cond("score", "lte", 0.5), ["a", "e", "g", "h", "j"]),
    ("gt 0", cond("score", "gt", 0), ["a", "b", "j"]),
    ("gt never matches booleans", cond("public", "gt", 0), ["e"]),
    ("gte with a negative bound", cond("year", "gte", -1), ["a", "b", "c", "e", "g", "h", "i", "j"]),
    ("exists true", cond("lang", "exists", True), ["a", "b", "d", "g", "i", "j"]),
    ("exists false", cond("lang", "exists", False), ["c", "e", "f", "h"]),
    ("exists true with an empty-string value", cond("source", "exists", True), everything_but("f")),
    ("and", {"and": [DOCS, cond("year", "gte", 2025)]}, ["a", "c"]),
    ("and with one filter", {"and": [DOCS]}, ["a", "c", "g"]),
    ("or", {"or": [cond("source", "eq", "faq"), cond("public", "eq", False)]}, ["b", "e", "g", "h"]),
    ("or with one filter", {"or": [cond("year", "eq", 2026)]}, ["e"]),
    ("not", {"not": DOCS}, everything_but("a", "c", "g")),
    ("not exists", {"not": cond("lang", "exists", True)}, ["c", "e", "f", "h"]),
    ("not of a range on missing fields", {"not": cond("score", "gt", 0)}, ["c", "d", "e", "f", "g", "h", "i"]),
    ("not not", {"not": {"not": DOCS}}, ["a", "c", "g"]),
    ("nesting depth 4", {"and": [{"or": [{"not": {"and": [DOCS]}}, cond("year", "eq", 2026)]}]},
     everything_but("a", "c", "g")),
    ("64 conditions", {"or": [cond("year", "eq", y) for y in range(1962, 2026)]}, ["a", "b", "c", "g"]),
    ("and of or", {"and": [{"or": [cond("lang", "eq", "en"), cond("lang", "eq", "de")]},
                           {"or": [cond("public", "eq", False), cond("score", "gte", 0.5)]}]}, ["a", "b", "g"]),
]

C = cond("year", "eq", 2025)
# (name, filter, path of the offending part).
INVALID_FILTERS = [
    ("not an object", [C], []),
    ("a string", "source = docs", []),
    ("empty object", {}, []),
    ("unknown keys", {"field": "year", "op": "eq", "value": 1, "extra": True}, []),
    ("missing value", {"field": "year", "op": "eq"}, []),
    ("no condition or logical key", {"year": 2025}, []),
    ("and and or in one object", {"and": [C], "or": [C]}, []),
    ("condition and logical keys mixed", {**C, "and": [C]}, []),
    ("unknown operator", cond("year", "between", 1), ["op"]),
    ("operators are lower case", cond("year", "EQ", 1), ["op"]),
    ("operator not a string", cond("year", 1, 1), ["op"]),
    ("field with a space", cond("bad field", "eq", 1), ["field"]),
    ("field with a dot", cond("a.b", "eq", 1), ["field"]),
    ("empty field", cond("", "eq", 1), ["field"]),
    ("field of 65 characters", cond("x" * 65, "eq", 1), ["field"]),
    ("field not a string", cond(5, "eq", 1), ["field"]),
    ("eq with an array", cond("year", "eq", [2025]), ["value"]),
    ("eq with null", cond("year", "eq", None), ["value"]),
    ("eq with an object", cond("year", "eq", {"gte": 1}), ["value"]),
    ("eq with a string of 1025 characters", cond("source", "eq", "x" * 1025), ["value"]),
    ("in with a scalar", cond("source", "in", "docs"), ["value"]),
    ("in with no values", cond("source", "in", []), ["value"]),
    ("in with 101 values", cond("year", "in", list(range(101))), ["value"]),
    ("in with null", cond("source", "in", ["docs", None]), ["value", 1]),
    ("in with a nested array", cond("source", "in", [["docs"]]), ["value", 0]),
    ("nin with a string of 1025 characters", cond("source", "nin", ["x" * 1025]), ["value", 0]),
    ("gt with a string", cond("year", "gt", "2025"), ["value"]),
    ("gt with a boolean", cond("year", "gt", True), ["value"]),
    ("lte with an array", cond("year", "lte", [1]), ["value"]),
    ("exists with a string", cond("lang", "exists", "true"), ["value"]),
    ("exists with 1", cond("lang", "exists", 1), ["value"]),
    ("and with an object", {"and": C}, ["and"]),
    ("and with no filters", {"and": []}, ["and"]),
    ("or with 65 filters", {"or": [C] * 65}, ["or"]),
    ("not with an array", {"not": [C]}, ["not"]),
    ("invalid nested condition", {"and": [C, {"or": [C, cond("year", "gt", "x")]}]}, ["and", 1, "or", 1, "value"]),
    ("nesting depth 5", {"and": [{"or": [{"not": {"and": [{"or": [C]}]}}]}]}, ["and", 0, "or", 0, "not", "and", 0]),
    ("65 conditions", {"and": [{"or": [C] * 33}, {"or": [C] * 32}]}, []),
]


def build_filters() -> dict:
    from breadbowl_embed.filters import MAX_CONDITIONS, MAX_DEPTH, MAX_LIST_VALUES, MAX_STRING_LENGTH, Filter, FilterError
    records = [{"id": name, "metadata": metadata} for name, metadata in RECORDS]
    cases = []
    for name, spec, expected in FILTER_CASES:
        got = [record["id"] for record in records if Filter(spec).matches(record["metadata"])]
        if got != expected:
            raise SystemExit(f"filters: case {name!r}: the library matches {got}, the case expects {expected}")
        cases.append({"name": name, "filter": spec, "expected": expected})
    invalid = []
    for name, spec, path in INVALID_FILTERS:
        try:
            Filter(spec)
        except FilterError as error:
            if list(error.path) != path:
                raise SystemExit(f"filters: invalid case {name!r}: the library reports {list(error.path)}, "
                                 f"the case expects {path}") from None
        else:
            raise SystemExit(f"filters: invalid case {name!r} was accepted")
        invalid.append({"name": name, "filter": spec, "path": path})
    names = [c["name"] for c in cases] + [c["name"] for c in invalid]
    if len(set(names)) != len(names):
        raise SystemExit("filters: case names must be unique")
    return {
        "$comment": "Conformance cases for metadata filters (bb-embed API Filter). Shared by the breadbowl-embed "
                    "library, the SDKs and the hosted service. `cases`: the ids of `records` each filter matches, "
                    "in record order. `invalid`: filters every implementation must reject; `path` locates the "
                    "offending part from the filter's root (object keys and array positions). Written by "
                    "tools/make_conformance.py filters.",
        "version": FILTERS_VERSION,
        "limits": {"max_depth": MAX_DEPTH, "max_conditions": MAX_CONDITIONS, "max_values": MAX_LIST_VALUES,
                   "max_string_length": MAX_STRING_LENGTH},
        "records": records, "cases": cases, "invalid": invalid,
    }


# ---- chunking -----------------------------------------------------------------------------------
def _ascii_long() -> str:
    subjects = ["The octopus", "A mantis shrimp", "The archive", "Our search index", "The tide table",
                "A lighthouse keeper", "The compiler", "Every routing slot"]
    verbs = ["records", "ignores", "compresses", "rediscovers", "measures", "translates", "outlives"]
    objects = ["three hearts", "the brightest colours", "forgotten letters", "sixteen value vectors",
               "the spring tides", "a storm in 1893", "nested loops", "long documents"]
    sentences = []
    for i in range(170):
        sentences.append(f"{subjects[i % 8]} {verbs[(i * 3) % 7]} {objects[(i * 5) % 8]} (note {i}).")
        if i % 9 == 8:
            sentences.append("\n\n")
    return " ".join(sentences).replace(" \n\n ", "\n\n")


def _cjk_long() -> str:
    parts = ["章鱼有三颗心脏，其中两颗负责把血液泵过鳃。", "東京の図書館は古い手紙を保存している。",
             "검색 색인은 문서마다 열여섯 개의 슬롯을 저장합니다。", "潮汐表记录了一八九三年的风暴。",
             "長い文書は重なり合う窓に分割される。"]
    return "".join(f"{parts[i % len(parts)]}（{i}）" for i in range(120))


def _emoji(count: int) -> str:
    pieces = ["😀", "👍🏽", "🇯🇵", "👩‍👩‍👧‍👦", "🧑🏿‍🚀", "❤️", "🏳️‍🌈", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "🐙", "∑∫√∞"]
    return " ".join(f"{pieces[i % len(pieces)]}{pieces[(i * 7) % len(pieces)]}" for i in range(count))


def _combining() -> str:
    # Decomposed accents (e + U+0301), stacked marks, Hangul jamo and Devanagari: the tokenizer's
    # NFC normaliser composes some of them, which shows in the offsets.
    words = ["café", "naïve", "Amélie", "x̀́̂̃", "각",
             "क्ष", "ǭ", "Zürich", "Å", "résumé"]
    return " ".join(words[i % len(words)] for i in range(220))


def _mixed() -> str:
    return ("English, Русский текст, العربية, हिन्दी, ไทย, Ελληνικά, עברית and 中文 in one line. "
            "Tabs\tand\u00a0non-breaking spaces, a zero\u200bwidth space, and a soft\u00adhyphen. 🐙")


TEXTS = {
    "ascii-short": "Octopuses have three hearts.",
    "ascii-long": _ascii_long(),
    "cjk-long": _cjk_long(),
    "emoji-long": _emoji(260),
    "emoji-medium": _emoji(40),
    "emoji-short": "😀👍🏽🇯🇵👩‍👩‍👧‍👦 ok",
    "combining-long": _combining(),
    "combining-short": "café naïve x̀́̂",
    "mixed-scripts": _mixed(),
    "whitespace-only": "   \n\t  \u3000 \n",
    "special-token-text": "Literal <|endoftext|> and <|im_start|>user markers stay text.",
    "code": "def chunk(text):\n    for i in range(3):\n        print(f\"{i}: {text!r}\")\n\treturn None  # tab\n",
    "single-character": "a",
    "empty": "",
}

CONFIGS = {
    "default": {},
    "small": {"max_tokens": 32, "overlap_tokens": 8, "minimum_chunk_tokens": 16},
    "no-overlap": {"max_tokens": 64, "overlap_tokens": 0, "minimum_chunk_tokens": 0},
    "one-token": {"max_tokens": 1, "overlap_tokens": 0, "minimum_chunk_tokens": 0},
    "merge-refused": {"max_tokens": 384, "overlap_tokens": 8, "minimum_chunk_tokens": 128},
    "heavy-overlap": {"max_tokens": 48, "overlap_tokens": 47, "minimum_chunk_tokens": 0},
}

CASES = [(text, "default") for text in TEXTS] + [
    ("ascii-long", "small"), ("cjk-long", "small"), ("emoji-medium", "small"), ("combining-long", "small"),
    ("mixed-scripts", "small"), ("ascii-long", "no-overlap"), ("cjk-long", "no-overlap"),
    ("emoji-short", "one-token"), ("combining-short", "one-token"), ("mixed-scripts", "one-token"),
    ("ascii-long", "merge-refused"), ("emoji-long", "merge-refused"), ("combining-long", "merge-refused"),
    ("mixed-scripts", "heavy-overlap"), ("emoji-short", "heavy-overlap"),
]

# (name, config, the field the error names).
INVALID_CONFIGS = [
    ("max_tokens 0", {"max_tokens": 0}, "max_tokens"),
    ("max_tokens above the document limit", {"max_tokens": 385}, "max_tokens"),
    ("max_tokens a string", {"max_tokens": "16"}, "max_tokens"),
    ("max_tokens a boolean", {"max_tokens": True}, "max_tokens"),
    ("negative overlap", {"overlap_tokens": -1}, "overlap_tokens"),
    ("overlap equal to the default max_tokens", {"overlap_tokens": 384}, "overlap_tokens"),
    ("overlap equal to max_tokens", {"max_tokens": 16, "overlap_tokens": 16}, "overlap_tokens"),
    ("negative minimum", {"minimum_chunk_tokens": -1}, "minimum_chunk_tokens"),
    ("minimum above max_tokens", {"max_tokens": 16, "overlap_tokens": 4, "minimum_chunk_tokens": 17},
     "minimum_chunk_tokens"),
    ("unknown strategy", {"strategy": "sentence"}, "strategy"),
]


def build_chunking(model_source: str, revision: str | None) -> dict:
    from breadbowl_embed import BreadBowlTokenizer, __version__
    from breadbowl_embed.chunking import chunk_texts, document_overhead, resolve_config
    from breadbowl_embed.model import _release_directory
    directory = _release_directory(model_source, revision=revision, local_files_only=False, weights=False)
    tokenizer = BreadBowlTokenizer.from_pretrained(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    limit = tokenizer.config["preprocessing"]["max_document_length"]
    overhead = document_overhead(tokenizer)
    stats = {"shrunk": 0, "merged": 0, "merge_refused": 0}
    cases = []
    for text_name, config_name in CASES:
        text = TEXTS[text_name]
        resolved = resolve_config(tokenizer, CONFIGS[config_name])
        window = max(1, min(resolved.max_tokens, limit - overhead))
        (chunks,) = chunk_texts(tokenizer, [text], CONFIGS[config_name])
        for chunk in chunks[:-1]:
            stats["shrunk"] += chunk.token_count < window
        if chunks and chunks[-1].token_count > window:
            stats["merged"] += 1
        if len(chunks) > 1 and chunks[-1].token_count < resolved.minimum_chunk_tokens:
            stats["merge_refused"] += 1
        cases.append({"name": f"{text_name} / {config_name}", "text": text_name, "config": config_name,
                      "chunking": resolved.to_dict(), "token_count": chunks[-1].token_end if chunks else 0,
                      "chunks": [chunk.to_dict() for chunk in chunks]})
    missing = [name for name, count in stats.items() if not count]
    if missing:
        raise SystemExit(f"chunking: no case exercises {missing}; adjust the texts or configs")
    invalid = []
    for name, config, field in INVALID_CONFIGS:
        try:
            resolve_config(tokenizer, config)
        except ValueError as error:
            if f"chunking.{field}" not in str(error):
                raise SystemExit(f"chunking: invalid config {name!r} failed for another reason: {error}") from None
        else:
            raise SystemExit(f"chunking: invalid config {name!r} was accepted")
        invalid.append({"name": name, "chunking": config, "field": field})
    files = manifest["files"]
    return {
        "$comment": "Conformance cases for chunking (bb-embed API ChunkingConfig, token_window). Shared by the "
                    "breadbowl-embed library, the SDKs and the hosted service. Each case chunks texts[text] with "
                    "configs[config] (resolved in `chunking`) and the model's tokenizer; offsets are Unicode code "
                    "points, end-exclusive; chunk text is text[char_start:char_end]; token_count is the text's "
                    "content tokens. `invalid_configs` must be rejected, naming `field`. Written by "
                    "tools/make_conformance.py chunking.",
        "version": CHUNKING_VERSION,
        "generated_with": {"breadbowl_embed": __version__},
        "model": {"id": "breadbowl-embed-v1.3", "huggingface": "dotproductx/breadbowl-embed-v1.3",
                  "release_id": tokenizer.release_id,
                  "tokenizer_files": {k: v for k, v in sorted(files.items()) if k.startswith("tokenizer/")},
                  "document_max_tokens": limit, "document_overhead_tokens": overhead,
                  "document_format": tokenizer.config["preprocessing"]["document_format"]},
        "coverage": stats,
        "texts": TEXTS, "configs": CONFIGS, "cases": cases, "invalid_configs": invalid,
    }


# ---- scoring ------------------------------------------------------------------------------------
# The release the first set's vectors come from, loaded as the hosted API loads it (bfloat16 compute).
SCORING_MODEL = {
    "id": "breadbowl-embed-v1.3",
    "huggingface": "dotproductx/breadbowl-embed-v1.3",
    "revision": "v1.3.0",
    "release_id": "b1f90b86d0bd3931a5c09193c43a460d05717b3702c6868ffa835b4154a27088",
    "model_representation_id": "a3a28d3a58c1cfca4443dbee40d004cb3d1199a1a74661e6430c469e8ad4c316",
    "compute_dtype": "bfloat16",
    "encoding": "BreadBowl.from_pretrained(huggingface, revision=revision, dtype=\"bfloat16\"); encode_queries and "
                "encode_documents with batch_size=1; slots stored as float32",
}
SCORING_SET = SCORING_MODEL["id"]
SCORING_DIMENSIONS = {"slots": 16, "routing_dim": 256, "value_dim": 256, "attention_heads": 4}
# The release's config.json "scoring" ({"qk_mode": "logmeanexp", "tau_k": 0.02, "tau_v": 0.1,
# "value_mix": 0.25}) as the API's ScoringParameters (the Models API's `scoring_defaults`).
SCORING_PARAMETERS = {"routing_aggregation": "logmeanexp", "tau_k": 0.02, "tau_v": 0.1,
                      "routing_weight": 0.75, "value_weight": 0.25}
ROUTING_AGGREGATIONS = ("logmeanexp", "max")  # what public releases support (ScoringConfig.qk_mode)
SCORING_TOLERANCE = {"score": 1e-5}  # absolute, on scores in cosine units; see conformance/README.md
SCORE_DIGITS = 12  # significant digits written; float64 products differ across machines in the 15th
SCORE_CHECK_TOLERANCE = 1e-9  # --check: written numbers may move this much when regenerated elsewhere
# A pair's scores by their names in the contract (search hits, explanations), and in the library's Scores.
SCORE_NAMES = {"routing_score": "routing", "value_score": "value", "score": "combined"}
STORAGES = {
    "float32": "documents[].routing and documents[].value as written (float32)",
    "float16": "documents[].float16: the float32 vectors rounded to float16 (to nearest, ties to even), as the "
               "hosted API stores documents; they widen to float32 exactly",
    "int8": "documents[].int8, read back as int8_layout.read_back says",
}

# The texts IMX's make_test_vectors.py encodes, in its order (imx/tools/bb-embed-local).
SCORING_QUERIES = [
    "Charli xcx announces tour dates",
    "new paper on multi-vector retrieval models",
    "cheap flights to Tokyo",
]
SCORING_DOCUMENTS = [
    ("Charli xcx: Example Tour\nCharli xcx at Example Arena, Inglewood, CA, US.\n"
     "Concert on Sunday 14 March 2027, 20:00."),
    ("Slot Embeddings for Streaming Retrieval\n\nWe study multi-vector representations that are encoded once "
     "and scored against many standing queries."),
    "City council approves new bike lanes downtown.",
    "A review of the new Charli xcx album.",
]
CONSTRUCTED_FROM = 2  # the constructed document starts from this model-made document
CONSTRUCTED_NOTE = (
    "Document 2's slots with edge cases for int8 storage and scoring: routing slot 13 holds round-half-even "
    "ties (127, 1.5, 2.5, -1.5, 0.5, -0.5, 3.5, -3.5, 126.5, -126.5) / 128, so its scale is 1/128; value slot "
    "13 starts with the same ties / 16, so its scale is 1/16; value slot 14 has a negative entry of twice its "
    "largest magnitude (it quantizes to -127); routing and value slot 15 are all zeros (scale 1, cosine 0). "
    "The routing slots it changes are not unit vectors; scoring normalises them.")
INT8_LAYOUT = {
    "name": "int8",
    "routing": "int8 [slots, routing_dim]: direction only, the scale is dropped (routing is compared by cosine)",
    "value": "int8 [slots, value_dim]",
    "value_scale": "float32 [slots]: one scale per value slot",
    "quantization": "per vector, in float32: scale = max|x| / 127, or 1 if the vector is all zeros; "
                    "q = round_half_even(x / scale) as int8",
    "read_back": "routing = float32(q) (normalised by scoring); value = float32(q) * value_scale in float32",
}
SYNTHETIC_SEED = 20261211  # numpy RandomState: its stream is frozen, so --check holds across numpy versions
_DTYPES = {"float32": "<f4", "float16": "<f2", "int8": "<i1"}


def _tensor(array, axes: list[str]) -> dict:
    """A contract Base64Tensor (little-endian), or the same form with dtype int8."""
    import numpy as np
    name = {np.dtype("float32"): "float32", np.dtype("float16"): "float16", np.dtype("int8"): "int8"}[array.dtype]
    data = np.ascontiguousarray(array, dtype=_DTYPES[name]).tobytes()
    return {"encoding": "base64", "dtype": name, "shape": list(array.shape), "axes": axes, "byte_order": "little",
            "data": base64.b64encode(data).decode("ascii")}


def tensor_array(tensor: dict):
    """The numpy array of a tensor written by `_tensor`."""
    import numpy as np
    if tensor["encoding"] != "base64" or tensor["byte_order"] != "little":
        raise ValueError("expected a little-endian base64 tensor")
    raw = base64.b64decode(tensor["data"], validate=True)
    return np.frombuffer(raw, dtype=_DTYPES[tensor["dtype"]]).reshape(tensor["shape"]).astype(tensor["dtype"])


def _constructed_document(routing, value):
    """The constructed document (CONSTRUCTED_NOTE) from document CONSTRUCTED_FROM's [slots, dim] slots."""
    import numpy as np
    routing, value = routing.copy(), value.copy()
    ties = np.array([127, 1.5, 2.5, -1.5, 0.5, -0.5, 3.5, -3.5, 126.5, -126.5], dtype=np.float32)
    if np.abs(value[13]).max() >= 127 / 16:
        raise SystemExit("scoring: value slot 13 is too large for the tie pattern")
    routing[13] = 0
    routing[13, :len(ties)] = ties / 128
    value[13, :len(ties)] = ties / 16
    value[14, 0] = -2 * np.abs(value[14]).max()
    routing[15] = 0
    value[15] = 0
    return routing, value


def _scoring_inputs(vectors: str | None) -> tuple[list, list]:
    """(queries, documents) made by the model, each a list of (routing, value) float32 [slots, dim] arrays."""
    import numpy as np
    if vectors is None:
        path = CONFORMANCE / "scoring.json"
        if not path.exists():
            raise SystemExit("scoring: conformance/scoring.json does not exist yet; pass --vectors")
        first = json.loads(path.read_text())["sets"][0]
        if first["name"] != SCORING_SET:
            raise SystemExit(f"scoring: the first set of conformance/scoring.json is not {SCORING_SET}")
        queries = [(tensor_array(q["routing"]), tensor_array(q["value"])) for q in first["queries"]]
        documents = [(tensor_array(d["routing"]), tensor_array(d["value"])) for d in first["documents"]
                     if d["source"] == "model"]
        return queries, documents
    from safetensors import safe_open
    from safetensors.numpy import load_file
    with safe_open(vectors, "np") as file:
        metadata = file.metadata() or {}
    arrays = load_file(vectors)
    if metadata.get("model") != SCORING_MODEL["id"] or \
            metadata.get("representation_id") != SCORING_MODEL["model_representation_id"]:
        raise SystemExit(f"scoring: {vectors} was not made by {SCORING_MODEL['id']} in "
                         f"{SCORING_MODEL['compute_dtype']} (metadata {metadata})")

    def rows(prefix: str, count: int) -> list:
        routing, value = arrays[f"{prefix}_routing"], arrays[f"{prefix}_value"]
        shape = (count, SCORING_DIMENSIONS["slots"], SCORING_DIMENSIONS["routing_dim"])
        if routing.dtype != np.float32 or value.dtype != np.float32 or routing.shape != shape or value.shape != shape:
            raise SystemExit(f"scoring: {prefix} vectors must be float32 {list(shape)}")
        return [(routing[i], value[i]) for i in range(count)]
    return rows("query", len(SCORING_QUERIES)), rows("passage", len(SCORING_DOCUMENTS))


def _synthetic_sets() -> list[dict]:
    """Small sets for corner cases at dimensions other than v1.3's. Their documents are float16-exact
    (rounded through float16 once), so storing them as float16 changes no score."""
    import numpy as np
    rng = np.random.RandomState(SYNTHETIC_SEED)

    def normal(*shape: int, scale: float = 1.0):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def unit(x):
        return (x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)).astype(np.float32)

    def half(x):
        return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)

    def entry(name: str, description: str, dims: tuple[int, int, int], queries: list, documents: list) -> dict:
        return {"name": f"synthetic: {name}", "description": description,
                "dimensions": dict(zip(("slots", "routing_dim", "value_dim"), dims, strict=True)),
                "queries": queries, "documents": [(half(r), half(v)) for r, v in documents]}

    sets = [entry(
        "random-5", "One query and five random documents with unit routing slots. value_dim (6) differs from "
        "routing_dim (8), so an implementation that confuses them fails.", (4, 8, 6),
        [(unit(normal(4, 8)), normal(4, 6))], [(unit(normal(4, 8)), normal(4, 6)) for _ in range(5)])]
    q_routing, q_value = unit(normal(4, 8)), normal(4, 8)
    shared = unit(normal(4, 8))
    shared[0] = q_routing[0]
    sets.append(entry(
        "self-negated-shared-slot", "The query itself as a document, its negation, and a document that shares "
        "one routing slot with it.", (4, 8, 8),
        [(q_routing, q_value)], [(q_routing, q_value), (-q_routing, -q_value), (shared, normal(4, 8))]))
    sets.append(entry(
        "unnormalised-lengths", "Query routing slots of length 7.5 and query values scaled by 3; document "
        "routing slots of length 0.25 and 3, document values scaled by 0.01 and 40. Scoring normalises routing "
        "slots and query values; a document's value magnitudes are part of the model.", (4, 8, 8),
        [(q_routing * 7.5, q_value * 3)],
        [(unit(normal(4, 8)) * 0.25, normal(4, 8, scale=0.01)), (unit(normal(4, 8)) * 3, normal(4, 8, scale=40))]))
    sets.append(entry("one-document", "A single document.", (4, 8, 8),
                      [(q_routing, q_value)], [(unit(normal(4, 8)), normal(4, 8))]))
    return sets


def _library_config(aggregation: str):
    from breadbowl_embed import ScoringConfig
    config = ScoringConfig(qk_mode=aggregation, tau_k=SCORING_PARAMETERS["tau_k"], tau_v=SCORING_PARAMETERS["tau_v"],
                           value_mix=SCORING_PARAMETERS["value_weight"])
    if 1 - config.value_mix != SCORING_PARAMETERS["routing_weight"]:
        raise SystemExit("scoring: routing_weight must be 1 - value_weight for the library's ScoringConfig")
    return config


def _embeddings(pairs: list, kind: str, representation_id: str):
    import numpy as np
    import torch
    from breadbowl_embed import Embeddings
    return Embeddings(torch.from_numpy(np.stack([r for r, _ in pairs]).astype(np.float32)),
                      torch.from_numpy(np.stack([v for _, v in pairs]).astype(np.float32)), representation_id, kind)


def _score_cases(queries, storages: dict) -> tuple[list, float]:
    """A case per routing aggregation and storage, scored by the library in float64, and the largest
    difference of the library's float32 scores from those."""
    from breadbowl_embed import Embeddings, score

    def as_float64(e: Embeddings) -> Embeddings:
        return Embeddings(e.routing.double(), e.value.double(), e.representation_id, e.kind)

    cases, worst = [], 0.0
    for aggregation in ROUTING_AGGREGATIONS:
        config = _library_config(aggregation)
        for storage, documents in storages.items():
            exact = score(as_float64(queries), as_float64(documents), config=config)
            single = score(queries, documents, config=config)
            for field in SCORE_NAMES.values():
                worst = max(worst, float((getattr(single, field).double() - getattr(exact, field)).abs().max()))
            cases.append({"name": f"{aggregation} / {storage}", "scoring": aggregation, "storage": storage,
                          **{name: [[float(f"{x:.{SCORE_DIGITS}g}") for x in row]
                                    for row in getattr(exact, field).tolist()]
                             for name, field in SCORE_NAMES.items()}})
    return cases, worst


def build_scoring(vectors: str | None = None) -> dict:
    import numpy as np
    import torch
    from breadbowl_embed import Dimensions, Embeddings, Index, Representation, __version__
    from breadbowl_embed.retrieval import quantize

    queries, documents = _scoring_inputs(vectors)
    documents = documents + [_constructed_document(*documents[CONSTRUCTED_FROM])]
    model_id = SCORING_MODEL["model_representation_id"]
    query_embeddings = _embeddings(queries, "query", model_id)
    document_embeddings = _embeddings(documents, "document", model_id)
    halves = [(r.astype(np.float16), v.astype(np.float16)) for r, v in documents]
    if not all(np.isfinite(r).all() and np.isfinite(v).all() for r, v in halves):
        raise SystemExit("scoring: a document overflows float16")
    half_embeddings = _embeddings(halves, "document", model_id)

    # int8 storage exactly as an Index stores it, and the vectors an Index reads back from it.
    stored = quantize(document_embeddings, "int8")
    index = Index(document_embeddings, [str(i) for i in range(len(documents))], storage="int8")
    positions = range(len(documents))
    read_back = Embeddings(index.routing_vectors(positions), index.value_vectors(positions), model_id, "document")
    if not (np.array_equal(read_back.routing.numpy(), stored["routing"].astype(np.float32)) and np.array_equal(
            read_back.value.numpy(), stored["value"].astype(np.float32) * stored["value_scale"][..., None])):
        raise SystemExit("scoring: Index read-back differs from the int8 layout described in INT8_LAYOUT")

    cases, worst = _score_cases(query_embeddings, {"float32": document_embeddings, "float16": half_embeddings,
                                                   "int8": read_back})
    slot_axes = ["slot", "dim"]
    representation = Representation(
        model_representation_id=model_id, compute_dtype=SCORING_MODEL["compute_dtype"], stored_dtype="float32",
        dimensions=Dimensions(**SCORING_DIMENSIONS))
    document_entries = []
    for i, (routing, value) in enumerate(documents):
        constructed = i == len(SCORING_DOCUMENTS)
        document_entries.append({
            "source": "constructed" if constructed else "model",
            "text": None if constructed else SCORING_DOCUMENTS[i],
            **({"note": CONSTRUCTED_NOTE} if constructed else {}),
            "routing": _tensor(routing, slot_axes), "value": _tensor(value, slot_axes),
            "float16": {"routing": _tensor(halves[i][0], slot_axes), "value": _tensor(halves[i][1], slot_axes)},
            "int8": {"routing": _tensor(stored["routing"][i], slot_axes),
                     "value": _tensor(stored["value"][i], slot_axes),
                     "value_scale": _tensor(stored["value_scale"][i], ["slot"])}})
    sets = [{
        "name": SCORING_SET,
        "description": "Queries and documents encoded by the v1.3 release in bfloat16, as the hosted API serves "
                       "it, plus one constructed document. Scored from float32, float16 and int8 storage.",
        "model": SCORING_MODEL,
        "representation": representation.to_dict(),
        "dimensions": {key: SCORING_DIMENSIONS[key] for key in ("slots", "routing_dim", "value_dim")},
        "queries": [{"text": text, "routing": _tensor(routing, slot_axes), "value": _tensor(value, slot_axes)}
                    for text, (routing, value) in zip(SCORING_QUERIES, queries, strict=True)],
        "documents": document_entries,
        "cases": cases,
    }]
    for synthetic in _synthetic_sets():
        synthetic_cases, synthetic_worst = _score_cases(
            _embeddings(synthetic["queries"], "query", "synthetic"),
            {"float32": _embeddings(synthetic["documents"], "document", "synthetic")})
        worst = max(worst, synthetic_worst)
        sets.append({
            "name": synthetic["name"], "description": synthetic["description"], "model": None, "representation": None,
            "dimensions": synthetic["dimensions"],
            "queries": [{"text": None, "routing": _tensor(r, slot_axes), "value": _tensor(v, slot_axes)}
                        for r, v in synthetic["queries"]],
            "documents": [{"source": "synthetic", "text": None, "routing": _tensor(r, slot_axes),
                           "value": _tensor(v, slot_axes)} for r, v in synthetic["documents"]],
            "cases": synthetic_cases,
        })
    if worst >= SCORING_TOLERANCE["score"] / 10:
        raise SystemExit(f"scoring: float32 scores differ from float64 by {worst:.2e}; the tolerance is too tight")
    print(f"scoring: the library's float32 scores are within {worst:.2e} of these (float64)", file=sys.stderr)
    return {
        "$comment": "Conformance cases for local scoring (bb-embed API ScoringParameters), float16 and int8 storage "
                    "(layout \"int8\"). Shared by the breadbowl-embed library, the SDKs, the hosted service and "
                    "IMX. Each set holds queries and documents as contract Base64Tensors, one [slots, dim] tensor "
                    "per text (int8 tensors have the same form with dtype int8). Each case scores every query of "
                    "its set against every document with scoring[case.scoring], from the storage named by "
                    "case.storage (see `storages`). routing_score, value_score and score are [query][document], "
                    "the library's scores evaluated in float64; implementations must agree within "
                    "tolerance.score (absolute). The float16 and int8 storage must be reproduced exactly from "
                    "the float32 vectors. Written by tools/make_conformance.py scoring.",
        "version": SCORING_VERSION,
        "generated_with": {"breadbowl_embed": __version__, "numpy": np.__version__,
                           "torch": torch.__version__.split("+")[0]},
        "tolerance": SCORING_TOLERANCE,
        "scoring": {aggregation: {**SCORING_PARAMETERS, "routing_aggregation": aggregation}
                    for aggregation in ROUTING_AGGREGATIONS},
        "storages": STORAGES,
        "int8_layout": INT8_LAYOUT,
        "sets": sets,
    }


# ---- shortlist ----------------------------------------------------------------------------------
SHORTLIST_TOLERANCE = {"shortlist_score": 1e-9}
SHORTLIST_HITS = 8  # hits per query slot in the case from the v1.3 set
# (name, description, hits per query slot as (chunk, cosine), shortlist size)
SHORTLIST_CASES = [
    ("missing-slots-count-minus-one",
     "c hits every query slot weakly; a hits two slots strongly and misses two; b's repeated hits keep only the best.",
     [[("a", 0.9), ("b", 0.5), ("b", 0.7), ("c", 0.2)], [("a", 0.8), ("c", 0.25)], [("b", 0.6), ("c", 0.3)],
      [("c", 0.1)]], 3),
    ("shortlist-cuts", "Five chunks, a shortlist of two.",
     [[("d", 0.95), ("e", 0.4), ("f", 0.3), ("g", 0.2), ("h", 0.1)], [("e", 0.9), ("d", 0.35), ("g", 0.31)],
      [("f", 0.85), ("d", 0.33), ("h", 0.12)]], 2),
    ("negative-scores", "Negative cosines still beat a missing slot (-1).",
     [[("p", -0.5), ("q", -0.9)], [("q", -0.2)]], 2),
]


def _shortlist_case(name: str, description: str, hits: list, shortlist: int) -> dict:
    """The library's rule on hits given per query slot as (chunk, cosine). A chunk may have several hits in
    one query slot (its best counts) and none in another (that slot counts -1)."""
    import numpy as np
    from breadbowl_embed._search import rank_documents_from_slot_hits
    chunks = sorted({chunk for row in hits for chunk, _ in row})
    position = {chunk: i for i, chunk in enumerate(chunks)}
    width = max(len(row) for row in hits)
    scores = np.full((len(hits), width), -np.inf, dtype=np.float32)
    slot_ids = np.full((len(hits), width), -1, dtype=np.int64)
    slot_chunks: list[int] = []
    for q, row in enumerate(hits):
        for j, (chunk, cosine) in enumerate(row):
            scores[q, j] = np.float32(cosine)
            slot_ids[q, j] = len(slot_chunks)
            slot_chunks.append(position[chunk])
    order = rank_documents_from_slot_hits(scores, slot_ids, np.array(slot_chunks, dtype=np.int64), shortlist)
    expected = []
    for chunk in order:
        best = [max((float(np.float32(c)) for name_, c in row if position[name_] == chunk), default=None)
                for row in hits]
        expected.append({"chunk": chunks[chunk],
                         "shortlist_score": sum(-1.0 if b is None else b for b in best) / len(hits),
                         "query_slots_hit": sum(b is not None for b in best)})
    means = [e["shortlist_score"] for e in expected]
    if any(a - b < 1e-6 for a, b in itertools.pairwise(means)):
        raise SystemExit(f"shortlist: {name} has ties or an order its means do not give; change the case")
    return {"name": name, "description": description, "query_slots": len(hits),
            "hits": [[{"chunk": chunk, "score": float(np.float32(cosine))} for chunk, cosine in row] for row in hits],
            "shortlist": shortlist, "expected": expected}


def build_shortlist() -> dict:
    import numpy as np
    from breadbowl_embed import __version__
    cases = [_shortlist_case(*case) for case in SHORTLIST_CASES]

    # The first query of scoring.json's v1.3 set against its model-made documents: each query slot's
    # SHORTLIST_HITS nearest document slots by cosine, computed in float64 and written as float32.
    path = CONFORMANCE / "scoring.json"
    if not path.exists():
        raise SystemExit("shortlist: write conformance/scoring.json first")
    first = json.loads(path.read_text())["sets"][0]
    documents = [(i, tensor_array(d["routing"]).astype(np.float64)) for i, d in enumerate(first["documents"])
                 if d["source"] == "model"]

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    query = unit(tensor_array(first["queries"][0]["routing"]).astype(np.float64))
    slots = np.concatenate([unit(routing) for _, routing in documents])  # [documents * slots, dim]
    owners = [f"document {i}" for i, routing in documents for _ in range(len(routing))]
    rows = []
    for q in range(len(query)):
        cosines = slots @ query[q]
        top = np.argsort(-cosines, kind="stable")[:SHORTLIST_HITS]
        if np.isclose(cosines[top[-1]], cosines[np.argsort(-cosines, kind="stable")[SHORTLIST_HITS]], rtol=0,
                      atol=1e-6):
            raise SystemExit(f"shortlist: query slot {q} has a tie at the hit boundary")
        rows.append([(owners[s], float(np.float32(cosines[s]))) for s in top])
    cases.append(_shortlist_case(
        "v1.3-query-0", f"The first query of scoring.json's {SCORING_SET} set against its model-made documents "
        f"(chunks named after their position there): each query slot's {SHORTLIST_HITS} nearest document slots.",
        rows, 3))
    return {
        "$comment": "Conformance cases for the document shortlist of the routing_slot_hits search profile. Each "
                    "case gives, per query slot, its hits (chunk, cosine). A chunk's shortlist_score is the mean "
                    "over query slots of its best hit in that slot, a slot without a hit counting -1; "
                    "query_slots_hit counts the slots with a hit. expected lists the best `shortlist` chunks by "
                    "shortlist_score, best first (no two within 1e-6). Implementations must agree within "
                    "tolerance.shortlist_score. Written by tools/make_conformance.py shortlist with "
                    "breadbowl_embed._search.rank_documents_from_slot_hits.",
        "version": SHORTLIST_VERSION,
        "generated_with": {"breadbowl_embed": __version__, "numpy": np.__version__},
        "tolerance": SHORTLIST_TOLERANCE,
        "cases": cases,
    }


def _close(a, b, tolerance: float) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, tolerance) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b))
        return numbers and abs(a - b) <= tolerance
    return type(a) is type(b) and a == b


def fixture_matches(on_disk: dict, built: dict, tolerance: float = SCORE_CHECK_TOLERANCE) -> bool:
    """Equal apart from `generated_with` (what wrote the file), with floats within `tolerance`."""
    def strip(data: dict) -> dict:
        return {k: v for k, v in data.items() if k != "generated_with"}
    return _close(strip(on_disk), strip(built), tolerance)


def _write(path: Path, data: dict, check: bool) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=True) + "\n"
    if check:
        if not path.exists() or path.read_text() != text:
            raise SystemExit(f"{path.relative_to(ROOT)} is out of date; run tools/make_conformance.py")
        print(f"{path.relative_to(ROOT)} is up to date")
        return
    path.write_text(text)
    print(f"wrote {path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fixture", choices=["filters", "chunking", "scoring", "shortlist"])
    parser.add_argument("--model", help="release directory or Hub repo id (chunking)")
    parser.add_argument("--revision", help="Hub revision (chunking)")
    parser.add_argument("--vectors", help="vectors.safetensors from IMX's make_test_vectors.py (scoring; default: "
                                          "the vectors already in conformance/scoring.json)")
    parser.add_argument("--check", action="store_true", help="compare with the file on disk instead of writing")
    args = parser.parse_args()
    if args.fixture == "filters":
        _write(CONFORMANCE / "filters.json", build_filters(), args.check)
        return
    if args.fixture in ("scoring", "shortlist"):
        path = CONFORMANCE / f"{args.fixture}.json"
        built = build_scoring(args.vectors) if args.fixture == "scoring" else build_shortlist()
        if args.check:
            if not path.exists() or not fixture_matches(json.loads(path.read_text()), built):
                raise SystemExit(f"{path.relative_to(ROOT)} is out of date; run tools/make_conformance.py")
            print(f"{path.relative_to(ROOT)} is up to date")
            return
        _write(path, built, check=False)
        return
    if not args.model:
        parser.error("chunking needs --model")
    _write(CONFORMANCE / "chunking.json", build_chunking(args.model, args.revision), args.check)


if __name__ == "__main__":
    main()
