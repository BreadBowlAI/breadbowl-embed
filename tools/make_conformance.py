"""Write (or check) the shared conformance fixtures in conformance/.

  python tools/make_conformance.py filters  [--check]
  python tools/make_conformance.py chunking --model PATH_OR_REPO [--revision REV] [--check]

filters.json: metadata records, filters with the ids they must match, and invalid filters with
the path of the offending part. The expected results below are written by hand from the API's
`Filter` semantics; the library must agree before the file is written.

chunking.json: texts (ASCII, CJK, emoji and other multi-byte text, combining marks, whitespace,
empty, long multi-chunk documents) chunked under several configs with the v1.3 tokenizer. The
expected chunks come from breadbowl_embed.chunking; only the tokenizer is loaded (no weights).

With --check nothing is written: the command fails if the file on disk differs from what it
would write. A changed case is a changed contract: bump `version` in the file when it changes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFORMANCE = ROOT / "conformance"
sys.path.insert(0, str(ROOT / "src"))

FILTERS_VERSION = 1
CHUNKING_VERSION = 1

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
    parser.add_argument("fixture", choices=["filters", "chunking"])
    parser.add_argument("--model", help="release directory or Hub repo id (chunking)")
    parser.add_argument("--revision", help="Hub revision (chunking)")
    parser.add_argument("--check", action="store_true", help="compare with the file on disk instead of writing")
    args = parser.parse_args()
    if args.fixture == "filters":
        _write(CONFORMANCE / "filters.json", build_filters(), args.check)
        return
    if not args.model:
        parser.error("chunking needs --model")
    _write(CONFORMANCE / "chunking.json", build_chunking(args.model, args.revision), args.check)


if __name__ == "__main__":
    main()
