"""breadbowl_embed.chunking: the hosted token-window chunker, checked without real weights.

The byte-level BPE model (conftest.bpe_model) has a 16-token document limit, so windows that start
inside multi-byte characters, the shrink loop and the last-chunk merge are all reachable.
tests/test_hosted_real_model.py checks conformance/chunking.json with the v1.3 tokenizer.
"""
import pytest

from breadbowl_embed import BreadBowl, BreadBowlTokenizer, Chunk, ChunkingConfig, chunk_text
from breadbowl_embed.chunking import _content_offsets, _document_length, chunk_texts, document_overhead, resolve_config

MULTIBYTE = "😀👍🏽🇯🇵 emoji café naïve 章鱼有三颗心脏 Русский " * 5
# The tiny models' document limit is 16 tokens: the default overlap (64) does not fit it.
CONFIGS = [ChunkingConfig(overlap_tokens=4, minimum_chunk_tokens=2), ChunkingConfig(overlap_tokens=3, minimum_chunk_tokens=0),
           ChunkingConfig(max_tokens=5, overlap_tokens=0, minimum_chunk_tokens=0),
           ChunkingConfig(max_tokens=8, overlap_tokens=2, minimum_chunk_tokens=6),
           ChunkingConfig(max_tokens=16, overlap_tokens=15, minimum_chunk_tokens=0),
           ChunkingConfig(max_tokens=1, overlap_tokens=0, minimum_chunk_tokens=0)]


def check_invariants(model, text, chunks, config):
    """What the algorithm guarantees, independent of the tokenizer."""
    resolved = resolve_config(model, config)
    limit = model.config["preprocessing"]["max_document_length"]
    window = max(1, min(resolved.max_tokens, limit - document_overhead(model)))
    overlap = min(resolved.overlap_tokens, window - 1)
    offsets = _content_offsets(model, text)
    assert (chunks[-1].token_end if chunks else 0) == len(offsets)
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i and chunk.token_count == chunk.token_end - chunk.token_start >= 1
        assert (chunk.char_start, chunk.char_end) == (offsets[chunk.token_start][0], offsets[chunk.token_end - 1][1])
        assert chunk.text == text[chunk.char_start:chunk.char_end]
        if chunk.token_count > 1 or i < len(chunks) - 1:
            # every chunk encodes without truncation (a single token can only be what it is)
            assert _document_length(model, chunk.text) <= limit or chunk.token_count == 1
        last = i == len(chunks) - 1
        if not last:
            assert chunk.token_count <= window
            following = chunks[i + 1]
            assert following.token_start == max(chunk.token_start + 1, chunk.token_end - overlap)
    if len(chunks) > 1 and chunks[-1].token_count > window:  # merged: the merge rule applied
        assert chunks[-1].token_count - (chunks[-1].token_end - chunks[-2].token_end) <= window


def test_config_defaults_validation_and_api_shape():
    config = ChunkingConfig()
    assert (config.max_tokens, config.overlap_tokens, config.minimum_chunk_tokens, config.strategy) == \
        (None, 64, 32, "token_window")
    assert config.to_dict() == {"strategy": "token_window", "overlap_tokens": 64, "minimum_chunk_tokens": 32}
    assert config.resolve(384).to_dict() == {"strategy": "token_window", "max_tokens": 384, "overlap_tokens": 64,
                                             "minimum_chunk_tokens": 32}
    assert ChunkingConfig.from_dict({"max_tokens": 100}) == ChunkingConfig(max_tokens=100)
    invalid = [({"max_tokens": 0}, "max_tokens"), ({"max_tokens": True}, "max_tokens"),
               ({"max_tokens": 16.0}, "max_tokens"), ({"overlap_tokens": -1}, "overlap_tokens"),
               ({"max_tokens": 16, "overlap_tokens": 16}, "overlap_tokens"),
               ({"max_tokens": 16, "overlap_tokens": 4, "minimum_chunk_tokens": 17}, "minimum_chunk_tokens"),
               ({"minimum_chunk_tokens": -2}, "minimum_chunk_tokens"), ({"strategy": "sentences"}, "strategy")]
    for values, field in invalid:
        with pytest.raises(ValueError, match=f"chunking.{field}"):
            ChunkingConfig.from_dict(values)
    with pytest.raises(ValueError, match="Unknown chunking fields"):
        ChunkingConfig.from_dict({"max_token": 10})
    with pytest.raises(TypeError, match="chunking must be an object"):
        ChunkingConfig.from_dict([("max_tokens", 10)])
    # Checked against the model when max_tokens is resolved (the API's rules).
    with pytest.raises(ValueError, match="chunking.max_tokens .* may not exceed"):
        ChunkingConfig(max_tokens=385).resolve(384)
    with pytest.raises(ValueError, match="chunking.overlap_tokens"):
        ChunkingConfig(overlap_tokens=384).resolve(384)


@pytest.mark.parametrize("config", CONFIGS)
def test_windows_follow_the_hosted_rules_on_multibyte_text(bpe_model, config):
    texts = [MULTIBYTE, "😀" * 40, "a", "naïve " * 30, MULTIBYTE[:57]]
    for text, chunks in zip(texts, bpe_model.chunk(texts, config)):
        check_invariants(bpe_model, text, chunks, config)


def test_shrink_and_merge_are_exercised(bpe_model):
    limit = 16
    (chunks,) = bpe_model.chunk([MULTIBYTE], ChunkingConfig(overlap_tokens=3, minimum_chunk_tokens=0))
    # Windows starting inside a multi-byte character re-tokenise to more tokens: they are shrunk.
    assert any(c.token_count < limit for c in chunks[:-1])
    assert all(_document_length(bpe_model, c.text) <= limit for c in chunks)
    # The last chunk is merged when it is shorter than the minimum and the result still fits.
    merges = 0
    for repeat in range(20, 40):
        text = "naïve café " * repeat
        plain = bpe_model.chunk([text], {"max_tokens": 8, "overlap_tokens": 2, "minimum_chunk_tokens": 0})[0]
        merged = bpe_model.chunk([text], {"max_tokens": 8, "overlap_tokens": 2, "minimum_chunk_tokens": 6})[0]
        if plain[-1].token_count >= 6:
            assert merged == plain
            continue
        merges += 1
        assert merged[:-1] == plain[:-2]
        assert (merged[-1].token_start, merged[-1].token_end) == (plain[-2].token_start, plain[-1].token_end)
        assert merged[-1].text == text[plain[-2].char_start:plain[-1].char_end]
    assert merges


def test_empty_and_whitespace_texts(tiny_model, bpe_model):
    # The word tokenizer has no tokens for whitespace: such a text has no chunks.
    config = ChunkingConfig(overlap_tokens=0, minimum_chunk_tokens=0)
    assert tiny_model.chunk(["", "   \n\t "], config) == [[], []]
    assert chunk_text(bpe_model, "", config) == []
    (chunks,) = bpe_model.chunk(["  \n "], config)
    assert len(chunks) == 1 and chunks[0].text == "  \n "


def test_word_tokenizer_offsets_and_overlap(tiny_model):
    text = " ".join(["cats", "dogs", "fish", "water", "land"] * 8)
    chunks = chunk_text(tiny_model, text, ChunkingConfig(max_tokens=10, overlap_tokens=3, minimum_chunk_tokens=5))
    assert [(c.token_start, c.token_end) for c in chunks] == [(0, 10), (7, 17), (14, 24), (21, 31), (28, 38),
                                                              (35, 40)]
    assert chunks[0].text == "cats dogs fish water land cats dogs fish water land"
    assert chunks[1].to_dict() == {"chunk_index": 1, "token_start": 7, "token_end": 17, "token_count": 10,
                                   "char_start": 36, "char_end": 87,
                                   "text": "fish water land cats dogs fish water land cats dogs"}
    check_invariants(tiny_model, text, chunks, ChunkingConfig(max_tokens=10, overlap_tokens=3, minimum_chunk_tokens=5))
    # max_tokens defaults to the document limit (16) minus what the format adds (nothing here).
    assert [c.token_count for c in tiny_model.chunk([text], {"overlap_tokens": 4, "minimum_chunk_tokens": 8})[0]] == [16, 16, 16]
    with pytest.raises(ValueError, match=r"overlap_tokens \(64\) must be less .*; max_tokens defaults to the model's"):
        tiny_model.chunk([text])
    # A minimum above the overlap merges a short last window when it still fits the limit.
    merged = chunk_text(tiny_model, text, ChunkingConfig(max_tokens=10, overlap_tokens=3, minimum_chunk_tokens=6))
    assert [(c.token_start, c.token_end) for c in merged][-1] == (28, 40)


def test_format_overhead_caps_the_window(tiny_model):
    tiny_model.config["preprocessing"]["document_format"] = "search : {text}"  # two template tokens
    assert document_overhead(tiny_model) == 2
    text = " ".join(["cats", "dogs"] * 20)
    chunks = tiny_model.chunk([text], {"overlap_tokens": 2, "minimum_chunk_tokens": 0})[0]
    assert max(c.token_count for c in chunks) == 14
    for chunk in chunks:  # every chunk encodes within the 16-token limit, template included
        assert tiny_model.tokenize([chunk.text], "document")[0].truncated is False
    assert tiny_model.chunk([text], ChunkingConfig(4, 0, 0))[0][0].token_count == 4


def test_input_checks(tiny_model):
    with pytest.raises(TypeError):
        tiny_model.chunk("one string")
    with pytest.raises(TypeError):
        chunk_text(tiny_model, 5)
    with pytest.raises(ValueError, match="unpaired surrogate"):
        chunk_text(tiny_model, "cats \ud800")
    with pytest.raises(TypeError):
        chunk_texts(tiny_model, ["cats"], config=16)
    assert isinstance(chunk_text(tiny_model, "cats dogs", {"overlap_tokens": 0, "minimum_chunk_tokens": 0})[0], Chunk)


@pytest.mark.parametrize("which", ["word", "bpe"])
def test_tokenizer_only_release_matches_the_model(tmp_path, tiny_model, bpe_model, which):
    model = tiny_model if which == "word" else bpe_model
    model.save_pretrained(tmp_path / "release")
    (tmp_path / "release/model.safetensors").unlink()  # the tokenizer loader never needs the weights
    light = BreadBowlTokenizer.from_pretrained(tmp_path / "release")
    with pytest.raises(ValueError):
        BreadBowl.from_pretrained(tmp_path / "release")
    texts = [MULTIBYTE, "cats dogs fish water land " * 7, ""]
    for config in CONFIGS:
        assert light.chunk(texts, config) == model.chunk(texts, config)
    for kind in ("query", "document"):
        for a, b in zip(light.tokenize(texts[:2], kind), model.tokenize(texts[:2], kind)):
            assert a.input_ids.tolist() == b.input_ids.tolist() and a.offsets == b.offsets
            assert a.segments == b.segments and a.untruncated_token_count == b.untruncated_token_count
    assert light.format_texts(["x"], "query") == model.format_texts(["x"], "query")
    assert light.release_id == json_manifest_id(tmp_path / "release")


def json_manifest_id(root):
    import json
    return json.loads((root / "manifest.json").read_text())["representation_id"]


def test_tokenizer_only_loader_checks_the_files(tmp_path, tiny_model):
    tiny_model.save_pretrained(tmp_path / "release")
    path = tmp_path / "release/tokenizer/tokenizer.json"
    path.write_text(path.read_text().replace('"cats"', '"bats"'))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        BreadBowlTokenizer.from_pretrained(tmp_path / "release")
