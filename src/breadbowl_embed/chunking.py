"""Token-window chunking of long documents, identical to the hosted service's chunker.

A document is tokenised once, without truncation; its content tokens (not template or special
tokens) are cut into windows of at most `max_tokens` tokens that overlap by `overlap_tokens`.
Each chunk is later encoded as its own document, so:

* the window is capped at the model's document limit minus what the document format adds;
* a window whose text re-tokenises to more tokens than the limit (a window that starts inside a
  multi-byte character gets the whole character) is shrunk until it encodes without truncation;
* a last chunk shorter than `minimum_chunk_tokens` is merged into the previous one when the
  merged text still encodes without truncation.

Offsets are Unicode code points into the caller's text, end-exclusive, as in the API. Only the
tokenizer and text formats are used, so `BreadBowlTokenizer` (no weights) chunks exactly as
`BreadBowl` does.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .tokenization import map_offsets

STRATEGY = "token_window"
DEFAULT_OVERLAP_TOKENS = 64
DEFAULT_MINIMUM_CHUNK_TOKENS = 32
_CONFIG_KEYS = ("strategy", "max_tokens", "overlap_tokens", "minimum_chunk_tokens")


def _integer(value, name: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")


@dataclass(frozen=True)
class ChunkingConfig:
    """The API's `ChunkingConfig`. max_tokens=None means the model's document token limit.

    overlap_tokens must be less than max_tokens, and minimum_chunk_tokens may not exceed it;
    max_tokens may not exceed the model's document limit (checked when a model resolves it).
    """
    max_tokens: int | None = None
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    minimum_chunk_tokens: int = DEFAULT_MINIMUM_CHUNK_TOKENS
    strategy: str = STRATEGY

    def __post_init__(self):
        if self.strategy != STRATEGY:
            raise ValueError(f"chunking.strategy must be {STRATEGY!r}, got {self.strategy!r}.")
        if self.max_tokens is not None:
            _integer(self.max_tokens, "chunking.max_tokens", 1)
        _integer(self.overlap_tokens, "chunking.overlap_tokens", 0)
        _integer(self.minimum_chunk_tokens, "chunking.minimum_chunk_tokens", 0)
        if self.max_tokens is not None:
            if self.overlap_tokens >= self.max_tokens:
                raise ValueError(f"chunking.overlap_tokens ({self.overlap_tokens}) must be less than "
                                 f"chunking.max_tokens ({self.max_tokens}).")
            if self.minimum_chunk_tokens > self.max_tokens:
                raise ValueError(f"chunking.minimum_chunk_tokens ({self.minimum_chunk_tokens}) may not exceed "
                                 f"chunking.max_tokens ({self.max_tokens}).")

    def resolve(self, document_max_tokens: int) -> ChunkingConfig:
        """This config for a model whose documents hold `document_max_tokens` tokens."""
        _integer(document_max_tokens, "document_max_tokens", 1)
        if self.max_tokens is not None:
            if self.max_tokens > document_max_tokens:
                raise ValueError(f"chunking.max_tokens ({self.max_tokens}) may not exceed the model's document "
                                 f"token limit ({document_max_tokens}).")
            return self
        try:
            return ChunkingConfig(document_max_tokens, self.overlap_tokens, self.minimum_chunk_tokens, self.strategy)
        except ValueError as error:
            raise ValueError(f"{str(error).rstrip('.')}; max_tokens defaults to the model's document token "
                             f"limit, {document_max_tokens}.") from None

    def to_dict(self) -> dict:
        """The API's (resolved) `ChunkingConfig`; `max_tokens` is left out while it is the default."""
        out = {"strategy": self.strategy, "max_tokens": self.max_tokens, "overlap_tokens": self.overlap_tokens,
               "minimum_chunk_tokens": self.minimum_chunk_tokens}
        return {k: v for k, v in out.items() if v is not None}

    @classmethod
    def from_dict(cls, value: Mapping) -> ChunkingConfig:
        """Parse the API's `ChunkingConfig` (every key optional; unknown keys are rejected)."""
        if not isinstance(value, Mapping):
            raise ValueError("chunking must be an object.")
        unknown = sorted(set(value) - set(_CONFIG_KEYS))
        if unknown:
            raise ValueError(f"Unknown chunking fields: {unknown}.")
        return cls(**dict(value))


@dataclass(frozen=True)
class Chunk:
    """One window of a document.

    token_start/token_end: the window in the document's content tokens (end-exclusive).
    char_start/char_end:   code-point offsets of its text in the document (end-exclusive).
    text:                  document[char_start:char_end], what is encoded for this chunk.
    """
    chunk_index: int
    token_start: int
    token_end: int
    token_count: int
    char_start: int
    char_end: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _config(config) -> ChunkingConfig:
    if config is None:
        return ChunkingConfig()
    if isinstance(config, ChunkingConfig):
        return config
    if isinstance(config, Mapping):
        return ChunkingConfig.from_dict(config)
    raise TypeError("config must be a ChunkingConfig, a mapping in the API's shape, or None.")


def _document_limit(model) -> int:
    return model.config["preprocessing"]["max_document_length"]


def resolve_config(model, config=None) -> ChunkingConfig:
    """`config` (ChunkingConfig, API mapping or None) with max_tokens filled in for `model`."""
    return _config(config).resolve(_document_limit(model))


def document_overhead(model) -> int:
    """Tokens the document format and special tokens add to any document."""
    sample = model.tokenize(["x"], "document")[0]
    return sum(1 for segment in sample.segments if segment != "text")


def _content_offsets(model, text: str) -> list[tuple[int, int]]:
    """Code-point offsets of all of the document content's tokens (no template or special tokens).

    The text is formatted and tokenised as the encoders do, but without truncation.
    """
    ((formatted, span),) = model.format_texts([text], "document")
    offsets = model.tokenizer(formatted, return_offsets_mapping=True)["offset_mapping"]
    return [offset for offset in map_offsets(offsets, span) if offset is not None]


def _document_length(model, text: str) -> int:
    """Tokens `text` is encoded with as a document, before truncation.

    The same tokenizer call as `tokenize(...).untruncated_token_count`, without the per-token detail.
    """
    ((formatted, _),) = model.format_texts([text], "document")
    return len(model.tokenizer([formatted], truncation=False)["input_ids"][0])


def _check_text(text, position: int | None = None) -> None:
    where = "text" if position is None else f"text {position}"
    if not isinstance(text, str):
        raise TypeError(f"{where} must be a string.")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{where} is not valid Unicode (unpaired surrogate).") from None


def _chunk(model, text: str, window: int, overlap: int, minimum: int, limit: int) -> list[Chunk]:
    offsets = _content_offsets(model, text)
    total = len(offsets)

    def span(start: int, end: int) -> str:
        return text[offsets[start][0]:offsets[end - 1][1]]

    windows: list[list[int]] = []
    start = 0
    while start < total:
        end = min(total, start + window)
        # Re-tokenising a window's text can give a few more tokens than the window: shrink it
        # until the chunk encodes without truncation. The next window still overlaps by `overlap`.
        while end - start > 1 and (excess := _document_length(model, span(start, end)) - limit) > 0:
            end = max(start + 1, end - excess)
        windows.append([start, end])
        if end == total:
            break
        start = max(start + 1, end - overlap)
    # The last window always has more than `overlap` tokens, so a merge only happens when
    # minimum > overlap, and the merged chunk is then longer than the window: merge only if it
    # still encodes without truncation.
    if (len(windows) > 1 and windows[-1][1] - windows[-1][0] < minimum
            and _document_length(model, span(windows[-2][0], windows[-1][1])) <= limit):
        windows[-2][1] = windows[-1][1]
        windows.pop()
    chunks = []
    for chunk_index, (token_start, token_end) in enumerate(windows):
        char_start, char_end = offsets[token_start][0], offsets[token_end - 1][1]
        chunks.append(Chunk(chunk_index, token_start, token_end, token_end - token_start, char_start, char_end,
                            text[char_start:char_end]))
    return chunks


def chunk_texts(model, texts: list[str], config=None) -> list[list[Chunk]]:
    """Chunks of every text (see chunk_text); the window is computed once."""
    if isinstance(texts, str) or not isinstance(texts, (list, tuple)):
        raise TypeError("Pass a list of strings, not one string.")
    for i, text in enumerate(texts):
        _check_text(text, i)
    resolved = resolve_config(model, config)
    limit = _document_limit(model)
    # A chunk's text is later encoded as a document: leave room for what the format adds.
    window = max(1, min(resolved.max_tokens, limit - document_overhead(model)))
    overlap = min(resolved.overlap_tokens, window - 1)
    return [_chunk(model, text, window, overlap, resolved.minimum_chunk_tokens, limit) for text in texts]


def chunk_text(model, text: str, config=None) -> list[Chunk]:
    """Cut one document into token windows exactly as the hosted service does.

    model:  a BreadBowl or a BreadBowlTokenizer (only the tokenizer and text formats are used).
    config: a ChunkingConfig, a mapping in the API's `ChunkingConfig` shape, or None for the
            defaults (max_tokens = the model's document limit, overlap 64, minimum 32).

    A text without content tokens (e.g. "") has no chunks. The text's content token count is
    the last chunk's token_end.
    """
    _check_text(text)
    return chunk_texts(model, [text], config)[0]
