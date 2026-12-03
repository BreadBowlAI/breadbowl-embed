"""Response models: plain dataclasses parsed from the contract's JSON.

Why dataclasses rather than pydantic: the SDK has to install cleanly next to ML stacks that pin
pydantic 1 or 2, and the response shapes are fixed by the OpenAPI contract, which
``tests/test_contract.py`` checks these classes against. Parsing is lenient (unknown fields are
kept in ``.raw``, never rejected) so a newer server does not break an older client.

Field names are the wire names. Timestamps stay ISO-8601 strings and counters stay decimal
strings, exactly as the contract sends them.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from ._errors import OperationFailedError
from ._tensor import Tensor
from ._utils import compute_representation_id, parse_retry_after

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    from ._pagination import AsyncPaginator, SyncPage

__all__ = [
    "ResponseMeta",
    "RateLimitInfo",
    "BaseModel",
    "MetadataValue",
    "Metadata",
    # health and models
    "HealthStatus",
    "ReadinessModel",
    "ReadinessStatus",
    "ModelRef",
    "ModelDeprecation",
    "HuggingFaceRef",
    "ModelIdentity",
    "ModelDimensions",
    "Representation",
    "TokenLimits",
    "TextFormats",
    "ScoringParameters",
    "SearchProfile",
    "ModelCapabilities",
    "ModelLimits",
    "Model",
    # inference
    "Usage",
    "Token",
    "TextEncoding",
    "EncodedText",
    "Explanation",
    "SlotVectors",
    "EncodeResponse",
    "RerankResultDocument",
    "RerankResult",
    "RerankResponse",
    "TokenizedText",
    "TokenizeResponse",
    # indexes and documents
    "ResolvedChunkingConfig",
    "IndexStats",
    "Index",
    "DeleteIndexResponse",
    "StoredChunk",
    "Document",
    "DocumentSummary",
    "DeleteDocumentResponse",
    # operations
    "ItemError",
    "OperationItem",
    "OperationCounts",
    "OperationUsage",
    "OperationErrorInfo",
    "BaseOperation",
    "Operation",
    "AsyncOperation",
    # search
    "SearchResult",
    "SearchResponse",
    # account
    "OrganizationLimits",
    "Organization",
    "UsageMeters",
    "StorageTotals",
    "UsagePeriod",
    "UsageRemaining",
    "UsageSummary",
    "DailyUsageGroup",
    "DailyUsageRow",
    "DailyUsage",
    "ApiKeyRateLimits",
    "ApiKey",
    "CreatedApiKey",
]

MetadataValue = str | float | bool
Metadata = dict[str, MetadataValue]

M = TypeVar("M", bound="BaseModel")

FINISHED_STATUSES = frozenset({"completed", "failed", "cancelled"})


@dataclass(frozen=True)
class RateLimitInfo:
    """The per-minute request window from ``ratelimit-*`` headers."""

    limit: int
    remaining: int
    reset: int
    """Seconds until the window resets."""


@dataclass(frozen=True)
class ResponseMeta:
    """HTTP facts about the response a model was parsed from."""

    request_id: str | None
    status_code: int
    headers: Mapping[str, str]
    idempotency_key: str | None = None

    @property
    def idempotent_replayed(self) -> bool:
        """``True`` when the server replayed a stored response for this ``Idempotency-Key``."""
        return str(self.headers.get("idempotent-replayed", "")).lower() == "true"

    @property
    def retry_after(self) -> float | None:
        """``Retry-After`` in seconds (on a 202 operation: when to poll again)."""
        return parse_retry_after(self.headers.get("retry-after"))

    @property
    def location(self) -> str | None:
        return self.headers.get("location")

    @property
    def preference_applied(self) -> str | None:
        """``wait=N`` when the server honoured ``Prefer: wait=N``."""
        return self.headers.get("preference-applied")

    @property
    def deprecation(self) -> str | None:
        """``Deprecation`` header (RFC 9745) of a response about a deprecated model."""
        return self.headers.get("deprecation")

    @property
    def sunset(self) -> str | None:
        """``Sunset`` header (RFC 8594): when a deprecated model retires."""
        return self.headers.get("sunset")

    @property
    def ratelimit(self) -> RateLimitInfo | None:
        try:
            return RateLimitInfo(
                int(self.headers["ratelimit-limit"]),
                int(self.headers["ratelimit-remaining"]),
                int(self.headers["ratelimit-reset"]),
            )
        except (KeyError, ValueError):
            return None


_HINTS: dict[type, dict[str, Any]] = {}


def _hints(cls: type) -> dict[str, Any]:
    hints = _HINTS.get(cls)
    if hints is None:
        module = sys.modules[cls.__module__]
        hints = get_type_hints(cls, vars(module))
        _HINTS[cls] = hints
    return hints


def _convert(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        members = [a for a in get_args(tp) if a is not type(None)]
        if len(members) == 1:
            return _convert(members[0], value)
        return value  # scalar unions (metadata values) pass through
    if origin is list:
        (item,) = get_args(tp) or (Any,)
        return [_convert(item, v) for v in value] if isinstance(value, list) else value
    if origin is dict:
        args = get_args(tp)
        item = args[1] if len(args) == 2 else Any
        return {k: _convert(item, v) for k, v in value.items()} if isinstance(value, dict) else value
    if isinstance(tp, type):
        if issubclass(tp, BaseModel):
            return tp.from_dict(value) if isinstance(value, Mapping) else value
        if tp is Tensor:
            return Tensor.from_dict(value) if isinstance(value, Mapping) else value
        if tp is float and isinstance(value, int) and not isinstance(value, bool):
            return float(value)
    return value


def _unconvert(value: Any) -> Any:
    if isinstance(value, (BaseModel, Tensor)):
        return value.to_dict()
    if isinstance(value, list):
        return [_unconvert(v) for v in value]
    if isinstance(value, dict):
        return {k: _unconvert(v) for k, v in value.items()}
    return value


class BaseModel:
    """Shared parsing, serialization and response metadata for every response model."""

    _raw: dict[str, Any]
    _meta: ResponseMeta | None

    @classmethod
    def from_dict(cls: type[M], data: Mapping[str, Any]) -> M:
        hints = _hints(cls)
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(cls):  # type: ignore[arg-type]
            if not f.init:
                continue
            if f.name in data:
                kwargs[f.name] = _convert(hints[f.name], data[f.name])
            elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                kwargs[f.name] = None  # lenient: a server that omits a required field still parses
        obj = cls(**kwargs)
        object.__setattr__(obj, "_raw", dict(data))
        object.__setattr__(obj, "_meta", None)
        return obj

    def to_dict(self) -> dict[str, Any]:
        """The wire JSON for this object (optional fields that are ``None`` are omitted)."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            value = getattr(self, f.name)
            optional = f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
            if value is None and optional:
                continue
            out[f.name] = _unconvert(value)
        return out

    @property
    def raw(self) -> dict[str, Any]:
        """The JSON object exactly as received, including fields this SDK version does not know."""
        return getattr(self, "_raw", None) or self.to_dict()

    @property
    def meta(self) -> ResponseMeta | None:
        """Request id, status and headers of the HTTP response (top-level objects only)."""
        return getattr(self, "_meta", None)

    @property
    def request_id(self) -> str | None:
        """The ``x-request-id`` of the response this object came from. Quote it in bug reports."""
        meta = self.meta
        return meta.request_id if meta else None

    def _with_meta(self: M, meta: ResponseMeta) -> M:
        object.__setattr__(self, "_meta", meta)
        return self

    def _bind(self: M, client: Any) -> M:
        object.__setattr__(self, "_client", client)
        return self

    @property
    def _bound_client(self) -> Any:
        client = getattr(self, "_client", None)
        if client is None:
            raise RuntimeError(
                f"this {type(self).__name__} is not bound to a client; get it from a client call"
            )
        return client


# ---------------------------------------------------------------------------- health & models


@dataclass
class HealthStatus(BaseModel):
    ok: bool


@dataclass
class ReadinessModel(BaseModel):
    id: str
    ready: bool
    revision: str | None = None


@dataclass
class ReadinessStatus(BaseModel):
    """``/readyz``: ``ok`` and every configured model's readiness (``ok=False`` on 503)."""

    ok: bool
    models: list[ReadinessModel]


@dataclass
class ModelRef(BaseModel):
    """The model and representation that produced a response."""

    id: str
    revision: str
    representation_id: str


@dataclass
class ModelDeprecation(BaseModel):
    deprecated_at: str
    sunset_at: str | None
    replacement: str | None
    message: str | None


@dataclass
class HuggingFaceRef(BaseModel):
    repo: str
    revision: str
    url: str


@dataclass
class ModelIdentity(BaseModel):
    architecture: str
    weights_sha256: str
    huggingface: HuggingFaceRef
    license: str


@dataclass
class ModelDimensions(BaseModel):
    slots: int
    routing_dim: int
    value_dim: int
    attention_heads: int


@dataclass
class Representation(BaseModel):
    """Everything stored vectors depend on. Vectors are comparable only when ``id``\\s match.

    ``model_representation_id`` is the open-source library's ``BreadBowl.representation_id``;
    library ``Embeddings`` made from this service's vectors carry it."""

    id: str
    model_representation_id: str
    compute_dtype: str
    stored_dtype: str
    slot_schema_version: int
    routing_normalization: str
    value_normalization: str
    dimensions: ModelDimensions

    def compute_id(self) -> str:
        """Recompute ``id`` from the other fields (it should equal ``id``)."""
        fields = self.to_dict()
        fields.pop("id")
        return compute_representation_id(fields)


@dataclass
class TokenLimits(BaseModel):
    query_max_tokens: int
    document_max_tokens: int


@dataclass
class TextFormats(BaseModel):
    query_format: str
    document_format: str
    default_instruction: str
    truncation_side: str


@dataclass
class ScoringParameters(BaseModel):
    routing_aggregation: str
    tau_k: float
    tau_v: float
    routing_weight: float
    value_weight: float


@dataclass
class SearchProfile(BaseModel):
    """A named search pipeline an index pins for life (see the contract's ``SearchProfile``)."""

    name: str
    description: str
    candidate_generation: str
    slot_hits: int
    shortlist: int
    default_candidate_k: int
    max_candidate_k: int
    exhaustive_up_to_chunks: int | None
    scoring: ScoringParameters
    tie_policy: str


@dataclass
class ModelCapabilities(BaseModel):
    operations: list[str]
    input_types: list[str]
    encode_includes: list[str]
    encoding_formats: list[str]
    dtypes: list[str]
    attention_heads: list[str]
    explain: bool
    vector_queries: bool
    vector_upserts: bool
    filter_operators: list[str]
    group_by: list[str]
    offset_unit: str


@dataclass
class ModelLimits(BaseModel):
    max_request_bytes: int
    max_batch_request_bytes: int
    max_inputs_per_encode: int
    max_inputs_per_tokenize: int
    max_documents_per_rerank: int
    max_documents_per_batch: int
    max_query_bytes: int
    max_inline_document_bytes: int
    max_document_bytes: int
    max_chunks_per_document: int
    max_instruction_bytes: int
    max_doc_id_length: int
    max_metadata_keys: int
    max_metadata_bytes: int
    max_filter_conditions: int
    max_top_k: int
    max_candidate_k: int
    max_attention_values_per_request: int
    max_chunks_per_index: int | None
    """Chunks one index may hold; ``None``: no limit."""
    max_page_size: int
    max_wait_seconds: int


@dataclass
class Model(BaseModel):
    id: str
    name: str
    kind: str
    revision: str
    aliases: list[str]
    lifecycle: str
    deprecation: ModelDeprecation | None
    default: bool
    ready: bool
    identity: ModelIdentity
    representation: Representation
    token_limits: TokenLimits
    text_formats: TextFormats
    scoring_defaults: ScoringParameters
    default_search_profile: str
    search_profiles: list[SearchProfile]
    capabilities: ModelCapabilities
    limits: ModelLimits

    def search_profile(self, name: str | None = None) -> SearchProfile:
        """The named profile (default: ``default_search_profile``)."""
        wanted = name or self.default_search_profile
        for profile in self.search_profiles:
            if profile.name == wanted:
                return profile
        raise KeyError(f"model {self.id} has no search profile {wanted!r}")


# ---------------------------------------------------------------------------- shared


@dataclass
class Usage(BaseModel):
    """What a request consumed; ``input_tokens`` is billed."""

    input_tokens: int
    latency_ms: int
    documents: int | None = None
    candidates: int | None = None


@dataclass
class Token(BaseModel):
    id: int
    text: str
    segment: str
    start: int | None
    end: int | None

    @property
    def span(self) -> tuple[int, int] | None:
        """``(start, end)`` in code points of the caller's text, or ``None`` for template/special."""
        if self.start is None or self.end is None:
            return None
        return (self.start, self.end)


@dataclass
class TextEncoding(BaseModel):
    """How one text was encoded; ``tokens``/``attention`` only when requested."""

    token_count: int
    truncated: bool
    tokens: list[Token] | None = None
    attention: Tensor | None = None


@dataclass
class EncodedText(BaseModel):
    """One ``encode`` output: a ``TextEncoding`` plus ``index`` and the requested slots."""

    index: int
    token_count: int
    truncated: bool
    tokens: list[Token] | None = None
    attention: Tensor | None = None
    routing: Tensor | None = None
    value: Tensor | None = None


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values) if values else float("nan")


@dataclass
class Explanation(BaseModel):
    """The four tensors a pair score is computed from (see the contract's ``Explanation``)."""

    slot_similarity: Tensor
    routing_contribution: Tensor
    value_attention: Tensor
    value_slot_cosine: Tensor

    def routing_score(self) -> float:
        """``mean(routing_contribution)``; equals the result's ``routing_score`` up to rounding."""
        return _mean(self.routing_contribution.flat())

    def value_score(self) -> float:
        """``mean(value_slot_cosine)``; equals the result's ``value_score`` up to rounding."""
        return _mean(self.value_slot_cosine.flat())

    def score(self, scoring: ScoringParameters) -> float:
        return scoring.routing_weight * self.routing_score() + scoring.value_weight * self.value_score()


@dataclass
class SlotVectors(BaseModel):
    routing: Tensor
    value: Tensor


# ---------------------------------------------------------------------------- inference


@dataclass
class EncodeResponse(BaseModel):
    model: ModelRef
    input_type: str
    data: list[EncodedText]
    usage: Usage
    instruction: str | None = None

    def to_numpy(self, dtype: str = "float32") -> tuple[np.ndarray, np.ndarray]:
        """``(routing, value)`` stacked as ``[texts, slots, dim]`` numpy arrays."""
        from ._bridge import stack_slots

        return stack_slots(self, dtype)

    def to_embeddings(self, *, model_representation_id: str | None = None) -> Any:
        """These vectors as ``breadbowl_embed.Embeddings`` (``pip install "breadbowl[embed]"``).

        ``representation_id`` of the result is the model's
        ``representation.model_representation_id``, which is fetched once per client and model
        with ``models.get`` unless you pass it. With ``AsyncBreadBowl`` use
        ``await response.ato_embeddings()`` (or fetch the model first)."""
        from ._bridge import encode_response_to_embeddings, model_representation_id_for

        mrid = model_representation_id or model_representation_id_for(self)
        return encode_response_to_embeddings(self, mrid)

    async def ato_embeddings(self, *, model_representation_id: str | None = None) -> Any:
        """:meth:`to_embeddings` for responses of ``AsyncBreadBowl`` (fetches the model
        representation without blocking the event loop)."""
        from ._bridge import amodel_representation_id_for, encode_response_to_embeddings

        mrid = model_representation_id or await amodel_representation_id_for(self)
        return encode_response_to_embeddings(self, mrid)


@dataclass
class RerankResultDocument(BaseModel):
    text: str
    metadata: Metadata | None = None


@dataclass
class RerankResult(BaseModel):
    index: int
    """Position of the document in the request."""
    id: str | None
    score: float
    routing_score: float
    value_score: float
    encoding: TextEncoding
    document: RerankResultDocument | None = None
    explanation: Explanation | None = None


@dataclass
class RerankResponse(BaseModel):
    model: ModelRef
    scoring: ScoringParameters
    query: TextEncoding
    results: list[RerankResult]
    usage: Usage

    def attribution(
        self,
        result: int | RerankResult,
        *,
        query_text: str | None = None,
        document_text: str | None = None,
        coupling: str = "score",
    ) -> Any:
        """Per-token attribution of one result's score; see :func:`breadbowl.token_attribution`.

        ``result`` is a result object or its position in ``results``. Requires a request made
        with ``explain=True`` and ``include_attention=True``.
        """
        from ._helpers import token_attribution

        res = self.results[result] if isinstance(result, int) else result
        if res.explanation is None:
            raise ValueError("result has no explanation; call rerank(..., explain=True)")
        return token_attribution(
            res.explanation,
            query=self.query,
            document=res.encoding,
            scoring=self.scoring,
            query_text=query_text,
            document_text=document_text,
            coupling=coupling,
        )


@dataclass
class TokenizedText(BaseModel):
    index: int
    token_count: int
    """Tokens the model would encode, after truncation."""
    truncated: bool
    untruncated_token_count: int
    """Tokens before truncation, useful to plan chunking."""
    tokens: list[Token] | None = None


@dataclass
class TokenizeResponse(BaseModel):
    model: ModelRef
    data: list[TokenizedText]


# ---------------------------------------------------------------------------- indexes & documents


@dataclass
class ResolvedChunkingConfig(BaseModel):
    strategy: str
    max_tokens: int
    overlap_tokens: int
    minimum_chunk_tokens: int


@dataclass
class IndexStats(BaseModel):
    document_count: int
    chunk_count: int
    vector_bytes: int
    text_bytes: int
    pending_items: int


@dataclass
class Index(BaseModel):
    id: str
    name: str
    description: str
    labels: dict[str, str]
    model: ModelRef
    model_status: str
    representation: Representation
    search_profile: SearchProfile
    chunking: ResolvedChunkingConfig
    metadata_schema: dict[str, str]
    text_retention: str
    stats: IndexStats
    created_at: str
    updated_at: str


@dataclass
class DeleteIndexResponse(BaseModel):
    id: str
    name: str
    deleted: bool


@dataclass
class StoredChunk(BaseModel):
    chunk_index: int
    char_start: int | None
    char_end: int | None
    token_count: int
    text: str | None = None
    routing: Tensor | None = None
    value: Tensor | None = None

    def slice(self, document_text: str) -> str:
        """This chunk's slice of your own copy of the document text (offsets are code points)."""
        if self.char_start is None or self.char_end is None:
            raise ValueError(f"chunk {self.chunk_index} has no character offsets (sent as vectors)")
        return document_text[self.char_start : self.char_end]


@dataclass
class Document(BaseModel):
    """A stored document (``documents.get``)."""

    doc_id: str
    index_id: str
    metadata: Metadata
    content_hash: str
    token_count: int
    chunk_count: int
    representation_id: str
    created_at: str
    updated_at: str
    text: str | None = None
    chunks: list[StoredChunk] | None = None


@dataclass
class DocumentSummary(BaseModel):
    doc_id: str
    metadata: Metadata
    content_hash: str
    token_count: int
    chunk_count: int
    updated_at: str


@dataclass
class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted: bool
    chunk_count: int


# ---------------------------------------------------------------------------- operations


@dataclass
class ItemError(BaseModel):
    code: str
    message: str
    retryable: bool
    """Whether sending the same document again can succeed."""


@dataclass
class OperationItem(BaseModel):
    """One document's outcome in an operation."""

    position: int
    doc_id: str
    status: str
    attempts: int
    chunk_count: int | None
    input_tokens: int | None
    error: ItemError | None
    updated_at: str


@dataclass
class OperationCounts(BaseModel):
    total: int
    pending: int
    upserted: int
    unchanged: int
    deleted: int
    not_found: int
    failed: int
    cancelled: int


@dataclass
class OperationUsage(BaseModel):
    input_tokens: int
    chunks_written: int


@dataclass
class OperationErrorInfo(BaseModel):
    """Why a ``failed`` operation could not run."""

    code: str
    message: str


@dataclass
class BaseOperation(BaseModel):
    """A durable background job that writes to an index (fields shared by :class:`Operation`
    and :class:`AsyncOperation`)."""

    id: str
    type: str
    status: str
    index_id: str
    counts: OperationCounts
    usage: OperationUsage
    error: OperationErrorInfo | None
    cancel_requested: bool
    created_at: str
    started_at: str | None
    finished_at: str | None
    items: list[OperationItem] | None = None

    @property
    def done(self) -> bool:
        """Whether the operation is finished (``completed``, ``failed`` or ``cancelled``)."""
        return self.status in FINISHED_STATUSES

    @property
    def succeeded(self) -> bool:
        """Finished as ``completed`` with no ``failed`` item."""
        return self.status == "completed" and self.counts.failed == 0

    def _failure_message(self, failed: list[OperationItem]) -> str | None:
        if self.status == "failed":
            err = self.error
            reason = f"{err.code}: {err.message}" if err else "no error given"
            return f"operation {self.id} failed ({reason})"
        if failed or self.counts.failed:
            shown = ", ".join(f"{i.doc_id} ({i.error.code if i.error else 'failed'})" for i in failed[:5])
            more = "" if len(failed) <= 5 else f" and {len(failed) - 5} more"
            counts = f"{self.counts.failed} of {self.counts.total} items failed"
            return f"operation {self.id}: {counts}: {shown}{more}"
        return None


@dataclass
class Operation(BaseOperation):
    """An operation returned by the synchronous client. ``wait()`` blocks until it finishes."""

    def refresh(self) -> Operation:
        """The operation's current state (a new object)."""
        result: Operation = self._bound_client.operations.get(self.id)
        return result

    def wait(self, timeout: float | None = None, poll_interval: float | None = None) -> Operation:
        """Wait until the operation finishes and return it in its final state.

        By default the server is long-polled (``Prefer: wait``); with ``poll_interval`` the
        operation is polled every ``poll_interval`` seconds (or after ``Retry-After`` when the
        server sends one). Raises :class:`OperationTimeoutError` after ``timeout`` seconds
        (``None``: no limit); the operation keeps running on the server."""
        if self.done:
            return self
        result: Operation = self._bound_client.operations.wait(
            self, timeout=timeout, poll_interval=poll_interval
        )
        return result

    def cancel(self) -> Operation:
        """Cancel it: pending items become ``cancelled``; committed items stay."""
        result: Operation = self._bound_client.operations.cancel(self.id)
        return result

    def list_items(self, *, status: str | None = None, limit: int | None = None) -> SyncPage[OperationItem]:
        """Page through the items (``status="failed"`` for failures)."""
        page: SyncPage[OperationItem] = self._bound_client.operations.list_items(
            self.id, status=status, limit=limit
        )
        return page

    def failed_items(self) -> list[OperationItem]:
        """Every item with status ``failed`` (inline when present, else paged from the server)."""
        if not self.counts.failed:
            return []
        if self.items is not None and len(self.items) == self.counts.total:
            return [i for i in self.items if i.status == "failed"]
        return list(self.list_items(status="failed", limit=100))

    def raise_for_failures(self) -> Operation:
        """Raise :class:`OperationFailedError` if the operation failed or any item failed;
        otherwise return ``self``. Checks the current state (``wait()`` first to check the
        final one)."""
        failed = self.failed_items() if self.counts.failed else []
        message = self._failure_message(failed)
        if message:
            raise OperationFailedError(message, self, failed)
        return self


@dataclass
class AsyncOperation(BaseOperation):
    """An operation returned by ``AsyncBreadBowl``: the same data, awaitable methods."""

    async def refresh(self) -> AsyncOperation:
        result: AsyncOperation = await self._bound_client.operations.get(self.id)
        return result

    async def wait(self, timeout: float | None = None, poll_interval: float | None = None) -> AsyncOperation:
        """See :meth:`Operation.wait`."""
        if self.done:
            return self
        result: AsyncOperation = await self._bound_client.operations.wait(
            self, timeout=timeout, poll_interval=poll_interval
        )
        return result

    async def cancel(self) -> AsyncOperation:
        result: AsyncOperation = await self._bound_client.operations.cancel(self.id)
        return result

    def list_items(
        self, *, status: str | None = None, limit: int | None = None
    ) -> AsyncPaginator[OperationItem]:
        paginator: AsyncPaginator[OperationItem] = self._bound_client.operations.list_items(
            self.id, status=status, limit=limit
        )
        return paginator

    async def failed_items(self) -> list[OperationItem]:
        if not self.counts.failed:
            return []
        if self.items is not None and len(self.items) == self.counts.total:
            return [i for i in self.items if i.status == "failed"]
        return [item async for item in self.list_items(status="failed", limit=100)]

    async def raise_for_failures(self) -> AsyncOperation:
        failed = await self.failed_items() if self.counts.failed else []
        message = self._failure_message(failed)
        if message:
            raise OperationFailedError(message, self, failed)
        return self


# ---------------------------------------------------------------------------- search


@dataclass
class SearchResult(BaseModel):
    doc_id: str
    chunk_index: int
    score: float
    routing_score: float
    value_score: float
    char_start: int | None
    char_end: int | None
    metadata: Metadata | None = None
    text: str | None = None
    explanation: Explanation | None = None
    vectors: SlotVectors | None = None

    def slice(self, document_text: str) -> str:
        """The hit's slice of your own copy of the document (offsets are code points)."""
        if self.char_start is None or self.char_end is None:
            raise ValueError(f"{self.doc_id}#{self.chunk_index} has no character offsets")
        return document_text[self.char_start : self.char_end]


@dataclass
class SearchResponse(BaseModel):
    index_id: str
    model: ModelRef
    search_profile: str
    results: list[SearchResult]
    usage: Usage
    query: TextEncoding | None = None

    def attribution(
        self,
        result: int | SearchResult,
        *,
        scoring: ScoringParameters | None = None,
        query_text: str | None = None,
        coupling: str = "score",
    ) -> Any:
        """Query-side token attribution of one hit (document side: slot weights only).

        Requires ``include=["explanation", "attention"]``. ``scoring`` is the index's
        ``search_profile.scoring`` (the contract's defaults otherwise)."""
        from ._helpers import token_attribution

        res = self.results[result] if isinstance(result, int) else result
        if res.explanation is None:
            raise ValueError('result has no explanation; search with include=["explanation"]')
        return token_attribution(
            res.explanation,
            query=self.query,
            document=None,
            scoring=scoring,
            query_text=query_text,
            coupling=coupling,
        )


# ---------------------------------------------------------------------------- account


@dataclass
class OrganizationLimits(BaseModel):
    requests_per_minute: int
    max_concurrent_requests: int
    monthly_input_tokens: str | None
    """Billed input tokens per calendar month (a decimal string); ``None``: no cap."""
    max_stored_chunks: int | None
    max_indexes: int | None
    max_pending_items: int


@dataclass
class Organization(BaseModel):
    id: str
    name: str
    status: str
    plan: str
    limits: OrganizationLimits
    created_at: str


@dataclass
class UsageMeters(BaseModel):
    """Metered usage. Counters are decimal strings (``int(x)`` is exact in Python)."""

    input_tokens: str
    encode_requests: str
    rerank_requests: str
    rerank_documents: str
    searches: str
    documents_upserted: str
    chunks_upserted: str

    def as_ints(self) -> dict[str, int]:
        return {f.name: int(getattr(self, f.name)) for f in dataclasses.fields(self)}


@dataclass
class StorageTotals(BaseModel):
    indexes: int
    documents: int
    chunks: int
    vector_bytes: int
    text_bytes: int


@dataclass
class UsagePeriod(BaseModel):
    start: str
    end: str


@dataclass
class UsageRemaining(BaseModel):
    input_tokens: str | None
    """Allowance left this period (a decimal string); ``None``: no cap."""


@dataclass
class UsageSummary(BaseModel):
    organization_id: str
    period: UsagePeriod
    meters: UsageMeters
    storage: StorageTotals
    limits: OrganizationLimits
    remaining: UsageRemaining


@dataclass
class DailyUsageGroup(BaseModel):
    model: str | None = None
    operation: str | None = None
    index_id: str | None = None


@dataclass
class DailyUsageRow(BaseModel):
    date: str
    group: DailyUsageGroup | None
    meters: UsageMeters
    stored_chunks: int | None
    stored_text_bytes: int | None


@dataclass
class DailyUsage(BaseModel):
    start: str
    end: str
    group_by: str
    data: list[DailyUsageRow]


@dataclass
class ApiKeyRateLimits(BaseModel):
    requests_per_minute: int | None = None
    max_concurrent_requests: int | None = None


@dataclass
class ApiKey(BaseModel):
    id: str
    name: str
    prefix: str
    scopes: list[str]
    status: str
    rate_limits: ApiKeyRateLimits
    expires_at: str | None
    revoked_at: str | None
    revokes_at: str | None
    last_used_at: str | None
    created_at: str


@dataclass
class CreatedApiKey(ApiKey):
    """A new key with its ``secret``, which is shown only once (not in ``repr``)."""

    secret: str = field(repr=False, kw_only=True)
