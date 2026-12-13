"""Resource namespaces of the synchronous client."""

from __future__ import annotations

import datetime as dt
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack

from . import _calls as calls
from ._base import MAX_PREFER_WAIT, Call, RequestOptions
from ._bridge import check_same_model, item_chunks
from ._errors import OperationTimeoutError
from ._generated import (
    ApiKeyScope,
    ApiKeyStatus,
    ChunkingConfig,
    DailyUsageGroupBy,
    EncodingFormat,
    Filter,
    OperationItemStatus,
    OperationStatus,
    TensorDtype,
    TextRetention,
)
from ._models import (
    ApiKey,
    BaseModel,
    CreatedApiKey,
    DailyUsage,
    DeleteDocumentResponse,
    DeleteIndexResponse,
    Document,
    DocumentSummary,
    HealthStatus,
    Index,
    Model,
    Operation,
    OperationItem,
    Organization,
    ReadinessStatus,
    ResponseMeta,
    SearchResponse,
    UsageSummary,
)
from ._pagination import SyncPage, parse_page_data

if TYPE_CHECKING:  # pragma: no cover
    from ._client import BreadBowl
    from ._ingest import IngestProgress, IngestResult

__all__ = [
    "Models",
    "Indexes",
    "Documents",
    "Operations",
    "ApiKeys",
    "OrganizationResource",
    "UsageResource",
    "Health",
    "IndexHandle",
    "poll_delay",
]

# Polling an operation when the server does not hold the request (no long poll).
POLL_INITIAL = 1.0
POLL_MAX = 10.0


def poll_delay(attempt: int, poll_interval: float | None, retry_after: float | None) -> float:
    """Seconds before the next poll: the caller's interval or a gentle backoff, never less than
    the server's ``Retry-After``."""
    base = poll_interval if poll_interval is not None else min(POLL_MAX, POLL_INITIAL * 1.5**attempt)
    return max(base, retry_after or 0.0)


def long_poll_seconds(remaining: float | None, cap: int) -> int:
    if remaining is None:
        return cap
    return max(1, min(cap, math.ceil(remaining)))


class _SyncResource:
    def __init__(self, client: BreadBowl) -> None:
        self._client = client

    def _list[T: BaseModel](
        self,
        operation_id: str,
        item_cls: type[T],
        query: dict[str, Any],
        options: RequestOptions,
        path_params: dict[str, str] | None = None,
    ) -> SyncPage[T]:
        def fetch(cursor: str | None) -> SyncPage[T]:
            q = {**query, **({"cursor": cursor} if cursor else {})}

            def parse(data: Any, meta: ResponseMeta) -> SyncPage[T]:
                items, has_more, next_cursor = parse_page_data(item_cls.from_dict, data)
                return SyncPage(items, has_more, next_cursor, meta, cursor, fetch)

            return self._client._call(
                Call(operation_id, parse, path_params=dict(path_params or {}), query=q, options=options)
            )

        return fetch(None)


class Models(_SyncResource):
    def list(self, *, limit: int | None = None, **options: Unpack[RequestOptions]) -> SyncPage[Model]:
        """Every model this deployment knows, default first. Iterate the page for all of them."""
        return self._list("listModels", Model, calls.list_query(limit), options)

    def get(self, model: str, **options: Unpack[RequestOptions]) -> Model:
        """A model by id (``breadbowl-embed-v1.3``) or alias (``breadbowl-embed``)."""
        return self._client._call(calls.get_model(model, options))


class Documents(_SyncResource):
    """``client.indexes.documents``: write, inspect and delete an index's documents."""

    def upsert(
        self,
        index: Any,
        documents: Iterable[calls.DocumentLike],
        *,
        representation_id: Any = None,
        force: bool | None = None,
        wait: float | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Operation:
        """Queue 1 to ``limits.max_documents_per_batch`` documents and return the operation.

        Documents are ``{"doc_id", "text"?, "metadata"?, "chunks"?}``; ``chunks`` (precomputed
        vectors, with ``representation_id``) may hold numpy arrays or torch tensors. ``wait``
        (≤ 60 s) asks the server to answer once the operation finishes; otherwise call
        ``.wait()`` on the result. For any number of documents use :meth:`BreadBowl.ingest`."""
        body = calls.upsert_body(documents, representation_id=representation_id, force=force)
        return self._client._call(
            calls.upsert_documents(
                Operation, index, body, wait=wait, idempotency_key=idempotency_key, options=options
            )
        )

    def upsert_vectors(
        self,
        index: Any,
        doc_ids: Sequence[str],
        vectors: Any,
        *,
        representation_id: Any,
        metadata: Sequence[Mapping[str, Any] | None] | None = None,
        texts: Sequence[str | None] | None = None,
        vector_dtype: TensorDtype = "float16",
        force: bool | None = None,
        wait: float | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Operation:
        """Upsert documents as precomputed vectors, one chunk per document.

        ``vectors`` has ``.routing``/``.value`` of shape ``[documents, slots, dim]`` (library
        ``Embeddings``, numpy arrays, torch tensors). ``representation_id`` must be the index's
        (``index.representation.id`` or ``breadbowl_embed.Representation.hosted(model).id``).
        ``texts`` are stored and give offsets on indexes with ``text_retention: store``."""
        check_same_model(vectors, representation_id)
        ids = list(doc_ids)
        chunks = item_chunks(vectors, len(ids), dtype=vector_dtype)
        docs: list[dict[str, Any]] = []
        for i, (doc_id, chunk) in enumerate(zip(ids, chunks)):
            doc: dict[str, Any] = {"doc_id": doc_id, "chunks": [chunk]}
            if metadata is not None and metadata[i] is not None:
                doc["metadata"] = dict(metadata[i])  # type: ignore[arg-type]
            if texts is not None and texts[i] is not None:
                doc["text"] = texts[i]
                chunk.setdefault("char_start", 0)
                chunk.setdefault("char_end", len(texts[i]))  # type: ignore[arg-type]
            docs.append(doc)
        body = calls.upsert_body(docs, representation_id=representation_id, force=force)
        return self._client._call(
            calls.upsert_documents(
                Operation, index, body, wait=wait, idempotency_key=idempotency_key, options=options
            )
        )

    def put(
        self,
        index: Any,
        doc_id: str,
        *,
        text: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        chunks: Sequence[Mapping[str, Any]] | None = None,
        representation_id: Any = None,
        force: bool | None = None,
        wait: float | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Operation:
        """Upsert one document. Without ``wait`` the server waits up to 30 s; the operation's
        single item says what happened."""
        return self._client._call(
            calls.put_document(
                Operation,
                index,
                doc_id,
                text=text,
                metadata=metadata,
                chunks=chunks,
                representation_id=representation_id,
                force=force,
                wait=wait,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    def get(
        self,
        index: Any,
        doc_id: str,
        *,
        include: str | Sequence[str] | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        **options: Unpack[RequestOptions],
    ) -> Document:
        """A stored document. ``include``: ``chunks``, ``text`` (indexes that store text),
        ``vectors`` (implies ``chunks``)."""
        return self._client._call(
            calls.get_document(
                index, doc_id, include=include, encoding_format=encoding_format, dtype=dtype, options=options
            )
        )

    def list(
        self,
        index: Any,
        *,
        doc_id_prefix: str | None = None,
        limit: int | None = None,
        **options: Unpack[RequestOptions],
    ) -> SyncPage[DocumentSummary]:
        """Documents by ``doc_id`` (UTF-8 byte order). Iterate the page for every page."""
        return self._list(
            "listDocuments",
            DocumentSummary,
            calls.list_query(limit, doc_id_prefix=doc_id_prefix),
            options,
            {"index": calls.index_ref(index)},
        )

    def update(
        self,
        index: Any,
        doc_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        remove: Sequence[str] | None = None,
        mode: str | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Document:
        """Change metadata without re-encoding: ``mode="merge"`` (default) sets ``metadata`` keys
        and removes ``remove``; ``mode="replace"`` replaces all metadata. Not billed."""
        return self._client._call(
            calls.update_document(
                index,
                doc_id,
                metadata=metadata,
                remove=remove,
                mode=mode,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    def delete(
        self,
        index: Any,
        doc_id: str,
        *,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> DeleteDocumentResponse:
        """Delete one document and its vectors at once."""
        return self._client._call(
            calls.delete_document(index, doc_id, idempotency_key=idempotency_key, options=options)
        )

    def delete_many(
        self,
        index: Any,
        *,
        doc_ids: Sequence[str] | None = None,
        filter: Filter | Mapping[str, Any] | None = None,
        wait: float | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Operation:
        """Queue the deletion of ``doc_ids`` (at most ``limits.max_documents_per_batch``) or of
        every document matching ``filter``; missing documents become ``not_found`` items."""
        return self._client._call(
            calls.delete_documents(
                Operation,
                index,
                doc_ids=doc_ids,
                filter=filter,
                wait=wait,
                idempotency_key=idempotency_key,
                options=options,
            )
        )


class Indexes(_SyncResource):
    def __init__(self, client: BreadBowl) -> None:
        super().__init__(client)
        self.documents = Documents(client)

    def create(
        self,
        name: str,
        *,
        description: str | None = None,
        labels: Mapping[str, str] | None = None,
        model: str | None = None,
        search_profile: str | None = None,
        chunking: ChunkingConfig | Mapping[str, Any] | None = None,
        metadata_schema: Mapping[str, str] | None = None,
        text_retention: TextRetention | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Index:
        """Create an index. It pins the resolved model, its representation, the search
        profile, the chunking and the text retention for its whole life."""
        return self._client._call(
            calls.create_index(
                name,
                description=description,
                labels=labels,
                model=model,
                search_profile=search_profile,
                chunking=chunking,
                metadata_schema=metadata_schema,
                text_retention=text_retention,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    def list(
        self, *, name: str | None = None, limit: int | None = None, **options: Unpack[RequestOptions]
    ) -> SyncPage[Index]:
        """Indexes, newest first (``name``: only that one). Iterate the page for every page."""
        return self._list("listIndexes", Index, calls.list_query(limit, name=name), options)

    def get(self, index: Any, **options: Unpack[RequestOptions]) -> Index:
        """An index by id (``idx_…``) or name."""
        return self._client._call(calls.get_index(index, options))

    def update(
        self,
        index: Any,
        *,
        name: str | None = None,
        description: str | None = None,
        labels: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Index:
        """Rename an index or change its description or labels (nothing else can change)."""
        return self._client._call(
            calls.update_index(
                index,
                name=name,
                description=description,
                labels=labels,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    def delete(
        self, index: Any, *, idempotency_key: str | None = None, **options: Unpack[RequestOptions]
    ) -> DeleteIndexResponse:
        """Delete an index; its documents and vectors are removed in the background."""
        return self._client._call(calls.delete_index(index, idempotency_key=idempotency_key, options=options))


class Operations(_SyncResource):
    """``client.operations``: follow, page through, wait for and cancel operations."""

    def list(
        self,
        *,
        index: Any = None,
        status: OperationStatus | None = None,
        limit: int | None = None,
        **options: Unpack[RequestOptions],
    ) -> SyncPage[Operation]:
        """Operations, newest first, optionally of one index or in one status."""
        return self._list(
            "listOperations", Operation, calls.list_operations_query(index, status, limit), options
        )

    def get(
        self, operation: Any, *, wait: float | None = None, **options: Unpack[RequestOptions]
    ) -> Operation:
        """An operation by id. ``wait`` (≤ 60 s) holds the request until it finishes."""
        return self._client._call(calls.get_operation(Operation, operation, wait=wait, options=options))

    def list_items(
        self,
        operation: Any,
        *,
        status: OperationItemStatus | None = None,
        limit: int | None = None,
        **options: Unpack[RequestOptions],
    ) -> SyncPage[OperationItem]:
        """An operation's items in request order (``status="failed"`` for failures)."""
        return self._list(
            "listOperationItems",
            OperationItem,
            calls.list_items_query(status, limit),
            options,
            {"operation_id": calls.operation_id(operation)},
        )

    def cancel(
        self, operation: Any, *, idempotency_key: str | None = None, **options: Unpack[RequestOptions]
    ) -> Operation:
        """Cancel: pending items become ``cancelled``; committed items stay."""
        return self._client._call(
            calls.cancel_operation(Operation, operation, idempotency_key=idempotency_key, options=options)
        )

    def wait(
        self,
        operation: Any,
        *,
        timeout: float | None = None,
        poll_interval: float | None = None,
        request_options: RequestOptions | None = None,
    ) -> Operation:
        """Wait until an operation (an id or an ``Operation``) finishes and return it.

        By default the server is long-polled with ``Prefer: wait``; when it does not hold the
        request, or with ``poll_interval``, the operation is polled every ``poll_interval``
        seconds (a gentle backoff by default), never sooner than ``Retry-After``. Raises
        :class:`OperationTimeoutError` after ``timeout`` seconds (``None``: no limit); the operation
        keeps running on the server. ``request_options`` apply to each poll."""
        return self._wait(
            operation, timeout=timeout, poll_interval=poll_interval, options=request_options or {}
        )

    def _wait(
        self,
        operation: Any,
        *,
        timeout: float | None,
        poll_interval: float | None,
        options: RequestOptions,
        max_long_poll: int = MAX_PREFER_WAIT,
        stop: Callable[[], bool] | None = None,
    ) -> Operation:
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be >= 0")
        if poll_interval is not None and poll_interval <= 0:
            raise ValueError("poll_interval must be > 0")
        op = operation if isinstance(operation, Operation) else self.get(operation, **options)
        deadline = None if timeout is None else time.monotonic() + timeout
        long_poll = poll_interval is None
        attempt = 0
        while not op.done:
            if stop is not None and stop():
                return op
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise OperationTimeoutError(
                    f"operation {op.id} is still {op.status} after {timeout} s "
                    f"({op.counts.pending} of {op.counts.total} items pending)",
                    op,
                )
            retry_after = op.meta.retry_after if op.meta else None
            if long_poll:
                started = time.monotonic()
                op = self.get(op.id, wait=long_poll_seconds(remaining, max_long_poll), **options)
                held = bool(op.meta and op.meta.preference_applied) or time.monotonic() - started >= 1.0
                if op.done or held:
                    continue
                retry_after = op.meta.retry_after if op.meta else None
            delay = poll_delay(attempt, poll_interval, retry_after)
            if remaining is not None:
                delay = min(delay, max(0.0, remaining))
            self._client._sleep(delay)
            attempt += 1
            if not long_poll:
                op = self.get(op.id, **options)
        return op


class ApiKeys(_SyncResource):
    """``client.api_keys`` (scope ``keys:manage``). A key can only grant scopes it holds."""

    def list(
        self,
        *,
        status: ApiKeyStatus | None = None,
        limit: int | None = None,
        **options: Unpack[RequestOptions],
    ) -> SyncPage[ApiKey]:
        return self._list("listApiKeys", ApiKey, calls.list_api_keys_query(status, limit), options)

    def create(
        self,
        name: str,
        *,
        scopes: Sequence[ApiKeyScope] | None = None,
        expires_at: str | dt.datetime | None = None,
        rate_limits: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> CreatedApiKey:
        """Create a key; ``.secret`` is returned only this once. ``scopes`` default to the
        calling key's."""
        return self._client._call(
            calls.create_api_key(
                name,
                scopes=scopes,
                expires_at=expires_at,
                rate_limits=rate_limits,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    def get(self, key_id: str, **options: Unpack[RequestOptions]) -> ApiKey:
        return self._client._call(calls.get_api_key(key_id, options))

    def update(
        self,
        key_id: str,
        *,
        name: str | None = None,
        scopes: Sequence[ApiKeyScope] | None = None,
        rate_limits: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> ApiKey:
        return self._client._call(
            calls.update_api_key(
                key_id,
                name=name,
                scopes=scopes,
                rate_limits=rate_limits,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    def revoke(
        self, key_id: str, *, idempotency_key: str | None = None, **options: Unpack[RequestOptions]
    ) -> ApiKey:
        """Revoke a key at once (revoking a revoked key returns it unchanged)."""
        return self._client._call(
            calls.revoke_api_key(key_id, idempotency_key=idempotency_key, options=options)
        )

    def rotate(
        self,
        key_id: str,
        *,
        grace_period_seconds: int | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> CreatedApiKey:
        """Create a replacement key (``.secret`` shown once); the old key stops working at once
        or after ``grace_period_seconds`` (at most 7 days)."""
        return self._client._call(
            calls.rotate_api_key(
                key_id,
                grace_period_seconds=grace_period_seconds,
                idempotency_key=idempotency_key,
                options=options,
            )
        )


class OrganizationResource(_SyncResource):
    def get(self, **options: Unpack[RequestOptions]) -> Organization:
        """The calling key's organization: plan, status and limits."""
        return self._client._call(calls.get_organization(options))


class UsageResource(_SyncResource):
    def summary(self, **options: Unpack[RequestOptions]) -> UsageSummary:
        """The current billing period: meters, storage, limits and remaining allowance."""
        return self._client._call(calls.get_usage(options))

    def daily(
        self,
        start: str | dt.date,
        end: str | dt.date,
        *,
        group_by: DailyUsageGroupBy | None = None,
        **options: Unpack[RequestOptions],
    ) -> DailyUsage:
        """Metered usage per UTC day from ``start`` to ``end`` (inclusive, at most 93 days),
        optionally grouped by ``model``, ``operation`` or ``index``."""
        return self._client._call(calls.get_daily_usage(start, end, group_by=group_by, options=options))


class Health(_SyncResource):
    def live(self, **options: Unpack[RequestOptions]) -> HealthStatus:
        """``GET /healthz`` (no key needed)."""
        return self._client._call(calls.get_health(options))

    def ready(self, **options: Unpack[RequestOptions]) -> ReadinessStatus:
        """``GET /readyz``. Returns ``ok=False`` on 503 instead of raising."""
        return self._client._call(calls.get_readiness(options))


class IndexHandle:
    """Operations bound to one index: ``client.index("support-articles")`` (an id or a name)."""

    def __init__(self, client: BreadBowl, index: Any) -> None:
        self._client = client
        self.ref = calls.index_ref(index)

    def get(self, **options: Unpack[RequestOptions]) -> Index:
        return self._client.indexes.get(self.ref, **options)

    def update(self, **kwargs: Any) -> Index:
        return self._client.indexes.update(self.ref, **kwargs)

    def delete(self, **kwargs: Any) -> DeleteIndexResponse:
        return self._client.indexes.delete(self.ref, **kwargs)

    def search(self, query: str | None = None, **kwargs: Any) -> SearchResponse:
        return self._client.search(self.ref, query, **kwargs)

    def upsert(self, documents: Iterable[calls.DocumentLike], **kwargs: Any) -> Operation:
        return self._client.indexes.documents.upsert(self.ref, documents, **kwargs)

    def upsert_vectors(self, doc_ids: Sequence[str], vectors: Any, **kwargs: Any) -> Operation:
        return self._client.indexes.documents.upsert_vectors(self.ref, doc_ids, vectors, **kwargs)

    def put(self, doc_id: str, **kwargs: Any) -> Operation:
        return self._client.indexes.documents.put(self.ref, doc_id, **kwargs)

    def get_document(self, doc_id: str, **kwargs: Any) -> Document:
        return self._client.indexes.documents.get(self.ref, doc_id, **kwargs)

    def list_documents(self, **kwargs: Any) -> SyncPage[DocumentSummary]:
        return self._client.indexes.documents.list(self.ref, **kwargs)

    def update_document(self, doc_id: str, **kwargs: Any) -> Document:
        return self._client.indexes.documents.update(self.ref, doc_id, **kwargs)

    def delete_document(self, doc_id: str, **kwargs: Any) -> DeleteDocumentResponse:
        return self._client.indexes.documents.delete(self.ref, doc_id, **kwargs)

    def delete_documents(self, **kwargs: Any) -> Operation:
        return self._client.indexes.documents.delete_many(self.ref, **kwargs)

    def operations(self, **kwargs: Any) -> SyncPage[Operation]:
        return self._client.operations.list(index=self.ref, **kwargs)

    def ingest(
        self,
        documents: Iterable[Mapping[str, Any]] | str | Path,
        *,
        on_progress: Callable[[IngestProgress], None] | None = None,
        **kwargs: Any,
    ) -> IngestResult:
        return self._client.ingest(self.ref, documents, on_progress=on_progress, **kwargs)

    def __repr__(self) -> str:
        return f"IndexHandle({self.ref!r})"
