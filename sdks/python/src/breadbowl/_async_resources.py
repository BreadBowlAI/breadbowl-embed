"""Resource namespaces of the asynchronous client (same surface as ``_resources``, awaited;
``list()`` methods return an :class:`AsyncPaginator`)."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable, Mapping, Sequence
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
    AsyncOperation,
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
    OperationItem,
    Organization,
    ReadinessStatus,
    ResponseMeta,
    SearchResponse,
    UsageSummary,
)
from ._pagination import AsyncPage, AsyncPaginator, parse_page_data
from ._resources import long_poll_seconds, poll_delay

if TYPE_CHECKING:  # pragma: no cover
    from ._client import AsyncBreadBowl
    from ._ingest import IngestProgress, IngestResult

__all__ = [
    "AsyncModels",
    "AsyncIndexes",
    "AsyncDocuments",
    "AsyncOperations",
    "AsyncApiKeys",
    "AsyncOrganizationResource",
    "AsyncUsageResource",
    "AsyncHealth",
    "AsyncIndexHandle",
]


class _AsyncResource:
    def __init__(self, client: AsyncBreadBowl) -> None:
        self._client = client

    def _list[T: BaseModel](
        self,
        operation_id: str,
        item_cls: type[T],
        query: dict[str, Any],
        options: RequestOptions,
        path_params: dict[str, str] | None = None,
    ) -> AsyncPaginator[T]:
        def fetch(cursor: str | None) -> Awaitable[AsyncPage[T]]:
            q = {**query, **({"cursor": cursor} if cursor else {})}

            def parse(data: Any, meta: ResponseMeta) -> AsyncPage[T]:
                items, has_more, next_cursor = parse_page_data(item_cls.from_dict, data)
                return AsyncPage(items, has_more, next_cursor, meta, cursor, fetch)

            return self._client._call(
                Call(operation_id, parse, path_params=dict(path_params or {}), query=q, options=options)
            )

        return AsyncPaginator(lambda: fetch(None))


class AsyncModels(_AsyncResource):
    def list(self, *, limit: int | None = None, **options: Unpack[RequestOptions]) -> AsyncPaginator[Model]:
        return self._list("listModels", Model, calls.list_query(limit), options)

    async def get(self, model: str, **options: Unpack[RequestOptions]) -> Model:
        return await self._client._call(calls.get_model(model, options))


class AsyncDocuments(_AsyncResource):
    async def upsert(
        self,
        index: Any,
        documents: Iterable[calls.DocumentLike],
        *,
        representation_id: Any = None,
        force: bool | None = None,
        wait: float | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> AsyncOperation:
        body = calls.upsert_body(documents, representation_id=representation_id, force=force)
        return await self._client._call(
            calls.upsert_documents(
                AsyncOperation, index, body, wait=wait, idempotency_key=idempotency_key, options=options
            )
        )

    async def upsert_vectors(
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
    ) -> AsyncOperation:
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
        return await self._client._call(
            calls.upsert_documents(
                AsyncOperation, index, body, wait=wait, idempotency_key=idempotency_key, options=options
            )
        )

    async def put(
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
    ) -> AsyncOperation:
        return await self._client._call(
            calls.put_document(
                AsyncOperation,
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

    async def get(
        self,
        index: Any,
        doc_id: str,
        *,
        include: str | Sequence[str] | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        **options: Unpack[RequestOptions],
    ) -> Document:
        return await self._client._call(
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
    ) -> AsyncPaginator[DocumentSummary]:
        return self._list(
            "listDocuments",
            DocumentSummary,
            calls.list_query(limit, doc_id_prefix=doc_id_prefix),
            options,
            {"index": calls.index_ref(index)},
        )

    async def update(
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
        return await self._client._call(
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

    async def delete(
        self,
        index: Any,
        doc_id: str,
        *,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> DeleteDocumentResponse:
        return await self._client._call(
            calls.delete_document(index, doc_id, idempotency_key=idempotency_key, options=options)
        )

    async def delete_many(
        self,
        index: Any,
        *,
        doc_ids: Sequence[str] | None = None,
        filter: Filter | Mapping[str, Any] | None = None,
        wait: float | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> AsyncOperation:
        return await self._client._call(
            calls.delete_documents(
                AsyncOperation,
                index,
                doc_ids=doc_ids,
                filter=filter,
                wait=wait,
                idempotency_key=idempotency_key,
                options=options,
            )
        )


class AsyncIndexes(_AsyncResource):
    def __init__(self, client: AsyncBreadBowl) -> None:
        super().__init__(client)
        self.documents = AsyncDocuments(client)

    async def create(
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
        return await self._client._call(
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
    ) -> AsyncPaginator[Index]:
        return self._list("listIndexes", Index, calls.list_query(limit, name=name), options)

    async def get(self, index: Any, **options: Unpack[RequestOptions]) -> Index:
        return await self._client._call(calls.get_index(index, options))

    async def update(
        self,
        index: Any,
        *,
        name: str | None = None,
        description: str | None = None,
        labels: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> Index:
        return await self._client._call(
            calls.update_index(
                index,
                name=name,
                description=description,
                labels=labels,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    async def delete(
        self, index: Any, *, idempotency_key: str | None = None, **options: Unpack[RequestOptions]
    ) -> DeleteIndexResponse:
        return await self._client._call(
            calls.delete_index(index, idempotency_key=idempotency_key, options=options)
        )


class AsyncOperations(_AsyncResource):
    def list(
        self,
        *,
        index: Any = None,
        status: OperationStatus | None = None,
        limit: int | None = None,
        **options: Unpack[RequestOptions],
    ) -> AsyncPaginator[AsyncOperation]:
        return self._list(
            "listOperations", AsyncOperation, calls.list_operations_query(index, status, limit), options
        )

    async def get(
        self, operation: Any, *, wait: float | None = None, **options: Unpack[RequestOptions]
    ) -> AsyncOperation:
        return await self._client._call(
            calls.get_operation(AsyncOperation, operation, wait=wait, options=options)
        )

    def list_items(
        self,
        operation: Any,
        *,
        status: OperationItemStatus | None = None,
        limit: int | None = None,
        **options: Unpack[RequestOptions],
    ) -> AsyncPaginator[OperationItem]:
        return self._list(
            "listOperationItems",
            OperationItem,
            calls.list_items_query(status, limit),
            options,
            {"operation_id": calls.operation_id(operation)},
        )

    async def cancel(
        self, operation: Any, *, idempotency_key: str | None = None, **options: Unpack[RequestOptions]
    ) -> AsyncOperation:
        return await self._client._call(
            calls.cancel_operation(
                AsyncOperation, operation, idempotency_key=idempotency_key, options=options
            )
        )

    async def wait(
        self,
        operation: Any,
        *,
        timeout: float | None = None,
        poll_interval: float | None = None,
        request_options: RequestOptions | None = None,
    ) -> AsyncOperation:
        """See :meth:`Operations.wait`."""
        return await self._wait(
            operation, timeout=timeout, poll_interval=poll_interval, options=request_options or {}
        )

    async def _wait(
        self,
        operation: Any,
        *,
        timeout: float | None,
        poll_interval: float | None,
        options: RequestOptions,
        max_long_poll: int = MAX_PREFER_WAIT,
        stop: Callable[[], bool] | None = None,
    ) -> AsyncOperation:
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be >= 0")
        if poll_interval is not None and poll_interval <= 0:
            raise ValueError("poll_interval must be > 0")
        op = operation if isinstance(operation, AsyncOperation) else await self.get(operation, **options)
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
                op = await self.get(op.id, wait=long_poll_seconds(remaining, max_long_poll), **options)
                held = bool(op.meta and op.meta.preference_applied) or time.monotonic() - started >= 1.0
                if op.done or held:
                    continue
                retry_after = op.meta.retry_after if op.meta else None
            delay = poll_delay(attempt, poll_interval, retry_after)
            if remaining is not None:
                delay = min(delay, max(0.0, remaining))
            await self._client._sleep(delay)
            attempt += 1
            if not long_poll:
                op = await self.get(op.id, **options)
        return op


class AsyncApiKeys(_AsyncResource):
    def list(
        self,
        *,
        status: ApiKeyStatus | None = None,
        limit: int | None = None,
        **options: Unpack[RequestOptions],
    ) -> AsyncPaginator[ApiKey]:
        return self._list("listApiKeys", ApiKey, calls.list_api_keys_query(status, limit), options)

    async def create(
        self,
        name: str,
        *,
        scopes: Sequence[ApiKeyScope] | None = None,
        expires_at: str | dt.datetime | None = None,
        rate_limits: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> CreatedApiKey:
        return await self._client._call(
            calls.create_api_key(
                name,
                scopes=scopes,
                expires_at=expires_at,
                rate_limits=rate_limits,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    async def get(self, key_id: str, **options: Unpack[RequestOptions]) -> ApiKey:
        return await self._client._call(calls.get_api_key(key_id, options))

    async def update(
        self,
        key_id: str,
        *,
        name: str | None = None,
        scopes: Sequence[ApiKeyScope] | None = None,
        rate_limits: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> ApiKey:
        return await self._client._call(
            calls.update_api_key(
                key_id,
                name=name,
                scopes=scopes,
                rate_limits=rate_limits,
                idempotency_key=idempotency_key,
                options=options,
            )
        )

    async def revoke(
        self, key_id: str, *, idempotency_key: str | None = None, **options: Unpack[RequestOptions]
    ) -> ApiKey:
        return await self._client._call(
            calls.revoke_api_key(key_id, idempotency_key=idempotency_key, options=options)
        )

    async def rotate(
        self,
        key_id: str,
        *,
        grace_period_seconds: int | None = None,
        idempotency_key: str | None = None,
        **options: Unpack[RequestOptions],
    ) -> CreatedApiKey:
        return await self._client._call(
            calls.rotate_api_key(
                key_id,
                grace_period_seconds=grace_period_seconds,
                idempotency_key=idempotency_key,
                options=options,
            )
        )


class AsyncOrganizationResource(_AsyncResource):
    async def get(self, **options: Unpack[RequestOptions]) -> Organization:
        return await self._client._call(calls.get_organization(options))


class AsyncUsageResource(_AsyncResource):
    async def summary(self, **options: Unpack[RequestOptions]) -> UsageSummary:
        return await self._client._call(calls.get_usage(options))

    async def daily(
        self,
        start: str | dt.date,
        end: str | dt.date,
        *,
        group_by: DailyUsageGroupBy | None = None,
        **options: Unpack[RequestOptions],
    ) -> DailyUsage:
        return await self._client._call(calls.get_daily_usage(start, end, group_by=group_by, options=options))


class AsyncHealth(_AsyncResource):
    async def live(self, **options: Unpack[RequestOptions]) -> HealthStatus:
        return await self._client._call(calls.get_health(options))

    async def ready(self, **options: Unpack[RequestOptions]) -> ReadinessStatus:
        return await self._client._call(calls.get_readiness(options))


class AsyncIndexHandle:
    """Operations bound to one index: ``aclient.index("support-articles")``."""

    def __init__(self, client: AsyncBreadBowl, index: Any) -> None:
        self._client = client
        self.ref = calls.index_ref(index)

    async def get(self, **options: Unpack[RequestOptions]) -> Index:
        return await self._client.indexes.get(self.ref, **options)

    async def update(self, **kwargs: Any) -> Index:
        return await self._client.indexes.update(self.ref, **kwargs)

    async def delete(self, **kwargs: Any) -> DeleteIndexResponse:
        return await self._client.indexes.delete(self.ref, **kwargs)

    async def search(self, query: str | None = None, **kwargs: Any) -> SearchResponse:
        return await self._client.search(self.ref, query, **kwargs)

    async def upsert(self, documents: Iterable[calls.DocumentLike], **kwargs: Any) -> AsyncOperation:
        return await self._client.indexes.documents.upsert(self.ref, documents, **kwargs)

    async def upsert_vectors(self, doc_ids: Sequence[str], vectors: Any, **kwargs: Any) -> AsyncOperation:
        return await self._client.indexes.documents.upsert_vectors(self.ref, doc_ids, vectors, **kwargs)

    async def put(self, doc_id: str, **kwargs: Any) -> AsyncOperation:
        return await self._client.indexes.documents.put(self.ref, doc_id, **kwargs)

    async def get_document(self, doc_id: str, **kwargs: Any) -> Document:
        return await self._client.indexes.documents.get(self.ref, doc_id, **kwargs)

    def list_documents(self, **kwargs: Any) -> AsyncPaginator[DocumentSummary]:
        return self._client.indexes.documents.list(self.ref, **kwargs)

    async def update_document(self, doc_id: str, **kwargs: Any) -> Document:
        return await self._client.indexes.documents.update(self.ref, doc_id, **kwargs)

    async def delete_document(self, doc_id: str, **kwargs: Any) -> DeleteDocumentResponse:
        return await self._client.indexes.documents.delete(self.ref, doc_id, **kwargs)

    async def delete_documents(self, **kwargs: Any) -> AsyncOperation:
        return await self._client.indexes.documents.delete_many(self.ref, **kwargs)

    def operations(self, **kwargs: Any) -> AsyncPaginator[AsyncOperation]:
        return self._client.operations.list(index=self.ref, **kwargs)

    async def ingest(
        self,
        documents: Iterable[Mapping[str, Any]] | AsyncIterable[Mapping[str, Any]] | str | Path,
        *,
        on_progress: Callable[[IngestProgress], None] | None = None,
        **kwargs: Any,
    ) -> IngestResult:
        return await self._client.ingest(self.ref, documents, on_progress=on_progress, **kwargs)

    def __repr__(self) -> str:
        return f"AsyncIndexHandle({self.ref!r})"
