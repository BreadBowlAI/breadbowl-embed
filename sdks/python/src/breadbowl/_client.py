"""``BreadBowl`` (sync) and ``AsyncBreadBowl`` (async) clients."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterable, Callable, Iterable, Mapping, Sequence
from types import TracebackType
from typing import Any, Unpack

import anyio
import httpx

from . import _calls as calls
from ._async_resources import (
    AsyncApiKeys,
    AsyncHealth,
    AsyncIndexes,
    AsyncIndexHandle,
    AsyncModels,
    AsyncOperations,
    AsyncOrganizationResource,
    AsyncUsageResource,
)
from ._base import DEFAULT_MAX_RETRIES, DEFAULT_MAX_RETRY_WAIT, BaseClient, Call, RequestOptions
from ._generated import (
    AttentionHeads,
    EncodeInclude,
    EncodingFormat,
    Filter,
    InputType,
    SearchInclude,
    TensorDtype,
)
from ._ingest import DEFAULT_CONCURRENCY, IngestProgress, IngestResult, ingest_async, ingest_sync
from ._models import EncodeResponse, RerankResponse, SearchResponse, TokenizeResponse
from ._resources import (
    ApiKeys,
    Health,
    Indexes,
    IndexHandle,
    Models,
    Operations,
    OrganizationResource,
    UsageResource,
)

__all__ = ["BreadBowl", "AsyncBreadBowl"]

_UNSET: Any = object()


class BreadBowl(BaseClient):
    """Synchronous client for the BreadBowl Embed v2 API.

    >>> client = BreadBowl()  # BREADBOWL_API_KEY, or the key stored by `breadbowl login`
    >>> hits = client.search("support-articles", "How do I rotate a key?", top_k=5)

    ``base_url`` defaults to ``BREADBOWL_BASE_URL``, the stored login, or the hosted service.
    ``timeout`` (seconds, default 60) and ``max_retries`` (default 2) apply to every call and can
    be overridden per call (``timeout=``, ``max_retries=``, ``extra_headers=``,
    ``request_id=``). Pass ``http_client`` to control proxies, TLS or the transport.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT,
        default_headers: Mapping[str, str] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            max_retry_wait=max_retry_wait,
            default_headers=default_headers,
        )
        self._owns_http = http_client is None
        self._http = http_client if http_client is not None else httpx.Client()
        self._sleep: Callable[[float], None] = time.sleep
        self.models = Models(self)
        self.indexes = Indexes(self)
        self.operations = Operations(self)
        self.api_keys = ApiKeys(self)
        self.organization = OrganizationResource(self)
        self.usage = UsageResource(self)
        self.health = Health(self)

    # ------------------------------------------------------------------ inference
    def encode(
        self,
        input: str | Sequence[str],
        *,
        input_type: InputType,
        model: str | None = None,
        instruction: str | None = None,
        include: Sequence[EncodeInclude] | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        attention_heads: AttentionHeads | None = None,
        **options: Unpack[RequestOptions],
    ) -> EncodeResponse:
        """Encode 1 to ``limits.max_inputs_per_encode`` queries or documents. ``include``
        defaults to ``["routing", "value"]``; add ``"attention"``/``"tokens"`` for more.
        ``.to_embeddings()`` turns the result into library ``Embeddings``."""
        return self._call(
            calls.encode(
                input,
                input_type=input_type,
                model=model,
                instruction=instruction,
                include=include,
                encoding_format=encoding_format,
                dtype=dtype,
                attention_heads=attention_heads,
                options=options,
            )
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[str | Mapping[str, Any]],
        *,
        model: str | None = None,
        instruction: str | None = None,
        top_n: int | None = None,
        return_documents: bool | None = None,
        explain: bool | None = None,
        include_attention: bool | None = None,
        attention_heads: AttentionHeads | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        **options: Unpack[RequestOptions],
    ) -> RerankResponse:
        """Score 1 to ``limits.max_documents_per_rerank`` texts (or ``{"id", "text",
        "metadata"}`` documents) against a query, best first."""
        return self._call(
            calls.rerank(
                query,
                documents,
                model=model,
                instruction=instruction,
                top_n=top_n,
                return_documents=return_documents,
                explain=explain,
                include_attention=include_attention,
                attention_heads=attention_heads,
                encoding_format=encoding_format,
                dtype=dtype,
                options=options,
            )
        )

    def tokenize(
        self,
        input: str | Sequence[str],
        *,
        input_type: InputType,
        model: str | None = None,
        instruction: str | None = None,
        include_tokens: bool | None = None,
        **options: Unpack[RequestOptions],
    ) -> TokenizeResponse:
        """Token counts and truncation exactly as ``encode`` would see them (not billed)."""
        return self._call(
            calls.tokenize(
                input,
                input_type=input_type,
                model=model,
                instruction=instruction,
                include_tokens=include_tokens,
                options=options,
            )
        )

    # ------------------------------------------------------------------ search and ingestion
    def search(
        self,
        index: Any,
        query: str | None = None,
        *,
        vectors: Any = None,
        representation_id: Any = None,
        instruction: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        filter: Filter | Mapping[str, Any] | None = None,
        group_by: str | None = None,
        include: str | Sequence[SearchInclude] | None = None,
        attention_heads: AttentionHeads | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        **options: Unpack[RequestOptions],
    ) -> SearchResponse:
        """Search an index (id, name, ``Index`` or handle) with a query text, or with
        precomputed ``vectors`` (library ``Embeddings`` of one query, or anything with
        ``.routing``/``.value`` of shape ``[slots, dim]``) and the index's
        ``representation_id``. ``include`` picks ``metadata`` (default), ``text``,
        ``explanation``, ``vectors`` and ``attention``."""
        return self._call(
            calls.search(
                index,
                query,
                vectors=vectors,
                representation_id=representation_id,
                instruction=instruction,
                top_k=top_k,
                candidate_k=candidate_k,
                filter=filter,
                group_by=group_by,
                include=include,
                attention_heads=attention_heads,
                encoding_format=encoding_format,
                dtype=dtype,
                options=options,
            )
        )

    def ingest(
        self,
        index: Any,
        documents: Iterable[Mapping[str, Any]] | str | os.PathLike[str],
        *,
        batch_size: int | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
        on_progress: Callable[[IngestProgress], None] | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        representation_id: Any = None,
        force: bool | None = None,
        max_batch_bytes: int | None = None,
        vector_dtype: TensorDtype = "float16",
        poll_interval: float | None = None,
        **options: Unpack[RequestOptions],
    ) -> IngestResult:
        """Upsert any number of documents (an iterable of mappings or a JSONL file path),
        streaming, in batches within the model's limits, with up to ``concurrency`` operations
        in flight, and wait for all of them.

        Batches carry deterministic idempotency keys, so re-running after a crash never creates
        duplicate work; with ``checkpoint`` (a file path) finished batches are recorded and a
        re-run resumes after them. Returns counts and every failed document; documents the
        server would reject are reported as failures instead of failing their batch. Raises
        :class:`IngestError` (with the partial result) if a batch cannot be sent."""
        return ingest_sync(
            self,
            index,
            documents,
            batch_size=batch_size,
            max_batch_bytes=max_batch_bytes,
            concurrency=concurrency,
            on_progress=on_progress,
            checkpoint=checkpoint,
            representation_id=representation_id,
            force=force,
            vector_dtype=vector_dtype,
            poll_interval=poll_interval,
            options=options,
        )

    def index(self, index: Any) -> IndexHandle:
        """A handle bound to one index (by id or name): ``.search``, ``.upsert``, ``.ingest``..."""
        return IndexHandle(self, index)

    def with_options(
        self,
        *,
        timeout: float | httpx.Timeout | None = _UNSET,
        max_retries: int = _UNSET,
        max_retry_wait: float = _UNSET,
    ) -> BreadBowl:
        """A copy with other timeout/retry settings that shares this client's connection pool."""
        clone = BreadBowl(
            self.api_key,
            base_url=self.base_url,
            timeout=self.timeout if timeout is _UNSET else timeout,
            max_retries=self.max_retries if max_retries is _UNSET else max_retries,
            max_retry_wait=self.max_retry_wait if max_retry_wait is _UNSET else max_retry_wait,
            default_headers=self.default_headers,
            http_client=self._http,
        )
        clone._sleep = self._sleep
        clone._representations = self._representations
        clone._models = self._models
        return clone

    # ------------------------------------------------------------------ plumbing
    def _call[T](self, call: Call[T]) -> T:
        prepared = self._prepare(call)
        attempt = 0
        while True:
            request = self._http.build_request(
                prepared.method,
                prepared.url,
                params=call.query,
                content=prepared.content,
                headers=prepared.headers,
                timeout=prepared.timeout,
            )
            try:
                response = self._http.send(request)
            except httpx.TransportError as exc:
                delay = self._retry_delay(prepared, attempt, exc=exc)
                if delay is None:
                    raise self._connection_error(exc, request) from exc
            else:
                if response.is_success or response.status_code in call.accept_statuses:
                    return self._parse_success(response, call, prepared)
                error = self._make_error(response)
                delay = self._retry_delay(prepared, attempt, error=error)
                if delay is None:
                    raise error
            self._sleep(delay)
            attempt += 1

    def close(self) -> None:
        """Close the connection pool (only if this client created it)."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> BreadBowl:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"BreadBowl(base_url={self.base_url!r})"


class AsyncBreadBowl(BaseClient):
    """Asynchronous client (asyncio or trio). Same surface as :class:`BreadBowl`, awaited.

    ``list()`` methods return a paginator: ``await`` it for the first page or ``async for``
    over it for every item. Operations are :class:`AsyncOperation`\\s (``await op.wait()``).
    """

    _is_async = True

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT,
        default_headers: Mapping[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            max_retry_wait=max_retry_wait,
            default_headers=default_headers,
        )
        self._owns_http = http_client is None
        self._http = http_client if http_client is not None else httpx.AsyncClient()
        self._sleep: Callable[[float], Any] = anyio.sleep
        self.models = AsyncModels(self)
        self.indexes = AsyncIndexes(self)
        self.operations = AsyncOperations(self)
        self.api_keys = AsyncApiKeys(self)
        self.organization = AsyncOrganizationResource(self)
        self.usage = AsyncUsageResource(self)
        self.health = AsyncHealth(self)

    async def encode(
        self,
        input: str | Sequence[str],
        *,
        input_type: InputType,
        model: str | None = None,
        instruction: str | None = None,
        include: Sequence[EncodeInclude] | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        attention_heads: AttentionHeads | None = None,
        **options: Unpack[RequestOptions],
    ) -> EncodeResponse:
        return await self._call(
            calls.encode(
                input,
                input_type=input_type,
                model=model,
                instruction=instruction,
                include=include,
                encoding_format=encoding_format,
                dtype=dtype,
                attention_heads=attention_heads,
                options=options,
            )
        )

    async def rerank(
        self,
        query: str,
        documents: Sequence[str | Mapping[str, Any]],
        *,
        model: str | None = None,
        instruction: str | None = None,
        top_n: int | None = None,
        return_documents: bool | None = None,
        explain: bool | None = None,
        include_attention: bool | None = None,
        attention_heads: AttentionHeads | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        **options: Unpack[RequestOptions],
    ) -> RerankResponse:
        return await self._call(
            calls.rerank(
                query,
                documents,
                model=model,
                instruction=instruction,
                top_n=top_n,
                return_documents=return_documents,
                explain=explain,
                include_attention=include_attention,
                attention_heads=attention_heads,
                encoding_format=encoding_format,
                dtype=dtype,
                options=options,
            )
        )

    async def tokenize(
        self,
        input: str | Sequence[str],
        *,
        input_type: InputType,
        model: str | None = None,
        instruction: str | None = None,
        include_tokens: bool | None = None,
        **options: Unpack[RequestOptions],
    ) -> TokenizeResponse:
        return await self._call(
            calls.tokenize(
                input,
                input_type=input_type,
                model=model,
                instruction=instruction,
                include_tokens=include_tokens,
                options=options,
            )
        )

    async def search(
        self,
        index: Any,
        query: str | None = None,
        *,
        vectors: Any = None,
        representation_id: Any = None,
        instruction: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        filter: Filter | Mapping[str, Any] | None = None,
        group_by: str | None = None,
        include: str | Sequence[SearchInclude] | None = None,
        attention_heads: AttentionHeads | None = None,
        encoding_format: EncodingFormat | None = None,
        dtype: TensorDtype | None = None,
        **options: Unpack[RequestOptions],
    ) -> SearchResponse:
        return await self._call(
            calls.search(
                index,
                query,
                vectors=vectors,
                representation_id=representation_id,
                instruction=instruction,
                top_k=top_k,
                candidate_k=candidate_k,
                filter=filter,
                group_by=group_by,
                include=include,
                attention_heads=attention_heads,
                encoding_format=encoding_format,
                dtype=dtype,
                options=options,
            )
        )

    async def ingest(
        self,
        index: Any,
        documents: Iterable[Mapping[str, Any]] | AsyncIterable[Mapping[str, Any]] | str | os.PathLike[str],
        *,
        batch_size: int | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
        on_progress: Callable[[IngestProgress], None] | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        representation_id: Any = None,
        force: bool | None = None,
        max_batch_bytes: int | None = None,
        vector_dtype: TensorDtype = "float16",
        poll_interval: float | None = None,
        **options: Unpack[RequestOptions],
    ) -> IngestResult:
        """See :meth:`BreadBowl.ingest`; ``documents`` may also be an async iterable."""
        return await ingest_async(
            self,
            index,
            documents,
            batch_size=batch_size,
            max_batch_bytes=max_batch_bytes,
            concurrency=concurrency,
            on_progress=on_progress,
            checkpoint=checkpoint,
            representation_id=representation_id,
            force=force,
            vector_dtype=vector_dtype,
            poll_interval=poll_interval,
            options=options,
        )

    def index(self, index: Any) -> AsyncIndexHandle:
        return AsyncIndexHandle(self, index)

    def with_options(
        self,
        *,
        timeout: float | httpx.Timeout | None = _UNSET,
        max_retries: int = _UNSET,
        max_retry_wait: float = _UNSET,
    ) -> AsyncBreadBowl:
        clone = AsyncBreadBowl(
            self.api_key,
            base_url=self.base_url,
            timeout=self.timeout if timeout is _UNSET else timeout,
            max_retries=self.max_retries if max_retries is _UNSET else max_retries,
            max_retry_wait=self.max_retry_wait if max_retry_wait is _UNSET else max_retry_wait,
            default_headers=self.default_headers,
            http_client=self._http,
        )
        clone._sleep = self._sleep
        clone._representations = self._representations
        clone._models = self._models
        return clone

    async def _call[T](self, call: Call[T]) -> T:
        prepared = self._prepare(call)
        attempt = 0
        while True:
            request = self._http.build_request(
                prepared.method,
                prepared.url,
                params=call.query,
                content=prepared.content,
                headers=prepared.headers,
                timeout=prepared.timeout,
            )
            try:
                response = await self._http.send(request)
            except httpx.TransportError as exc:
                delay = self._retry_delay(prepared, attempt, exc=exc)
                if delay is None:
                    raise self._connection_error(exc, request) from exc
            else:
                if response.is_success or response.status_code in call.accept_statuses:
                    return self._parse_success(response, call, prepared)
                error = self._make_error(response)
                delay = self._retry_delay(prepared, attempt, error=error)
                if delay is None:
                    raise error
            await self._sleep(delay)
            attempt += 1

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> AsyncBreadBowl:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        return f"AsyncBreadBowl(base_url={self.base_url!r})"
