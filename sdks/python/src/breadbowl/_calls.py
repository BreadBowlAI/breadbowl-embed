"""One builder per contract operation. A builder validates arguments and returns a ``Call``;
the sync and async clients only differ in how they execute it."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from ._base import PUT_DOCUMENT_DEFAULT_WAIT, WAIT_MARGIN, Call, RequestOptions, prefer_wait
from ._bridge import convert_chunk, query_vectors, representation_id_of
from ._generated import (
    ApiKeyScope,
    ApiKeyStatus,
    AttentionHeads,
    ChunkingConfig,
    DailyUsageGroupBy,
    EncodeInclude,
    EncodingFormat,
    Filter,
    InputType,
    OperationItemStatus,
    OperationStatus,
    SearchInclude,
    TensorDtype,
    TextRetention,
)
from ._models import (
    ApiKey,
    BaseModel,
    BaseOperation,
    CreatedApiKey,
    DailyUsage,
    DeleteDocumentResponse,
    DeleteIndexResponse,
    Document,
    EncodeResponse,
    HealthStatus,
    Index,
    Model,
    Organization,
    ReadinessStatus,
    RerankResponse,
    ResponseMeta,
    SearchResponse,
    TokenizeResponse,
    UsageSummary,
)
from ._utils import compact, query_value, require_str

DocumentLike = Mapping[str, Any]
"""A document to upsert: ``{"doc_id", "text"?, "metadata"?, "chunks"?}``. ``chunks`` may hold
numpy arrays or torch tensors for ``routing``/``value``; they are encoded as contract tensors."""


def parser[M: BaseModel](cls: type[M]) -> Callable[[Any, ResponseMeta], M]:
    return lambda data, meta: cls.from_dict(data)._with_meta(meta)


def index_ref(index: Any) -> str:
    """An index id or name from a string, an ``Index`` or an index handle."""
    if isinstance(index, str):
        return require_str("index", index)
    for attr in ("ref", "id"):
        value = getattr(index, attr, None)
        if isinstance(value, str) and value:
            return value
    raise TypeError(
        f"index must be an index id or name, an Index or an index handle; got {type(index).__name__}"
    )


def _csv(values: str | Sequence[str] | None, name: str) -> str | None:
    if values is None:
        return None
    if isinstance(values, str):
        return values
    items = [require_str(name, v) for v in values]
    return ",".join(items) if items else None


def _list_of(values: str | Sequence[str] | None) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        return [v.strip() for v in values.split(",") if v.strip()]
    return list(values)


def _texts(input: str | Sequence[str]) -> str | list[str]:
    if isinstance(input, str):
        return input
    texts = list(input)
    if not texts:
        raise ValueError("input must hold at least one text")
    return texts


def _timestamp(value: str | dt.datetime | None, name: str) -> str | None:
    if value is None or isinstance(value, str):
        return value
    if value.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware (for example datetime.now(timezone.utc))")
    return value.isoformat()


def _day(value: str | dt.date, name: str) -> str:
    if isinstance(value, dt.datetime):
        value = value.date()
    if isinstance(value, dt.date):
        return value.isoformat()
    return require_str(name, value)


def list_query(limit: int | None, **filters: Any) -> dict[str, Any]:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    return {k: query_value(v) for k, v in compact({**filters, "limit": limit}).items()}


# ---------------------------------------------------------------------------- health & models


def get_health(options: RequestOptions) -> Call[HealthStatus]:
    return Call("getHealth", parser(HealthStatus), options=options)


def get_readiness(options: RequestOptions) -> Call[ReadinessStatus]:
    return Call("getReadiness", parser(ReadinessStatus), accept_statuses=(503,), options=options)


def get_model(model: str, options: RequestOptions) -> Call[Model]:
    return Call(
        "getModel", parser(Model), path_params={"model": require_str("model", model)}, options=options
    )


# ---------------------------------------------------------------------------- inference


def encode(
    input: str | Sequence[str],
    *,
    input_type: InputType,
    model: str | None,
    instruction: str | None,
    include: Sequence[EncodeInclude] | None,
    encoding_format: EncodingFormat | None,
    dtype: TensorDtype | None,
    attention_heads: AttentionHeads | None,
    options: RequestOptions,
) -> Call[EncodeResponse]:
    body = compact(
        {
            "model": model,
            "input": _texts(input),
            "input_type": input_type,
            "instruction": instruction,
            "include": _list_of(include),
            "encoding_format": encoding_format,
            "dtype": dtype,
            "attention_heads": attention_heads,
        }
    )
    return Call("encode", parser(EncodeResponse), body=body, options=options)


def _rerank_document(doc: Any, position: int) -> Any:
    if isinstance(doc, str):
        return doc
    if isinstance(doc, Mapping):
        return compact(dict(doc))
    raise TypeError(
        f"documents[{position}] must be a string or a mapping with text, got {type(doc).__name__}"
    )


def rerank(
    query: str,
    documents: Sequence[str | Mapping[str, Any]],
    *,
    model: str | None,
    instruction: str | None,
    top_n: int | None,
    return_documents: bool | None,
    explain: bool | None,
    include_attention: bool | None,
    attention_heads: AttentionHeads | None,
    encoding_format: EncodingFormat | None,
    dtype: TensorDtype | None,
    options: RequestOptions,
) -> Call[RerankResponse]:
    if isinstance(documents, (str, Mapping)):
        raise TypeError("documents must be a sequence of texts or documents")
    body = compact(
        {
            "model": model,
            "query": require_str("query", query),
            "instruction": instruction,
            "documents": [_rerank_document(d, i) for i, d in enumerate(documents)],
            "top_n": top_n,
            "return_documents": return_documents,
            "explain": explain,
            "include_attention": include_attention,
            "attention_heads": attention_heads,
            "encoding_format": encoding_format,
            "dtype": dtype,
        }
    )
    return Call("rerank", parser(RerankResponse), body=body, options=options)


def tokenize(
    input: str | Sequence[str],
    *,
    input_type: InputType,
    model: str | None,
    instruction: str | None,
    include_tokens: bool | None,
    options: RequestOptions,
) -> Call[TokenizeResponse]:
    body = compact(
        {
            "model": model,
            "input": _texts(input),
            "input_type": input_type,
            "instruction": instruction,
            "include_tokens": include_tokens,
        }
    )
    return Call("tokenize", parser(TokenizeResponse), body=body, options=options)


# ---------------------------------------------------------------------------- indexes


def create_index(
    name: str,
    *,
    description: str | None,
    labels: Mapping[str, str] | None,
    model: str | None,
    search_profile: str | None,
    chunking: ChunkingConfig | Mapping[str, Any] | None,
    metadata_schema: Mapping[str, str] | None,
    text_retention: TextRetention | None,
    idempotency_key: str | None,
    options: RequestOptions,
) -> Call[Index]:
    body = compact(
        {
            "name": require_str("name", name),
            "description": description,
            "labels": dict(labels) if labels is not None else None,
            "model": model,
            "search_profile": search_profile,
            "chunking": compact(dict(chunking)) if chunking is not None else None,
            "metadata_schema": dict(metadata_schema) if metadata_schema is not None else None,
            "text_retention": text_retention,
        }
    )
    return Call("createIndex", parser(Index), body=body, idempotency_key=idempotency_key, options=options)


def get_index(index: Any, options: RequestOptions) -> Call[Index]:
    return Call("getIndex", parser(Index), path_params={"index": index_ref(index)}, options=options)


def update_index(
    index: Any,
    *,
    name: str | None,
    description: str | None,
    labels: Mapping[str, str] | None,
    idempotency_key: str | None,
    options: RequestOptions,
) -> Call[Index]:
    body = compact(
        {"name": name, "description": description, "labels": dict(labels) if labels is not None else None}
    )
    if not body:
        raise ValueError("pass at least one of name, description or labels")
    return Call(
        "updateIndex",
        parser(Index),
        path_params={"index": index_ref(index)},
        body=body,
        idempotency_key=idempotency_key,
        options=options,
    )


def delete_index(
    index: Any, *, idempotency_key: str | None, options: RequestOptions
) -> Call[DeleteIndexResponse]:
    return Call(
        "deleteIndex",
        parser(DeleteIndexResponse),
        path_params={"index": index_ref(index)},
        idempotency_key=idempotency_key,
        options=options,
    )


# ---------------------------------------------------------------------------- documents


def _resolve_rid(representation_id: Any) -> str | None:
    return None if representation_id is None else representation_id_of(representation_id)


def document_body(doc: Any, position: int, *, vector_dtype: str) -> dict[str, Any]:
    if not isinstance(doc, Mapping):
        raise TypeError(f"documents[{position}] must be a mapping with doc_id, got {type(doc).__name__}")
    out = compact(dict(doc))
    chunks = out.get("chunks")
    if chunks is not None:
        if isinstance(chunks, (str, Mapping)) or not isinstance(chunks, Iterable):
            raise TypeError(f"documents[{position}].chunks must be a list of chunks")
        out["chunks"] = [
            convert_chunk(c, dtype=vector_dtype, where=f"documents[{position}].chunks[{j}]")
            for j, c in enumerate(chunks)
        ]
    return out


def upsert_body(
    documents: Iterable[DocumentLike],
    *,
    representation_id: Any,
    force: bool | None,
    vector_dtype: str = "float16",
) -> dict[str, Any]:
    if isinstance(documents, (str, bytes, Mapping)):
        raise TypeError("documents must be a sequence of documents")
    docs = [document_body(d, i, vector_dtype=vector_dtype) for i, d in enumerate(documents)]
    if not docs:
        raise ValueError("documents must hold at least one document")
    rid = _resolve_rid(representation_id)
    if rid is None and any("chunks" in d for d in docs):
        raise ValueError("documents with precomputed chunks need representation_id (the index's)")
    return compact({"documents": docs, "representation_id": rid, "force": force})


def upsert_documents[OpT: BaseOperation](
    op_cls: type[OpT],
    index: Any,
    body: dict[str, Any],
    *,
    wait: float | None,
    idempotency_key: str | None,
    options: RequestOptions,
) -> Call[OpT]:
    return Call(
        "upsertDocuments",
        parser(op_cls),
        path_params={"index": index_ref(index)},
        body=body,
        idempotency_key=idempotency_key,
        prefer_wait=prefer_wait(wait),
        options=options,
    )


def put_document[OpT: BaseOperation](
    op_cls: type[OpT],
    index: Any,
    doc_id: str,
    *,
    text: str | None,
    metadata: Mapping[str, Any] | None,
    chunks: Sequence[Mapping[str, Any]] | None,
    representation_id: Any,
    force: bool | None,
    wait: float | None,
    idempotency_key: str | None,
    vector_dtype: str = "float16",
    options: RequestOptions,
) -> Call[OpT]:
    if text is None and chunks is None:
        raise ValueError("pass text, chunks or both")
    converted = None
    if chunks is not None:
        converted = [convert_chunk(c, dtype=vector_dtype, where=f"chunks[{j}]") for j, c in enumerate(chunks)]
    rid = _resolve_rid(representation_id)
    if converted is not None and rid is None:
        raise ValueError("precomputed chunks need representation_id (the index's)")
    body = compact(
        {
            "text": text,
            "metadata": dict(metadata) if metadata is not None else None,
            "chunks": converted,
            "representation_id": rid,
            "force": force,
        }
    )
    return Call(
        "putDocument",
        parser(op_cls),
        path_params={"index": index_ref(index), "doc_id": require_str("doc_id", doc_id)},
        body=body,
        idempotency_key=idempotency_key,
        prefer_wait=prefer_wait(wait),
        # Without Prefer the server waits up to 30 s before answering.
        min_read_timeout=PUT_DOCUMENT_DEFAULT_WAIT + WAIT_MARGIN if wait is None else None,
        options=options,
    )


def get_document(
    index: Any,
    doc_id: str,
    *,
    include: str | Sequence[str] | None,
    encoding_format: EncodingFormat | None,
    dtype: TensorDtype | None,
    options: RequestOptions,
) -> Call[Document]:
    query = compact({"include": _csv(include, "include"), "encoding_format": encoding_format, "dtype": dtype})
    return Call(
        "getDocument",
        parser(Document),
        path_params={"index": index_ref(index), "doc_id": require_str("doc_id", doc_id)},
        query=query or None,
        options=options,
    )


def update_document(
    index: Any,
    doc_id: str,
    *,
    metadata: Mapping[str, Any] | None,
    remove: Sequence[str] | None,
    mode: str | None,
    idempotency_key: str | None,
    options: RequestOptions,
) -> Call[Document]:
    if mode not in (None, "merge", "replace"):
        raise ValueError(f"mode must be 'merge' or 'replace', got {mode!r}")
    if remove is not None and mode == "replace":
        raise ValueError("remove only applies to mode='merge'")
    body = compact(
        {
            "metadata": dict(metadata) if metadata is not None else None,
            "remove": list(remove) if remove is not None else None,
            "mode": mode,
        }
    )
    if not body.keys() - {"mode"}:
        raise ValueError("pass metadata, remove or both")
    return Call(
        "updateDocument",
        parser(Document),
        path_params={"index": index_ref(index), "doc_id": require_str("doc_id", doc_id)},
        body=body,
        idempotency_key=idempotency_key,
        options=options,
    )


def delete_document(
    index: Any, doc_id: str, *, idempotency_key: str | None, options: RequestOptions
) -> Call[DeleteDocumentResponse]:
    return Call(
        "deleteDocument",
        parser(DeleteDocumentResponse),
        path_params={"index": index_ref(index), "doc_id": require_str("doc_id", doc_id)},
        idempotency_key=idempotency_key,
        options=options,
    )


def delete_documents[OpT: BaseOperation](
    op_cls: type[OpT],
    index: Any,
    *,
    doc_ids: Sequence[str] | None,
    filter: Filter | Mapping[str, Any] | None,
    wait: float | None,
    idempotency_key: str | None,
    options: RequestOptions,
) -> Call[OpT]:
    if (doc_ids is None) == (filter is None):
        raise ValueError("pass exactly one of doc_ids or filter")
    if doc_ids is not None:
        if isinstance(doc_ids, str):
            raise TypeError("doc_ids must be a sequence of ids, not one string")
        ids = [require_str("doc_id", d) for d in doc_ids]
        if not ids:
            raise ValueError("doc_ids must not be empty")
        body: dict[str, Any] = {"doc_ids": ids}
    else:
        body = {"filter": dict(filter)}  # type: ignore[arg-type]
    return Call(
        "deleteDocuments",
        parser(op_cls),
        path_params={"index": index_ref(index)},
        body=body,
        idempotency_key=idempotency_key,
        prefer_wait=prefer_wait(wait),
        options=options,
    )


# ---------------------------------------------------------------------------- search


def search(
    index: Any,
    query: str | None,
    *,
    vectors: Any,
    representation_id: Any,
    instruction: str | None,
    top_k: int | None,
    candidate_k: int | None,
    filter: Filter | Mapping[str, Any] | None,
    group_by: str | None,
    include: str | Sequence[SearchInclude] | None,
    attention_heads: AttentionHeads | None,
    encoding_format: EncodingFormat | None,
    dtype: TensorDtype | None,
    vector_dtype: str = "float16",
    options: RequestOptions,
) -> Call[SearchResponse]:
    if (query is None) == (vectors is None):
        raise ValueError("pass a query text or vectors=..., not both")
    q: Any
    if vectors is not None:
        if representation_id is None:
            raise ValueError("query vectors need representation_id (the index's)")
        q = query_vectors(vectors, representation_id, dtype=vector_dtype)
    else:
        if not isinstance(query, str):
            raise TypeError("query must be a string; pass precomputed vectors as vectors=...")
        if representation_id is not None:
            raise ValueError("representation_id only applies to vector queries")
        q = require_str("query", query)
    body = compact(
        {
            "query": q,
            "instruction": instruction,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "filter": dict(filter) if filter is not None else None,
            "group_by": group_by,
            "include": _list_of(include),
            "attention_heads": attention_heads,
            "encoding_format": encoding_format,
            "dtype": dtype,
        }
    )
    return Call(
        "searchIndex",
        parser(SearchResponse),
        path_params={"index": index_ref(index)},
        body=body,
        options=options,
    )


# ---------------------------------------------------------------------------- operations


def operation_id(operation: Any) -> str:
    if isinstance(operation, str):
        return require_str("operation_id", operation)
    value = getattr(operation, "id", None)
    if isinstance(value, str) and value:
        return value
    raise TypeError(f"expected an operation id or an Operation, got {type(operation).__name__}")


def get_operation[OpT: BaseOperation](
    op_cls: type[OpT], operation: Any, *, wait: float | None, options: RequestOptions
) -> Call[OpT]:
    return Call(
        "getOperation",
        parser(op_cls),
        path_params={"operation_id": operation_id(operation)},
        prefer_wait=prefer_wait(wait),
        options=options,
    )


def cancel_operation[OpT: BaseOperation](
    op_cls: type[OpT], operation: Any, *, idempotency_key: str | None, options: RequestOptions
) -> Call[OpT]:
    return Call(
        "cancelOperation",
        parser(op_cls),
        path_params={"operation_id": operation_id(operation)},
        idempotency_key=idempotency_key,
        options=options,
    )


def list_operations_query(index: Any, status: OperationStatus | None, limit: int | None) -> dict[str, Any]:
    return list_query(limit, index=index_ref(index) if index is not None else None, status=status)


def list_items_query(status: OperationItemStatus | None, limit: int | None) -> dict[str, Any]:
    return list_query(limit, status=status)


# ---------------------------------------------------------------------------- account


def get_organization(options: RequestOptions) -> Call[Organization]:
    return Call("getOrganization", parser(Organization), options=options)


def get_usage(options: RequestOptions) -> Call[UsageSummary]:
    return Call("getUsage", parser(UsageSummary), options=options)


def get_daily_usage(
    start: str | dt.date, end: str | dt.date, *, group_by: DailyUsageGroupBy | None, options: RequestOptions
) -> Call[DailyUsage]:
    query = compact({"start": _day(start, "start"), "end": _day(end, "end"), "group_by": group_by})
    return Call("getDailyUsage", parser(DailyUsage), query=query, options=options)


def list_api_keys_query(status: ApiKeyStatus | None, limit: int | None) -> dict[str, Any]:
    return list_query(limit, status=status)


def _rate_limits(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return dict(value) if value is not None else None


def create_api_key(
    name: str,
    *,
    scopes: Sequence[ApiKeyScope] | None,
    expires_at: str | dt.datetime | None,
    rate_limits: Mapping[str, Any] | None,
    idempotency_key: str | None,
    options: RequestOptions,
) -> Call[CreatedApiKey]:
    body = compact(
        {
            "name": require_str("name", name),
            "scopes": list(scopes) if scopes is not None else None,
            "expires_at": _timestamp(expires_at, "expires_at"),
            "rate_limits": _rate_limits(rate_limits),
        }
    )
    return Call(
        "createApiKey", parser(CreatedApiKey), body=body, idempotency_key=idempotency_key, options=options
    )


def get_api_key(key_id: str, options: RequestOptions) -> Call[ApiKey]:
    return Call(
        "getApiKey", parser(ApiKey), path_params={"key_id": require_str("key_id", key_id)}, options=options
    )


def update_api_key(
    key_id: str,
    *,
    name: str | None,
    scopes: Sequence[ApiKeyScope] | None,
    rate_limits: Mapping[str, Any] | None,
    idempotency_key: str | None,
    options: RequestOptions,
) -> Call[ApiKey]:
    body = compact(
        {
            "name": name,
            "scopes": list(scopes) if scopes is not None else None,
            "rate_limits": _rate_limits(rate_limits),
        }
    )
    if not body:
        raise ValueError("pass at least one of name, scopes or rate_limits")
    return Call(
        "updateApiKey",
        parser(ApiKey),
        path_params={"key_id": require_str("key_id", key_id)},
        body=body,
        idempotency_key=idempotency_key,
        options=options,
    )


def revoke_api_key(key_id: str, *, idempotency_key: str | None, options: RequestOptions) -> Call[ApiKey]:
    return Call(
        "revokeApiKey",
        parser(ApiKey),
        path_params={"key_id": require_str("key_id", key_id)},
        idempotency_key=idempotency_key,
        options=options,
    )


def rotate_api_key(
    key_id: str, *, grace_period_seconds: int | None, idempotency_key: str | None, options: RequestOptions
) -> Call[CreatedApiKey]:
    return Call(
        "rotateApiKey",
        parser(CreatedApiKey),
        path_params={"key_id": require_str("key_id", key_id)},
        body=compact({"grace_period_seconds": grace_period_seconds}),
        idempotency_key=idempotency_key,
        options=options,
    )
