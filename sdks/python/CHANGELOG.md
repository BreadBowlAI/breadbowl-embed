# Changelog

## Unreleased

### Fixed

- `upsert_vectors()` (sync and async) now refuses vectors whose model differs from the index
  representation's, as `search(vectors=...)` already did, before sending anything. Library
  vectors computed in another dtype were stored without an error: the server cannot tell, because
  the request names the index's representation.
- The library bridge example in the README loads the model in the index's compute dtype
  (`dtype=index.representation.compute_dtype`). With the default dtype it wrote float32-computed
  vectors to a bfloat16 index and then failed at the search.

## 0.2.0

**Breaking: targets the hosted API of release 1.3** (`sdks/openapi/bb-embed.v1.yaml`,
`info.version` 1.3.0, paths under `/v1`). It replaces the pre-release API that 0.1.x was built
for: the paths still start with `/v1`, but most calls changed shape, so code written for 0.1 needs
updating, and 0.2.0 does not work against the legacy deployment.

### Removed or replaced (from 0.1)

- `score()` is replaced by `rerank()` (`RerankResponse`, `results[].index`, `top_n`).
- `indexes.search(index, ...)` is now `client.search(index, ...)` (also `client.index(ref).search`).
- `documents.upsert()` queues an operation and returns an `Operation` instead of per-document
  results; `upsert_batched()`, `BatchUpsertError` and `upsert_timeout` are replaced by
  `ingest()`.
- `encode(return_=...)` is now `encode(include=...)`; `usage.get()` is now `usage.summary()`.
- Error classes follow the new error codes: `TenantSuspendedError` → `OrganizationSuspendedError`;
  `IndexNotReadyError`, `ModelRevisionUnavailableError`, `RepresentationUnavailableError`,
  `DocumentLimitExceededError`, `ChunkLimitExceededError` and `IndexChunkLimitExceededError` are
  gone (the contract has no such codes).
- `Tensor.from_list()` encodes float16 by default (the contract's default dtype).

### Added

- Every operation, sync (`BreadBowl`) and async (`AsyncBreadBowl`): `models`, `encode`,
  `rerank`, `tokenize`, `indexes` (create, list, get, update, delete; by id or name),
  `indexes.documents` (upsert, upsert_vectors, put, get with `include`, list with
  `doc_id_prefix`, metadata update with merge/replace/remove, delete, delete many by ids or
  filter), `search`, `operations` (list, get, list_items, cancel, wait), `api_keys` (list,
  create, get, update, revoke, rotate), `organization.get`, `usage.summary` and `usage.daily`,
  `health.live` and `health.ready`.
- Operations: `wait=N` on every call that creates one (`Prefer: wait=N`, at most 60 s; `200` when
  it finished, `202` otherwise), `Operation.wait(timeout, poll_interval)` with long polling and
  `Retry-After`, `failed_items()`, `raise_for_failures()`, `cancel()`, `refresh()`,
  `OperationFailedError` and `OperationTimeoutError`.
- `ingest(index, documents, batch_size, concurrency, on_progress, checkpoint)`: streaming bulk
  upserts from an iterable or a JSONL file; batches within the model's document and byte limits;
  concurrent operations; deterministic idempotency keys; resumable checkpoints; local validation;
  failed documents reported with their position and code (`IngestResult`, `IngestFailure`,
  `IngestProgress`, `IngestError`).
- The `breadbowl` command line (`login`, `logout`, `models`, `indexes`, `ingest`, `search`,
  `docs`, `ops`, `keys`, `usage`, `tokenize`), with human or `--json` output and exit codes per
  failure class. `breadbowl login` stores the key in `$XDG_CONFIG_HOME/breadbowl/credentials.json`
  (mode 0600); the clients fall back to it after the arguments and the environment.
- `BREADBOWL_BASE_URL`; per-call `timeout`, `max_retries`, `extra_headers` and `request_id`
  (`x-request-id`).
- Error classes for every error code, including `QueueFullError`, `QuotaExceededError`,
  `RepresentationMismatchError`, `InvalidVectorsError`, `ModelRetiredError` (410),
  `ModelDeprecatedError`, `OperationFinishedError`, `ApiKeyRevokedError` and
  `ScopeNotGrantableError`, with typed `details`. `ModelDeprecationWarning` for responses with
  `Deprecation`/`Sunset` headers.
- 402 `insufficient_credit` (contract sync): `encode`, `rerank`, document upserts (`upsert`,
  `put`) and `search` answer 402 when the organization's prepaid credit is used up. It raises
  `InsufficientCreditError` (a new `PaymentRequiredError` status class) with
  `balance_usd`, and `breadbowl.types` gains `InsufficientCreditDetails`. It is never retried;
  operation items can also fail with this code.
- `ResponseMeta` gains `location`, `retry_after`, `preference_applied`, `deprecation` and
  `sunset`.
- Tensors: `Tensor.from_array()` encodes numpy arrays, torch tensors and lists (float16
  little-endian base64 by default, float32 or JSON floats on request, overflow and non-finite
  checks); `Tensor.to_torch()`; `byte_order`.
- The library bridge (`pip install "breadbowl[embed]"`): `EncodeResponse.to_embeddings()` /
  `ato_embeddings()` return `breadbowl_embed.Embeddings` labelled with the model's
  `model_representation_id`; `search(vectors=..., representation_id=...)`, `upsert_vectors()` and
  documents with precomputed `chunks` take library `Embeddings`, numpy or torch vectors with an
  explicit representation id (a string or any object with `.id`). The library is imported only
  when used. `EncodeResponse.to_numpy()`.
- `compute_representation_id()` and `Representation.compute_id()`, checked against the shared
  conformance cases.
- Depends on `httpx` and `anyio`; extras `numpy` and `embed`.

## 0.1.0

First release, built against the pre-release hosted API that the legacy deployment serves (its
contract was then `sdks/openapi/bb-embed.v1.yaml`, OpenAPI `info.version` 1.3.0). 0.2.0 replaces it.

- Sync `BreadBowl` and async `AsyncBreadBowl` clients for all 15 public operations:
  - `health.live` and `health.ready`
  - `models.list` and `models.get`
  - `encode` and `score`
  - `indexes.create`, `indexes.list`, `indexes.get`, `indexes.delete` and `indexes.search`
  - `indexes.documents.upsert`, `indexes.documents.get` and `indexes.documents.delete`
  - `usage.get`
  - `client.index(id)`, a handle bound to one index
- Dataclass response models with `.request_id`, `.meta` and `.raw`.
- Request `TypedDict`s and enum `Literal`s generated from the contract.
- Exception classes per status and per error code.
- Bounded retries with jittered backoff that honour `Retry-After`, following the contract's
  guidance:
  - Retried: 429 except `usage_limit_exceeded`, 500/502/503/504, timeouts and connection
    failures, `idempotency_request_in_progress`, and `index_not_ready` while
    `details.status == "creating"`.
  - Only 2xx responses are billed, so failed attempts are never billed twice.
  - `Idempotency-Key` on every mutation, reused across retries.
- Typed error details (`x-error-details`): `details_for(code)`, typed properties on the
  specific exception classes, and `TypedDict`s in `breadbowl.types`.
- Cursor pagination: iterate a page for every item, or use `iter_pages()`. The async paginator is
  awaitable and async-iterable.
- `Tensor`: pure-Python decoding (float16 through `struct`), `to_numpy()` with the `numpy` extra,
  and shape and length checks.
- `token_attribution`, `token_spans` and `attention_matrix`.
- `ScoreResponse.attribution()` and `SearchResponse.attribution()`.
- Depends on httpx only. numpy is optional. Python 3.12+.
- Contract features used by the SDK:
  - `SearchResponse` carries the full `search_profile`, `scoring`, `top_k` and `candidate_k`.
  - Explanation tensors are always float32.
  - `next_cursor` is a string exactly when `has_more` is true; a violation raises.
  - Stored chunks may have null character offsets (pilot data).
- Shared fixtures are generated from the contract's examples. Examples marked `x-abbreviated`
  are expanded; any other example with inconsistent tensors fails generation.
- Apache-2.0 `LICENSE` file.
- `documents.upsert_batched` (and `IndexHandle.upsert_batched`), sync and async:
  - any number of documents, sent in batches of up to 50
  - a batch is split and retried on `chunk_limit_exceeded`
  - outcomes merged in input order
  - `BatchUpsertError` with the partial result and the pending `doc_id`s
- Upserts use `upsert_timeout` (default 180 s) because the hosted service encodes about 3 chunks/s.
- `RepresentationUnavailableError` (409, never retried) and `ChunkLimitExceededError` (422), with
  typed details.
- `Representation.compute_dtype` and `ServiceLimits.max_chunks_per_upsert`.
- `IndexChunkLimitExceededError` (422 `index_chunk_limit_exceeded`, an index would hold more than
  `limits.max_chunks_per_index` chunks) with `limit`, `current`, `requested` and `replaced`, and
  `IndexChunkLimitDetails` in `breadbowl.types`; `upsert_batched` does not split or retry it.
  `ServiceLimits.max_chunks_per_index` (`None`: no limit).
- Spans follow the contract's token rule: offsets of tokens that split a character overlap, so
  `token_spans`, `query_spans()` and `document_spans()` merge overlapping offsets (union range,
  summed weight, all positions). The spans never overlap and tile the text. `TokenSpan` now has
  `positions` and `tokens`.
