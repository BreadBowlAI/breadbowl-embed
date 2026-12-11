# Changelog

## 0.3.0

Additive: local scoring. The calls to the API are unchanged; the contract is still
`sdks/openapi/bb-embed.v1.yaml`, API release 1.3 (`info.version` 1.3.0). Tested against the
hosted API release 1.3 and the model release `breadbowl-embed-v1.3`
(`conformance/scoring.json`, version 1).

Added:

- Entry point `breadbowl/scoring`: the scorer and int8 storage alone, with no HTTP client, network
  or Node code (about 10 KB minified). The package root exports the same names.
- `Scorer` scores query–document pairs from their slot vectors on your own machine, with the
  formula of the contract's `ScoringParameters`:
  - `routing(q, qi, d, di)`, and `pair(q, qi, d, di, out?)` for `{ routing, value, combined }`
    (`combined` is the API's `score`).
  - Batched: `routingAll` and `scoreAll`, with `queryRows`, `documentRows` and `out`.
  - It takes `ScoringParameters`, for example a model's `scoring_defaults`. `routing_aggregation`
    is `logmeanexp` or `max` (`ROUTING_AGGREGATIONS`).
  - It keeps its working buffers, so its code allocates nothing per pair.
- `queryMatrix`, `documentMatrix`, `documentMatrixFromInt8` and `concatMatrices` build matrices
  ready to score from flat float32 slots `[rows, slots, dim]`, normalised as the formula needs.
  `stackSlots` builds the flat arrays from `encode` results, search hits and stored chunks.
- int8 storage, layout `int8` (`INT8_LAYOUT`): `quantizeInt8` and `dequantizeInt8`. The bytes are
  those of the library's `Index(storage="int8")`. Readers reject other layout names.
- `MODEL_DEFAULTS` holds the dimensions and scoring defaults of each model release this version
  is tested against, keyed by model id (`breadbowl-embed-v1.3`), for scoring offline.
  `client.models.get(id)` reports the same values.
- Types: `QueryMatrix`, `DocumentMatrix`, `PairScore`, `ScoreMatrix`, `BatchRows`,
  `Float32Slots`, `Int8Slots`, `SlotDimensions`, `SlotTensors`, `ModelScoringDefaults` and
  `RoutingAggregation`.
- Scores are within 2e-8 of `conformance/scoring.json` (every implementation must be within
  1e-5): the v1.3 set from float32, float16 and int8 storage, and four synthetic sets at other
  dimensions. int8 bytes and scales, and float16 bytes from `encodeTensor`, equal the library's.
  Wrong types, shapes, dimensions, rows and non-finite numbers throw `TypeError` or `RangeError`
  with their location.

## 0.2.1

No code changes. The first release published from GitHub Actions through npm trusted publishing,
so it carries a provenance attestation; 0.2.0 was published by hand and has none.

## 0.2.0

**Breaking: targets the hosted API of release 1.3** (`sdks/openapi/bb-embed.v1.yaml`,
`info.version` 1.3.0). It replaces the pre-release API that 0.1.x was built for: both use `/v1`
paths, but the shapes differ, so 0.2.0 does not work against the legacy deployment and 0.1.x does
not work against the new one. Upgrade the client and the server together.

Added:

- Resources for the whole API: `models` (list, get), `encode`, `rerank`, `tokenize`,
  `indexes` (create, list, get, update, delete; by id or name), `indexes.documents` (upsert, put,
  get with `include`, list with `docIdPrefix`, update with merge, replace or remove, delete,
  deleteMany by ids or filter), `search`, `operations` (list, get, listItems, cancel, wait),
  `apiKeys` (list, create, get, update, revoke, rotate), `organization.get`, `usage.summary` and
  `usage.daily`. `client.index(ref)` binds calls to one index.
- Operations: `upsert`, `put` and `deleteMany` return an `Operation` and take `wait` (sent as
  `Prefer: wait=N`, 0–60 s). `operations.wait` long-polls, honours `Retry-After`, and takes
  `timeoutMs`, `signal` and `throwOnFailure`. `operations.failedItems`,
  `operations.throwIfFailed`, `isFinished` and `isSuccessful`. `OperationFailedError` and
  `OperationWaitTimeoutError`.
- `client.ingest(index, documents, options)` for any number of documents from an array, an
  iterable or an async iterable: batches within the model's document and byte limits,
  `concurrency` operations in flight, deterministic SHA-256 idempotency keys per batch,
  checkpoints (`onCheckpoint`, `resumeFrom`), progress events, failed items by input position,
  abort, and patience with a full queue. `IngestError` carries the checkpoint to resume from.
- `breadbowl/node`: `readJsonl`, `FileCheckpoint` and `ingestJsonl` (resumable JSONL
  ingest with a checkpoint file).
- Precomputed vectors: `queryVectors` for search and `precomputedChunk` for upserts.
  `encodeTensor(values, { shape, axes, dtype, encoding })` now takes nested arrays, typed arrays
  and decoded tensors, and defaults to float16 base64. `DecodedTensor.rows()` and `toTensor()`.
- float16 uses the runtime's `Float16Array` when there is one; the portable codec is unchanged
  and gives identical results.
- Error classes for the new codes: `OrganizationSuspendedError`, `GoneError`,
  `ModelRetiredError`, `ModelUnavailableError`, `OperationFinishedError`, `ApiKeyRevokedError`,
  `ModelDeprecatedError`, `UnsupportedByModelError`, `RepresentationMismatchError`,
  `InvalidVectorsError`, `QuotaExceededError`, `ScopeNotGrantableError` and `QueueFullError`,
  with typed getters for their details.
- 402 `insufficient_credit` (contract sync): `encode`, `rerank`, document upserts (`upsert`,
  `put`) and `search` answer 402 when the organization's prepaid credit is used up. It throws
  `InsufficientCreditError` (a new `PaymentRequiredError` status class) with `balanceUsd`. It
  is never retried; operation items can also fail with this code.
- `queue_full` (429) is retried, honouring `Retry-After`.
- `canonicalJson` and `sha256Hex`.

Changed:

- The npm package is now `breadbowl`, the same name as the Python client (it was
  `@breadbowl/embed`, under which nothing was published). The Node helpers are `breadbowl/node`.
- `score` is now `rerank` (`RerankRequest`, `RerankResponse`); results are identified by
  `index` and `id`.
- `usage.get` is now `usage.summary`; counters are under `meters`.
- `encode` takes `include` (was `return`).
- Index calls take an id or a name; document handles are `client.index(ref).documents`.
- `TenantSuspendedError` is now `OrganizationSuspendedError`.
- `encodeTensor(values, shape, axes, options)` is now `encodeTensor(values, options)` and
  defaults to float16.
- `Retry-After` values that are neither seconds nor an HTTP date are ignored.

Removed:

- `documents.upsertBatched`, `IndexHandle.upsertBatched` and `BatchUpsertError`: use `ingest`.
- `upsertTimeoutMs`: upserts return an operation at once.
- The v1-only errors `IndexNotReadyError`, `ModelRevisionUnavailableError`,
  `RepresentationUnavailableError`, `DocumentLimitExceededError`, `ChunkLimitExceededError` and
  `IndexChunkLimitExceededError` (limits are now reported as `QuotaExceededError`), and the
  `index_not_ready` retry.

## 0.1.0

First release, built against the pre-release hosted API that the legacy deployment serves (its
contract was then `sdks/openapi/bb-embed.v1.yaml`, OpenAPI `info.version` 1.3.0). 0.2.0 replaces it.

- `BreadBowl` client for all 15 public operations:
  - `health.live` and `health.ready`
  - `models.list` and `models.get`
  - `encode` and `score`
  - `indexes.create`, `indexes.list`, `indexes.get`, `indexes.delete` and `indexes.search`
  - `indexes.documents.upsert`, `indexes.documents.get` and `indexes.documents.delete`
  - `usage.get`
  - `index(id)`, a handle bound to one index
- Types generated with openapi-typescript; the client's parameters and results are those types.
- Zero runtime dependencies. Uses `fetch`, with an injectable `fetch`. ESM and CJS builds with
  declarations. Node 18+, Bun, Deno, browsers.
- Error classes per status and per error code, with `requestId`, `details`, `issues` and
  `retryAfter`.
- Bounded retries with jittered backoff that honour `Retry-After`, following the contract's
  guidance:
  - Retried: 429 except `usage_limit_exceeded`, 500/502/503/504, timeouts and network errors,
    `idempotency_request_in_progress`, and `index_not_ready` while `details.status` is
    `creating`.
  - Only 2xx responses are billed, so failed attempts are never billed twice.
  - `Idempotency-Key` on every mutation, reused across retries.
  - Per-attempt timeouts, and caller aborts.
- Typed error details (`x-error-details`, generated as `ErrorDetailsByCode`): `detailsFor(code)`
  and typed getters on the specific error classes.
- Cursor pagination: `await` for a page, `for await` for every item.
- `decodeTensor`: float16 decoded by hand, float32, the nested-float encoding, shape checks and
  indexing helpers. `encodeTensor` builds tensors.
- `CodePointIndex`, `tokenSpans` and `sliceCodePoints` for code-point offsets.
- `parseCounter` and `parseCounters` for decimal-string counters.
- `tokenAttribution`, `explanationScores` and `attentionMatrix` for explaining scores.
- The client refuses an API key in a browser page unless `dangerouslyAllowBrowser` is set.
- Contract features used by the SDK:
  - `SearchResponse` carries the full `search_profile`, `scoring`, `top_k` and `candidate_k`.
  - Explanation tensors are always float32.
  - `next_cursor` is a string exactly when `has_more` is true; a violation raises.
  - Stored chunks may have null character offsets (pilot data).
- Shared fixtures are generated from the contract's examples. Examples marked `x-abbreviated`
  are expanded; any other example with inconsistent tensors fails generation.
- Apache-2.0 `LICENSE` file.
- `documents.upsertBatched` (and `IndexHandle.upsertBatched`):
  - any number of documents, sent in batches of up to 50
  - a batch is split and retried on `chunk_limit_exceeded`
  - outcomes merged in input order
  - `BatchUpsertError` with the partial result and the pending `doc_id`s
- Upserts use `upsertTimeoutMs` (default 180 s) because the hosted service encodes about 3 chunks/s.
- `RepresentationUnavailableError` (409, never retried) and `ChunkLimitExceededError` (422), with
  typed details. `Representation.compute_dtype` and `ServiceLimits.max_chunks_per_upsert` come
  from the generated types.
- `IndexChunkLimitExceededError` (422 `index_chunk_limit_exceeded`, an index would hold more than
  `limits.max_chunks_per_index` chunks) with `limit`, `current`, `requested` and `replaced`;
  `upsertBatched` does not split or retry it. `ServiceLimits.max_chunks_per_index` (`null`: no
  limit) comes from the generated types.
- Spans follow the contract's token rule: offsets of tokens that split a character overlap, so
  `tokenSpans`, `querySpans()` and `documentSpans()` merge overlapping offsets (union range,
  summed weight, all positions). The spans never overlap and tile the text. `tokenSpans` returns
  merged spans (`positions`, `tokens`), and `mergeOffsetRanges` is exported.
