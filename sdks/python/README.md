# breadbowl

**The Python API client** (PyPI `breadbowl`) for the hosted BreadBowl Embed API. To run the models on your own machine instead, use the local library [`breadbowl-embed`](https://github.com/BreadBowlAI/breadbowl-embed#readme); the TypeScript/JavaScript API client is [`breadbowl` on npm](https://github.com/BreadBowlAI/breadbowl-embed/tree/main/sdks/typescript).

Python client and command line for the hosted BreadBowl Embed API, release 1.3: encoding,
reranking, managed indexes, bulk ingestion and search. The model is open, so the API also returns
its raw data (routing and value slots, slot→token attention, tokens with character offsets) and
accepts vectors you computed yourself. This SDK decodes that data and moves it in both directions.

- Sync `BreadBowl` and async `AsyncBreadBowl` clients for every operation of the API contract
- `ingest()`: any number of documents from an iterable or a JSONL file, batched, concurrent,
  resumable
- Operations (`202 Accepted`) with `wait=` on the request and `Operation.wait()` afterwards
- Typed errors per status and per error code, with request ids
- Bounded retries that honour `Retry-After`; an `Idempotency-Key` on every mutation
- Pagination iterators for every list
- Tensor decoding without numpy (float16 too); encoding numpy arrays and torch tensors
- A bridge to the open-source `breadbowl-embed` library (`breadbowl_embed.Embeddings`)
- A `breadbowl` command (`login`, `ingest`, `search`, `ops wait`, ...)

The dependencies are `httpx` and `anyio`. numpy, torch and the model library are optional.

The source of this SDK is
[`sdks/python`](https://github.com/BreadBowlAI/breadbowl-embed/tree/main/sdks/python) in
[BreadBowlAI/breadbowl-embed](https://github.com/BreadBowlAI/breadbowl-embed).

```bash
pip install "breadbowl @ git+https://github.com/BreadBowlAI/breadbowl-embed.git#subdirectory=sdks/python"
pip install "breadbowl[numpy] @ git+..."   # Tensor.to_numpy(), numpy arrays as vectors
pip install "breadbowl[embed] @ git+..."   # the library bridge (pulls in torch)
```

Once the package is published on PyPI: `pip install breadbowl` (or `"breadbowl[numpy]"`,
`"breadbowl[embed]"`). Python 3.12 or newer.

**Compatibility.** This client (0.2.x) and the TypeScript client `breadbowl` (0.2.x, and 0.3.x,
which adds local scoring) are generated from
[`sdks/openapi/bb-embed.v1.yaml`](https://github.com/BreadBowlAI/breadbowl-embed/blob/main/sdks/openapi/bb-embed.v1.yaml), the public
contract of the hosted API, release 1.3 (`info.version` 1.3.0, paths under `/v1`), including the
402 `insufficient_credit` response. `breadbowl.SPEC_VERSION` reports that version at run time. It
does not work with the retired pre-release API that 0.1.x was built for.
See [CHANGELOG.md](CHANGELOG.md) for what changed.

## Quickstart

```python
from breadbowl import BreadBowl

client = BreadBowl()  # BREADBOWL_API_KEY, else the key saved by `breadbowl login`

client.indexes.create("support-articles", metadata_schema={"source": "string"})

op = client.indexes.documents.upsert(
    "support-articles",  # an index id, name or Index
    [
        {
            "doc_id": "doc-1",
            "text": "Keys can be rotated from the dashboard.",
            "metadata": {"source": "docs"},
        },
        {"doc_id": "doc-2", "text": "Refunds are available within 30 days."},
    ],
    wait=30,  # answer once done (at most 60 s); otherwise call op.wait()
)
op.wait().raise_for_failures()

hits = client.search(
    "support-articles",
    "How do I rotate a key?",
    top_k=5,
    filter={"field": "source", "op": "eq", "value": "docs"},
)
for hit in hits.results:
    print(hit.doc_id, hit.chunk_index, round(hit.score, 4))
print(hits.request_id)  # quote this when you report a problem
```

Keep API keys on a server. Do not put them in a URL, a browser bundle or a log.

Credentials are resolved in this order: the `api_key=` / `base_url=` arguments, then
`BREADBOWL_API_KEY` / `BREADBOWL_BASE_URL`, then the file written by `breadbowl login`. A stored
base URL is only used together with the stored key, so an environment key is never sent to a URL
saved for another key. The default base URL is `https://embed.breadbowl.ai`
(`breadbowl.DEFAULT_BASE_URL`).

## What the client covers

| Area | Calls |
| --- | --- |
| Models | `models.list()`, `models.get(id)` |
| Inference | `encode(input, input_type=...)`, `rerank(query, documents)`, `tokenize(input, input_type=...)` |
| Indexes | `indexes.create(name, ...)`, `.list(name=...)`, `.get(ref)`, `.update(ref, ...)`, `.delete(ref)` |
| Documents | `indexes.documents.upsert`, `.upsert_vectors`, `.put`, `.get(include=...)`, `.list(doc_id_prefix=...)`, `.update` (metadata `merge`/`replace`, `remove=`), `.delete`, `.delete_many(doc_ids=...)` or `(filter=...)` |
| Search | `search(index, query, top_k=, candidate_k=, filter=, group_by=, include=, ...)`, or `vectors=` |
| Bulk | `ingest(index, documents, batch_size=, concurrency=, on_progress=, checkpoint=)` |
| Operations | `operations.list(index=, status=)`, `.get(id, wait=)`, `.list_items(id, status=)`, `.cancel(id)`, `.wait(op)` |
| API keys | `api_keys.list()`, `.create(name, scopes=...)`, `.get`, `.update`, `.revoke`, `.rotate(grace_period_seconds=)` |
| Account | `organization.get()`, `usage.summary()`, `usage.daily(start, end, group_by=)` |
| Probes | `health.live()`, `health.ready()` |

Indexes are referred to by id (`idx_...`) or by name everywhere; an `Index` object works too.
`client.index("support-articles")` returns a handle with the same calls bound to one index:

```python
kb = client.index("support-articles")
kb.put("doc-3", text="Invoices are emailed monthly.", metadata={"source": "billing"})
kb.search("invoice", include=["metadata", "text"])
kb.update_document("doc-3", metadata={"source": "finance"})  # merge
kb.update_document("doc-3", metadata={"year": 2026}, mode="replace")  # replace all metadata
kb.get_document("doc-3", include=["chunks", "text"])
kb.delete_documents(filter={"field": "source", "op": "eq", "value": "finance"}, wait=30)
```

## Bulk ingestion

`ingest()` takes any number of documents, as an iterable of mappings or a path to a JSONL file
(one document per line), and streams them: the input is never loaded into memory at once.

```python
from breadbowl import BreadBowl, IngestProgress

client = BreadBowl()


def progress(p: IngestProgress) -> None:
    print(f"{p.documents_done}/{p.documents_read} done, {p.failed} failed, {p.in_flight} in flight")


result = client.ingest(
    "support-articles",
    "articles.jsonl",  # or a generator of {"doc_id", "text", "metadata"} dicts
    concurrency=4,  # operations in flight
    checkpoint="articles.checkpoint",  # resume here after a crash
    on_progress=progress,
)
print(result.upserted, result.unchanged, result.failed, result.input_tokens)
for failure in result.failures:
    print(failure.doc_id, failure.code, failure.message, failure.retryable)
result.raise_for_failures()  # IngestError if any document failed
```

- **Batches** hold at most `max_documents_per_batch` documents and at most
  `max_batch_request_bytes` of JSON, from the index's model limits (1000 documents and 32 MiB when
  the model does not say). `batch_size=` and `max_batch_bytes=` can only lower them.
- **Concurrency**: up to `concurrency` operations are queued or running at once (default 4).
  `queue_full` (429) is retried after its `Retry-After`.
- **Deterministic idempotency keys**: each batch's `Idempotency-Key` is a hash of the index id and
  the batch body, so re-running the same input never queues the same work twice, even without a
  checkpoint.
- **Checkpoints**: with `checkpoint=PATH` every finished batch is appended to `PATH` (flushed and
  fsynced). A re-run with the same input, batch size and checkpoint skips those batches and
  counts them in `result.batches_skipped`. A checkpoint written for another index is refused.
- **Failures** do not stop the run. Documents the server would reject (empty text, too large,
  bad metadata, a `doc_id` repeated in a batch) are reported without being sent; documents
  rejected in a `422` are dropped and the rest of their batch is resent; a `413` batch is split.
  Each failure has the document's `doc_id`, `code`, `message`, `retryable`, its `position` in the
  input and the `operation_id`. Invalid JSONL lines become `invalid_json` failures.
- Only a problem that cannot be recovered (for example a `401`, or an operation that fails as a
  whole) raises `IngestError`; `err.result` has the partial result.
- `Ctrl-C` stops at once. Operations already queued keep running on the server and the checkpoint
  holds only finished batches; a re-run sends the same idempotency keys, so it picks those
  operations up instead of queueing them again.

Precomputed vectors can be ingested too: give documents `chunks` (numpy arrays, torch tensors or
contract tensors as `routing`/`value`) and pass `representation_id=` (see the library bridge).

`AsyncBreadBowl.ingest()` is the same on asyncio or trio; the sync client uses a thread pool.

## Operations

Writes to an index (`upsert`, `upsert_vectors`, `put`, `delete_many`) are operations: the server
answers `202 Accepted` with an `Operation` and processes it in the background.

```python
op = client.indexes.documents.upsert("support-articles", docs)  # 202: queued
op.status, op.counts.pending, op.meta.location

op = op.wait(timeout=600)  # long-polls; raises OperationTimeoutError after 600 s
op.succeeded  # completed with no failed item
for item in op.failed_items():  # pages through the failed items if they are not inline
    print(item.doc_id, item.error.code, item.error.message)
op.raise_for_failures()  # OperationFailedError if the operation or any item failed
```

- `wait=N` on the call itself (`upsert(..., wait=30)`) sends `Prefer: wait=N` (0–60 s). If the
  operation finishes in time the answer is `200` with the final operation, otherwise `202` with
  its current state; `op.meta.preference_applied` tells which.
- `Operation.wait(timeout=None, poll_interval=None)` long-polls `GET /v1/operations/{id}` with
  `Prefer: wait`; with `poll_interval` it polls at that interval instead. `Retry-After` is always
  honoured. On timeout the operation keeps running on the server.
- `client.operations.wait(op_or_id)`, `.get(id, wait=10)`, `.cancel(id)` and
  `.list_items(id, status="failed")` work with ids from elsewhere (for example the CLI).
- `put` waits up to 30 s on the server by default.

## Encode, rerank, tokenize

```python
out = client.encode(
    ["Keys can be rotated from the dashboard."],
    input_type="document",
    include=["routing", "value", "attention", "tokens"],
    attention_heads="mean",
)
item = out.data[0]
item.routing.shape  # (16, 256), L2-normalised
item.value.to_list()  # nested floats, no numpy needed
routing, value = out.to_numpy()  # [texts, slots, dim] float32 arrays (numpy extra)
[t.text for t in item.tokens]

ranked = client.rerank("refund policy", ["Refunds within 30 days.", "Rotate keys."], top_n=1)
ranked.results[0].index, ranked.results[0].score

client.tokenize("hello world", input_type="query", include_tokens=True)
```

## Tensors

`Tensor` holds `{encoding, dtype, shape, axes, data, byte_order}` as sent:

- `to_list()`, `flat()`, `t[i, j]` and `axis("token")` are pure Python; `to_numpy()` and
  `to_torch()` need numpy (and torch).
- Decoding checks the data length against `shape × itemsize` and the nesting against `shape`;
  a mismatch raises `TensorDecodeError` (also a `ValueError`).
- `Tensor.from_array(x, axes=[...], dtype="float16", encoding="base64")` encodes a numpy array,
  torch tensor, nested list or existing tensor for a request: little-endian, finite values only,
  and an error instead of a silent overflow to infinity in float16.

## The library bridge

With `pip install "breadbowl[embed]"`, hosted vectors become library objects and library vectors
go to hosted indexes. Nothing is imported until you use it.

```python
import breadbowl_embed

queries = client.encode(["refund policy"], input_type="query").to_embeddings()
documents = client.encode(texts, input_type="document").to_embeddings()
scores = breadbowl_embed.score(queries, documents)  # local scoring of hosted vectors
```

`to_embeddings()` returns `breadbowl_embed.Embeddings(routing, value, representation_id, kind)`.
Its `representation_id` is the model's `representation.model_representation_id`, fetched once
per client and model with `models.get` (pass `model_representation_id=` to skip the lookup). With
`AsyncBreadBowl` use `await response.ato_embeddings()`.

Vectors computed locally can be searched and stored. Pass the index's `representation_id`
explicitly: a `"sha256:..."` string or any object with an `.id` attribute (such as
`index.representation`, or a `breadbowl_embed.Representation` from library 0.3 on).

```python
index = client.indexes.get("support-articles")
# Compute in the index's dtype (bfloat16 on the hosted service): the compute dtype is part of the
# model's identity, and vectors computed in another one are refused.
model = breadbowl_embed.BreadBowl.from_pretrained(..., dtype=index.representation.compute_dtype)

local = model.encode_documents(texts)  # or numpy / torch [documents, slots, dim]
client.index(index).upsert_vectors(doc_ids, local, representation_id=index.representation, texts=texts)

query = model.encode_queries(["refund policy"])
client.search(index, vectors=query, representation_id=index.representation, top_k=5)
```

The SDK checks shapes and routing norms before sending, refuses a bare 64-hex model id where a
representation id is expected, and refuses vectors whose model differs from the representation's
when both say which model they come from, for searches and upserts alike. Library `Embeddings`
and `index.representation` both say: a model loaded with another `dtype` (the default, `"native"`,
is float32 for v1.3) is a different model to this check. Mismatches found by the server raise
`RepresentationMismatchError` or `InvalidVectorsError`.

`breadbowl.compute_representation_id(fields)` and `Representation.compute_id()` recompute a
representation id from its fields.

## Errors

Every non-2xx response raises an `APIStatusError` subclass with `status_code`, `code`, `message`,
`details`, `issues` (for `validation_error`), `request_id`, `retry_after` and `headers`:

```python
from breadbowl import NotFoundError, RequestValidationError

try:
    client.indexes.get("missing")
except NotFoundError as e:
    print(e.code, e.request_id)
except RequestValidationError as e:
    for issue in e.issues:
        print(issue["path"], issue["code"], issue["message"])
```

| Status | Class (subclasses by `code`) |
| --- | --- |
| 400 | `BadRequestError` |
| 401 | `AuthenticationError` (`ApiKeyExpiredError`) |
| 402 | `PaymentRequiredError` (`InsufficientCreditError`) |
| 403 | `PermissionDeniedError` (`OrganizationSuspendedError`, `InsufficientScopeError`) |
| 404 | `NotFoundError` |
| 409 | `ConflictError` (`IdempotencyRequestInProgressError`, `IndexNameConflictError`, `ModelUnavailableError`, `OperationFinishedError`, `ApiKeyRevokedError`) |
| 410 | `GoneError` (`ModelRetiredError`) |
| 413 / 415 | `PayloadTooLargeError` / `UnsupportedMediaTypeError` |
| 422 | `UnprocessableEntityError` (`RequestValidationError`, `InvalidCursorError`, `UnsupportedModelError`, `UnsupportedByModelError`, `AttentionLimitExceededError`, `IdempotencyKeyReusedError`, `ModelDeprecatedError`, `UnsupportedSearchProfileError`, `QuotaExceededError`, `RepresentationMismatchError`, `InvalidVectorsError`, `UnsupportedFilterError`, `ScopeNotGrantableError`) |
| 429 | `RateLimitError` (`RateLimitExceededError`, `ConcurrencyLimitExceededError`, `UsageLimitExceededError`, `QueueFullError`) |
| 500 | `InternalServerError` |
| 503 | `ServiceUnavailableError` |

An unknown `code` maps to the class of its status. Without an HTTP response the SDK raises
`APIConnectionError` (`APITimeoutError` for a timeout). Operations add `OperationFailedError` and
`OperationTimeoutError`. Every exception derives from `BreadBowlError`.

`details` has a fixed shape per code (the contract's `x-error-details`): `err.details_for(code)`
returns it when the code matches, `breadbowl.types` has a `TypedDict` per shape, and the specific
classes have typed properties (`InsufficientScopeError.required_scope`,
`IndexNameConflictError.index_id`, `QueueFullError.pending_items`,
`InsufficientCreditError.balance_usd`, ...).

## Retries, idempotency and timeouts

- `max_retries=2` (3 attempts); exponential backoff with jitter (0.5 s doubling, at most 8 s).
- Retried: 429 except `usage_limit_exceeded`, 500/502/503/504, 409
  `idempotency_request_in_progress`, timeouts and connection failures. The health probes are not
  retried. 402 `insufficient_credit` is never retried: add credit in the console, then send the
  request again.
- `Retry-After` is honoured; one longer than `max_retry_wait` (60 s) is raised instead.
- Every mutation sends an `Idempotency-Key` (a fresh UUID, or `idempotency_key=` if you pass
  one) and reuses it on every retry, so a retried write is applied once. `ingest()` derives its
  keys from the batch content.
- Every call accepts per-call options: `timeout=`, `max_retries=`, `extra_headers=` and
  `request_id=` (sent as `x-request-id`).

```python
client = BreadBowl(timeout=30.0, max_retries=4)
fast = client.with_options(timeout=5.0, max_retries=0)  # shares the connection pool
client.search("kb", "q", timeout=2.0, request_id="checkout-42", extra_headers={"traceparent": tp})
```

`http_client=httpx.Client(...)` takes proxies, TLS settings or a custom transport. For calls made
with `wait=N` the read timeout is raised to at least N + 15 s.

## Pagination

`list()` returns the first page; iterating it walks every page:

```python
page = client.indexes.list(limit=50)
page.data, page.has_more, page.next_cursor
for index in page:  # every index, page after page
    print(index.name)
for p in page.iter_pages():
    ...
```

With `AsyncBreadBowl`, `await client.indexes.list()` is the first page and
`async for index in client.indexes.list()` gives every item.

## Response metadata

Every result has `.request_id`, `.meta` (status, headers, `idempotency_key`,
`idempotent_replayed`, `retry_after`, `location`, `preference_applied`, `deprecation`, `sunset`)
and `.raw` (the JSON as received, including fields this SDK version does not know). `to_dict()`
serialises a model back to wire JSON. Responses about a deprecated model emit
`ModelDeprecationWarning`.

Models are plain dataclasses with the wire field names. Parsing is lenient, so a new field never
breaks an older client; the test suite checks the models against the contract instead.

## Async

```python
import asyncio
from breadbowl import AsyncBreadBowl


async def main() -> None:
    async with AsyncBreadBowl() as client:
        op = await client.indexes.documents.upsert("kb", docs)
        await op.wait()
        async for index in client.indexes.list():
            print(index.name)


asyncio.run(main())
```

Works on asyncio and trio (through anyio).

## Command line

Installing the package installs `breadbowl` (also `python -m breadbowl`).

```bash
breadbowl login                     # prompts for the key (or reads it from stdin), verifies it
breadbowl models list
breadbowl indexes create support-articles --metadata-field source:string --text-retention store
breadbowl ingest support-articles articles.jsonl --checkpoint   # progress on stderr
breadbowl ingest support-articles articles.jsonl --resume       # after an interruption
breadbowl search support-articles "rotate a key" -k 5 --filter '{"field":"source","op":"eq","value":"docs"}'
breadbowl docs get support-articles doc-1 --include text,chunks
breadbowl docs delete support-articles --filter '{"field":"source","op":"eq","value":"old"}' --yes
breadbowl ops list --index support-articles --status running
breadbowl ops wait op_...
breadbowl keys create ci --scope encode,indexes:read   # the secret is printed once
breadbowl usage --daily --start 2026-11-01 --end 2026-11-30 --group-by model
breadbowl tokenize "hello world" --tokens
```

| Command | Subcommands and options |
| --- | --- |
| `login`, `logout` | store or remove the key in `$XDG_CONFIG_HOME/breadbowl/credentials.json` (mode 0600) |
| `models` | `list`, `get` |
| `indexes` | `list`, `create`, `get`, `delete` |
| `ingest INDEX FILE` | `FILE` or `-` for stdin; `--batch-size`, `--concurrency`, `--checkpoint [PATH]`, `--resume`, `--failures-out`, `--force`, `-q` |
| `search INDEX QUERY` | `QUERY` or `-`; `--top-k`, `--candidate-k`, `--filter JSON`, `--group-by`, `--include`, `--instruction` |
| `docs` | `get`, `list`, `delete` (ids or `--filter`) |
| `ops` | `list`, `get` (`--items`), `wait`, `cancel` |
| `keys` | `list`, `get`, `create`, `revoke`, `rotate` |
| `usage` | the current period, or `--daily --start --end --group-by` |
| `tokenize TEXT...` | `--input-type`, `--model`, `--instruction`, `--tokens` |

- Output is human-readable by default; `--json` (before or after the command) prints JSON.
- Destructive commands ask for confirmation on a terminal and need `--yes` otherwise.
- Keys are never printed, except the secret of a newly created or rotated key, once.
- `--base-url` and `--timeout` override the configuration for one command.

Exit codes: `0` success, `1` API or other error, `2` usage error, `3` authentication or
permission (no key, 401, 403), `4` not found, `5` partial failure (some documents or items
failed), `6` timed out waiting, `7` connection error, `130` interrupted.

## Development

The HTTP surface is defined by the OpenAPI contract `../openapi/bb-embed.v1.yaml`, shared with
the TypeScript SDK in `../typescript`. From this directory (`sdks/python`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/generate_types.py              # src/breadbowl/_generated.py from the contract
python scripts/generate_types.py --check
(cd ../typescript && pnpm install && node scripts/generate-fixtures.mjs)   # tests/fixtures/contract.json
ruff check . && ruff format --check . && mypy
python -m pytest
```

The tests use mock transports and never contact a server. `tests/test_contract.py` checks every
operation's method, path, query, headers and body against the contract (with every option set),
the response models against the response schemas, and the sync and async clients against each
other. `tests/test_representation.py` checks representation ids against the shared cases in
`conformance/`. The bridge tests use a stand-in library, plus the real one when `breadbowl_embed`
and torch are importable.
