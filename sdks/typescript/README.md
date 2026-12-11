# breadbowl

**The TypeScript/JavaScript API client** (npm `breadbowl`) for the hosted BreadBowl Embed API. To run the models on your own machine instead, use the local Python library [`breadbowl-embed`](https://github.com/BreadBowlAI/breadbowl-embed#readme); the Python API client is [`breadbowl` for Python](https://github.com/BreadBowlAI/breadbowl-embed/tree/main/sdks/python).

TypeScript client for the BreadBowl Embed API: encoding, reranking, managed indexes, search,
background operations and bulk ingestion, including the model's raw data:

- routing and value slots
- slot→token attention
- tokens with offsets
- the tensors every score is computed from

It also scores stored slot vectors on your own machine ([Scoring locally](#scoring-locally)).

The client has no runtime dependencies and uses `fetch`. It runs on Node 18+, Bun, Deno and
modern browsers, and ships as ESM and CJS with type declarations. Its types are generated from the
OpenAPI contract.

The source of this SDK is [`sdks/typescript`](https://github.com/BreadBowlAI/breadbowl-embed/tree/main/sdks/typescript)
in [BreadBowlAI/breadbowl-embed](https://github.com/BreadBowlAI/breadbowl-embed).

```bash
npm install breadbowl
```

Until the package is published on npm, build it from the repository and install the tarball
(needs Node.js and pnpm):

```bash
git clone https://github.com/BreadBowlAI/breadbowl-embed.git
cd breadbowl-embed/sdks/typescript
pnpm install && pnpm run build && npm pack     # writes breadbowl-0.3.0.tgz
# then, in your project:
npm install /path/to/breadbowl-embed/sdks/typescript/breadbowl-0.3.0.tgz
```

**Compatibility.** This client (0.2.x and 0.3.x) and the Python client `breadbowl` 0.2.x are
generated from
[`sdks/openapi/bb-embed.v1.yaml`](https://github.com/BreadBowlAI/breadbowl-embed/blob/main/sdks/openapi/bb-embed.v1.yaml), the public
contract of the hosted API, release 1.3 (`info.version` 1.3.0, paths under `/v1`), including the
402 `insufficient_credit` response. `SPEC_VERSION` and `SPEC_SHA256` identify that copy at run
time. 0.3 adds [local scoring](#scoring-locally), tested against the model release
`breadbowl-embed-v1.3`; its API calls are those of 0.2. It does not work with the retired
pre-release API that 0.1.x was built for.

> [!WARNING]
> **Never put an account API key in a browser bundle.** Anyone who opens the page can read it and
> spend your quota. Call the API from your server, or from a server-side proxy that adds the key.
> The client refuses an API key when it detects a browser page. It never reads one from the
> environment there, and there is no default key. `dangerouslyAllowBrowser: true` overrides this;
> use it only for a key that is safe to expose. See [Browser use](#browser-use).

## Quickstart

```ts
import { BreadBowl } from 'breadbowl';

const client = new BreadBowl(); // BREADBOWL_API_KEY (Node, Bun, Deno); or { apiKey: '...' }

// Rerank a few texts.
const ranked = await client.rerank({
  query: 'How do I rotate a key?',
  documents: ['Refunds are available within 30 days.', { id: 'keys', text: 'Keys can be rotated from the dashboard.' }],
});
for (const r of ranked.results) console.log(r.index, r.id, r.score);
console.log(ranked.requestId); // quote this when you report a problem

// Or keep documents in an index and search it.
await client.indexes.create({ name: 'support-articles', text_retention: 'store', metadata_schema: { source: 'string' } });
await client.ingest('support-articles', [
  { doc_id: 'doc-1', text: 'Keys can be rotated from the dashboard.', metadata: { source: 'docs' } },
  { doc_id: 'doc-2', text: 'Refunds are available within 30 days.', metadata: { source: 'faq' } },
]);
const hits = await client.search('support-articles', {
  query: 'rotate a key',
  top_k: 5,
  filter: { field: 'source', op: 'eq', value: 'docs' },
  include: ['metadata', 'text'],
});
for (const h of hits.results) console.log(h.doc_id, h.score, h.text);
```

Deno: `import { BreadBowl } from 'npm:breadbowl';`

Options: `new BreadBowl({ apiKey, baseURL, timeoutMs, maxRetries, maxRetryWaitMs, fetch, defaultHeaders })`.
`baseURL` defaults to `BREADBOWL_BASE_URL`, else `https://embed.breadbowl.ai` (`DEFAULT_BASE_URL`).
For a self-hosted server: `new BreadBowl({ apiKey, baseURL: 'http://localhost:8080' })`.

Request and response fields use the wire names (`input_type`, `top_k`, `doc_id`, ...), and the
types are the generated contract types (`import type { SearchResponse, components } from 'breadbowl'`).
Options the SDK adds, and query parameters, are camelCase (`docIdPrefix`, `encodingFormat`,
`groupBy`, `timeoutMs`).

An index is addressed by its id (`idx_...`) or its name wherever an index is taken; `{ id }`
(an `Index` object, for example) works too.

## Encode and tensors

```ts
import { decodeTensor } from 'breadbowl';

const out = await client.encode({
  input: ['Keys can be rotated from the dashboard.'],
  input_type: 'document',
  include: ['routing', 'value', 'attention', 'tokens'],
  attention_heads: 'mean',
});
const routing = decodeTensor(out.data[0]!.routing!); // Float32Array + shape + axes
routing.shape;          // [16, 256]
routing.get(0, 3);      // one value
routing.slice(0);       // slot 0 as a Float32Array view
routing.rows();         // one Float32Array view per slot
routing.toNested();     // number[][]
```

Tensors come as float16 base64 by default (`encoding_format: 'float'` and `dtype: 'float32'` are
request options). `decodeTensor` widens float16 to float32 exactly. It uses the runtime's
`Float16Array` when there is one and a portable decoder otherwise; both give the same values. It
handles float32 and the `float` (nested JSON) encoding too; values from `float` are rounded to
`dtype`, so both encodings decode to the same numbers.

Decoding checks the byte length against `shape × itemsize` and the nesting against `shape`; a
mismatch throws `TensorDecodeError`. `encodeTensor` goes the other way (see
[Precomputed vectors](#precomputed-vectors)).

`client.tokenize({ input, input_type, include_tokens: true })` counts tokens without encoding.

## Rerank

```ts
const res = await client.rerank({
  query: 'refund policy',
  documents: ['plain text', { id: 'faq-7', text: 'Refunds are available within 30 days.', metadata: { lang: 'en' } }],
  top_n: 1,
  return_documents: true,
});
res.results[0]; // { index, id, score, routing_score, value_score, encoding, document }
res.scoring;    // the parameters the scores were computed with
```

`explain: true` adds the four explanation tensors to every result, `include_attention: true` the
slot→token attention and tokens. See [Explaining a score](#explaining-a-score).

## Indexes, documents and search

```ts
const index = await client.indexes.create({
  name: 'support-articles',
  text_retention: 'store', // keep text so search can return it
  metadata_schema: { source: 'string', year: 'number' },
});
await client.indexes.list({ name: 'support-articles' });
await client.indexes.update('support-articles', { description: 'Help center', labels: { team: 'support' } });

const docs = client.indexes.documents;
await docs.put('support-articles', 'doc-1', { text: 'Keys can be rotated.', metadata: { year: 2026 } });
await docs.get('support-articles', 'doc-1', { include: ['chunks', 'text'] });
await docs.update('support-articles', 'doc-1', { metadata: { source: 'docs' } }); // merge
await docs.update('support-articles', 'doc-1', { metadata: { year: 2027 }, mode: 'replace' });
await docs.update('support-articles', 'doc-1', { remove: ['source'] });
for await (const d of docs.list('support-articles', { docIdPrefix: 'doc-' })) console.log(d.doc_id);
await docs.delete('support-articles', 'doc-1');
await docs.deleteMany('support-articles', { doc_ids: ['doc-2', 'doc-3'] });
await docs.deleteMany('support-articles', { filter: { field: 'year', op: 'lt', value: 2020 } });

const hits = await client.search('support-articles', {
  query: 'How do I rotate a key?',
  top_k: 10,
  filter: { and: [{ field: 'source', op: 'eq', value: 'docs' }, { field: 'year', op: 'gte', value: 2025 }] },
  include: ['metadata', 'text', 'explanation'],
});
await client.search('support-articles', 'rotate key'); // a plain query

const idx = client.index('support-articles'); // calls bound to one index
await idx.search('rotate key');
await idx.documents.get('doc-1');
await idx.ingest(myDocuments);
```

Document ids are percent-encoded in paths, so ids like `'a/b c'` work. The ids `.` and `..`
cannot be carried in a URL path (URL parsers remove them, even percent-encoded), so the
single-document calls refuse them; reach such documents with `upsert`, `list` and `deleteMany`.
`upsert`, `put` and `deleteMany` start an [operation](#operations).

## Operations

Writes to an index run in the background as operations. `upsert` (up to the model's
`max_documents_per_batch` documents), `put` and `deleteMany` return an `Operation`:

- With `wait: N` (0–60 seconds), the server holds the request until the operation finishes or
  `N` seconds pass. A finished operation comes back with status 200, a running one with 202 (and
  `Location` and `Retry-After`). Without `wait`, `upsert` and `deleteMany` return at once and
  `put` waits up to 30 seconds.
- A finished operation of at most 100 items carries its `items` inline.

```ts
import { isFinished } from 'breadbowl';

let op = await client.indexes.documents.upsert('support-articles', documents, { wait: 10 });
op.meta.status; // 200 (finished) or 202 (still running)
if (!isFinished(op)) op = await client.operations.wait(op, { timeoutMs: 10 * 60_000 });

op.counts; // { total, pending, upserted, unchanged, deleted, not_found, failed, cancelled }
const failed = await client.operations.failedItems(op); // inline items, or listItems({ status: 'failed' })
for (const item of failed) console.log(item.position, item.doc_id, item.error?.code);

await client.operations.throwIfFailed(op); // OperationFailedError with .failedItems, or the operation
await client.operations.wait(op.id, { throwOnFailure: true }); // the same, while waiting
```

`operations.wait(op | id, options)`:

- Pass the operation a call returned and its `Retry-After` is honoured before the first poll.
- Each poll is a long-poll (`Prefer: wait=N`), held open on the server for up to 60 seconds, so
  the operation is seen as soon as it finishes. `longPoll: false` uses plain polls that follow
  `Retry-After`, or back off from `pollIntervalMs` (1 s) to `maxPollIntervalMs` (10 s).
- `timeoutMs` (default: none) throws `OperationWaitTimeoutError` with the operation as last seen;
  the operation keeps running on the server. `signal` aborts the wait.

Also: `operations.get(id, { wait })`, `operations.list({ index, status })`,
`operations.listItems(id, { status })` and `operations.cancel(id)` (a finished operation answers
`OperationFinishedError`). `isSuccessful(op)` is true when it completed with no failed items.

## Bulk ingest

`client.ingest(index, documents, options)` loads any number of documents: an array, any
iterable, or an async iterable (a stream, a generator reading a file or a database cursor).

```ts
const result = await client.ingest('support-articles', readDocuments(), {
  concurrency: 4, // operations in flight (default 4)
  onProgress: (p) => console.log(p.event, p.batch.number, p.completed, p.counts),
  signal: controller.signal,
});
result.counts; // { upserted, unchanged, failed }
result.failed; // [{ position, docId, operationId, error }] in input order
result.inputTokens;
```

- **Batches** hold at most the model's `max_documents_per_batch` documents and
  `max_batch_request_bytes` UTF-8 bytes of JSON, read from the index's model (1000 and 32 MiB if
  they cannot be read; pass `limits` to skip the lookup). `batchSize` and `maxBatchBytes` lower
  them. Batches are submitted in input order. A repeated `doc_id` starts a new batch, which is not
  sent while the batch with the earlier version is in flight, so the input's last version wins.
- **Idempotency**: each batch is sent with `Idempotency-Key: ingest-<SHA-256 of the index and the
  batch>` (Web Crypto when available, a portable SHA-256 otherwise). Running the same ingest
  again, or resuming it, returns the operations already created instead of creating new ones.
- **Failures**: documents the API rejects are reported by input position. Documents over
  `max_document_bytes` or `max_chunks_per_document` are not sent; they are reported with
  `operationId: null` and the code `document_too_large` or `too_many_chunks`. A request that
  fails after its retries, a failed or cancelled operation, a throwing callback, invalid input or
  an abort stops the ingest with `IngestError` (`cause`, `result`, `checkpoint`); operations
  already submitted keep running. A full queue (`queue_full`) is waited out, up to 10 more times.
- **Checkpoints**: `onCheckpoint` is called, in order and awaited, each time the first
  `position` documents of the input are done. Store the checkpoint anywhere (it is plain JSON) and
  pass it as `resumeFrom` with the same input to continue: done documents are skipped and the
  remaining batches are identical, with the same idempotency keys.

```ts
// Any runtime: keep the checkpoint where you like.
const saved = localStorage.getItem('ingest');
await client.ingest('support-articles', docs, {
  resumeFrom: saved ? JSON.parse(saved) : null,
  onCheckpoint: (c) => localStorage.setItem('ingest', JSON.stringify(c)),
});
```

On Node, `breadbowl/node` reads JSONL files and keeps the checkpoint in a file:

```ts
import { ingestJsonl, readJsonl, FileCheckpoint } from 'breadbowl/node';

// One {"doc_id", "text", "metadata"} object per line. Run it again after a crash or Ctrl-C and
// it continues from docs.jsonl.checkpoint.json.
const result = await ingestJsonl(client, 'support-articles', 'docs.jsonl', { concurrency: 8 });

for await (const doc of readJsonl('docs.jsonl')) { /* ... */ } // streaming reader
const checkpoint = new FileCheckpoint('state.json');           // load(), save(c), clear()
```

## Precomputed vectors

Vectors computed on your own machine with the `breadbowl-embed` library can be searched with and
stored, so the text does not have to be sent. They must be in the index's representation
(`index.representation.id`); the API rejects others with `RepresentationMismatchError`.

```ts
import { queryVectors, precomputedChunk } from 'breadbowl';

const index = await client.indexes.get('support-articles');
const representation_id = index.representation.id;

// routing and value are [slots, dim]: number[][], an array of Float32Array rows, a decoded
// tensor, { data: Float32Array, shape: [16, 256] }, or a contract tensor.
await client.search('support-articles', {
  query: queryVectors({ routing, value, representation_id }),
  top_k: 10,
});

await client.indexes.documents.upsert('support-articles', {
  representation_id,
  documents: [
    {
      doc_id: 'doc-9',
      text: 'Optional: stored if the index keeps text.',
      chunks: [precomputedChunk({ routing, value, char_start: 0, char_end: 42, token_count: 11 })],
    },
  ],
});
```

Vectors are sent as float16 base64 by default, which is what an index stores; pass
`{ dtype: 'float32' }` or `{ encoding: 'float' }` as the second argument for another form.
`encodeTensor(values, { shape, axes, dtype, encoding })` builds any tensor: values are rounded
half to even, and non-finite values or values outside the float16 range (|v| ≥ 65520) throw
`TensorEncodeError`. `ingest` takes documents with `chunks` too (pass `representation_id`).

## Pagination

```ts
const page = await client.indexes.list({ limit: 50 }); // first page
page.data; page.hasMore; page.nextCursor; page.requestId;
await page.nextPage();

for await (const index of client.indexes.list()) console.log(index.name); // every page
```

Every list works the same way: models, indexes, documents, operations, operation items and API
keys. Filters are kept on every page, and `signal` stops the iteration.

The contract guarantees that `next_cursor` is a string exactly when `has_more` is true. A server
that breaks this makes `nextPage()` throw `APIResponseError` instead of stopping silently.

## Models, API keys, organization and usage

```ts
await client.models.list();
const model = await client.models.get('breadbowl-embed'); // limits, representation, search profiles

const key = await client.apiKeys.create({ name: 'ingest worker', scopes: ['indexes:read', 'indexes:write'] });
key.secret; // shown only once
await client.apiKeys.update(key.id, { rate_limits: { requests_per_minute: 60 } });
await client.apiKeys.rotate(key.id, { grace_period_seconds: 3600 }); // a new secret; the old one works for an hour
await client.apiKeys.revoke(key.id);

await client.organization.get();
const usage = await client.usage.summary(); // this period's meters, storage, limits and what remains
await client.usage.daily({ start: '2026-12-01', end: new Date(), groupBy: 'index' });
```

`client.health.live()` and `client.health.ready()` call the unauthenticated probes.

## Offsets are code points

Token `start`/`end` and chunk `char_start`/`char_end` count Unicode code points. JavaScript
strings index UTF-16 code units, so `text.slice(start, end)` is wrong once the text contains an
emoji or another character outside the BMP. Use the helpers:

```ts
import { CodePointIndex, tokenSpans, sliceCodePoints } from 'breadbowl';

const idx = new CodePointIndex(text);      // build once per text
idx.slice(hit.char_start!, hit.char_end!); // the hit's chunk of your own copy of the document
tokenSpans(text, tokens);                  // merged: [{ start, end, utf16Start, utf16End, text, positions, tokens }]
```

### Tokens, offsets and spans

A character can be split across byte-level tokens; an emoji is 4 UTF-8 bytes, for example.

- The token that ends inside the character shows only what precedes it (possibly `''`).
- The token that completes the character shows the whole character.
- Both report the whole character's offsets, so the offsets of neighbouring tokens can overlap
  without being identical (`[4, 6)` and `[5, 6)`).

A token's `text` is a display string: the tokens' texts concatenate to the decoded text. Its
offsets are not, because they may overlap a neighbour's.

`tokenSpans`, `querySpans()` and `documentSpans()` merge overlapping offsets into one span: the
union range, the summed weight, and every token position. The spans never overlap, and for a
complete tokenization they tile the text; a truncated text is tiled up to the cut. **Highlight
with these merged spans**, never with per-token offsets. Per-token weights stay unmerged in
`queryTokens` and `documentTokens`.

`mergeOffsetRanges` applies the same rule to your own ranges. Stored chunks are different: with
`overlap_tokens` they overlap by design, and the SDK never merges them.

## Explaining a score

```ts
import { tokenAttribution, explanationScores } from 'breadbowl';

const query = 'refund policy';
const doc = 'Refunds accepted.';
const res = await client.rerank({ query, documents: [doc], explain: true, include_attention: true, attention_heads: 'mean' });
const r = res.results[0]!;
const att = tokenAttribution(r.explanation!, {
  query: res.query, document: r.encoding, scoring: res.scoring, queryText: query, documentText: doc,
});
att.total;        // = r.score (explanation tensors are always float32)
att.querySpans(); // merged, non-overlapping: [{ start, end, text, weight, positions }]
att.documentSpans();
att.slotPairs;    // [16][16] share of the score per (query slot, document slot)
explanationScores(r.explanation!, res.scoring); // { routingScore, valueScore, score } recomputed
```

How it is computed:

1. Each query slot's share of the score is
   `s[i] = (routing_weight · routing_contribution[i] + value_weight · value_slot_cosine[i]) / slots`.
2. `s[i]` is spread over document slots by `value_attention` (`coupling: 'value'`), by
   `softmax(slot_similarity / tau_k)` (`'routing'`), or by both (`'score'`, the default).
3. Slot→token attention carries the shares to tokens. Each side sums to the score.

Search can explain hits too (`include: ['explanation', 'attention']`); it gives only the query
side, because an index keeps no document attention. Its scoring parameters are the index's
`search_profile.scoring`.

## Scoring locally

Score queries against documents on your own machine, from their slot vectors, without a request
per pair. For example, a feed that carries each item's vectors can be scored against standing
queries as items arrive. The scorer computes the formula of the contract's `ScoringParameters`.
[`conformance/scoring.json`](https://github.com/BreadBowlAI/breadbowl-embed/blob/main/conformance/scoring.json)
pins its results, the library's `breadbowl_embed.score` computed in float64. Every implementation
must be within 1e-5 of them. This scorer reads float32 and computes in float64, and is within 2e-8;
the library's own float32 scoring is within 1.2e-7.

Code that only scores stored vectors can import `breadbowl/scoring` instead of `breadbowl`. That
entry holds the scorer and int8 storage, with no HTTP client, network or Node code; minified, it is
about 10 KB. The package root exports the same names.

```ts
import { MODEL_DEFAULTS, Scorer, documentMatrix, queryMatrix, stackSlots } from 'breadbowl';

// The model's dimensions and scoring parameters, from the Models API...
const model = await client.models.get('breadbowl-embed-v1.3');
const dims = model.representation.dimensions;
const scorer = new Scorer(model.scoring_defaults);
// ...or offline, for a model release this SDK version is tested against:
// const { dimensions: dims, scoring_defaults } = MODEL_DEFAULTS['breadbowl-embed-v1.3'];

const encode = async (input: string[], input_type: 'query' | 'document') =>
  stackSlots((await client.encode({ model: model.id, input, input_type, include: ['routing', 'value'] })).data, dims);
const queries = queryMatrix(await encode(['How do I rotate a key?'], 'query'), dims);
const documents = documentMatrix(await encode(texts, 'document'), dims);

scorer.pair(queries, 0, documents, 3);          // { routing, value, combined }; combined is the API's score
scorer.routing(queries, 0, documents, 3);       // the routing score alone, about half the work
const all = scorer.scoreAll(queries, documents); // Float64Arrays; pair (i, j) is at i * all.documents + j
```

- **Matrices.** `queryMatrix` and `documentMatrix` take float32 slots `{ routing, value }`, flat
  `[rows, slots, dim]` Float32Arrays (the layout of the library's encodings). `stackSlots` builds
  them from `encode` results, search hits with `encoding`, or stored chunks; float16 tensors, as
  an index stores documents, widen to float32 exactly. The matrices copy the
  vectors and L2-normalise what the formula needs: both slot kinds of a query, and the routing
  slots of a document. A document's value slots stay raw, because their magnitudes are part of
  the model. `concatMatrices` joins matrices of one kind.
- **Scoring parameters.** `new Scorer(scoring)` takes `ScoringParameters`: the model's
  `scoring_defaults`, an index's `search_profile.scoring`, or `MODEL_DEFAULTS[id].scoring_defaults`.
  `routing_aggregation` is `logmeanexp` or `max` (`ROUTING_AGGREGATIONS`), the two that public
  releases support.
- **Speed.** A scorer keeps its working buffers, so its code allocates nothing per pair. `pair`
  writes into `out` when you pass one. `routingAll` and `scoreAll` take
  `{ queryRows, documentRows, out }`. For v1.3 (16 slots of 256), one core of an AMD Ryzen 9 7950X3D
  with Node 24 scores about 45,000 pairs a second for routing alone and 22,000 for the full score.
  Compute routing for every pair, then the full score only where routing comes near your bar.
- **One representation.** Score only queries and documents of one representation (the same
  `representation.id`). Vectors carry no id, so the scorer cannot check this; keep the id next to
  them.

int8 storage holds a v1.3 document in 8,256 bytes instead of 32,768:

```ts
import { documentMatrixFromInt8, quantizeInt8 } from 'breadbowl';

const stored = quantizeInt8(slots, dims); // { layout: 'int8', routing, value, value_scale }
const documents = documentMatrixFromInt8(stored, dims);
```

Layout `int8` (`INT8_LAYOUT`) stores the bytes of the library's `Index(storage="int8")` and of IMX
feeds. Per vector, in float32, `scale = max|x| / 127` (1 for an all-zero vector) and
`q = round_half_even(x / scale)`. Routing keeps no scale, because it is compared by cosine;
`value_scale` holds one scale per value slot. `dequantizeInt8` reads the storage back as the
library does. A different quantization would be a new layout with a new name, and the readers
reject a layout they do not know. On the conformance vectors, int8 storage moves v1.3 scores by
at most 6.4e-4.

Wrong input throws:

- `TypeError` for a wrong type: a Float64Array or a plain array where a Float32Array is needed, or
  a document matrix where a query matrix is expected.
- `RangeError` for a wrong shape, dimension or row number, an unsupported routing aggregation or
  temperature, and a non-finite number. The message names the number's row, slot and index.

## Counters

Counters that grow without bound (`meters.input_tokens`, `meters.searches`, ...) are decimal
strings, so no precision is lost. Convert them with `parseCounter('50000000')` (a `bigint`), or
with `parseCounters(usage.meters)` for every counter at once.

## Errors

Non-2xx responses throw `APIStatusError` subclasses. Each one carries `status`, `code`,
`errorMessage`, `requestId`, `details`, `issues`, `retryAfter`, `headers` and `body`:

- 400 `BadRequestError`
- 401 `AuthenticationError` (`ApiKeyExpiredError`)
- 402 `PaymentRequiredError` (`InsufficientCreditError`)
- 403 `PermissionDeniedError` (`OrganizationSuspendedError`, `InsufficientScopeError`)
- 404 `NotFoundError`
- 409 `ConflictError` (`IndexNameConflictError`, `ModelUnavailableError`, `OperationFinishedError`, `ApiKeyRevokedError`, `IdempotencyRequestInProgressError`)
- 410 `GoneError` (`ModelRetiredError`)
- 413 `PayloadTooLargeError`
- 415 `UnsupportedMediaTypeError`
- 422 `UnprocessableEntityError` (`RequestValidationError`, `InvalidCursorError`, `UnsupportedModelError`, `ModelDeprecatedError`, `UnsupportedByModelError`, `UnsupportedSearchProfileError`, `UnsupportedFilterError`, `AttentionLimitExceededError`, `RepresentationMismatchError`, `InvalidVectorsError`, `QuotaExceededError`, `ScopeNotGrantableError`, `IdempotencyKeyReusedError`)
- 429 `RateLimitError` (`RateLimitExceededError`, `ConcurrencyLimitExceededError`, `QueueFullError`, `UsageLimitExceededError`)
- 503 `ServiceUnavailableError`
- other 5xx `InternalServerError`

An unknown `code` maps to its status class. Failures without a response throw
`APIConnectionError` or `APITimeoutError`. Aborting through your `signal` throws
`APIUserAbortError`. Operations add `OperationFailedError` and `OperationWaitTimeoutError`, and
`ingest` adds `IngestError`. All of them extend `BreadBowlError`.

```ts
import { QuotaExceededError, RequestValidationError } from 'breadbowl';

try {
  await client.indexes.documents.upsert('support-articles', documents);
} catch (err) {
  if (err instanceof QuotaExceededError) console.log(err.quota, err.limit, err.current, err.requested);
  else if (err instanceof RequestValidationError) for (const i of err.issues) console.log(i.path, i.message);
  else throw err;
}
```

`details` has a fixed shape per code: the contract's `x-error-details`, generated as
`ErrorDetailsByCode`. `err.detailsFor('quota_exceeded')?.limit` is typed, and the specific classes
have getters, for example `InsufficientScopeError.requiredScope`, `IndexNameConflictError.indexId`,
`ModelUnavailableError.reason`, `ModelRetiredError.replacement`,
`RepresentationMismatchError.expected` and `.received`, `QueueFullError.pendingItems`,
`UsageLimitExceededError.periodEnd` and `InsufficientCreditError.balanceUsd`.

## Retries, idempotency, timeouts

Defaults:

- `maxRetries: 2`
- exponential backoff with jitter, from 0.5 s up to 8 s
- `Retry-After` honoured up to `maxRetryWaitMs` (60 s); a longer one is thrown, not waited for
- `timeoutMs: 60000` per attempt; a request with `wait: N` gets at least `N` seconds plus 15

Every operation except the health probes is retried on:

- 429, except `usage_limit_exceeded` (the allowance resets next period)
- 500, 502, 503 and 504
- 409 `idempotency_request_in_progress`
- timeouts and network errors

402 `insufficient_credit` is never retried: add credit in the console, then send the request
again.

Every write carries an `Idempotency-Key` (a UUID unless you pass your own) and reuses it on every
retry, so a retried write is applied once. The read-only POSTs (`encode`, `rerank`, `tokenize`,
`search`) carry none. The API keeps keys for 24 hours; reusing one with a different body fails
with `IdempotencyKeyReusedError`.

Per call: `client.usage.summary({ signal, timeoutMs, maxRetries, headers })`. Writes also take
`{ idempotencyKey }`, and the calls that start an operation `{ wait }`.

Every result has non-enumerable properties, so `JSON.stringify` leaves them out:

- `requestId`
- `meta`: `status`, `headers`, `requestId`, `idempotencyKey`, `idempotentReplayed` and `retryAfter`

Pass `fetch` to use a custom implementation (proxies, tests, instrumentation).

## Browser use

In a browser, send requests to your own server, which adds the key:

```ts
const client = new BreadBowl({ apiKey: null, baseURL: '/api/bb' }); // your proxy forwards /api/bb/v1/...
```

With `apiKey: null` no `Authorization` header is sent. The main entry point uses only web APIs
(`fetch`, `AbortController`, `TextEncoder`, `atob`/`btoa`, and `crypto.subtle` and
`Float16Array` when present), so it works with any bundler; `breadbowl/node` is the only
part that needs Node. The client refuses an API key in a page unless
`dangerouslyAllowBrowser: true`, and never reads `BREADBOWL_API_KEY` or `BREADBOWL_BASE_URL`
there.

## Development

The package has its own lockfile (`pnpm-lock.yaml`); use pnpm (the version is pinned in
`packageManager`) and Node.js 22.12 or newer for the development tools (the published package
itself runs on Node 18+). The OpenAPI contract is `../openapi/bb-embed.v1.yaml`
(`sdks/openapi/` in the repository), shared with the Python SDK in `../python`. From this
directory (`sdks/typescript`):

```bash
pnpm install --frozen-lockfile
pnpm run generate       # types (openapi-typescript) + shared fixtures for both SDKs, from the contract
pnpm run generate:check
pnpm run build && pnpm run typecheck && pnpm run lint && pnpm run test
npm pack --dry-run      # what would be published: dist/, README.md, CHANGELOG.md, LICENSE, package.json
```

`typecheck` checks `src/` against browser-only libraries, without Node types, so the library
cannot use Node APIs by accident (`src/node.ts`, the Node entry point, is checked separately).

`test/contract.test.ts` validates every contract example and every SDK-built request against the
spec with ajv, and asserts that the generated types and fixtures are current.
`test/requests.test.ts` checks every operation's method, path, query and headers against the
fixtures. `test/browser.test.ts` bundles the SDK for the browser and runs it with web globals
only.

The tests use a scripted mock `fetch`; the global `fetch` is replaced so that any real network
request fails the test.
