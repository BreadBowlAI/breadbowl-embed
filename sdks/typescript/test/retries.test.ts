// Bounded retries, Retry-After, idempotency keys across retries, timeouts and aborts.
import { describe, expect, it } from 'vitest';
import {
  APIConnectionError,
  APITimeoutError,
  APIUserAbortError,
  ConcurrencyLimitExceededError,
  IdempotencyKeyReusedError,
  InsufficientCreditError,
  InternalServerError,
  QueueFullError,
  RateLimitExceededError,
  RequestValidationError,
  ServiceUnavailableError,
  UsageLimitExceededError,
  parseRetryAfter,
  type FetchLike,
} from '../src/index.js';
import { MockServer, connectionRefused, errorBody, example, makeClient } from './helpers.js';
import { INDEX_ID, deleteDocumentResponse, deleteIndexResponse, runningOperation } from './samples.js';

const RATE = errorBody('rate_limit_exceeded');
const INTERNAL = errorBody('internal_error');
const UNAVAILABLE = errorBody('service_unavailable');
const QUERY = { input: 'q', input_type: 'query' } as const;

describe('Retry-After', () => {
  it('parses seconds and HTTP dates', () => {
    expect(parseRetryAfter('7')).toBe(7);
    expect(parseRetryAfter(' 0 ')).toBe(0);
    expect(parseRetryAfter('Wed, 21 Oct 2015 07:28:00 GMT')).toBe(0);
    const future = new Date(Date.now() + 30_000).toUTCString();
    expect(parseRetryAfter(future)).toBeGreaterThanOrEqual(28);
    expect(parseRetryAfter(future)).toBeLessThanOrEqual(30);
    expect(parseRetryAfter('soon')).toBeNull();
    expect(parseRetryAfter('-1')).toBeNull();
    expect(parseRetryAfter(null)).toBeNull();
  });

  it('429 honours Retry-After then succeeds', async () => {
    const server = new MockServer().add(RATE, 429, { 'Retry-After': '2' }).add(example('encode'));
    const res = await makeClient(server).encode(QUERY);
    expect(server.sleeps).toEqual([2000]);
    expect(res.requestId).toBe('req-test-1');
  });

  it('a Retry-After beyond maxRetryWaitMs is thrown, not waited for', async () => {
    const server = new MockServer().add(RATE, 429, { 'Retry-After': '600' });
    const err = await makeClient(server).usage.summary().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(RateLimitExceededError);
    expect((err as RateLimitExceededError).retryAfter).toBe(600);
    expect(server.sleeps).toEqual([]);
  });

  it('maxRetryWaitMs is configurable', async () => {
    const server = new MockServer().add(RATE, 429, { 'Retry-After': '600' }).add(example('getUsage'));
    await makeClient(server, { maxRetryWaitMs: 600_000 }).usage.summary();
    expect(server.sleeps).toEqual([600_000]);
  });
});

describe('what is retried', () => {
  it.each([
    ['rate_limit_exceeded', RateLimitExceededError],
    ['concurrency_limit_exceeded', ConcurrencyLimitExceededError],
    ['queue_full', QueueFullError],
  ] as const)('429 %s is retried', async (code, Cls) => {
    const server = new MockServer().add(errorBody(code), 429, { 'Retry-After': '1' }).add(example('getUsage'));
    await makeClient(server).usage.summary();
    expect(server.requests).toHaveLength(2);
    const again = new MockServer().add(errorBody(code), 429).add(errorBody(code), 429).add(errorBody(code), 429);
    await expect(makeClient(again).usage.summary()).rejects.toBeInstanceOf(Cls);
    expect(again.requests).toHaveLength(3);
  });

  it('usage_limit_exceeded is not retried (it resets next period)', async () => {
    const server = new MockServer().add(errorBody('usage_limit_exceeded'), 429, { 'Retry-After': '86400' });
    const err = await makeClient(server).encode(QUERY).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(UsageLimitExceededError);
    expect((err as UsageLimitExceededError).retryAfter).toBe(86400);
    expect(server.requests).toHaveLength(1);
  });

  it('insufficient_credit (402) is not retried', async () => {
    const body = errorBody('insufficient_credit'); // the contract's example
    const server = new MockServer().add(body, 402);
    const err = await makeClient(server).encode(QUERY).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(InsufficientCreditError);
    expect((err as InsufficientCreditError).status).toBe(402);
    expect((err as InsufficientCreditError).balanceUsd).toBe((body.error.details as { balance_usd: string }).balance_usd);
    expect(server.requests).toHaveLength(1);
  });

  it.each([500, 502, 503, 504])('%i is retried, for reads and writes', async (status) => {
    const server = new MockServer()
      .add(INTERNAL, status)
      .add(example('getIndex'))
      .add(INTERNAL, status)
      .add(example('searchIndex'))
      .add(INTERNAL, status)
      .add(deleteIndexResponse());
    const c = makeClient(server);
    await c.indexes.get(INDEX_ID);
    await c.search(INDEX_ID, 'q');
    await c.indexes.delete(INDEX_ID);
    expect(server.requests).toHaveLength(6);
  });

  it.each([400, 401, 403, 404, 409, 410, 413, 415, 422])('%i is not retried', async (status) => {
    const server = new MockServer().add({ error: { code: 'x', message: 'no' } }, status);
    await expect(makeClient(server).usage.summary()).rejects.toThrow();
    expect(server.requests).toHaveLength(1);
  });

  it('422 keeps its issues and is not retried', async () => {
    const server = new MockServer().add(errorBody('validation_error'), 422);
    const err = await makeClient(server).indexes.documents.upsert(INDEX_ID, [{ doc_id: 'd', text: 't' }]).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(RequestValidationError);
    expect(server.requests).toHaveLength(1);
  });

  it('idempotency_key_reused is not retried', async () => {
    const server = new MockServer().add(errorBody('idempotency_key_reused'), 422);
    await expect(makeClient(server).indexes.create({ name: 'n' }, { idempotencyKey: 'k' })).rejects.toBeInstanceOf(IdempotencyKeyReusedError);
    expect(server.requests).toHaveLength(1);
  });

  it('gives up after maxRetries with jittered exponential backoff', async () => {
    const server = new MockServer().add(UNAVAILABLE, 503).add(UNAVAILABLE, 503).add(UNAVAILABLE, 503);
    await expect(makeClient(server).models.list()).rejects.toBeInstanceOf(ServiceUnavailableError);
    expect(server.requests).toHaveLength(3);
    expect(server.sleeps).toHaveLength(2);
    expect(server.sleeps[0]).toBeGreaterThanOrEqual(250);
    expect(server.sleeps[0]).toBeLessThanOrEqual(500);
    expect(server.sleeps[1]).toBeGreaterThanOrEqual(500);
    expect(server.sleeps[1]).toBeLessThanOrEqual(1000);
  });

  it('backoff is capped', async () => {
    const server = new MockServer();
    for (let i = 0; i < 9; i++) server.add(INTERNAL, 500);
    await expect(makeClient(server, { maxRetries: 8 }).usage.summary()).rejects.toBeInstanceOf(InternalServerError);
    expect(server.sleeps).toHaveLength(8);
    for (const ms of server.sleeps) expect(ms).toBeLessThanOrEqual(8000);
    expect(server.sleeps[7]).toBeGreaterThanOrEqual(4000);
  });

  it('maxRetries per client and per request', async () => {
    const none = new MockServer().add(UNAVAILABLE, 503);
    await expect(makeClient(none, { maxRetries: 0 }).usage.summary()).rejects.toBeInstanceOf(ServiceUnavailableError);
    expect(none.requests).toHaveLength(1);
    const perRequest = new MockServer().add(UNAVAILABLE, 503);
    await expect(makeClient(perRequest).usage.summary({ maxRetries: 0 })).rejects.toBeInstanceOf(ServiceUnavailableError);
    expect(perRequest.requests).toHaveLength(1);
    const more = new MockServer().add(UNAVAILABLE, 503).add(UNAVAILABLE, 503).add(UNAVAILABLE, 503).add(example('getUsage'));
    await makeClient(more).usage.summary({ maxRetries: 3 });
    expect(more.requests).toHaveLength(4);
  });

  it('health probes are never retried', async () => {
    const server = new MockServer().add(UNAVAILABLE, 503);
    await expect(makeClient(server).health.live()).rejects.toBeInstanceOf(ServiceUnavailableError);
    expect(server.requests).toHaveLength(1);
  });
});

describe('idempotency keys', () => {
  it('mutations reuse one Idempotency-Key across retries', async () => {
    const server = new MockServer()
      .add(INTERNAL, 500)
      .fail(connectionRefused())
      .add(UNAVAILABLE, 503)
      .add(example('createIndex', 201), 201);
    const index = await makeClient(server, { maxRetries: 3 }).indexes.create({ name: 'production' });
    const keys = new Set(server.requests.map((r) => r.headers.get('idempotency-key')));
    expect(server.requests).toHaveLength(4);
    expect(keys.size).toBe(1);
    expect(keys.has(index.meta.idempotencyKey)).toBe(true);
    // The body is identical across attempts too, as the key requires.
    expect(new Set(server.requests.map((r) => r.rawBody)).size).toBe(1);
  });

  it('each mutation call gets a fresh key', async () => {
    const server = new MockServer().add(deleteDocumentResponse()).add(deleteDocumentResponse());
    const c = makeClient(server);
    await c.indexes.documents.delete(INDEX_ID, 'd');
    await c.indexes.documents.delete(INDEX_ID, 'd');
    expect(server.requests[0]!.headers.get('idempotency-key')).not.toBe(server.requests[1]!.headers.get('idempotency-key'));
  });

  it('a caller key is sent as given', async () => {
    const server = new MockServer().add(runningOperation(), 202);
    const op = await makeClient(server).indexes.documents.upsert(INDEX_ID, [{ doc_id: 'd', text: 't' }], {
      idempotencyKey: 'nightly-2026-12-03',
    });
    expect(server.last.headers.get('idempotency-key')).toBe('nightly-2026-12-03');
    expect(op.meta.idempotencyKey).toBe('nightly-2026-12-03');
  });

  it('idempotency_request_in_progress is retried with the same key (backoff without Retry-After)', async () => {
    const server = new MockServer().add(errorBody('idempotency_request_in_progress'), 409).add(deleteIndexResponse());
    await makeClient(server).indexes.delete(INDEX_ID, { idempotencyKey: 'k1' });
    expect(server.requests.map((r) => r.headers.get('idempotency-key'))).toEqual(['k1', 'k1']);
    expect(server.sleeps).toHaveLength(1);
  });

  it('idempotency_request_in_progress honours Retry-After', async () => {
    const server = new MockServer()
      .add(errorBody('idempotency_request_in_progress'), 409, { 'Retry-After': '3' })
      .add(example('upsertDocuments'));
    await makeClient(server).indexes.documents.upsert(INDEX_ID, [{ doc_id: 'd', text: 't' }], { idempotencyKey: 'fixed' });
    expect(server.sleeps).toEqual([3000]);
    expect(server.requests.map((r) => r.headers.get('idempotency-key'))).toEqual(['fixed', 'fixed']);
  });

  it('reads carry no key', async () => {
    const server = new MockServer().add(INTERNAL, 500).add(example('getIndex'));
    await makeClient(server).indexes.get(INDEX_ID);
    expect(server.requests.map((r) => r.headers.get('idempotency-key'))).toEqual([null, null]);
  });
});

describe('connections, timeouts and aborts', () => {
  it('connection failures are retried', async () => {
    const server = new MockServer().fail(connectionRefused()).fail(new TypeError('fetch failed')).add(example('encode'));
    await makeClient(server).encode(QUERY);
    expect(server.requests).toHaveLength(3);
  });

  it('a connection failure is thrown after the retries are spent', async () => {
    const server = new MockServer().fail(new TypeError('a')).fail(new TypeError('b')).fail(new TypeError('c'));
    const err = await makeClient(server).encode(QUERY).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(APIConnectionError);
    expect((err as Error).cause).toBeInstanceOf(TypeError);
    expect(server.requests).toHaveLength(3);
  });

  const hanging = (): { fetch: FetchLike; calls: () => number } => {
    let calls = 0;
    return {
      fetch: (_url, init) => {
        calls += 1;
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => {
            reject(new DOMException('aborted', 'AbortError'));
          });
        });
      },
      calls: () => calls,
    };
  };

  it('times out per attempt, and retries timeouts', async () => {
    const h = hanging();
    const c = makeClient(new MockServer(), { fetch: h.fetch, timeoutMs: 20, maxRetries: 1 });
    const err = await c.encode(QUERY).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(APITimeoutError);
    expect(err).toBeInstanceOf(APIConnectionError);
    expect(h.calls()).toBe(2);
  });

  it('per-request timeoutMs wins', async () => {
    const h = hanging();
    const c = makeClient(new MockServer(), { fetch: h.fetch, timeoutMs: 60_000, maxRetries: 0 });
    const started = Date.now();
    await expect(c.usage.summary({ timeoutMs: 20 })).rejects.toBeInstanceOf(APITimeoutError);
    expect(Date.now() - started).toBeLessThan(5_000);
  });

  it('a caller abort is never retried', async () => {
    const controller = new AbortController();
    const server = new MockServer();
    const fetchThatAborts: FetchLike = (url, init) => {
      controller.abort();
      return server.fetch(url, init);
    };
    server.add(UNAVAILABLE, 503);
    const c = makeClient(server, { fetch: fetchThatAborts });
    await expect(c.usage.summary({ signal: controller.signal })).rejects.toBeInstanceOf(APIUserAbortError);
    await expect(c.usage.summary({ signal: controller.signal })).rejects.toBeInstanceOf(APIUserAbortError);
    expect(server.requests).toHaveLength(1);
  });

  it('an abort during a hanging request rejects promptly', async () => {
    const h = hanging();
    const controller = new AbortController();
    const c = makeClient(new MockServer(), { fetch: h.fetch });
    const pending = c.usage.summary({ signal: controller.signal });
    setTimeout(() => {
      controller.abort(new Error('user stop'));
    }, 5);
    const err = await pending.catch((e: unknown) => e);
    expect(err).toBeInstanceOf(APIUserAbortError);
    expect(h.calls()).toBe(1);
  });

  it('an abort during the backoff sleep stops retrying', async () => {
    const controller = new AbortController();
    const server = new MockServer().add(UNAVAILABLE, 503).add(example('getUsage'));
    const c = makeClient(server);
    c._sleep = () => {
      controller.abort();
      return Promise.reject(new APIUserAbortError('request aborted'));
    };
    await expect(c.usage.summary({ signal: controller.signal })).rejects.toBeInstanceOf(APIUserAbortError);
    expect(server.requests).toHaveLength(1);
  });

  it('a Prefer wait stretches the attempt timeout past the wait', async () => {
    let seen: AbortSignal | undefined;
    const server = new MockServer().add(example('upsertDocuments'));
    const slow: FetchLike = async (url, init) => {
      seen = init.signal ?? undefined;
      await new Promise((r) => setTimeout(r, 50));
      return server.fetch(url, init);
    };
    // A 10 ms client timeout, but the request asked the server to wait up to 1 s.
    const c = makeClient(server, { fetch: slow, timeoutMs: 10, maxRetries: 0 });
    const op = await c.indexes.documents.upsert(INDEX_ID, [{ doc_id: 'd', text: 't' }], { wait: 1 });
    expect(op.status).toBe('completed');
    expect(seen?.aborted).toBe(false);
  });
});
