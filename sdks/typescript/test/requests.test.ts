// Every operation: method, path, query, headers and body, checked against the contract fixtures,
// and the parsed result.
import { describe, expect, it } from 'vitest';
import { BreadBowl, BreadBowlError, DEFAULT_BASE_URL, OPERATIONS, Page, VERSION } from '../src/index.js';
import { API_KEY, BASE_URL, FIXTURES, MockServer, example, makeClient } from './helpers.js';
import {
  INDEX_ID,
  KEY_ID,
  OP_ID,
  apiKey,
  completedOperation,
  createdApiKey,
  dailyUsage,
  deleteDocumentResponse,
  deleteIndexResponse,
  documentSummary,
  operationItems,
  page,
  readinessNotReady,
  runningOperation,
  tokenizeResponse,
} from './samples.js';

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

interface Case {
  operation: keyof typeof OPERATIONS;
  run: (c: BreadBowl) => PromiseLike<any>;
  status?: number;
  response: any;
  path: string;
  query?: Record<string, string>;
  body?: any;
  prefer?: string;
  check: (r: any) => void;
}

const req = (name: string): any => FIXTURES.operations[name]!.request_examples.example;

const CASES: Case[] = [
  {
    operation: 'getHealth',
    run: (c) => c.health.live(),
    response: example('getHealth'),
    path: '/healthz',
    check: (r) => expect(r.ok).toBe(true),
  },
  {
    operation: 'getReadiness',
    run: (c) => c.health.ready(),
    response: example('getReadiness'),
    path: '/readyz',
    check: (r) => expect(r.models[0].ready).toBe(true),
  },
  {
    operation: 'listModels',
    run: (c) => c.models.list({ limit: 5 }),
    response: page([example('getModel')]),
    path: '/v2/models',
    query: { limit: '5' },
    check: (p: Page<any>) => {
      expect(p).toBeInstanceOf(Page);
      expect(p.data[0].representation.dimensions.slots).toBe(16);
      expect(p.hasMore).toBe(false);
    },
  },
  {
    operation: 'getModel',
    run: (c) => c.models.get('breadbowl-embed'),
    response: example('getModel'),
    path: '/v2/models/breadbowl-embed',
    check: (m) => expect(m.limits.max_documents_per_batch).toBe(1000),
  },
  {
    operation: 'encode',
    run: (c) => c.encode(req('encode')),
    response: example('encode'),
    path: '/v2/encode',
    body: req('encode'),
    check: (r) => expect(r.data[0].routing.shape).toEqual([16, 256]),
  },
  {
    operation: 'rerank',
    run: (c) => c.rerank(req('rerank')),
    response: example('rerank'),
    path: '/v2/rerank',
    body: req('rerank'),
    check: (r) => expect(r.results.map((x: any) => x.id)).toEqual([null, 'refunds']),
  },
  {
    operation: 'tokenize',
    run: (c) => c.tokenize({ input: ['Keys rotate'], input_type: 'document', include_tokens: true }),
    response: tokenizeResponse(),
    path: '/v2/tokenize',
    body: { input: ['Keys rotate'], input_type: 'document', include_tokens: true },
    check: (r) => expect(r.data[0].untruncated_token_count).toBe(4),
  },
  {
    operation: 'listIndexes',
    run: (c) => c.indexes.list({ name: 'support-articles', limit: 1 }),
    response: page([example('getIndex')], 'c1'),
    path: '/v2/indexes',
    query: { name: 'support-articles', limit: '1' },
    check: (p: Page<any>) => {
      expect(p.hasMore).toBe(true);
      expect(p.nextCursor).toBe('c1');
    },
  },
  {
    operation: 'createIndex',
    run: (c) => c.indexes.create(req('createIndex')),
    status: 201,
    response: example('createIndex', 201),
    path: '/v2/indexes',
    body: req('createIndex'),
    check: (r) => expect(r.id).toBe(INDEX_ID),
  },
  {
    operation: 'getIndex',
    run: (c) => c.indexes.get('support-articles'),
    response: example('getIndex'),
    path: '/v2/indexes/support-articles',
    check: (r) => expect(r.model_status).toBe('served'),
  },
  {
    operation: 'updateIndex',
    run: (c) => c.indexes.update({ id: INDEX_ID }, { name: 'kb', labels: { team: 'support' } }),
    response: example('getIndex'),
    path: `/v2/indexes/${INDEX_ID}`,
    body: { name: 'kb', labels: { team: 'support' } },
    check: (r) => expect(r.name).toBe('support-articles'),
  },
  {
    operation: 'deleteIndex',
    run: (c) => c.indexes.delete('support-articles'),
    response: deleteIndexResponse(),
    path: '/v2/indexes/support-articles',
    check: (r) => expect(r.deleted).toBe(true),
  },
  {
    operation: 'listDocuments',
    run: (c) => c.indexes.documents.list('kb', { docIdPrefix: 'doc-', limit: 50 }),
    response: page([documentSummary('doc-1')]),
    path: '/v2/indexes/kb/documents',
    query: { doc_id_prefix: 'doc-', limit: '50' },
    check: (p: Page<any>) => expect(p.data[0].doc_id).toBe('doc-1'),
  },
  {
    operation: 'upsertDocuments',
    run: (c) => c.indexes.documents.upsert('kb', req('upsertDocuments').documents, { wait: 10 }),
    response: example('upsertDocuments'),
    path: '/v2/indexes/kb/documents',
    body: req('upsertDocuments'),
    prefer: 'wait=10',
    check: (r) => expect(r.counts.failed).toBe(1),
  },
  {
    operation: 'deleteDocuments',
    run: (c) => c.indexes.documents.deleteMany('kb', { filter: { field: 'source', op: 'eq', value: 'docs' } }),
    status: 202,
    response: runningOperation({ type: 'documents.delete' }),
    path: '/v2/indexes/kb/documents/delete',
    body: { filter: { field: 'source', op: 'eq', value: 'docs' } },
    check: (r) => expect(r.status).toBe('running'),
  },
  {
    operation: 'getDocument',
    run: (c) => c.indexes.documents.get('kb', 'a/b c', { include: ['chunks', 'text'], encodingFormat: 'float', dtype: 'float32' }),
    response: example('getDocument'),
    path: '/v2/indexes/kb/documents/a%2Fb%20c',
    query: { include: 'chunks,text', encoding_format: 'float', dtype: 'float32' },
    check: (r) => expect(r.chunks[0].char_end).toBe(70),
  },
  {
    operation: 'putDocument',
    run: (c) => c.indexes.documents.put('kb', 'doc-1', { text: 'Keys rotate.', metadata: { year: 2026 } }),
    response: completedOperation(),
    path: '/v2/indexes/kb/documents/doc-1',
    body: { text: 'Keys rotate.', metadata: { year: 2026 } },
    check: (r) => expect(r.status).toBe('completed'),
  },
  {
    operation: 'updateDocument',
    run: (c) => c.indexes.documents.update('kb', 'doc-1', { metadata: { year: 2027 }, remove: ['draft'] }),
    response: example('getDocument'),
    path: '/v2/indexes/kb/documents/doc-1',
    body: { metadata: { year: 2027 }, remove: ['draft'] },
    check: (r) => expect(r.doc_id).toBe('doc-1'),
  },
  {
    operation: 'deleteDocument',
    run: (c) => c.indexes.documents.delete('kb', 'doc-1'),
    response: deleteDocumentResponse(),
    path: '/v2/indexes/kb/documents/doc-1',
    check: (r) => expect(r.chunk_count).toBe(1),
  },
  {
    operation: 'searchIndex',
    run: (c) => c.search('support-articles', req('searchIndex')),
    response: example('searchIndex'),
    path: '/v2/indexes/support-articles/search',
    body: req('searchIndex'),
    check: (r) => expect(r.results[0].doc_id).toBe('doc-1'),
  },
  {
    operation: 'listOperations',
    run: (c) => c.operations.list({ index: 'kb', status: 'running', limit: 10 }),
    response: page([runningOperation()]),
    path: '/v2/operations',
    query: { index: 'kb', status: 'running', limit: '10' },
    check: (p: Page<any>) => expect(p.data[0].id).toBe(OP_ID),
  },
  {
    operation: 'getOperation',
    run: (c) => c.operations.get(OP_ID),
    response: example('getOperation'),
    path: `/v2/operations/${OP_ID}`,
    check: (r) => expect(r.items).toHaveLength(2),
  },
  {
    operation: 'listOperationItems',
    run: (c) => c.operations.listItems({ id: OP_ID }, { status: 'failed', limit: 100 }),
    response: page(operationItems().filter((i) => i.status === 'failed')),
    path: `/v2/operations/${OP_ID}/items`,
    query: { status: 'failed', limit: '100' },
    check: (p: Page<any>) => expect(p.data[0].error.code).toBe('metadata_invalid'),
  },
  {
    operation: 'cancelOperation',
    run: (c) => c.operations.cancel(OP_ID),
    response: runningOperation({ cancel_requested: true }),
    path: `/v2/operations/${OP_ID}/cancel`,
    check: (r) => expect(r.cancel_requested).toBe(true),
  },
  {
    operation: 'getOrganization',
    run: (c) => c.organization.get(),
    response: example('getOrganization'),
    path: '/v2/organization',
    check: (r) => expect(r.limits.monthly_input_tokens).toBe('50000000'),
  },
  {
    operation: 'getUsage',
    run: (c) => c.usage.summary(),
    response: example('getUsage'),
    path: '/v2/usage',
    check: (r) => expect(r.remaining.input_tokens).toBe('48750000'),
  },
  {
    operation: 'getDailyUsage',
    run: (c) => c.usage.daily({ start: '2026-12-01', end: new Date(Date.UTC(2026, 11, 2, 23, 59)), groupBy: 'index' }),
    response: dailyUsage(),
    path: '/v2/usage/daily',
    query: { start: '2026-12-01', end: '2026-12-02', group_by: 'index' },
    check: (r) => expect(r.data).toHaveLength(2),
  },
  {
    operation: 'listApiKeys',
    run: (c) => c.apiKeys.list({ status: 'active' }),
    response: page([apiKey()]),
    path: '/v2/api-keys',
    query: { status: 'active' },
    check: (p: Page<any>) => expect(p.data[0].prefix).toBe('bb_live_Xk2'),
  },
  {
    operation: 'createApiKey',
    run: (c) => c.apiKeys.create({ name: 'ingest worker', scopes: ['indexes:read', 'indexes:write'] }),
    status: 201,
    response: createdApiKey(),
    path: '/v2/api-keys',
    body: { name: 'ingest worker', scopes: ['indexes:read', 'indexes:write'] },
    check: (r) => expect(r.secret).toMatch(/^bb_live_/),
  },
  {
    operation: 'getApiKey',
    run: (c) => c.apiKeys.get(KEY_ID),
    response: apiKey(),
    path: `/v2/api-keys/${KEY_ID}`,
    check: (r) => expect(r.status).toBe('active'),
  },
  {
    operation: 'updateApiKey',
    run: (c) => c.apiKeys.update(KEY_ID, { rate_limits: { requests_per_minute: 60 } }),
    response: apiKey({ rate_limits: { requests_per_minute: 60, max_concurrent_requests: 4 } }),
    path: `/v2/api-keys/${KEY_ID}`,
    body: { rate_limits: { requests_per_minute: 60 } },
    check: (r) => expect(r.rate_limits.requests_per_minute).toBe(60),
  },
  {
    operation: 'revokeApiKey',
    run: (c) => c.apiKeys.revoke(KEY_ID),
    response: apiKey({ status: 'revoked', revoked_at: '2026-12-03T11:00:00Z' }),
    path: `/v2/api-keys/${KEY_ID}/revoke`,
    check: (r) => expect(r.status).toBe('revoked'),
  },
  {
    operation: 'rotateApiKey',
    run: (c) => c.apiKeys.rotate(KEY_ID, { grace_period_seconds: 3600 }),
    status: 201,
    response: createdApiKey(),
    path: `/v2/api-keys/${KEY_ID}/rotate`,
    body: { grace_period_seconds: 3600 },
    check: (r) => expect(r.secret).toBeTruthy(),
  },
];

function templateRegex(template: string): RegExp {
  return new RegExp(`^${template.replace(/\{[a-z_]+\}/g, '[^/]+')}$`);
}

describe('requests', () => {
  it('cover every operation in the contract', () => {
    expect(CASES.map((c) => c.operation).sort()).toEqual(Object.keys(FIXTURES.operations).sort());
  });

  it.each(CASES.map((c) => [c.operation, c] as const))('%s', async (name, c) => {
    const fixture = FIXTURES.operations[name]!;
    const server = new MockServer().add(c.response, c.status ?? 200);
    const result = await c.run(makeClient(server));
    expect(server.requests).toHaveLength(1);
    const sent = server.last;
    // Method and path follow the contract.
    expect(sent.method).toBe(fixture.method);
    expect(sent.url.origin).toBe(BASE_URL);
    expect(sent.url.pathname).toMatch(templateRegex(fixture.path));
    expect(sent.url.pathname).toBe(c.path);
    // Only the contract's query parameters, with the expected values.
    for (const key of sent.url.searchParams.keys()) expect(fixture.query_params, key).toContain(key);
    expect(Object.fromEntries(sent.url.searchParams)).toEqual(c.query ?? {});
    // Body.
    expect(sent.body).toEqual(c.body);
    expect(sent.headers.get('content-type')).toBe(c.body === undefined ? null : 'application/json');
    // Headers.
    expect(sent.headers.get('user-agent')).toBe(`breadbowl-typescript/${VERSION}`);
    expect(sent.headers.get('accept')).toBe('application/json');
    expect(sent.headers.get('authorization')).toBe(fixture.authenticated ? `Bearer ${API_KEY}` : null);
    if (fixture.idempotency_key) expect(sent.headers.get('idempotency-key')).toMatch(UUID);
    else expect(sent.headers.get('idempotency-key')).toBeNull();
    expect(sent.headers.get('prefer')).toBe(c.prefer ?? null);
    // Result.
    expect(result.requestId ?? result.meta?.requestId).toBe('req-test-1');
    c.check(result);
  });

  it('every operation with a request body sends one', () => {
    for (const c of CASES) {
      const schema = FIXTURES.operations[c.operation]!.request_schema;
      if (schema !== null) expect(c.body, c.operation).toBeDefined();
    }
  });
});

describe('response metadata', () => {
  it('is non-enumerable and carries replay information', async () => {
    const server = new MockServer().add(deleteIndexResponse(), 200, { 'Idempotent-Replayed': 'true' });
    const res = await makeClient(server).indexes.delete(INDEX_ID, { idempotencyKey: 'my-key-1' });
    expect(server.last.headers.get('idempotency-key')).toBe('my-key-1');
    expect(res.meta).toMatchObject({ status: 200, idempotencyKey: 'my-key-1', idempotentReplayed: true, requestId: 'req-test-1' });
    expect(JSON.parse(JSON.stringify(res))).toEqual(deleteIndexResponse());
    expect(Object.keys(res)).not.toContain('meta');
  });

  it('a 202 operation carries Retry-After and Location', async () => {
    const server = new MockServer().add(runningOperation(), 202, { 'Retry-After': '2', Location: `/v2/operations/${OP_ID}` });
    const op = await makeClient(server).indexes.documents.upsert('kb', [{ doc_id: 'a', text: 'b' }]);
    expect(op.meta.status).toBe(202);
    expect(op.meta.retryAfter).toBe(2);
    expect(op.meta.headers.get('location')).toBe(`/v2/operations/${OP_ID}`);
  });

  it('readiness 503 resolves ok:false and is not retried', async () => {
    const server = new MockServer().add(readinessNotReady(), 503);
    const res = await makeClient(server).health.ready();
    expect(res.ok).toBe(false);
    expect(server.requests).toHaveLength(1);
  });
});

describe('path segments', () => {
  it('ids are percent-encoded as one segment', async () => {
    const server = new MockServer().handle(() => ({ body: deleteDocumentResponse() }));
    const c = makeClient(server);
    for (const id of ['a/b', 'a?b#c', '...', '%2e%2e', 'é \u{1F44B}', '$&$1']) await c.indexes.documents.delete('kb', id);
    expect(server.requests.map((r) => r.url.pathname.split('/').at(-1))).toEqual([
      'a%2Fb',
      'a%3Fb%23c',
      '...',
      '%252e%252e',
      '%C3%A9%20%F0%9F%91%8B',
      '%24%26%241',
    ]);
    expect(server.requests.every((r) => r.url.pathname.startsWith('/v2/indexes/kb/documents/'))).toBe(true);
  });

  it('"." and ".." are refused: a URL parser would remove them and address another resource', async () => {
    const server = new MockServer();
    const c = makeClient(server);
    await expect(c.indexes.documents.delete('kb', '..')).rejects.toThrow(/cannot be sent in a URL path; use documents.deleteMany/);
    await expect(c.indexes.documents.get('kb', '.')).rejects.toThrow(TypeError);
    await expect(c.indexes.documents.put('kb', '..', { text: 'x' })).rejects.toThrow(TypeError);
    await expect(c.indexes.delete('..')).rejects.toThrow(TypeError);
    await expect(c.operations.get('..')).rejects.toThrow(TypeError);
    await expect(c.indexes.documents.get('kb', 'a\uD800')).rejects.toThrow(/lone surrogate/);
    expect(server.requests).toHaveLength(0);
  });
});

describe('index handle', () => {
  it('binds every index call', async () => {
    const server = new MockServer()
      .add(example('searchIndex'))
      .add(completedOperation(), 200)
      .add(completedOperation(), 200)
      .add(example('getDocument'))
      .add(page([documentSummary()]))
      .add(example('getDocument'))
      .add(deleteDocumentResponse())
      .add(completedOperation(), 200)
      .add(example('getIndex'))
      .add(example('getIndex'))
      .add(deleteIndexResponse());
    const idx = makeClient(server).index({ id: INDEX_ID });
    expect(idx.ref).toBe(INDEX_ID);
    await idx.search('q');
    expect(server.last.body).toEqual({ query: 'q' });
    await idx.documents.upsert([{ doc_id: 'd', text: 't' }], { wait: 5 });
    await idx.documents.put('d', { text: 't' });
    await idx.documents.get('d');
    await idx.documents.list();
    await idx.documents.update('d', { metadata: { a: 1 }, mode: 'replace' });
    await idx.documents.delete('d');
    await idx.documents.deleteMany({ doc_ids: ['d'] });
    await idx.get();
    await idx.update({ description: 'x' });
    await idx.delete();
    expect(server.requests.map((r) => `${r.method} ${r.url.pathname}`)).toEqual([
      `POST /v2/indexes/${INDEX_ID}/search`,
      `POST /v2/indexes/${INDEX_ID}/documents`,
      `PUT /v2/indexes/${INDEX_ID}/documents/d`,
      `GET /v2/indexes/${INDEX_ID}/documents/d`,
      `GET /v2/indexes/${INDEX_ID}/documents`,
      `PATCH /v2/indexes/${INDEX_ID}/documents/d`,
      `DELETE /v2/indexes/${INDEX_ID}/documents/d`,
      `POST /v2/indexes/${INDEX_ID}/documents/delete`,
      `GET /v2/indexes/${INDEX_ID}`,
      `PATCH /v2/indexes/${INDEX_ID}`,
      `DELETE /v2/indexes/${INDEX_ID}`,
    ]);
  });
});

describe('client options', () => {
  it('reads the key and base URL from the environment', async () => {
    const prev = { key: process.env.BREADBOWL_API_KEY, url: process.env.BREADBOWL_BASE_URL };
    process.env.BREADBOWL_API_KEY = 'from-env';
    process.env.BREADBOWL_BASE_URL = 'https://self-hosted.example:8080/';
    try {
      const server = new MockServer().add(example('getUsage'));
      const c = new BreadBowl({ fetch: server.fetch });
      expect(c.baseURL).toBe('https://self-hosted.example:8080');
      await c.usage.summary();
      expect(server.last.headers.get('authorization')).toBe('Bearer from-env');
      expect(server.last.url.host).toBe('self-hosted.example:8080');
    } finally {
      if (prev.key === undefined) delete process.env.BREADBOWL_API_KEY;
      else process.env.BREADBOWL_API_KEY = prev.key;
      if (prev.url === undefined) delete process.env.BREADBOWL_BASE_URL;
      else process.env.BREADBOWL_BASE_URL = prev.url;
    }
  });

  it('explicit options win over the environment', () => {
    process.env.BREADBOWL_API_KEY = 'from-env';
    try {
      const c = new BreadBowl({ apiKey: 'explicit', baseURL: 'http://localhost:8080', fetch: new MockServer().fetch });
      expect(c.apiKey).toBe('explicit');
      expect(c.baseURL).toBe('http://localhost:8080');
    } finally {
      delete process.env.BREADBOWL_API_KEY;
    }
  });

  it('requires a key unless apiKey is explicitly null', () => {
    const prev = process.env.BREADBOWL_API_KEY;
    delete process.env.BREADBOWL_API_KEY;
    try {
      expect(() => new BreadBowl({ fetch: new MockServer().fetch })).toThrow(/No API key/);
      expect(new BreadBowl({ apiKey: null, fetch: new MockServer().fetch }).apiKey).toBeNull();
    } finally {
      if (prev !== undefined) process.env.BREADBOWL_API_KEY = prev;
    }
  });

  it('defaults to the contract server URL', () => {
    const prev = process.env.BREADBOWL_BASE_URL;
    delete process.env.BREADBOWL_BASE_URL;
    try {
      expect(DEFAULT_BASE_URL).toBe('https://embed.breadbowl.ai');
      expect(new BreadBowl({ apiKey: 'k' }).baseURL).toBe(DEFAULT_BASE_URL);
    } finally {
      if (prev !== undefined) process.env.BREADBOWL_BASE_URL = prev;
    }
  });

  it('sends default and per-request headers (x-request-id, traceparent)', async () => {
    const server = new MockServer().add(example('getUsage'));
    await makeClient(server, { defaultHeaders: { 'X-Trace': '1' } }).usage.summary({
      headers: { 'x-request-id': 'my-req-1', traceparent: '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01' },
    });
    expect(server.last.headers.get('x-trace')).toBe('1');
    expect(server.last.headers.get('x-request-id')).toBe('my-req-1');
    expect(server.last.headers.get('traceparent')).toMatch(/^00-/);
  });

  it('checks arguments before sending', async () => {
    const server = new MockServer();
    const c = makeClient(server);
    expect(() => c.indexes.get('')).toThrow(TypeError);
    expect(() => c.index('')).toThrow(TypeError);
    expect(() => c.indexes.get({ id: '' })).toThrow(TypeError);
    expect(() => c.operations.get('')).toThrow(TypeError);
    expect(() => c.indexes.list({ limit: 0 })).toThrow(RangeError);
    expect(() => c.indexes.list({ limit: 101 })).toThrow(RangeError);
    expect(() => c.usage.daily({ start: '2026/12/01', end: '2026-12-02' })).toThrow(RangeError);
    expect(() => c.indexes.documents.upsert('kb', [{ doc_id: 'a', text: 'b' }], { wait: 61 })).toThrow(RangeError);
    expect(() => c.indexes.documents.upsert('kb', [{ doc_id: 'a', text: 'b' }], { wait: 1.5 })).toThrow(RangeError);
    expect(() => c.indexes.documents.upsert('kb', { nope: 1 } as any)).toThrow(TypeError);
    expect(() => c.indexes.documents.deleteMany('kb', {} as any)).toThrow(/exactly one/);
    expect(() => c.indexes.documents.deleteMany('kb', { doc_ids: ['a'], filter: { not: { field: 'a', op: 'exists', value: true } } } as any)).toThrow(
      /exactly one/,
    );
    await expect(c.indexes.documents.upsert('kb', [{ doc_id: 'a', text: 'b', metadata: { x: Number.NaN } }])).rejects.toThrow(BreadBowlError);
    await expect(c.indexes.create({ name: 'n' }, { idempotencyKey: 'has space' })).rejects.toThrow(TypeError);
    await expect(c.indexes.create({ name: 'n' }, { idempotencyKey: 'x'.repeat(256) })).rejects.toThrow(TypeError);
    expect(server.requests).toHaveLength(0);
    expect(() => new BreadBowl({ apiKey: 'k', maxRetries: -1, fetch: server.fetch })).toThrow(RangeError);
  });
});
