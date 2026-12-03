// Opt-in: the SDK against a running v2 API. Set BREADBOWL_LIVE_BASE_URL and BREADBOWL_LIVE_API_KEY
// (a key with every scope, on an organization you can write test indexes to). For a local API with
// a fake model worker, run `pnpm dev:fake` in the service's services/api; it prints both values.
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { AuthenticationError, BreadBowl, InsufficientScopeError, NotFoundError } from '../src/index.js';

const baseURL = process.env.BREADBOWL_LIVE_BASE_URL;
const apiKey = process.env.BREADBOWL_LIVE_API_KEY;
// test/setup.ts blocks the global fetch for every other test.
const realFetch = (globalThis as { __realFetch?: typeof fetch }).__realFetch!;

const DOCS = [
  { doc_id: 'rotate', text: 'Keys can be rotated from the dashboard.', metadata: { source: 'docs', year: 2026 } },
  { doc_id: 'refunds', text: 'Refunds are available within 30 days.', metadata: { source: 'policy', year: 2025 } },
  { doc_id: 'octopus', text: 'Octopuses have three hearts.', metadata: { source: 'docs', year: 2024 } },
];

describe.skipIf(!baseURL || !apiKey)('live API', () => {
  // Built in beforeAll: the describe body also runs (to collect tests) when the suite is skipped.
  let client: BreadBowl;
  let index = '';

  beforeAll(async () => {
    client = new BreadBowl({ apiKey: apiKey!, baseURL: baseURL!, fetch: realFetch });
    const created = await client.indexes.create({
      name: `sdk-live-ts-${Math.random().toString(16).slice(2, 10)}`,
      metadata_schema: { source: 'string', year: 'number' },
      text_retention: 'store',
    });
    index = created.id;
  });
  afterAll(async () => {
    if (index) await client.indexes.delete(index).catch(() => undefined);
  });

  it('serves models and inference', async () => {
    expect((await client.health.ready()).ok).toBe(true);
    const models = await client.models.list();
    expect(models.data.length).toBeGreaterThan(0);
    const encoded = await client.encode({ input: 'rotate an API key', input_type: 'query', include: ['routing', 'tokens'] });
    const tokens = await client.tokenize({ input: 'rotate an API key', input_type: 'query' });
    expect(tokens.data[0]!.token_count).toBe(encoded.data[0]!.token_count);
    const ranked = await client.rerank({ query: 'how do I rotate a key?', documents: DOCS.map((doc) => doc.text), top_n: 2 });
    expect(ranked.results).toHaveLength(2);
    expect(ranked.requestId).toBeTruthy();
  });

  it('writes, searches, updates and deletes documents', async () => {
    const upserted = await client.operations.wait(await client.indexes.documents.upsert(index, DOCS, { wait: 30 }), { throwOnFailure: true });
    expect(upserted.counts.upserted).toBe(3);

    const hits = await client.search(index, {
      query: 'rotate a key',
      top_k: 5,
      filter: { field: 'source', op: 'eq', value: 'docs' },
      include: ['metadata', 'text'],
    });
    expect(new Set(hits.results.map((hit) => hit.doc_id))).toEqual(new Set(['rotate', 'octopus']));
    const newer = await client.search(index, { query: 'anything', filter: { field: 'year', op: 'gte', value: 2025 } });
    expect(new Set(newer.results.map((hit) => hit.doc_id))).toEqual(new Set(['rotate', 'refunds']));

    expect((await client.indexes.documents.get(index, 'rotate', { include: ['text'] })).text).toBe(DOCS[0]!.text);
    const updated = await client.indexes.documents.update(index, 'rotate', { metadata: { year: 2027 } });
    expect(updated.metadata).toEqual({ source: 'docs', year: 2027 });

    const deleted = await client.operations.wait(
      await client.indexes.documents.deleteMany(index, { filter: { field: 'source', op: 'eq', value: 'policy' } }, { wait: 30 }),
    );
    expect(deleted.counts.deleted).toBe(1);
    await expect(client.indexes.documents.get(index, 'refunds')).rejects.toBeInstanceOf(NotFoundError);
  });

  it('ingests many documents in batches', async () => {
    const documents = Array.from({ length: 120 }, (_, n) => ({ doc_id: `bulk-${n}`, text: `Bulk document number ${n} about topic ${n % 7}.` }));
    const result = await client.ingest(index, documents, { batchSize: 50 });
    expect(result.documents).toBe(120);
    expect(result.batches).toBe(3);
    expect(result.counts.upserted).toBe(120);
  });

  it('enforces key scopes and revocation', async () => {
    const created = await client.apiKeys.create({ name: `read-only-${Date.now()}`, scopes: ['indexes:read'] });
    const reader = new BreadBowl({ apiKey: created.secret, baseURL: baseURL!, maxRetries: 0, fetch: realFetch });
    await reader.search(index, 'rotate');
    await expect(reader.indexes.documents.upsert(index, DOCS.slice(0, 1))).rejects.toBeInstanceOf(InsufficientScopeError);
    await client.apiKeys.revoke(created.id);
    await expect(reader.search(index, 'rotate')).rejects.toBeInstanceOf(AuthenticationError);
    expect(Number((await client.usage.summary()).meters.searches)).toBeGreaterThan(0);
  });
});
