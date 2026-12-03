// ingest: batching by count and bytes, concurrency, deterministic idempotency keys, failed
// items, checkpoints and resume, abort, and patience with a full queue.
import { describe, expect, it } from 'vitest';
import {
  APIUserAbortError,
  AuthenticationError,
  DEFAULT_LIMITS,
  IngestError,
  OperationFailedError,
  canonicalJson,
  sha256Hex,
  type BreadBowl,
  type DocumentInput,
  type IngestCheckpoint,
  type IngestProgress,
  type Operation,
  type OperationItem,
} from '../src/index.js';
import { MockServer, errorBody, example, makeClient, tick, type Recorded, type Reply } from './helpers.js';
import { INDEX_ID, REPRESENTATION_ID } from './samples.js';

interface FakeOp {
  op: Operation;
  key: string;
  polls: number;
}

interface FakeOptions {
  /** Model limits served by GET /v2/models/{id}. */
  limits?: Record<string, number>;
  /** Polls an operation stays running for (default 1). */
  pollsUntilDone?: number;
  /** Inline items only up to this many (the contract says 100). */
  inlineItems?: number;
  /** Answer a request instead of the service (return undefined to let the service handle it). */
  intercept?: (req: Recorded) => Reply | undefined | Promise<Reply | undefined>;
  /** Final status of an operation (default completed). */
  finalStatus?: (op: Operation) => Operation['status'];
}

/**
 * A small BreadBowl Embed service: upserts create operations (replayed by Idempotency-Key),
 * which finish after a few polls. Documents whose doc_id starts with `bad` fail; those whose
 * text is `same` come back unchanged.
 */
class FakeService {
  readonly server = new MockServer();
  readonly ops = new Map<string, FakeOp>();
  readonly byKey = new Map<string, string>();
  readonly batches: { key: string; docIds: string[]; bytes: number; body: any }[] = [];
  /** doc_ids sent while an unfinished operation still had them. */
  readonly conflicts: string[] = [];
  open = 0;
  maxOpen = 0;
  private n = 0;

  constructor(private readonly options: FakeOptions = {}) {
    this.server.handle((req) => this.route(req));
  }

  client(): BreadBowl {
    return makeClient(this.server);
  }

  get upserts(): Recorded[] {
    return this.server.requests.filter((r) => r.method === 'POST' && r.url.pathname.endsWith('/documents'));
  }

  private async route(req: Recorded): Promise<Reply> {
    const intercepted = await this.options.intercept?.(req);
    if (intercepted) return intercepted;
    const path = req.url.pathname;
    if (req.method === 'GET' && /^\/v2\/indexes\/[^/]+$/.test(path)) return { body: example('getIndex') };
    if (req.method === 'GET' && path.startsWith('/v2/models/')) {
      const model = example('getModel');
      return { body: { ...model, limits: { ...model.limits, ...this.options.limits } } };
    }
    if (req.method === 'POST' && path.endsWith('/documents')) return this.upsert(req);
    const items = /^\/v2\/operations\/([^/]+)\/items$/.exec(path);
    if (items) return this.listItems(items[1]!, req);
    const get = /^\/v2\/operations\/([^/]+)$/.exec(path);
    if (get) return this.poll(get[1]!);
    throw new Error(`fake service: no route for ${req.method} ${path}`);
  }

  private upsert(req: Recorded): Reply {
    const key = req.headers.get('idempotency-key')!;
    const existing = this.byKey.get(key);
    if (existing) {
      const f = this.ops.get(existing)!;
      return { status: f.op.status === 'running' ? 202 : 200, body: this.view(f), headers: { 'Idempotent-Replayed': 'true' } };
    }
    const docs = req.body.documents as DocumentInput[];
    for (const f of this.ops.values()) {
      if (f.op.status !== 'running') continue;
      const running = this.batches.find((b) => b.key === f.key)!.docIds;
      for (const d of docs) if (running.includes(d.doc_id)) this.conflicts.push(d.doc_id);
    }
    this.batches.push({ key, docIds: docs.map((d) => d.doc_id), bytes: Buffer.byteLength(req.rawBody!), body: req.body });
    const id = `op_${String(++this.n).padStart(4, '0')}`;
    const op: Operation = {
      id,
      type: 'documents.upsert',
      status: 'running',
      index_id: INDEX_ID,
      counts: { total: docs.length, pending: docs.length, upserted: 0, unchanged: 0, deleted: 0, not_found: 0, failed: 0, cancelled: 0 },
      usage: { input_tokens: 0, chunks_written: 0 },
      error: null,
      cancel_requested: false,
      created_at: '2026-12-03T10:00:00Z',
      started_at: '2026-12-03T10:00:00Z',
      finished_at: null,
    };
    this.ops.set(id, { op, key, polls: 0 });
    this.byKey.set(key, id);
    this.open++;
    this.maxOpen = Math.max(this.maxOpen, this.open);
    return { status: 202, body: op, headers: { Location: `/v2/operations/${id}`, 'Retry-After': '1' } };
  }

  private itemsOf(f: FakeOp): OperationItem[] {
    const body = this.batches.find((b) => b.key === f.key)!.body;
    return (body.documents as DocumentInput[]).map((d, position) => {
      const failed = d.doc_id.startsWith('bad');
      const unchanged = d.text === 'same';
      return {
        position,
        doc_id: d.doc_id,
        status: failed ? 'failed' : unchanged ? 'unchanged' : 'upserted',
        attempts: 1,
        chunk_count: failed ? null : 1,
        input_tokens: failed || unchanged ? null : 10,
        error: failed ? { code: 'metadata_invalid', message: `${d.doc_id}: bad metadata`, retryable: false } : null,
        updated_at: '2026-12-03T10:00:01Z',
      };
    });
  }

  private view(f: FakeOp): Operation {
    if (f.op.status === 'running') return structuredClone(f.op);
    const items = this.itemsOf(f);
    const inline = this.options.inlineItems ?? 100;
    return structuredClone(items.length <= inline ? { ...f.op, items } : f.op);
  }

  private async poll(id: string): Promise<Reply> {
    const f = this.ops.get(id);
    if (!f) return { status: 404, body: errorBody('not_found') };
    await tick(); // let other batches interleave
    f.polls++;
    if (f.op.status === 'running' && f.polls >= (this.options.pollsUntilDone ?? 1)) {
      const items = this.itemsOf(f);
      const count = (s: string): number => items.filter((i) => i.status === s).length;
      f.op = {
        ...f.op,
        status: this.options.finalStatus?.(f.op) ?? 'completed',
        counts: { ...f.op.counts, pending: 0, upserted: count('upserted'), unchanged: count('unchanged'), failed: count('failed') },
        usage: { input_tokens: 10 * count('upserted'), chunks_written: count('upserted') },
        finished_at: '2026-12-03T10:00:01Z',
      };
      this.open--;
    }
    return { body: this.view(f) };
  }

  private listItems(id: string, req: Recorded): Reply {
    const f = this.ops.get(id)!;
    let items = this.itemsOf(f);
    const status = req.url.searchParams.get('status');
    if (status) items = items.filter((i) => i.status === status);
    const limit = Number(req.url.searchParams.get('limit') ?? 50);
    const start = Number(req.url.searchParams.get('cursor') ?? 0);
    const data = items.slice(start, start + limit);
    const next = start + limit < items.length ? String(start + limit) : null;
    return { body: { data, has_more: next !== null, next_cursor: next } };
  }
}

const docs = (n: number, prefix = 'doc', text = (i: number) => `text ${i}`): DocumentInput[] =>
  Array.from({ length: n }, (_, i) => ({ doc_id: `${prefix}-${i}`, text: text(i) }));

async function* slowly<T>(items: T[]): AsyncGenerator<T> {
  for (const item of items) {
    await tick();
    yield item;
  }
}

describe('batching', () => {
  it('reads the limits from the index model and splits by count', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 3 } });
    const result = await fake.client().ingest('kb', docs(8));
    expect(fake.batches.map((b) => b.docIds.length)).toEqual([3, 3, 2]);
    expect(fake.server.requests.slice(0, 2).map((r) => r.url.pathname)).toEqual(['/v2/indexes/kb', '/v2/models/breadbowl-embed-v1.3']);
    expect(result.counts).toEqual({ upserted: 8, unchanged: 0, failed: 0 });
    expect(result.documents).toBe(8);
    expect(result.batches).toBe(3);
    expect(result.operationIds).toHaveLength(3);
    expect(result.inputTokens).toBe(80);
    expect(result.chunksWritten).toBe(8);
    expect(result.checkpoint).toMatchObject({ position: 8, batches: 3, batchSize: 3 });
    // Request order is input order.
    expect(fake.batches.flatMap((b) => b.docIds)).toEqual(docs(8).map((d) => d.doc_id));
  });

  it('batchSize lowers the model limit but cannot raise it', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 4 } });
    await fake.client().ingest('kb', docs(6), { batchSize: 2 });
    expect(fake.batches.map((b) => b.docIds.length)).toEqual([2, 2, 2]);
    const capped = new FakeService({ limits: { max_documents_per_batch: 4 } });
    await capped.client().ingest('kb', docs(6), { batchSize: 100 });
    expect(capped.batches.map((b) => b.docIds.length)).toEqual([4, 2]);
  });

  it('splits by UTF-8 request bytes, exactly at the limit', async () => {
    // Each document serializes to the same number of bytes; multi-byte text makes UTF-16 length wrong.
    const input = docs(7, 'd', () => 'é€😀'.repeat(10));
    const one = Buffer.byteLength(JSON.stringify(input[0]));
    const overhead = Buffer.byteLength(JSON.stringify({ documents: [] }));
    const maxBatchBytes = overhead + 3 * one + 2; // exactly three documents and two commas
    const fake = new FakeService();
    await fake.client().ingest('kb', input, { maxBatchBytes });
    expect(fake.batches.map((b) => b.docIds.length)).toEqual([3, 3, 1]);
    for (const b of fake.batches) expect(b.bytes).toBeLessThanOrEqual(maxBatchBytes);
    expect(fake.batches[0]!.bytes).toBe(maxBatchBytes);
  });

  it('uses max_batch_request_bytes from the model', async () => {
    const input = docs(5, 'd', () => 'x'.repeat(1000));
    const fake = new FakeService({ limits: { max_batch_request_bytes: 2500 } });
    await fake.client().ingest('kb', input);
    expect(fake.batches.map((b) => b.docIds.length)).toEqual([2, 2, 1]);
  });

  it('the byte budget counts representation_id and force', async () => {
    const input = docs(4, 'd', () => 'x'.repeat(100));
    const one = Buffer.byteLength(JSON.stringify(input[0]));
    const envelope = Buffer.byteLength(JSON.stringify({ documents: [], force: true }));
    const fake = new FakeService();
    await fake.client().ingest('kb', input, { force: true, maxBatchBytes: envelope + 2 * one + 1 });
    expect(fake.batches.map((b) => b.docIds.length)).toEqual([2, 2]);
    expect(fake.batches[0]!.body.force).toBe(true);
    expect(fake.batches[0]!.bytes).toBe(envelope + 2 * one + 1);
  });

  it('a repeated doc_id starts a new batch (the API rejects duplicates within one)', async () => {
    const fake = new FakeService();
    const input = [
      { doc_id: 'a', text: '1' },
      { doc_id: 'b', text: '2' },
      { doc_id: 'a', text: '3' },
      { doc_id: 'c', text: '4' },
    ];
    await fake.client().ingest('kb', input);
    expect(fake.batches.map((b) => b.docIds)).toEqual([['a', 'b'], ['a', 'c']]);
    expect(fake.conflicts).toEqual([]);
  });

  it('a later version of a document is not sent while the batch with the earlier one is in flight', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 2 }, pollsUntilDone: 3 });
    const input = docs(10).map((d, i) => (i === 7 ? { doc_id: 'doc-0', text: 'newer' } : d));
    const result = await fake.client().ingest('kb', input, { concurrency: 5 });
    expect(fake.conflicts).toEqual([]);
    expect(fake.maxOpen).toBeGreaterThan(1);
    expect(result.counts.upserted).toBe(10);
  });

  it('batches are submitted in input order', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 1 } });
    const result = await fake.client().ingest('kb', docs(12), { concurrency: 6 });
    expect(fake.batches.flatMap((b) => b.docIds)).toEqual(docs(12).map((d) => d.doc_id));
    expect(result.operationIds).toEqual([...fake.ops.keys()]);
  });

  it('falls back to the default limits when they cannot be read', async () => {
    const fake = new FakeService({
      intercept: (req) => (req.method === 'GET' && req.url.pathname.startsWith('/v2/models/') ? { status: 404, body: errorBody('not_found') } : undefined),
    });
    await fake.client().ingest('kb', docs(1001));
    expect(fake.batches.map((b) => b.docIds.length)).toEqual([DEFAULT_LIMITS.max_documents_per_batch, 1]);
  });

  it('explicit limits skip the lookup', async () => {
    const fake = new FakeService();
    await fake.client().ingest('kb', docs(3), { limits: { max_documents_per_batch: 2 } });
    expect(fake.server.requests[0]!.method).toBe('POST');
    expect(fake.batches.map((b) => b.docIds.length)).toEqual([2, 1]);
  });

  it('accepts arrays, iterables and async iterables alike', async () => {
    const make = (): FakeService => new FakeService({ limits: { max_documents_per_batch: 2 } });
    const a = make();
    await a.client().ingest('kb', docs(5));
    const b = make();
    await b.client().ingest('kb', new Set(docs(5)));
    const c = make();
    await c.client().ingest('kb', slowly(docs(5)));
    expect(b.batches.map((x) => x.key)).toEqual(a.batches.map((x) => x.key));
    expect(c.batches.map((x) => x.key)).toEqual(a.batches.map((x) => x.key));
  });

  it('an empty input sends nothing', async () => {
    const fake = new FakeService();
    const result = await fake.client().ingest('kb', [], { limits: {} });
    expect(fake.server.requests).toHaveLength(0);
    expect(result).toMatchObject({ documents: 0, batches: 0, counts: { upserted: 0, unchanged: 0, failed: 0 } });
  });

  it('precomputed chunks need representation_id, which every batch carries', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 1 } });
    const chunk = { routing: { encoding: 'float', dtype: 'float32', shape: [1, 2], axes: ['slot', 'dim'], byte_order: 'little', data: [1, 0] } };
    const input = [
      { doc_id: 'v1', text: 'one', chunks: [{ ...chunk, value: chunk.routing }] },
      { doc_id: 'v2', chunks: [{ ...chunk, value: chunk.routing }] },
    ] as DocumentInput[];
    await fake.client().ingest('kb', input, { representation_id: REPRESENTATION_ID });
    expect(fake.batches.map((b) => b.body.representation_id)).toEqual([REPRESENTATION_ID, REPRESENTATION_ID]);
  });
});

describe('concurrency', () => {
  it.each([1, 3])('keeps at most %i operations in flight', async (concurrency) => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 2 }, pollsUntilDone: 3 });
    const events: IngestProgress[] = [];
    await fake.client().ingest('kb', docs(20), { concurrency, onProgress: (p) => events.push(p) });
    expect(fake.batches).toHaveLength(10);
    expect(fake.maxOpen).toBe(concurrency);
    for (const e of events) expect(e.inFlight).toBeLessThanOrEqual(concurrency);
    expect(events.filter((e) => e.event === 'submitted')).toHaveLength(10);
    expect(events.filter((e) => e.event === 'completed')).toHaveLength(10);
    const last = events.at(-1)!;
    expect([last.read, last.completed, last.position]).toEqual([20, 20, 20]);
  });

  it('rejects invalid options before sending', async () => {
    const fake = new FakeService();
    const c = fake.client();
    await expect(c.ingest('kb', docs(1), { concurrency: 0 })).rejects.toThrow(RangeError);
    await expect(c.ingest('kb', docs(1), { batchSize: 1.5 })).rejects.toThrow(RangeError);
    await expect(c.ingest('kb', docs(1), { maxBatchBytes: -1 })).rejects.toThrow(RangeError);
    await expect(c.ingest('kb', 42 as never)).rejects.toThrow(TypeError);
    await expect(c.ingest('kb', 'doc' as never)).rejects.toThrow(TypeError);
    expect(fake.server.requests).toHaveLength(0);
  });
});

describe('idempotency keys', () => {
  it('are the SHA-256 of the index and the canonical batch body', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 2 } });
    await fake.client().ingest('kb', docs(3));
    const expected = await Promise.all(
      [docs(3).slice(0, 2), docs(3).slice(2)].map(async (documents) => `ingest-${await sha256Hex(canonicalJson({ index: 'kb', request: { documents } }))}`),
    );
    expect(fake.batches.map((b) => b.key)).toEqual(expected);
    for (const key of expected) expect(key).toMatch(/^ingest-[0-9a-f]{64}$/);
  });

  it('are deterministic: the same input gives the same keys; key order in documents does not matter', async () => {
    const a = new FakeService({ limits: { max_documents_per_batch: 2 } });
    await a.client().ingest('kb', [{ doc_id: 'x', text: 't', metadata: { a: 1, b: 2 } }]);
    const b = new FakeService({ limits: { max_documents_per_batch: 2 } });
    await b.client().ingest('kb', [{ metadata: { b: 2, a: 1 }, text: 't', doc_id: 'x' }]);
    expect(a.batches[0]!.key).toBe(b.batches[0]!.key);
  });

  it('differ by index, content and options', async () => {
    const keys = async (index: string, input: DocumentInput[], force?: boolean): Promise<string> => {
      const fake = new FakeService();
      await fake.client().ingest(index, input, force === undefined ? {} : { force });
      return fake.batches[0]!.key;
    };
    const base = await keys('kb', docs(2));
    expect(await keys('kb-2', docs(2))).not.toBe(base);
    expect(await keys('kb', docs(2, 'doc', (i) => `changed ${i}`))).not.toBe(base);
    expect(await keys('kb', docs(2), true)).not.toBe(base);
  });

  it('running twice replays the same operations instead of creating new ones', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 2 } });
    const first = await fake.client().ingest('kb', docs(5));
    const second = await fake.client().ingest('kb', docs(5));
    expect(second.operationIds).toEqual(first.operationIds);
    expect(second.counts).toEqual(first.counts);
    expect(fake.ops.size).toBe(3);
    const keys = fake.upserts.map((r) => r.headers.get('idempotency-key'));
    expect(keys.slice(3)).toEqual(keys.slice(0, 3));
  });
});

describe('failed items', () => {
  it('are reported by input position, with counts', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 3 } });
    const input = docs(7).map((d, i) => (i === 1 || i === 5 ? { ...d, doc_id: `bad-${i}` } : i === 6 ? { ...d, text: 'same' } : d));
    const result = await fake.client().ingest('kb', input);
    expect(result.counts).toEqual({ upserted: 4, unchanged: 1, failed: 2 });
    expect(result.failed.map((f) => [f.position, f.docId, f.error.code, f.operationId])).toEqual([
      [1, 'bad-1', 'metadata_invalid', result.operationIds[0]],
      [5, 'bad-5', 'metadata_invalid', result.operationIds[1]],
    ]);
    expect(result.checkpoint.counts).toEqual(result.counts);
  });

  it('are listed when an operation has too many to carry inline', async () => {
    const fake = new FakeService({ inlineItems: 0 });
    const input = docs(3).map((d, i) => (i === 2 ? { ...d, doc_id: 'bad-2' } : d));
    const result = await fake.client().ingest('kb', input);
    expect(result.failed.map((f) => f.position)).toEqual([2]);
    expect(fake.server.requests.some((r) => r.url.pathname.endsWith('/items') && r.url.searchParams.get('status') === 'failed')).toBe(true);
  });

  it('documents over the model limits are failed by the SDK, not sent', async () => {
    const fake = new FakeService({ limits: { max_document_bytes: 50, max_chunks_per_document: 1 } });
    const chunk = { routing: { encoding: 'float', dtype: 'float32', shape: [1, 1], axes: ['slot', 'dim'], byte_order: 'little', data: [1] } } as const;
    const input = [
      { doc_id: 'ok-0', text: 'short' },
      { doc_id: 'big', text: 'x'.repeat(51) },
      { doc_id: 'chunky', chunks: [{ ...chunk, value: chunk.routing }, { ...chunk, value: chunk.routing }] },
      { doc_id: 'ok-1', text: 'short' },
    ] as DocumentInput[];
    const result = await fake.client().ingest('kb', input, { representation_id: REPRESENTATION_ID });
    expect(fake.batches.map((b) => b.docIds)).toEqual([['ok-0', 'ok-1']]);
    expect(result.failed.map((f) => [f.position, f.docId, f.error.code, f.operationId])).toEqual([
      [1, 'big', 'document_too_large', null],
      [2, 'chunky', 'too_many_chunks', null],
    ]);
    expect(result.counts).toEqual({ upserted: 2, unchanged: 0, failed: 2 });
    expect(result.checkpoint.position).toBe(4);
  });

  it('a document too large for any batch is failed by the SDK', async () => {
    const fake = new FakeService();
    const result = await fake.client().ingest('kb', [{ doc_id: 'a', text: 'x'.repeat(200) }, { doc_id: 'b', text: 'y' }], { maxBatchBytes: 100 });
    expect(fake.batches.map((b) => b.docIds)).toEqual([['b']]);
    expect(result.failed[0]).toMatchObject({ position: 0, docId: 'a', error: { code: 'document_too_large' } });
  });

  it('a batch of only rejected documents still advances the checkpoint', async () => {
    const fake = new FakeService({ limits: { max_document_bytes: 5 } });
    const checkpoints: IngestCheckpoint[] = [];
    const result = await fake.client().ingest('kb', [{ doc_id: 'a', text: 'too long' }], { onCheckpoint: (c) => void checkpoints.push(c) });
    expect(fake.batches).toHaveLength(0);
    expect(result.counts.failed).toBe(1);
    expect(checkpoints.map((c) => c.position)).toEqual([1]);
  });

  it('a failed operation stops the ingest', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 2 }, finalStatus: () => 'failed' });
    const err = (await fake.client().ingest('kb', docs(4), { concurrency: 1 }).catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect(err.cause).toBeInstanceOf(OperationFailedError);
    expect(err.checkpoint.position).toBe(0);
    expect(fake.batches).toHaveLength(1);
  });

  it('a malformed document stops the ingest with its position', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 2 } });
    const input = [...docs(2), { doc_id: 'x' }, ...docs(2, 'more')] as DocumentInput[];
    const err = (await fake.client().ingest('kb', input, { concurrency: 1 }).catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect(err.message).toMatch(/position 2 needs text or chunks/);
    expect(err.checkpoint.position).toBe(2);
  });
});

describe('checkpoints and resume', () => {
  it('the checkpoint advances over a contiguous prefix of finished batches, in order', async () => {
    // Batch 0 runs until the others have finished; the checkpoint waits for it.
    const slowFirst: FakeService = new FakeService({
      limits: { max_documents_per_batch: 2 },
      intercept: async (req) => {
        const id = /^\/v2\/operations\/([^/]+)$/.exec(req.url.pathname)?.[1];
        const f = id === undefined ? undefined : slowFirst.ops.get(id);
        if (!f || !slowFirst.batches.find((b) => b.key === f.key)!.docIds.includes('doc-0')) return undefined;
        const others = [...slowFirst.ops.values()].filter((o) => o !== f);
        if (others.length === 2 && others.every((o) => o.op.status === 'completed')) return undefined;
        await tick();
        return { body: f.op };
      },
    });
    const checkpoints: number[] = [];
    const completedOrder: number[] = [];
    await slowFirst.client().ingest('kb', docs(6), {
      concurrency: 3,
      onCheckpoint: (c) => void checkpoints.push(c.position),
      onProgress: (p) => {
        if (p.event === 'completed') completedOrder.push(p.batch.number);
      },
    });
    expect(completedOrder[completedOrder.length - 1]).toBe(0);
    expect(checkpoints).toEqual([6]);
  });

  it('onCheckpoint calls are serialized and awaited', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 1 } });
    const log: string[] = [];
    let active = 0;
    await fake.client().ingest('kb', docs(5), {
      concurrency: 5,
      onCheckpoint: async (c) => {
        active++;
        expect(active).toBe(1);
        log.push(`start ${c.position}`);
        await tick();
        log.push(`end ${c.position}`);
        active--;
      },
    });
    const positions = log.filter((l) => l.startsWith('end')).map((l) => Number(l.split(' ')[1]));
    expect(positions).toEqual([...positions].sort((a, b) => a - b));
    expect(positions.at(-1)).toBe(5);
  });

  it('resumes after a crash: done documents are skipped and the rest are sent with the same keys', async () => {
    const full = new FakeService({ limits: { max_documents_per_batch: 2 } });
    await full.client().ingest('kb', docs(7));
    const allKeys = full.batches.map((b) => b.key);

    // First run: the 3rd batch's upsert fails hard.
    let upserts = 0;
    const crashing = new FakeService({
      limits: { max_documents_per_batch: 2 },
      intercept: (req) => {
        if (req.method === 'POST' && ++upserts === 3) return { status: 401, body: errorBody('authentication_failed') };
        return undefined;
      },
    });
    let saved: IngestCheckpoint | undefined;
    const err = (await crashing
      .client()
      .ingest('kb', docs(7), { concurrency: 1, onCheckpoint: (c) => void (saved = structuredClone(c)) })
      .catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect(err.cause).toBeInstanceOf(AuthenticationError);
    expect(err.checkpoint).toEqual(saved);
    expect(saved).toMatchObject({ version: 1, index: 'kb', position: 4, batches: 2, counts: { upserted: 4 } });
    expect(err.result.counts.upserted).toBe(4);

    // Second run: the checkpoint is plain JSON; it survives a round trip through storage.
    const resumed = new FakeService({ limits: { max_documents_per_batch: 2 } });
    const result = await resumed.client().ingest('kb', docs(7), { resumeFrom: JSON.parse(JSON.stringify(saved)) as IngestCheckpoint });
    expect(resumed.batches.map((b) => b.key)).toEqual(allKeys.slice(2));
    expect(resumed.batches.flatMap((b) => b.docIds)).toEqual(['doc-4', 'doc-5', 'doc-6']);
    expect(result.documents).toBe(3);
    expect(result.counts).toEqual({ upserted: 7, unchanged: 0, failed: 0 });
    expect(result.checkpoint).toMatchObject({ position: 7, batches: 4 });
  });

  it('resume reuses the checkpoint batch limits so batches stay identical', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 10 } });
    const checkpoint: IngestCheckpoint = {
      version: 1,
      index: 'kb',
      position: 2,
      batches: 1,
      batchSize: 2,
      maxBatchBytes: 1_000_000,
      counts: { upserted: 2, unchanged: 0, failed: 0 },
      inputTokens: 20,
      chunksWritten: 2,
    };
    const result = await fake.client().ingest('kb', docs(6), { resumeFrom: checkpoint });
    expect(fake.batches.map((b) => b.docIds)).toEqual([
      ['doc-2', 'doc-3'],
      ['doc-4', 'doc-5'],
    ]);
    expect(result.inputTokens).toBe(60);
    expect(result.failed).toEqual([]);
  });

  it('refuses a checkpoint of another index or a shorter input', async () => {
    const fake = new FakeService();
    const c = fake.client();
    const checkpoint: IngestCheckpoint = {
      version: 1,
      index: 'kb',
      position: 5,
      batches: 1,
      batchSize: 5,
      maxBatchBytes: 1000,
      counts: { upserted: 5, unchanged: 0, failed: 0 },
      inputTokens: 0,
      chunksWritten: 0,
    };
    await expect(c.ingest('other', docs(10), { resumeFrom: checkpoint })).rejects.toThrow(/checkpoint of index "kb"/);
    await expect(c.ingest('kb', docs(10), { resumeFrom: { version: 2 } as never })).rejects.toThrow(/not an ingest checkpoint/);
    const err = (await c.ingest('kb', docs(3), { resumeFrom: checkpoint, limits: {} }).catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect(err.message).toMatch(/has 3 documents but the checkpoint says 5/);
    expect(fake.batches).toHaveLength(0);
  });

  it('a throwing onCheckpoint stops the ingest', async () => {
    const fake = new FakeService({ limits: { max_documents_per_batch: 1 } });
    const err = (await fake
      .client()
      .ingest('kb', docs(5), {
        concurrency: 1,
        onCheckpoint: (c) => {
          if (c.position === 2) throw new Error('disk full');
        },
      })
      .catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect((err.cause as Error).message).toBe('disk full');
    expect(fake.batches).toHaveLength(2);
  });
});

describe('abort', () => {
  it('stops reading, waits for nothing new, closes the source, and reports the checkpoint', async () => {
    const controller = new AbortController();
    const fake = new FakeService({ limits: { max_documents_per_batch: 2 } });
    let closed = false;
    let produced = 0;
    async function* source(): AsyncGenerator<DocumentInput> {
      try {
        for (let i = 0; i < 1000; i++) {
          await tick();
          produced++;
          yield { doc_id: `d-${i}`, text: 't' };
        }
      } finally {
        closed = true;
      }
    }
    const err = (await fake
      .client()
      .ingest('kb', source(), {
        concurrency: 1,
        signal: controller.signal,
        onCheckpoint: (c) => {
          if (c.position >= 4) controller.abort();
        },
      })
      .catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect(err.cause).toBeInstanceOf(APIUserAbortError);
    expect(err.checkpoint.position).toBe(4);
    expect(closed).toBe(true);
    expect(produced).toBeLessThan(10);
    expect(fake.batches.length).toBeLessThanOrEqual(3);
  });

  it('an aborted signal while an operation is in flight stops polling', async () => {
    const controller = new AbortController();
    const fake = new FakeService({
      pollsUntilDone: 1000,
      intercept: (req) => {
        if (req.url.pathname.startsWith('/v2/operations/')) controller.abort();
        return undefined;
      },
    });
    const err = (await fake.client().ingest('kb', docs(3), { signal: controller.signal }).catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect(err.cause).toBeInstanceOf(APIUserAbortError);
    expect(err.checkpoint.position).toBe(0);
    expect(err.result.operationIds).toHaveLength(1);
  });

  it('an already aborted signal sends nothing', async () => {
    const fake = new FakeService();
    const err = await fake.client().ingest('kb', docs(3), { signal: AbortSignal.abort() }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(APIUserAbortError);
    expect(fake.server.requests).toHaveLength(0);
  });
});

describe('a full queue', () => {
  it('queue_full beyond the transport retries is waited out with the same key', async () => {
    let fails = 4; // the transport tries 3 times (maxRetries 2), then ingest waits and tries again
    const fake = new FakeService({
      intercept: (req) => {
        if (req.method === 'POST' && fails-- > 0) return { status: 429, body: errorBody('queue_full'), headers: { 'Retry-After': '7' } };
        return undefined;
      },
    });
    const result = await fake.client().ingest('kb', docs(2));
    expect(result.counts.upserted).toBe(2);
    expect(new Set(fake.upserts.map((r) => r.headers.get('idempotency-key'))).size).toBe(1);
    expect(fake.upserts).toHaveLength(5);
    expect(fake.server.sleeps.filter((ms) => ms === 7000).length).toBeGreaterThanOrEqual(3);
  });

  it('a usage limit is not waited out', async () => {
    const fake = new FakeService({
      intercept: (req) => (req.method === 'POST' ? { status: 429, body: errorBody('usage_limit_exceeded'), headers: { 'Retry-After': '3600' } } : undefined),
    });
    const err = (await fake.client().ingest('kb', docs(2)).catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    expect(fake.upserts).toHaveLength(1);
  });
});

describe('index handle', () => {
  it('ingests into the bound index', async () => {
    const fake = new FakeService();
    const result = await fake.client().index({ id: INDEX_ID }).ingest(docs(2));
    expect(result.index).toBe(INDEX_ID);
    expect(fake.upserts[0]!.url.pathname).toBe(`/v2/indexes/${INDEX_ID}/documents`);
  });
});
