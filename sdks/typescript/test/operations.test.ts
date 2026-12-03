// Operations: Prefer: wait (200 finished vs 202 running), polling with long-poll and
// Retry-After, timeouts, aborts and failed items.
import { describe, expect, it } from 'vitest';
import {
  APIUserAbortError,
  OperationFailedError,
  OperationFinishedError,
  OperationWaitTimeoutError,
  isFinished,
  isSuccessful,
  type BreadBowl,
  type FetchLike,
  type Operation,
} from '../src/index.js';
import { MockServer, errorBody, makeClient, type Recorded, type Reply } from './helpers.js';
import { OP_ID, completedOperation, operationItems, page, runningOperation } from './samples.js';

const DOCS = [
  { doc_id: 'doc-1', text: 'Keys rotate.' },
  { doc_id: 'doc-2', text: 'Refunds.', metadata: { year: 'x' } },
];
const LOCATION = { Location: `/v2/operations/${OP_ID}` };

/** A client whose clock moves only when it sleeps or the server holds a long-poll. */
function clocked(server: MockServer): { client: BreadBowl; now: () => number } {
  let now = 0;
  const fetch: FetchLike = async (input, init) => {
    const res = await server.fetch(input, init);
    const prefer = new Headers(init.headers).get('prefer');
    // A held poll that comes back still running took the whole wait.
    const body = (await res.clone().json()) as { status?: string };
    if (prefer && body.status === 'running') now += Number(prefer.slice('wait='.length)) * 1000;
    return res;
  };
  const client = makeClient(server, { fetch });
  client._now = () => now;
  client._sleep = (ms, signal) => {
    server.sleeps.push(ms);
    if (signal?.aborted) return Promise.reject(new APIUserAbortError('aborted'));
    now += ms;
    return Promise.resolve();
  };
  return { client, now: () => now };
}

const preferOf = (r: Recorded): string | null => r.headers.get('prefer');

describe('Prefer: wait on operation-creating calls', () => {
  it('200: the operation finished within the wait', async () => {
    const server = new MockServer().add(completedOperation(), 200, { 'Preference-Applied': 'wait=10' });
    const op = await makeClient(server).indexes.documents.upsert('kb', DOCS, { wait: 10 });
    expect(preferOf(server.last)).toBe('wait=10');
    expect(op.meta.status).toBe(200);
    expect(isFinished(op)).toBe(true);
    expect(isSuccessful(op)).toBe(false);
    expect(op.items?.[1]?.error?.code).toBe('metadata_invalid');
  });

  it('202: still running, with Location and Retry-After', async () => {
    const server = new MockServer().add(runningOperation(), 202, { ...LOCATION, 'Retry-After': '1' });
    const op = await makeClient(server).indexes.documents.upsert('kb', DOCS, { wait: 0 });
    expect(preferOf(server.last)).toBe('wait=0');
    expect(op.meta.status).toBe(202);
    expect(op.meta.retryAfter).toBe(1);
    expect(isFinished(op)).toBe(false);
  });

  it('without wait no Prefer is sent (put waits on the server by default)', async () => {
    const server = new MockServer().add(completedOperation()).add(runningOperation(), 202).add(runningOperation(), 202);
    const c = makeClient(server);
    await c.indexes.documents.put('kb', 'doc-1', { text: 'x' });
    await c.indexes.documents.upsert('kb', DOCS);
    await c.indexes.documents.deleteMany('kb', { doc_ids: ['a'] });
    expect(server.requests.map(preferOf)).toEqual([null, null, null]);
  });

  it('put and deleteMany accept wait', async () => {
    const server = new MockServer().add(completedOperation()).add(completedOperation({ type: 'documents.delete' }));
    const c = makeClient(server);
    await c.indexes.documents.put('kb', 'doc-1', { text: 'x' }, { wait: 60 });
    await c.indexes.documents.deleteMany('kb', { doc_ids: ['a'] }, { wait: 5 });
    expect(server.requests.map(preferOf)).toEqual(['wait=60', 'wait=5']);
  });

  it('wait outside 0-60 is refused before sending', () => {
    const server = new MockServer();
    const c = makeClient(server);
    expect(() => c.indexes.documents.put('kb', 'd', { text: 'x' }, { wait: -1 })).toThrow(RangeError);
    expect(() => c.operations.get(OP_ID, { wait: 120 })).toThrow(RangeError);
    expect(server.requests).toHaveLength(0);
  });

  it('get with wait long-polls', async () => {
    const server = new MockServer().add(runningOperation(), 200, { 'Preference-Applied': 'wait=30' });
    await makeClient(server).operations.get(OP_ID, { wait: 30 });
    expect(preferOf(server.last)).toBe('wait=30');
  });
});

describe('operations.wait', () => {
  it('a 202 then polling: honours the first Retry-After, then long-polls until finished', async () => {
    const server = new MockServer()
      .add(runningOperation(), 202, { ...LOCATION, 'Retry-After': '2' })
      .add(runningOperation(), 200, { 'Preference-Applied': 'wait=60' })
      .add(completedOperation(), 200);
    const { client } = clocked(server);
    const accepted = await client.indexes.documents.upsert('kb', DOCS);
    const done = await client.operations.wait(accepted);
    expect(done.status).toBe('completed');
    expect(server.sleeps).toEqual([2000]); // the held poll needs no pause after it
    expect(server.requests.map((r) => `${r.method} ${r.url.pathname} ${preferOf(r)}`)).toEqual([
      'POST /v2/indexes/kb/documents null',
      `GET /v2/operations/${OP_ID} wait=60`,
      `GET /v2/operations/${OP_ID} wait=60`,
    ]);
  });

  it('a Retry-After on a poll is honoured', async () => {
    const server = new MockServer()
      .add(runningOperation(), 200, { 'Retry-After': '3' })
      .add(runningOperation(), 200, { 'Retry-After': '1' })
      .add(completedOperation());
    const { client } = clocked(server);
    await client.operations.wait(OP_ID, { longPoll: false });
    expect(server.sleeps).toEqual([3000, 1000]);
    expect(server.requests.map(preferOf)).toEqual([null, null, null]);
  });

  it('without Retry-After, plain polls back off from pollIntervalMs to maxPollIntervalMs', async () => {
    const server = new MockServer();
    for (let i = 0; i < 5; i++) server.add(runningOperation());
    server.add(completedOperation());
    const { client } = clocked(server);
    await client.operations.wait(OP_ID, { longPoll: false, pollIntervalMs: 100, maxPollIntervalMs: 300 });
    expect(server.sleeps).toEqual([100, 150, 225, 300, 300]);
  });

  it('a long-poll the server did not hold falls back to the poll interval', async () => {
    const server = new MockServer().add(runningOperation()).add(completedOperation());
    const c = makeClient(server);
    await c.operations.wait(OP_ID);
    expect(server.sleeps).toEqual([1000]);
  });

  it('by id: polls at once; an already finished operation needs no request', async () => {
    const server = new MockServer().add(completedOperation());
    const c = makeClient(server);
    const done = await c.operations.wait({ id: OP_ID });
    expect(server.requests).toHaveLength(1);
    expect(await c.operations.wait(done)).toBe(done);
    expect(server.requests).toHaveLength(1);
  });

  it('the long-poll never outlasts timeoutMs, then throws with the last operation', async () => {
    const server = new MockServer().handle((): Reply => ({ status: 200, body: runningOperation(), headers: { 'Preference-Applied': 'wait' } }));
    const { client, now } = clocked(server);
    const err = await client.operations.wait(OP_ID, { timeoutMs: 90_500 }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(OperationWaitTimeoutError);
    expect((err as OperationWaitTimeoutError).operation.status).toBe('running');
    expect((err as Error).message).toMatch(/keeps running on the server/);
    expect(server.requests.map(preferOf)).toEqual(['wait=60', 'wait=30', null]);
    expect(now()).toBeGreaterThanOrEqual(90_000);
  });

  it('timeoutMs 0 checks once', async () => {
    const server = new MockServer().add(runningOperation());
    const err = await makeClient(server).operations.wait(OP_ID, { timeoutMs: 0 }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(OperationWaitTimeoutError);
    expect(server.requests).toHaveLength(1);
    expect(preferOf(server.last)).toBeNull();
  });

  it('an abort stops waiting', async () => {
    const controller = new AbortController();
    const server = new MockServer().handle(() => {
      controller.abort();
      return { body: runningOperation(), headers: { 'Retry-After': '5' } };
    });
    const err = await makeClient(server).operations.wait(OP_ID, { signal: controller.signal }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(APIUserAbortError);
    expect(server.requests).toHaveLength(1);
  });

  it('an already aborted signal sends nothing', async () => {
    const server = new MockServer();
    const err = await makeClient(server).operations.wait(OP_ID, { signal: AbortSignal.abort() }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(APIUserAbortError);
    expect(server.requests).toHaveLength(0);
  });

  it('throwOnFailure throws with the failed items', async () => {
    const server = new MockServer().add(completedOperation());
    const err = await makeClient(server).operations.wait(OP_ID, { throwOnFailure: true }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(OperationFailedError);
    const failed = err as OperationFailedError;
    expect(failed.operation.id).toBe(OP_ID);
    expect(failed.failedItems.map((i) => [i.position, i.doc_id, i.error?.code])).toEqual([[1, 'doc-2', 'metadata_invalid']]);
    expect(failed.message).toContain('1 failed item of 2');
    expect(server.requests).toHaveLength(1); // the items were inline
  });

  it('poll requests keep their request options', async () => {
    const server = new MockServer().add(completedOperation());
    await makeClient(server).operations.wait(OP_ID, { requestOptions: { headers: { 'x-trace': 't1' } } });
    expect(server.last.headers.get('x-trace')).toBe('t1');
  });
});

describe('failed items', () => {
  it('from the inline items of a finished operation', async () => {
    const server = new MockServer();
    const items = await makeClient(server).operations.failedItems(completedOperation());
    expect(items.map((i) => i.doc_id)).toEqual(['doc-2']);
    expect(server.requests).toHaveLength(0);
  });

  it('listed when the operation is too large to carry its items', async () => {
    const big = completedOperation({ counts: { ...completedOperation().counts, total: 250, upserted: 247, failed: 3 } });
    delete big.items;
    const failed = operationItems()[1]!;
    const server = new MockServer()
      .add(page([failed, { ...failed, position: 7 }], 'n1'))
      .add(page([{ ...failed, position: 200 }]));
    const items = await makeClient(server).operations.failedItems(big);
    expect(items.map((i) => i.position)).toEqual([1, 7, 200]);
    expect(server.requests.map((r) => Object.fromEntries(r.url.searchParams))).toEqual([
      { status: 'failed', limit: '100' },
      { status: 'failed', limit: '100', cursor: 'n1' },
    ]);
  });

  it('by id fetches the operation first', async () => {
    const server = new MockServer().add(completedOperation());
    const items = await makeClient(server).operations.failedItems(OP_ID);
    expect(items).toHaveLength(1);
  });

  it('none when nothing failed', async () => {
    const ok = completedOperation({ counts: { ...completedOperation().counts, upserted: 2, failed: 0 } });
    const server = new MockServer();
    const c = makeClient(server);
    expect(await c.operations.failedItems(ok)).toEqual([]);
    expect(await c.operations.throwIfFailed(ok)).toBe(ok);
    expect(isSuccessful(ok)).toBe(true);
  });

  it('throwIfFailed: a failed or cancelled operation', async () => {
    const c = makeClient(new MockServer());
    const failed: Operation = {
      ...runningOperation(),
      status: 'failed',
      error: { code: 'index_deleted', message: 'the index was deleted' },
    };
    await expect(c.operations.throwIfFailed(failed)).rejects.toThrow(/failed: index_deleted: the index was deleted/);
    const cancelled: Operation = { ...runningOperation(), status: 'cancelled', counts: { ...runningOperation().counts, pending: 0, cancelled: 2 } };
    const err = (await c.operations.throwIfFailed(cancelled).catch((e: unknown) => e)) as OperationFailedError;
    expect(err).toBeInstanceOf(OperationFailedError);
    expect(err.message).toMatch(/cancelled \(2 of 2/);
    expect(err.failedItems).toEqual([]);
  });
});

describe('cancel', () => {
  it('a finished operation answers operation_finished', async () => {
    const server = new MockServer().add(errorBody('operation_finished'), 409);
    const err = await makeClient(server).operations.cancel(OP_ID).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(OperationFinishedError);
    expect((err as OperationFinishedError).operationStatus).toBe(errorBody('operation_finished').error.details?.status ?? null);
    expect(server.requests).toHaveLength(1);
  });
});
