// Response bodies for operations without a contract example, built from the contract's examples
// where possible. contract.test.ts validates every one of them against its schema.
import type { components } from '../src/index.js';
import { explainedRerank } from './attribution-data.js';
import { example } from './helpers.js';

type S = components['schemas'];

export const INDEX_ID = 'idx_01JDZ3K6Q8R9S0T1V2W3X4Y5Z6';
export const OP_ID = 'op_01JDZ3K6Q8R9S0T1V2W3X4Y5Z6';
export const KEY_ID = 'key_01JDZ3K6Q8R9S0T1V2W3X4Y5Z6';
export const REPRESENTATION_ID = 'sha256:93153068f8158c80d43e99ec2861fc54cac5e47976e6cd85d79ab729a090db97';

/** The contract's finished operation (one upserted item, one failed). */
export function completedOperation(overrides: Partial<S['Operation']> = {}): S['Operation'] {
  return { ...(example('getOperation') as S['Operation']), ...overrides };
}

/** An operation still running: no items yet, `pending` items left. */
export function runningOperation(overrides: Partial<S['Operation']> = {}): S['Operation'] {
  const op = completedOperation();
  delete op.items;
  return {
    ...op,
    status: 'running',
    counts: { ...op.counts, pending: 2, upserted: 0, failed: 0 },
    usage: { input_tokens: 0, chunks_written: 0 },
    finished_at: null,
    ...overrides,
  };
}

export function operationItems(): S['OperationItem'][] {
  return completedOperation().items!;
}

export function page<T>(data: T[], nextCursor: string | null = null): { data: T[]; has_more: boolean; next_cursor: string | null } {
  return { data, has_more: nextCursor !== null, next_cursor: nextCursor };
}

export function apiKey(overrides: Partial<S['ApiKey']> = {}): S['ApiKey'] {
  return {
    id: KEY_ID,
    name: 'ingest worker',
    prefix: 'bb_live_Xk2',
    scopes: ['indexes:read', 'indexes:write'],
    status: 'active',
    rate_limits: { requests_per_minute: null, max_concurrent_requests: 4 },
    expires_at: null,
    revoked_at: null,
    revokes_at: null,
    last_used_at: '2026-12-03T10:00:00Z',
    created_at: '2026-12-01T09:00:00Z',
    ...overrides,
  };
}

export function createdApiKey(): S['CreatedApiKey'] {
  return { ...apiKey(), secret: 'bb_live_Xk2-not-a-real-secret' };
}

export function documentSummary(docId = 'doc-1'): S['DocumentSummary'] {
  const d = example('getDocument') as S['Document'];
  return {
    doc_id: docId,
    metadata: d.metadata,
    content_hash: d.content_hash,
    token_count: d.token_count,
    chunk_count: d.chunk_count,
    updated_at: d.updated_at,
  };
}

export function tokenizeResponse(): S['TokenizeResponse'] {
  return {
    model: example('getIndex').model,
    data: [
      {
        index: 0,
        token_count: 4,
        truncated: false,
        untruncated_token_count: 4,
        tokens: [
          { id: 0, text: '<s>', segment: 'special', start: null, end: null },
          { id: 1, text: 'Keys', segment: 'input', start: 0, end: 4 },
          { id: 2, text: ' rotate', segment: 'input', start: 4, end: 11 },
          { id: 3, text: '</s>', segment: 'special', start: null, end: null },
        ],
      },
    ],
  };
}

export function dailyUsage(): S['DailyUsage'] {
  const meters = (example('getUsage') as S['UsageSummary']).meters;
  return {
    start: '2026-12-01',
    end: '2026-12-02',
    group_by: 'index',
    data: [
      { date: '2026-12-01', group: { index_id: INDEX_ID }, meters, stored_chunks: 3456, stored_text_bytes: 4194304 },
      { date: '2026-12-02', group: { index_id: INDEX_ID }, meters, stored_chunks: 3456, stored_text_bytes: 4194304 },
    ],
  };
}

export function deleteIndexResponse(): S['DeleteIndexResponse'] {
  return { id: INDEX_ID, name: 'support-articles', deleted: true };
}

export function deleteDocumentResponse(docId = 'doc-1'): S['DeleteDocumentResponse'] {
  return { doc_id: docId, deleted: true, chunk_count: 1 };
}

export function readinessNotReady(): S['ReadinessStatus'] {
  return { ok: false, models: [{ id: 'breadbowl-embed-v1.3', ready: false }] };
}

/** Every sample with the schema it must satisfy. */
export function allSamples(): [string, string, unknown][] {
  return [
    ['running operation', 'Operation', runningOperation()],
    ['operation list', 'OperationList', page([completedOperation()], 'c1')],
    ['operation item list', 'OperationItemList', page(operationItems())],
    ['api key', 'ApiKey', apiKey()],
    ['created api key', 'CreatedApiKey', createdApiKey()],
    ['api key list', 'ApiKeyList', page([apiKey()])],
    ['document list', 'DocumentList', page([documentSummary('a'), documentSummary('b')])],
    ['tokenize', 'TokenizeResponse', tokenizeResponse()],
    ['daily usage', 'DailyUsage', dailyUsage()],
    ['delete index', 'DeleteIndexResponse', deleteIndexResponse()],
    ['delete document', 'DeleteDocumentResponse', deleteDocumentResponse()],
    ['model list', 'ModelList', page([example('getModel')])],
    ['index list', 'IndexList', page([example('getIndex')], 'c1')],
    ['readiness 503', 'ReadinessStatus', readinessNotReady()],
    ['explained rerank', 'RerankResponse', explainedRerank()],
  ];
}
