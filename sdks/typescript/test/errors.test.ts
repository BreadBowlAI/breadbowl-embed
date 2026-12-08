// Error mapping: every code of the contract to its class, unknown codes by status, and the
// fields every error carries.
import { describe, expect, it } from 'vitest';
import * as sdk from '../src/index.js';
import { APIResponseError, APIStatusError, ERROR_DETAILS, InternalServerError, errorClassFor } from '../src/index.js';
import { FIXTURES, MockServer, makeClient } from './helpers.js';

const EXPECTED: Record<string, string> = {
  bad_request: 'BadRequestError',
  authentication_failed: 'AuthenticationError',
  api_key_expired: 'ApiKeyExpiredError',
  insufficient_credit: 'InsufficientCreditError',
  organization_suspended: 'OrganizationSuspendedError',
  insufficient_scope: 'InsufficientScopeError',
  not_found: 'NotFoundError',
  index_name_conflict: 'IndexNameConflictError',
  model_unavailable: 'ModelUnavailableError',
  operation_finished: 'OperationFinishedError',
  api_key_revoked: 'ApiKeyRevokedError',
  idempotency_request_in_progress: 'IdempotencyRequestInProgressError',
  model_retired: 'ModelRetiredError',
  payload_too_large: 'PayloadTooLargeError',
  unsupported_media_type: 'UnsupportedMediaTypeError',
  validation_error: 'RequestValidationError',
  invalid_cursor: 'InvalidCursorError',
  unsupported_model: 'UnsupportedModelError',
  model_deprecated: 'ModelDeprecatedError',
  unsupported_by_model: 'UnsupportedByModelError',
  unsupported_search_profile: 'UnsupportedSearchProfileError',
  unsupported_filter: 'UnsupportedFilterError',
  attention_limit_exceeded: 'AttentionLimitExceededError',
  representation_mismatch: 'RepresentationMismatchError',
  invalid_vectors: 'InvalidVectorsError',
  quota_exceeded: 'QuotaExceededError',
  scope_not_grantable: 'ScopeNotGrantableError',
  idempotency_key_reused: 'IdempotencyKeyReusedError',
  rate_limit_exceeded: 'RateLimitExceededError',
  concurrency_limit_exceeded: 'ConcurrencyLimitExceededError',
  queue_full: 'QueueFullError',
  usage_limit_exceeded: 'UsageLimitExceededError',
  internal_error: 'InternalServerError',
  service_unavailable: 'ServiceUnavailableError',
};

const BASE: Record<number, string> = {
  400: 'BadRequestError',
  401: 'AuthenticationError',
  402: 'PaymentRequiredError',
  403: 'PermissionDeniedError',
  404: 'NotFoundError',
  409: 'ConflictError',
  410: 'GoneError',
  413: 'PayloadTooLargeError',
  415: 'UnsupportedMediaTypeError',
  422: 'UnprocessableEntityError',
  429: 'RateLimitError',
  500: 'InternalServerError',
  503: 'ServiceUnavailableError',
};

const ALL_CODES = Object.entries(FIXTURES.error_codes).flatMap(([status, codes]) => codes.map((code) => [Number(status), code] as const));

describe('contract error examples', () => {
  it.each(FIXTURES.errors.map((e) => [`${e.status} ${e.code}`, e] as const))('%s', async (_n, e) => {
    const headers: Record<string, string> = { 'x-request-id': 'req-err-1' };
    if (e.status === 429) headers['Retry-After'] = '12';
    const server = new MockServer().add(e.body, e.status, headers);
    const err = await makeClient(server, { maxRetries: 0 }).usage.summary().catch((x: unknown) => x);
    expect(err).toBeInstanceOf(APIStatusError);
    const s = err as APIStatusError;
    expect(s.constructor.name).toBe(EXPECTED[e.code]);
    expect(s.name).toBe(EXPECTED[e.code]);
    expect(s.status).toBe(e.status);
    expect(s.code).toBe(e.code);
    expect(s.errorMessage).toBe(e.body.error.message);
    expect(s.message).toContain(e.body.error.message);
    expect(s.requestId).toBe('req-err-1');
    expect(s.message).toContain('req-err-1');
    expect(s.headers.get('x-request-id')).toBe('req-err-1');
    expect(s.details).toEqual(e.body.error.details ?? {});
    if (e.code in ERROR_DETAILS && e.body.error.details) {
      expect(s.detailsFor(e.code as keyof typeof ERROR_DETAILS)).toEqual(e.body.error.details);
    }
    expect(s.issues).toEqual(e.body.error.issues ?? []);
    expect(s.body).toEqual(e.body);
    if (e.status === 429) expect(s.retryAfter).toBe(12);
  });
});

describe('every documented code', () => {
  it('has its own exported class, under the class of its status', () => {
    expect(Object.keys(EXPECTED).sort()).toEqual([...new Set(ALL_CODES.map(([, c]) => c))].sort());
    for (const [status, code] of ALL_CODES) {
      const cls = errorClassFor(status, code);
      expect(cls.name, code).toBe(EXPECTED[code]);
      expect((sdk as Record<string, unknown>)[cls.name]).toBe(cls);
      const base = (sdk as unknown as Record<string, typeof APIStatusError>)[BASE[status]!]!;
      expect(cls === base || cls.prototype instanceof base, `${code} under ${BASE[status]}`).toBe(true);
    }
  });

  it.each(ALL_CODES)('%i %s is mapped from a response', async (status, code) => {
    const details = { k: 'v' };
    const server = new MockServer().add({ error: { code, message: `m ${code}`, details } }, status, { 'x-request-id': 'r1' });
    const err = (await makeClient(server, { maxRetries: 0 }).models.get('m').catch((x: unknown) => x)) as APIStatusError;
    expect(err.constructor.name).toBe(EXPECTED[code]);
    expect([err.status, err.code, err.errorMessage, err.requestId]).toEqual([status, code, `m ${code}`, 'r1']);
    expect(err.details).toEqual(details);
  });
});

describe('fallbacks', () => {
  it('maps unknown codes by status', () => {
    expect(errorClassFor(422, 'brand_new')).toBe(sdk.UnprocessableEntityError);
    expect(errorClassFor(429, 'brand_new')).toBe(sdk.RateLimitError);
    expect(errorClassFor(409, 'brand_new')).toBe(sdk.ConflictError);
    expect(errorClassFor(410, null)).toBe(sdk.GoneError);
    expect(errorClassFor(502, null)).toBe(InternalServerError);
    expect(errorClassFor(504, 'gateway_timeout')).toBe(InternalServerError);
    expect(errorClassFor(418, 'teapot')).toBe(APIStatusError);
    // A known code with the wrong status is handled by the status.
    expect(errorClassFor(400, 'not_found')).toBe(sdk.BadRequestError);
    expect(errorClassFor(500, 'queue_full')).toBe(InternalServerError);
  });

  it('an unknown code from the server keeps its code and is mapped by status', async () => {
    const server = new MockServer().add({ error: { code: 'shiny_new_code', message: 'new' } }, 422);
    const err = (await makeClient(server).usage.summary().catch((x: unknown) => x)) as APIStatusError;
    expect(err).toBeInstanceOf(sdk.UnprocessableEntityError);
    expect(err.code).toBe('shiny_new_code');
    expect(server.requests).toHaveLength(1);
  });

  it('typed details', () => {
    const scope = new sdk.InsufficientScopeError('x', { status: 403, code: 'insufficient_scope', requestId: null, details: { required_scope: 'indexes:write' } });
    expect(scope.requiredScope).toBe('indexes:write');
    const quota = new sdk.QuotaExceededError('x', {
      status: 422,
      code: 'quota_exceeded',
      requestId: null,
      details: { quota: 'index_chunks', limit: 100000, current: 99990, requested: 46 },
    });
    expect([quota.quota, quota.limit, quota.current, quota.requested]).toEqual(['index_chunks', 100000, 99990, 46]);
    expect(quota.detailsFor('quota_exceeded')?.quota).toBe('index_chunks');
    const mismatch = new sdk.RepresentationMismatchError('x', {
      status: 422,
      code: 'representation_mismatch',
      requestId: null,
      details: { expected: 'sha256:a', received: 'sha256:b' },
    });
    expect([mismatch.expected, mismatch.received]).toEqual(['sha256:a', 'sha256:b']);
    const unavailable = new sdk.ModelUnavailableError('x', {
      status: 409,
      code: 'model_unavailable',
      requestId: null,
      details: { model: 'm', representation_id: 'sha256:a', reason: 'representation_changed' },
    });
    expect([unavailable.model, unavailable.representationId, unavailable.reason]).toEqual(['m', 'sha256:a', 'representation_changed']);
    const finished = new sdk.OperationFinishedError('x', { status: 409, code: 'operation_finished', requestId: null, details: { status: 'completed' } });
    expect(finished.operationStatus).toBe('completed');
    expect(finished.status).toBe(409);
    // Missing or malformed details give null, not a crash.
    const empty = new sdk.QueueFullError('x', { status: 429, code: 'queue_full', requestId: null });
    expect([empty.pendingItems, empty.limit]).toEqual([null, null]);
    expect(empty.detailsFor('queue_full')).toBeNull();
    const malformed = new sdk.InvalidVectorsError('x', { status: 422, code: 'invalid_vectors', requestId: null, details: { path: 'nope', reason: 3 } });
    expect([malformed.path, malformed.reason]).toEqual([null, null]);
  });

  it('validation issues', async () => {
    const body = FIXTURES.errors.find((e) => e.code === 'validation_error')!.body;
    const server = new MockServer().add(body, 422);
    const err = (await makeClient(server).search('kb', { query: 'q', top_k: 1000 }).catch((x: unknown) => x)) as sdk.RequestValidationError;
    expect(err).toBeInstanceOf(sdk.RequestValidationError);
    expect(err.issues[0]).toEqual({ path: ['top_k'], code: 'too_big', message: 'must be <= 100' });
  });

  it('non-JSON error bodies', async () => {
    const server = new MockServer().addText('<html>Bad gateway</html>', 502);
    const err = await makeClient(server, { maxRetries: 0 }).models.get('m').catch((x: unknown) => x);
    expect(err).toBeInstanceOf(InternalServerError);
    expect((err as InternalServerError).code).toBeNull();
    expect((err as InternalServerError).errorMessage).toContain('Bad gateway');
  });

  it('401 exposes WWW-Authenticate and is not retried', async () => {
    const server = new MockServer().add({ error: { code: 'authentication_failed', message: 'nope' } }, 401, {
      'WWW-Authenticate': 'Bearer realm="bb-embed", error="invalid_token"',
    });
    const err = await makeClient(server).usage.summary().catch((x: unknown) => x);
    expect(err).toBeInstanceOf(sdk.AuthenticationError);
    expect((err as APIStatusError).headers.get('www-authenticate')).toMatch(/^Bearer/);
    expect(server.requests).toHaveLength(1);
  });

  it('2xx without JSON is an APIResponseError', async () => {
    const server = new MockServer().addText('not json', 200);
    await expect(makeClient(server).usage.summary()).rejects.toBeInstanceOf(APIResponseError);
    const arrays = new MockServer().add([1, 2]);
    await expect(makeClient(arrays).usage.summary()).rejects.toThrow(/JSON object/);
  });

  it('hierarchy', () => {
    expect(new sdk.APITimeoutError('t')).toBeInstanceOf(sdk.APIConnectionError);
    expect(new sdk.TensorEncodeError('t')).toBeInstanceOf(sdk.BreadBowlError);
    for (const name of [...Object.values(EXPECTED), ...Object.values(BASE)]) {
      const Cls = (sdk as unknown as Record<string, typeof APIStatusError>)[name]!;
      const err = new Cls('m', { status: 400, code: null, requestId: null });
      expect(err).toBeInstanceOf(sdk.BreadBowlError);
      expect(err).toBeInstanceOf(Error);
      expect(err.name).toBe(name);
    }
  });
});
