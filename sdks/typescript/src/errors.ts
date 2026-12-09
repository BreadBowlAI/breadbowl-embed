// Typed errors mapped from the contract's {error: {code, message, issues?, details?}} envelope.
// The shape of `details` per code comes from the contract's x-error-details (generated as
// ErrorDetailsByCode). A code this SDK does not know is mapped by its HTTP status.
import type { ErrorDetailsByCode } from './generated/meta.js';
import type { ApiKeyScope, Operation, OperationItem, OperationStatus, ValidationIssue } from './types.js';

export class BreadBowlError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = new.target.name;
  }
}

/** A tensor's data does not match its dtype, shape or encoding. */
export class TensorDecodeError extends BreadBowlError {}

/** Values cannot be encoded as a contract tensor (wrong length, non-finite, out of float16 range). */
export class TensorEncodeError extends BreadBowlError {}

/** The request never produced an HTTP response. */
export class APIConnectionError extends BreadBowlError {}

/** The request timed out (per attempt, see `timeoutMs`). */
export class APITimeoutError extends APIConnectionError {}

/** The caller aborted the request through its `signal`. Never retried. */
export class APIUserAbortError extends BreadBowlError {}

/** A 2xx response whose body is not the JSON the contract promises. */
export class APIResponseError extends BreadBowlError {
  readonly status: number;
  readonly requestId: string | null;
  readonly body: unknown;
  constructor(message: string, init: { status: number; requestId: string | null; body?: unknown }) {
    super(message);
    this.status = init.status;
    this.requestId = init.requestId;
    this.body = init.body;
  }
}

export interface APIStatusErrorInit {
  status: number;
  code: string | null;
  requestId: string | null;
  details?: Record<string, unknown> | undefined;
  issues?: ValidationIssue[] | undefined;
  /** Seconds, from `Retry-After`. */
  retryAfter?: number | null | undefined;
  headers?: Headers | undefined;
  body?: unknown;
}

/**
 * A non-2xx response. `code` is the stable machine-readable error code; `errorMessage` is the
 * server's human-readable message (not stable; do not parse it). `message` adds the status, the
 * code and the request id, for logs.
 */
export class APIStatusError extends BreadBowlError {
  readonly status: number;
  readonly code: string | null;
  readonly errorMessage: string;
  readonly requestId: string | null;
  readonly details: Record<string, unknown>;
  readonly issues: ValidationIssue[];
  /** Seconds to wait before retrying, from `Retry-After` (null when absent). */
  readonly retryAfter: number | null;
  readonly headers: Headers;
  readonly body: unknown;

  constructor(message: string, init: APIStatusErrorInit) {
    const rid = init.requestId ? ` (request id ${init.requestId})` : '';
    super(`${init.status} ${init.code ?? 'error'}: ${message}${rid}`);
    this.status = init.status;
    this.code = init.code;
    this.errorMessage = message;
    this.requestId = init.requestId;
    this.details = init.details ?? {};
    this.issues = init.issues ?? [];
    this.retryAfter = init.retryAfter ?? null;
    this.headers = init.headers ?? new Headers();
    this.body = init.body;
  }

  /**
   * `details` typed by the contract for `code`, or null when this error has another code or
   * no details: `err.detailsFor('quota_exceeded')?.limit`.
   */
  detailsFor<C extends keyof ErrorDetailsByCode>(code: C): ErrorDetailsByCode[C] | null {
    if (this.code !== code || Object.keys(this.details).length === 0) return null;
    return this.details as unknown as ErrorDetailsByCode[C];
  }
}

const str = (v: unknown): string | null => (typeof v === 'string' ? v : null);
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const strs = (v: unknown): string[] | null => (Array.isArray(v) && v.every((x) => typeof x === 'string') ? v : null);
const path = (v: unknown): (string | number)[] | null =>
  Array.isArray(v) && v.every((x) => typeof x === 'string' || typeof x === 'number') ? v : null;

// ------------------------------------------------------------------ 400
export class BadRequestError extends APIStatusError {}

// ------------------------------------------------------------------ 401
export class AuthenticationError extends APIStatusError {}
export class ApiKeyExpiredError extends AuthenticationError {}

// ------------------------------------------------------------------ 402
export class PaymentRequiredError extends APIStatusError {}
/**
 * The organization pays from prepaid credit and its balance is used up. Not retried: add credit
 * in the console, then send the request again. Reading, listing and deleting keep working.
 */
export class InsufficientCreditError extends PaymentRequiredError {
  /** The credit balance in US dollars (a decimal string), zero or slightly below. */
  get balanceUsd(): string | null {
    return str(this.details.balance_usd);
  }
}

// ------------------------------------------------------------------ 403
export class PermissionDeniedError extends APIStatusError {}
export class OrganizationSuspendedError extends PermissionDeniedError {}
export class InsufficientScopeError extends PermissionDeniedError {
  get requiredScope(): ApiKeyScope | null {
    return str(this.details.required_scope) as ApiKeyScope | null;
  }
}

// ------------------------------------------------------------------ 404
export class NotFoundError extends APIStatusError {}

// ------------------------------------------------------------------ 409
export class ConflictError extends APIStatusError {}
export class IndexNameConflictError extends ConflictError {
  /** The existing index with that name. */
  get indexId(): string | null {
    return str(this.details.index_id);
  }
}
/**
 * The index's model or representation is not served by this deployment. Not retried: it
 * resolves only if the model is served again.
 */
export class ModelUnavailableError extends ConflictError {
  get model(): string | null {
    return str(this.details.model);
  }
  get representationId(): string | null {
    return str(this.details.representation_id);
  }
  /** `not_served` or `representation_changed`. */
  get reason(): 'not_served' | 'representation_changed' | null {
    const v = this.details.reason;
    return v === 'not_served' || v === 'representation_changed' ? v : null;
  }
}
export class OperationFinishedError extends ConflictError {
  /** The operation's final status (`details.status`). */
  get operationStatus(): OperationStatus | null {
    return str(this.details.status) as OperationStatus | null;
  }
}
export class ApiKeyRevokedError extends ConflictError {}
/** A request with the same `Idempotency-Key` is still running. Retried automatically. */
export class IdempotencyRequestInProgressError extends ConflictError {}

// ------------------------------------------------------------------ 410
export class GoneError extends APIStatusError {}
export class ModelRetiredError extends GoneError {
  get model(): string | null {
    return str(this.details.model);
  }
  /** The model to move to, if any. */
  get replacement(): string | null {
    return str(this.details.replacement);
  }
}

// ------------------------------------------------------------------ 413, 415
export class PayloadTooLargeError extends APIStatusError {}
export class UnsupportedMediaTypeError extends APIStatusError {}

// ------------------------------------------------------------------ 422
export class UnprocessableEntityError extends APIStatusError {}
/** `validation_error`: see `issues`. */
export class RequestValidationError extends UnprocessableEntityError {}
export class InvalidCursorError extends UnprocessableEntityError {}
export class UnsupportedModelError extends UnprocessableEntityError {
  /** The requested id or alias. */
  get model(): string | null {
    return str(this.details.model);
  }
  /** Ids and aliases that are served. */
  get available(): string[] | null {
    return strs(this.details.available);
  }
}
export class ModelDeprecatedError extends UnprocessableEntityError {
  get model(): string | null {
    return str(this.details.model);
  }
  get sunsetAt(): string | null {
    return str(this.details.sunset_at);
  }
  get replacement(): string | null {
    return str(this.details.replacement);
  }
}
export class UnsupportedByModelError extends UnprocessableEntityError {
  get model(): string | null {
    return str(this.details.model);
  }
  /** The unsupported operation or option, such as `explain` or `vector_queries`. */
  get feature(): string | null {
    return str(this.details.feature);
  }
}
export class UnsupportedSearchProfileError extends UnprocessableEntityError {
  get searchProfile(): string | null {
    return str(this.details.search_profile);
  }
  get available(): string[] | null {
    return strs(this.details.available);
  }
}
export class UnsupportedFilterError extends UnprocessableEntityError {
  /** Location of the offending condition in `filter`. */
  get path(): (string | number)[] | null {
    return path(this.details.path);
  }
  get reason(): string | null {
    return str(this.details.reason);
  }
}
export class AttentionLimitExceededError extends UnprocessableEntityError {
  get limit(): number | null {
    return num(this.details.limit);
  }
  get requested(): number | null {
    return num(this.details.requested);
  }
}
/** The request's `representation_id` is not the index's (or model's). */
export class RepresentationMismatchError extends UnprocessableEntityError {
  get expected(): string | null {
    return str(this.details.expected);
  }
  get received(): string | null {
    return str(this.details.received);
  }
}
/** Precomputed vectors have the wrong shape or routing slots that are not L2-normalized. */
export class InvalidVectorsError extends UnprocessableEntityError {
  get path(): (string | number)[] | null {
    return path(this.details.path);
  }
  get reason(): string | null {
    return str(this.details.reason);
  }
}
export class QuotaExceededError extends UnprocessableEntityError {
  /** `indexes`, `stored_chunks`, `index_chunks`, `chunks_per_document` or `api_keys`. */
  get quota(): string | null {
    return str(this.details.quota);
  }
  get limit(): number | null {
    return num(this.details.limit);
  }
  get current(): number | null {
    return num(this.details.current);
  }
  get requested(): number | null {
    return num(this.details.requested);
  }
}
export class ScopeNotGrantableError extends UnprocessableEntityError {
  /** Requested scopes the calling key does not hold. */
  get scopes(): ApiKeyScope[] | null {
    return strs(this.details.scopes) as ApiKeyScope[] | null;
  }
}
/** The same `Idempotency-Key` was sent with another body. */
export class IdempotencyKeyReusedError extends UnprocessableEntityError {}

// ------------------------------------------------------------------ 429
export class RateLimitError extends APIStatusError {}
export class RateLimitExceededError extends RateLimitError {}
export class ConcurrencyLimitExceededError extends RateLimitError {}
/** Too many pending operation items in the organization. Retried after `Retry-After`. */
export class QueueFullError extends RateLimitError {
  get pendingItems(): number | null {
    return num(this.details.pending_items);
  }
  get limit(): number | null {
    return num(this.details.limit);
  }
}
/** The period's allowance is exhausted; `retryAfter` points to the next period. Not retried. */
export class UsageLimitExceededError extends RateLimitError {
  /** The allowance, a decimal string. */
  get limit(): string | null {
    return str(this.details.limit);
  }
  get periodEnd(): string | null {
    return str(this.details.period_end);
  }
}

// ------------------------------------------------------------------ 5xx
/** 500 and any other 5xx except 503. */
export class InternalServerError extends APIStatusError {}
export class ServiceUnavailableError extends APIStatusError {}

type StatusErrorClass = new (message: string, init: APIStatusErrorInit) => APIStatusError;

const BY_CODE: Record<string, StatusErrorClass> = {
  bad_request: BadRequestError,
  authentication_failed: AuthenticationError,
  api_key_expired: ApiKeyExpiredError,
  insufficient_credit: InsufficientCreditError,
  organization_suspended: OrganizationSuspendedError,
  insufficient_scope: InsufficientScopeError,
  not_found: NotFoundError,
  index_name_conflict: IndexNameConflictError,
  model_unavailable: ModelUnavailableError,
  operation_finished: OperationFinishedError,
  api_key_revoked: ApiKeyRevokedError,
  idempotency_request_in_progress: IdempotencyRequestInProgressError,
  model_retired: ModelRetiredError,
  payload_too_large: PayloadTooLargeError,
  unsupported_media_type: UnsupportedMediaTypeError,
  validation_error: RequestValidationError,
  invalid_cursor: InvalidCursorError,
  unsupported_model: UnsupportedModelError,
  model_deprecated: ModelDeprecatedError,
  unsupported_by_model: UnsupportedByModelError,
  unsupported_search_profile: UnsupportedSearchProfileError,
  unsupported_filter: UnsupportedFilterError,
  attention_limit_exceeded: AttentionLimitExceededError,
  representation_mismatch: RepresentationMismatchError,
  invalid_vectors: InvalidVectorsError,
  quota_exceeded: QuotaExceededError,
  scope_not_grantable: ScopeNotGrantableError,
  idempotency_key_reused: IdempotencyKeyReusedError,
  rate_limit_exceeded: RateLimitExceededError,
  concurrency_limit_exceeded: ConcurrencyLimitExceededError,
  queue_full: QueueFullError,
  usage_limit_exceeded: UsageLimitExceededError,
  internal_error: InternalServerError,
  service_unavailable: ServiceUnavailableError,
};

const BY_STATUS: Record<number, StatusErrorClass> = {
  400: BadRequestError,
  401: AuthenticationError,
  402: PaymentRequiredError,
  403: PermissionDeniedError,
  404: NotFoundError,
  409: ConflictError,
  410: GoneError,
  413: PayloadTooLargeError,
  415: UnsupportedMediaTypeError,
  422: UnprocessableEntityError,
  429: RateLimitError,
  503: ServiceUnavailableError,
};

function statusClass(status: number): StatusErrorClass {
  const cls = BY_STATUS[status];
  if (cls) return cls;
  return status >= 500 ? InternalServerError : APIStatusError;
}

/**
 * The error class for a status and code. A known code wins only when its status matches; an
 * unknown code is handled by its status, as the contract requires.
 */
export function errorClassFor(status: number, code: string | null | undefined): StatusErrorClass {
  const base = statusClass(status);
  const specific = code ? BY_CODE[code] : undefined;
  if (specific && (specific === base || specific.prototype instanceof base)) return specific;
  return base;
}

// ------------------------------------------------------------------ operations

/**
 * A finished operation did not fully succeed: it `failed` as a whole (`operation.error`), was
 * `cancelled`, or some of its items failed (`failedItems`). Thrown by `operations.throwIfFailed`.
 */
export class OperationFailedError extends BreadBowlError {
  readonly operation: Operation;
  /** The items with status `failed`, in request order. Empty when the operation itself failed. */
  readonly failedItems: OperationItem[];

  constructor(operation: Operation, failedItems: OperationItem[]) {
    let what: string;
    if (operation.status === 'failed') {
      what = `failed: ${operation.error ? `${operation.error.code}: ${operation.error.message}` : 'no reason given'}`;
    } else if (operation.status === 'cancelled') {
      what = `was cancelled (${operation.counts.cancelled} of ${operation.counts.total} items cancelled)`;
    } else {
      const n = operation.counts.failed;
      const first = failedItems[0];
      const sample = first?.error ? `; first: ${first.doc_id}: ${first.error.code}: ${first.error.message}` : '';
      what = `has ${n} failed item${n === 1 ? '' : 's'} of ${operation.counts.total}${sample}`;
    }
    super(`operation ${operation.id} ${what}`);
    this.operation = operation;
    this.failedItems = failedItems;
  }
}

/** `operations.wait` gave up before the operation finished. The operation keeps running. */
export class OperationWaitTimeoutError extends BreadBowlError {
  /** The operation as last seen. */
  readonly operation: Operation;
  constructor(operation: Operation, timeoutMs: number) {
    const done = operation.counts.total - operation.counts.pending;
    super(
      `operation ${operation.id} is still ${operation.status} after ${timeoutMs} ms ` +
        `(${done} of ${operation.counts.total} items done); it keeps running on the server`,
    );
    this.operation = operation;
  }
}
