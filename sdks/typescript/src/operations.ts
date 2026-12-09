// Operations: durable background jobs created by upsert, put and delete-many. `wait` polls with
// long-polling (`Prefer: wait=N` on GET) and honours `Retry-After`.
import { checkWait, isAborted, MAX_WAIT_SECONDS, type MutationOptions, type RequestOptions, type WithMeta } from './core.js';
import { APIUserAbortError, OperationFailedError, OperationWaitTimeoutError } from './errors.js';
import type { PagePromise } from './pagination.js';
import { indexRef, operationRef, Resource, type IndexRef, type ListParams, type OperationRef } from './resource.js';
import type { Operation, OperationItem, OperationItemStatus, OperationStatus } from './types.js';

export interface ListOperationsParams extends ListParams {
  /** Only operations on this index (id or name). */
  index?: IndexRef | undefined;
  status?: OperationStatus | undefined;
}

export interface ListOperationItemsParams extends ListParams {
  /** Only items in this status, for example `failed`. */
  status?: OperationItemStatus | undefined;
}

export interface GetOperationOptions extends RequestOptions {
  /** Long-poll: the server answers when the operation finishes or after this many seconds (0–60). */
  wait?: number | undefined;
}

export interface WaitOptions {
  /** Give up after this long and throw `OperationWaitTimeoutError` (default: no limit). */
  timeoutMs?: number | undefined;
  signal?: AbortSignal | undefined;
  /**
   * Hold each poll open on the server with `Prefer: wait=N` (default true), so the operation is
   * seen as soon as it finishes. Off: plain polls.
   */
  longPoll?: boolean | undefined;
  /** First pause between polls when the server sends no `Retry-After` and did not hold the poll (default 1000). */
  pollIntervalMs?: number | undefined;
  /** Pauses grow by half up to this (default 10 000). */
  maxPollIntervalMs?: number | undefined;
  /** Throw `OperationFailedError` when the finished operation failed, was cancelled or has failed items. */
  throwOnFailure?: boolean | undefined;
  /** Options for each poll request (timeouts, retries, headers). */
  requestOptions?: Omit<RequestOptions, 'signal'> | undefined;
}

const FINAL: readonly OperationStatus[] = ['completed', 'failed', 'cancelled'];

/** `completed`, `failed` or `cancelled`: the operation will not change any more. */
export function isFinished(operation: Pick<Operation, 'status'>): boolean {
  return FINAL.includes(operation.status);
}

/** Whether every item succeeded: completed, with no failed items. */
export function isSuccessful(operation: Pick<Operation, 'status' | 'counts'>): boolean {
  return operation.status === 'completed' && operation.counts.failed === 0;
}

function asOperation(ref: OperationRef): Operation | null {
  if (typeof ref === 'string') return null;
  const op = ref as Partial<Operation>;
  return typeof op.status === 'string' && typeof op.counts === 'object' ? (op as Operation) : null;
}

function retryAfterOf(op: Operation | null): number | null {
  const meta = (op as Partial<WithMeta<Operation>> | null)?.meta;
  return meta?.retryAfter ?? null;
}

export class OperationsResource extends Resource {
  /** The organization's operations, newest first. */
  list(params: ListOperationsParams = {}, options?: RequestOptions): PagePromise<Operation> {
    return this.paginate<Operation>(
      'listOperations',
      {},
      { index: params.index === undefined ? undefined : indexRef(params.index), status: params.status },
      params,
      options,
    );
  }

  /** An operation with its progress and counts; a finished one with at most 100 items includes them. */
  get(operation: OperationRef, options: GetOperationOptions = {}): Promise<WithMeta<Operation>> {
    const { wait, ...requestOptions } = options;
    const waitSeconds = checkWait(wait);
    return this.call<Operation>(
      {
        operation: 'getOperation',
        pathParams: { operation_id: operationRef(operation) },
        ...(waitSeconds === undefined ? {} : { waitSeconds }),
      },
      requestOptions,
    );
  }

  /** An operation's items in request order, optionally only one status (`{ status: 'failed' }`). */
  listItems(operation: OperationRef, params: ListOperationItemsParams = {}, options?: RequestOptions): PagePromise<OperationItem> {
    return this.paginate<OperationItem>(
      'listOperationItems',
      { operation_id: operationRef(operation) },
      { status: params.status },
      params,
      options,
    );
  }

  /**
   * Stop an operation: items not yet started become `cancelled`; committed items stay. A finished
   * operation fails with `OperationFinishedError` (409).
   */
  cancel(operation: OperationRef, options?: MutationOptions): Promise<WithMeta<Operation>> {
    return this.mutate<Operation>({ operation: 'cancelOperation', pathParams: { operation_id: operationRef(operation) } }, options);
  }

  /**
   * Wait until an operation finishes and return it. Pass the operation a call returned to honour
   * its `Retry-After` before the first poll. Each poll is held open on the server for up to 60 s
   * (`longPoll`); otherwise polls follow `Retry-After` or a growing interval.
   */
  async wait(operation: OperationRef, options: WaitOptions = {}): Promise<WithMeta<Operation>> {
    const id = operationRef(operation);
    const { signal, requestOptions } = options;
    const longPoll = options.longPoll ?? true;
    const maxInterval = options.maxPollIntervalMs ?? 10_000;
    let interval = Math.min(options.pollIntervalMs ?? 1000, maxInterval);
    if (options.timeoutMs !== undefined && !(options.timeoutMs >= 0)) throw new RangeError('timeoutMs must be >= 0');
    const now = (): number => this.client._now();
    const deadline = options.timeoutMs === undefined ? Infinity : now() + options.timeoutMs;

    let last = asOperation(operation);
    if (last && isFinished(last)) return this.finish(last as WithMeta<Operation>, options);
    const firstRetryAfter = retryAfterOf(last);
    let delayMs = firstRetryAfter === null ? 0 : firstRetryAfter * 1000;

    for (;;) {
      if (isAborted(signal)) throw new APIUserAbortError('wait aborted', { cause: signal?.reason });
      let remaining = deadline - now();
      if (delayMs > 0 && remaining > 0) {
        await this.client._sleep(Math.min(delayMs, remaining), signal);
        remaining = deadline - now();
      }
      if (remaining <= 0 && last) throw new OperationWaitTimeoutError(last, options.timeoutMs ?? 0);
      const holdSeconds = longPoll ? Math.min(MAX_WAIT_SECONDS, Math.floor(remaining / 1000)) : 0;
      const current = await this.get(id, { ...requestOptions, signal, ...(holdSeconds >= 1 ? { wait: holdSeconds } : {}) });
      last = current;
      if (isFinished(current)) return this.finish(current, options);
      if (current.meta.retryAfter !== null) delayMs = current.meta.retryAfter * 1000;
      else if (holdSeconds >= 1 && current.meta.headers.has('preference-applied')) delayMs = 0; // the server held the poll
      else {
        delayMs = interval;
        interval = Math.min(interval * 1.5, maxInterval);
      }
    }
  }

  private async finish(operation: WithMeta<Operation>, options: WaitOptions): Promise<WithMeta<Operation>> {
    if (options.throwOnFailure) await this.throwIfFailed(operation, { ...options.requestOptions, signal: options.signal });
    return operation;
  }

  /**
   * The failed items of an operation, in request order: the inline `items` of a finished
   * operation when it has them all, otherwise `listItems` with `status: 'failed'`.
   */
  async failedItems(operation: OperationRef, options?: RequestOptions): Promise<OperationItem[]> {
    const op = asOperation(operation) ?? (await this.get(operation, options));
    if (op.counts.failed === 0) return [];
    if (op.items && op.items.length === op.counts.total) return op.items.filter((item) => item.status === 'failed');
    const out: OperationItem[] = [];
    for await (const item of this.listItems(op.id, { status: 'failed', limit: 100 }, options)) out.push(item);
    return out;
  }

  /**
   * Throw `OperationFailedError` if the operation failed as a whole, was cancelled, or has failed
   * items (with those items); otherwise return it. Call it on a finished operation.
   */
  async throwIfFailed<T extends Operation>(operation: T | string, options?: RequestOptions): Promise<T> {
    const op = (asOperation(operation) ?? (await this.get(operation, options))) as T;
    if (op.status === 'failed' || op.status === 'cancelled') {
      throw new OperationFailedError(op, op.counts.failed > 0 ? await this.failedItems(op, options) : []);
    }
    if (op.counts.failed > 0) throw new OperationFailedError(op, await this.failedItems(op, options));
    return op;
  }
}
