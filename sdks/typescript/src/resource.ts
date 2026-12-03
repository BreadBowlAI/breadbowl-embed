// Shared plumbing for the resource classes: calls with metadata, mutations with idempotency keys,
// operation-creating calls with `wait`, and cursor pagination.
import {
  attachMeta,
  checkWait,
  type APIClientCore,
  type CallSpec,
  type MutationOptions,
  type OperationRequestOptions,
  type QueryValue,
  type RequestOptions,
  type WithMeta,
} from './core.js';
import type { OperationId } from './generated/meta.js';
import { Page, PagePromise, type PageBody } from './pagination.js';
import type { Index, Operation } from './types.js';

/** An index id (`idx_…`), an index name, or an object with the index's `id` (such as an `Index`). */
export type IndexRef = string | Pick<Index, 'id'>;

/** An operation id (`op_…`) or an object with the operation's `id` (such as an `Operation`). */
export type OperationRef = string | Pick<Operation, 'id'>;

export interface ListParams {
  /** Page size, 1–100 (server default 20). */
  limit?: number | undefined;
  /** `next_cursor` of the previous page; omit for the first page. */
  cursor?: string | undefined;
}

export function requireId(name: string, value: unknown): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
  return value;
}

export function indexRef(ref: IndexRef): string {
  return requireId('index', typeof ref === 'string' ? ref : (ref as { id?: unknown } | null)?.id);
}

export function operationRef(ref: OperationRef): string {
  return requireId('operation', typeof ref === 'string' ? ref : (ref as { id?: unknown } | null)?.id);
}

function checkLimit(limit: number | undefined): number | undefined {
  if (limit !== undefined && (!Number.isInteger(limit) || limit < 1 || limit > 100)) {
    throw new RangeError(`limit must be an integer from 1 to 100, got ${String(limit)}`);
  }
  return limit;
}

export abstract class Resource {
  constructor(protected readonly client: APIClientCore) {}

  protected async call<T extends object>(spec: CallSpec, options?: RequestOptions): Promise<WithMeta<T>> {
    const { body, meta } = await this.client.request<T>(spec, options);
    return attachMeta(body, meta);
  }

  /** A mutation: one `Idempotency-Key` for every attempt of this call. */
  protected mutate<T extends object>(spec: Omit<CallSpec, 'idempotencyKey'>, options?: MutationOptions): Promise<WithMeta<T>> {
    const key = options?.idempotencyKey ?? this.client.newIdempotencyKey();
    return this.call<T>({ ...spec, idempotencyKey: key }, options);
  }

  /** A mutation that creates an operation, with `Prefer: wait=N` when `wait` is given. */
  protected createOperation(
    spec: Omit<CallSpec, 'idempotencyKey' | 'waitSeconds'>,
    options?: OperationRequestOptions,
  ): Promise<WithMeta<Operation>> {
    const wait = checkWait(options?.wait);
    return this.mutate<Operation>(wait === undefined ? spec : { ...spec, waitSeconds: wait }, options);
  }

  protected paginate<T>(
    operation: OperationId,
    pathParams: Record<string, string>,
    query: Record<string, QueryValue>,
    params: ListParams,
    options?: RequestOptions,
  ): PagePromise<T> {
    const limit = checkLimit(params.limit);
    const fetchPage = async (cursor: string | undefined): Promise<Page<T>> => {
      const { body, meta } = await this.client.request<PageBody<T>>(
        { operation, pathParams, query: { ...query, limit, cursor } },
        options,
      );
      return new Page<T>(body, meta, cursor, (next) => fetchPage(next));
    };
    return new PagePromise(() => fetchPage(params.cursor));
  }
}
