// The BreadBowl client: resources mirroring the v2 API over the generated contract types.
import { APIClientCore, type ClientOptions, type MutationOptions, type OperationRequestOptions, type RequestOptions, type WithMeta } from './core.js';
import { ingest, type IngestOptions, type IngestResult, type IngestSource } from './ingest.js';
import { OperationsResource } from './operations.js';
import type { PagePromise } from './pagination.js';
import { indexRef, requireId, Resource, type IndexRef, type ListParams } from './resource.js';
import type {
  ApiKey,
  ApiKeyStatus,
  CreateApiKeyRequest,
  CreatedApiKey,
  CreateIndexRequest,
  DailyUsage,
  DeleteDocumentResponse,
  DeleteDocumentsRequest,
  DeleteIndexResponse,
  Document,
  DocumentInput,
  DocumentSummary,
  EncodeRequest,
  EncodeResponse,
  EncodingFormat,
  HealthStatus,
  Index,
  Model,
  Operation,
  Organization,
  PutDocumentRequest,
  ReadinessStatus,
  RerankRequest,
  RerankResponse,
  RotateApiKeyRequest,
  SearchRequest,
  SearchResponse,
  TensorDtype,
  TokenizeRequest,
  TokenizeResponse,
  UpdateApiKeyRequest,
  UpdateDocumentRequest,
  UpdateIndexRequest,
  UpsertDocumentsRequest,
  UsageSummary,
} from './types.js';

export interface ListIndexesParams extends ListParams {
  /** Only the index with exactly this name. */
  name?: string | undefined;
}

export interface ListDocumentsParams extends ListParams {
  /** Only documents whose `doc_id` starts with this string. */
  docIdPrefix?: string | undefined;
}

/** Parts `documents.get` can add: chunk offsets, text (indexes that store it), stored vectors. */
export type DocumentIncludePart = 'chunks' | 'text' | 'vectors';

export interface GetDocumentParams {
  include?: readonly DocumentIncludePart[] | undefined;
  /** Tensor encoding of returned vectors (default `base64`). */
  encodingFormat?: EncodingFormat | undefined;
  /** Element type of returned vectors (default `float16`). */
  dtype?: TensorDtype | undefined;
}

export interface ListApiKeysParams extends ListParams {
  status?: ApiKeyStatus | undefined;
}

export interface DailyUsageParams {
  /** First UTC day: `YYYY-MM-DD`, or a Date (its UTC day). */
  start: string | Date;
  /** Last UTC day, inclusive, at most 93 days after `start`. */
  end: string | Date;
  /** Split each day by model, operation or index (default `none`). */
  groupBy?: 'none' | 'model' | 'operation' | 'index' | undefined;
}

function utcDay(name: string, value: string | Date): string {
  if (value instanceof Date) {
    if (Number.isNaN(value.getTime())) throw new RangeError(`${name} is an invalid Date`);
    return value.toISOString().slice(0, 10);
  }
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) throw new RangeError(`${name} must be YYYY-MM-DD, got ${JSON.stringify(value)}`);
  return value;
}

function upsertBody(documents: readonly DocumentInput[] | UpsertDocumentsRequest): UpsertDocumentsRequest {
  if (Array.isArray(documents)) return { documents: documents as DocumentInput[] };
  const body = documents as UpsertDocumentsRequest;
  if (!Array.isArray(body.documents)) throw new TypeError('documents must be an array, or { documents: [...] }');
  return body;
}

export class ModelsResource extends Resource {
  /** Every model this deployment knows, including deprecated and retired ones; default first. */
  list(params: ListParams = {}, options?: RequestOptions): PagePromise<Model> {
    return this.paginate<Model>('listModels', {}, {}, params, options);
  }

  /** A model by id (`breadbowl-embed-v1.3`) or alias (`breadbowl-embed`). */
  get(model: string, options?: RequestOptions): Promise<WithMeta<Model>> {
    return this.call<Model>({ operation: 'getModel', pathParams: { model: requireId('model', model) } }, options);
  }
}

export class DocumentsResource extends Resource {
  /**
   * Queue 1 to `limits.max_documents_per_batch` documents for upsert and return the operation.
   * Pass an array, or `{ documents, representation_id, force }`. With `wait: N` the server holds
   * the response up to N seconds for the operation to finish. For any number of documents, use
   * `client.ingest`.
   */
  upsert(
    index: IndexRef,
    documents: readonly DocumentInput[] | UpsertDocumentsRequest,
    options?: OperationRequestOptions,
  ): Promise<WithMeta<Operation>> {
    return this.createOperation(
      { operation: 'upsertDocuments', pathParams: { index: indexRef(index) }, body: upsertBody(documents) },
      options,
    );
  }

  /**
   * Upsert one document through a one-item operation. Without `wait` the server waits up to 30 s;
   * the operation's single item says what happened.
   */
  put(index: IndexRef, docId: string, document: PutDocumentRequest, options?: OperationRequestOptions): Promise<WithMeta<Operation>> {
    return this.createOperation(
      {
        operation: 'putDocument',
        pathParams: { index: indexRef(index), doc_id: requireId('docId', docId) },
        body: document,
      },
      options,
    );
  }

  /** A stored document; `include` adds its chunks, its text and the chunks' stored vectors. */
  get(index: IndexRef, docId: string, params: GetDocumentParams = {}, options?: RequestOptions): Promise<WithMeta<Document>> {
    return this.call<Document>(
      {
        operation: 'getDocument',
        pathParams: { index: indexRef(index), doc_id: requireId('docId', docId) },
        query: {
          include: params.include && params.include.length > 0 ? params.include.join(',') : undefined,
          encoding_format: params.encodingFormat,
          dtype: params.dtype,
        },
      },
      options,
    );
  }

  /** An index's documents by `doc_id` (UTF-8 byte order). */
  list(index: IndexRef, params: ListDocumentsParams = {}, options?: RequestOptions): PagePromise<DocumentSummary> {
    return this.paginate<DocumentSummary>(
      'listDocuments',
      { index: indexRef(index) },
      { doc_id_prefix: params.docIdPrefix },
      params,
      options,
    );
  }

  /**
   * Change a document's metadata without re-encoding it: `mode: 'merge'` (default) sets the
   * given keys and removes those in `remove`; `mode: 'replace'` replaces all metadata.
   */
  update(index: IndexRef, docId: string, changes: UpdateDocumentRequest, options?: MutationOptions): Promise<WithMeta<Document>> {
    return this.mutate<Document>(
      {
        operation: 'updateDocument',
        pathParams: { index: indexRef(index), doc_id: requireId('docId', docId) },
        body: changes,
      },
      options,
    );
  }

  /** Delete one document and its vectors at once. */
  delete(index: IndexRef, docId: string, options?: MutationOptions): Promise<WithMeta<DeleteDocumentResponse>> {
    return this.mutate<DeleteDocumentResponse>(
      { operation: 'deleteDocument', pathParams: { index: indexRef(index), doc_id: requireId('docId', docId) } },
      options,
    );
  }

  /**
   * Queue the deletion of the documents in `doc_ids`, or of every document whose metadata
   * matches `filter`, and return the operation. Missing documents become `not_found` items.
   */
  deleteMany(index: IndexRef, selector: DeleteDocumentsRequest, options?: OperationRequestOptions): Promise<WithMeta<Operation>> {
    const hasIds = (selector as { doc_ids?: unknown }).doc_ids !== undefined;
    const hasFilter = (selector as { filter?: unknown }).filter !== undefined;
    if (hasIds === hasFilter) throw new TypeError('deleteMany needs exactly one of doc_ids or filter');
    return this.createOperation(
      { operation: 'deleteDocuments', pathParams: { index: indexRef(index) }, body: selector },
      options,
    );
  }
}

export class IndexesResource extends Resource {
  readonly documents: DocumentsResource;

  constructor(client: BreadBowl) {
    super(client);
    this.documents = new DocumentsResource(client);
  }

  /** Create an index; it pins the resolved model, representation, search profile, chunking and text retention. */
  create(params: CreateIndexRequest, options?: MutationOptions): Promise<WithMeta<Index>> {
    return this.mutate<Index>({ operation: 'createIndex', body: params }, options);
  }

  /** The organization's indexes, newest first. */
  list(params: ListIndexesParams = {}, options?: RequestOptions): PagePromise<Index> {
    return this.paginate<Index>('listIndexes', {}, { name: params.name }, params, options);
  }

  /** An index by id or name, with its pins, statistics and whether its model is served. */
  get(index: IndexRef, options?: RequestOptions): Promise<WithMeta<Index>> {
    return this.call<Index>({ operation: 'getIndex', pathParams: { index: indexRef(index) } }, options);
  }

  /** Change an index's name, description or labels (its pins never change). */
  update(index: IndexRef, changes: UpdateIndexRequest, options?: MutationOptions): Promise<WithMeta<Index>> {
    return this.mutate<Index>({ operation: 'updateIndex', pathParams: { index: indexRef(index) }, body: changes }, options);
  }

  /** Delete an index; its name is free at once and its data is removed in the background. */
  delete(index: IndexRef, options?: MutationOptions): Promise<WithMeta<DeleteIndexResponse>> {
    return this.mutate<DeleteIndexResponse>({ operation: 'deleteIndex', pathParams: { index: indexRef(index) } }, options);
  }

  /** Search an index by text or precomputed query vectors. A string is shorthand for `{ query }`. */
  search(index: IndexRef, params: SearchRequest | string, options?: RequestOptions): Promise<WithMeta<SearchResponse>> {
    const body: SearchRequest = typeof params === 'string' ? { query: params } : params;
    return this.call<SearchResponse>({ operation: 'searchIndex', pathParams: { index: indexRef(index) }, body }, options);
  }
}

export class ApiKeysResource extends Resource {
  /** The organization's keys, newest first. Secrets are never returned after creation. */
  list(params: ListApiKeysParams = {}, options?: RequestOptions): PagePromise<ApiKey> {
    return this.paginate<ApiKey>('listApiKeys', {}, { status: params.status }, params, options);
  }

  /** Create a key and return its secret, once. `scopes` defaults to the calling key's scopes. */
  create(params: CreateApiKeyRequest, options?: MutationOptions): Promise<WithMeta<CreatedApiKey>> {
    return this.mutate<CreatedApiKey>({ operation: 'createApiKey', body: params }, options);
  }

  get(keyId: string, options?: RequestOptions): Promise<WithMeta<ApiKey>> {
    return this.call<ApiKey>({ operation: 'getApiKey', pathParams: { key_id: requireId('keyId', keyId) } }, options);
  }

  /** Change a key's name, scopes (within the calling key's) or rate limits. */
  update(keyId: string, changes: UpdateApiKeyRequest, options?: MutationOptions): Promise<WithMeta<ApiKey>> {
    return this.mutate<ApiKey>(
      { operation: 'updateApiKey', pathParams: { key_id: requireId('keyId', keyId) }, body: changes },
      options,
    );
  }

  /** Revoke a key at once (revoking a revoked key returns it unchanged). */
  revoke(keyId: string, options?: MutationOptions): Promise<WithMeta<ApiKey>> {
    return this.mutate<ApiKey>({ operation: 'revokeApiKey', pathParams: { key_id: requireId('keyId', keyId) } }, options);
  }

  /**
   * Create a replacement key with the same name, scopes and limits and return its secret, once.
   * The old key is revoked at once, or after `grace_period_seconds` (at most 7 days).
   */
  rotate(keyId: string, params: RotateApiKeyRequest = {}, options?: MutationOptions): Promise<WithMeta<CreatedApiKey>> {
    return this.mutate<CreatedApiKey>(
      { operation: 'rotateApiKey', pathParams: { key_id: requireId('keyId', keyId) }, body: params },
      options,
    );
  }
}

export class OrganizationResource extends Resource {
  /** The calling key's organization: plan, status and limits. */
  get(options?: RequestOptions): Promise<WithMeta<Organization>> {
    return this.call<Organization>({ operation: 'getOrganization' }, options);
  }
}

export class UsageResource extends Resource {
  /** The current billing period's metered usage, storage, limits and remaining allowance. */
  summary(options?: RequestOptions): Promise<WithMeta<UsageSummary>> {
    return this.call<UsageSummary>({ operation: 'getUsage' }, options);
  }

  /** Metered usage per UTC day between `start` and `end` (inclusive). */
  daily(params: DailyUsageParams, options?: RequestOptions): Promise<WithMeta<DailyUsage>> {
    return this.call<DailyUsage>(
      {
        operation: 'getDailyUsage',
        query: { start: utcDay('start', params.start), end: utcDay('end', params.end), group_by: params.groupBy },
      },
      options,
    );
  }
}

export class HealthResource extends Resource {
  /** `GET /healthz` (no key needed). Never retried. */
  live(options?: RequestOptions): Promise<WithMeta<HealthStatus>> {
    return this.call<HealthStatus>({ operation: 'getHealth' }, options);
  }

  /** `GET /readyz`. Resolves `{ ok: false, ... }` on 503 instead of throwing. Never retried. */
  ready(options?: RequestOptions): Promise<WithMeta<ReadinessStatus>> {
    return this.call<ReadinessStatus>({ operation: 'getReadiness', acceptStatuses: [503] }, options);
  }
}

/** The documents of one index: `client.index('kb').documents`. */
export class BoundDocuments {
  constructor(
    private readonly client: BreadBowl,
    private readonly ref: string,
  ) {}

  upsert(documents: readonly DocumentInput[] | UpsertDocumentsRequest, options?: OperationRequestOptions): Promise<WithMeta<Operation>> {
    return this.client.indexes.documents.upsert(this.ref, documents, options);
  }
  put(docId: string, document: PutDocumentRequest, options?: OperationRequestOptions): Promise<WithMeta<Operation>> {
    return this.client.indexes.documents.put(this.ref, docId, document, options);
  }
  get(docId: string, params?: GetDocumentParams, options?: RequestOptions): Promise<WithMeta<Document>> {
    return this.client.indexes.documents.get(this.ref, docId, params, options);
  }
  list(params?: ListDocumentsParams, options?: RequestOptions): PagePromise<DocumentSummary> {
    return this.client.indexes.documents.list(this.ref, params, options);
  }
  update(docId: string, changes: UpdateDocumentRequest, options?: MutationOptions): Promise<WithMeta<Document>> {
    return this.client.indexes.documents.update(this.ref, docId, changes, options);
  }
  delete(docId: string, options?: MutationOptions): Promise<WithMeta<DeleteDocumentResponse>> {
    return this.client.indexes.documents.delete(this.ref, docId, options);
  }
  deleteMany(selector: DeleteDocumentsRequest, options?: OperationRequestOptions): Promise<WithMeta<Operation>> {
    return this.client.indexes.documents.deleteMany(this.ref, selector, options);
  }
}

/** Calls bound to one index (by id or name): `client.index('support-articles')`. */
export class IndexHandle {
  readonly documents: BoundDocuments;

  constructor(
    private readonly client: BreadBowl,
    /** The id or name used in paths. */
    readonly ref: string,
  ) {
    requireId('index', ref);
    this.documents = new BoundDocuments(client, ref);
  }

  get(options?: RequestOptions): Promise<WithMeta<Index>> {
    return this.client.indexes.get(this.ref, options);
  }
  update(changes: UpdateIndexRequest, options?: MutationOptions): Promise<WithMeta<Index>> {
    return this.client.indexes.update(this.ref, changes, options);
  }
  delete(options?: MutationOptions): Promise<WithMeta<DeleteIndexResponse>> {
    return this.client.indexes.delete(this.ref, options);
  }
  search(params: SearchRequest | string, options?: RequestOptions): Promise<WithMeta<SearchResponse>> {
    return this.client.indexes.search(this.ref, params, options);
  }
  ingest(documents: IngestSource, options?: IngestOptions): Promise<IngestResult> {
    return this.client.ingest(this.ref, documents, options);
  }
}

/** encode, rerank and tokenize, exposed as methods of the client. */
class InferenceCalls extends Resource {
  encode(params: EncodeRequest, options?: RequestOptions): Promise<WithMeta<EncodeResponse>> {
    return this.call<EncodeResponse>({ operation: 'encode', body: params }, options);
  }
  rerank(params: RerankRequest, options?: RequestOptions): Promise<WithMeta<RerankResponse>> {
    return this.call<RerankResponse>({ operation: 'rerank', body: params }, options);
  }
  tokenize(params: TokenizeRequest, options?: RequestOptions): Promise<WithMeta<TokenizeResponse>> {
    return this.call<TokenizeResponse>({ operation: 'tokenize', body: params }, options);
  }
}

/**
 * ```ts
 * const client = new BreadBowl(); // BREADBOWL_API_KEY
 * const res = await client.search('support-articles', 'how do I rotate a key?');
 * ```
 */
export class BreadBowl extends APIClientCore {
  readonly models: ModelsResource;
  readonly indexes: IndexesResource;
  readonly operations: OperationsResource;
  readonly apiKeys: ApiKeysResource;
  readonly organization: OrganizationResource;
  readonly usage: UsageResource;
  readonly health: HealthResource;
  private readonly inference: InferenceCalls;

  constructor(options: ClientOptions = {}) {
    super(options);
    this.models = new ModelsResource(this);
    this.indexes = new IndexesResource(this);
    this.operations = new OperationsResource(this);
    this.apiKeys = new ApiKeysResource(this);
    this.organization = new OrganizationResource(this);
    this.usage = new UsageResource(this);
    this.health = new HealthResource(this);
    this.inference = new InferenceCalls(this);
  }

  /** Encode queries or documents: routing and value slots, and on request attention and tokens. */
  encode(params: EncodeRequest, options?: RequestOptions): Promise<WithMeta<EncodeResponse>> {
    return this.inference.encode(params, options);
  }

  /** Score texts against one query with the exact pair score, best first. */
  rerank(params: RerankRequest, options?: RequestOptions): Promise<WithMeta<RerankResponse>> {
    return this.inference.rerank(params, options);
  }

  /** Tokenize texts exactly as `encode` would, without running the model. Not billed. */
  tokenize(params: TokenizeRequest, options?: RequestOptions): Promise<WithMeta<TokenizeResponse>> {
    return this.inference.tokenize(params, options);
  }

  /** Search an index by text or precomputed query vectors (`indexes.search`). */
  search(index: IndexRef, params: SearchRequest | string, options?: RequestOptions): Promise<WithMeta<SearchResponse>> {
    return this.indexes.search(index, params, options);
  }

  /**
   * Upsert any number of documents from an array, iterable or async iterable: batches within
   * the model's limits, `concurrency` operations in flight, deterministic idempotency keys and
   * checkpoints to resume from. See `IngestOptions`.
   */
  ingest(index: IndexRef, documents: IngestSource, options?: IngestOptions): Promise<IngestResult> {
    return ingest(this, indexRef(index), documents, options);
  }

  /** Calls bound to one index (by id or name). */
  index(index: IndexRef): IndexHandle {
    return new IndexHandle(this, indexRef(index));
  }
}
