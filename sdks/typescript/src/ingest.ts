// Bulk ingestion: any number of documents from an array, iterable or async iterable, sent as
// batch upserts within the model's limits, with `concurrency` operations in flight.
//
// Determinism is what makes it safe to retry and restart:
// - batches are cut greedily and deterministically (count, bytes, duplicate doc_ids), so the same
//   input with the same limits always gives the same batches;
// - each batch's Idempotency-Key is the SHA-256 of its canonical body and the index, so a batch
//   sent again (retry, restart, resume) returns the operation already created for it;
// - the checkpoint only advances over a contiguous prefix of finished batches, at a batch
//   boundary, so resuming from it re-creates exactly the batches that may not have finished.
// Batches are submitted in input order, and a batch that repeats a doc_id of a batch still in
// flight waits for it, so the later version of a document is always the one stored.
import type { BreadBowl } from './client.js';
import { isAborted, type RequestOptions, type WithMeta } from './core.js';
import {
  APIUserAbortError,
  BreadBowlError,
  IdempotencyRequestInProgressError,
  OperationFailedError,
  QueueFullError,
} from './errors.js';
import { canonicalJson, sha256Hex, utf8Length } from './hash.js';
import type { DocumentInput, ItemError, ModelLimits, Operation, UpsertDocumentsRequest } from './types.js';

/** Documents for `ingest`: an array, any iterable, or an async iterable (a stream, a generator). */
export type IngestSource = Iterable<DocumentInput> | AsyncIterable<DocumentInput>;

export interface IngestCounts {
  /** Documents encoded and stored. */
  upserted: number;
  /** Documents identical to the stored version: nothing encoded, nothing billed. */
  unchanged: number;
  /** Documents that failed, on the server or rejected by the SDK before sending. */
  failed: number;
}

export interface IngestFailure {
  /** Position of the document in the whole input (0-based, counting documents before `resumeFrom`). */
  position: number;
  docId: string;
  /** The operation that reported the failure; null when the SDK rejected the document before sending it. */
  operationId: string | null;
  /**
   * The item's error. SDK-side codes: `document_too_large` (over `max_document_bytes`, or alone
   * over `max_batch_request_bytes`) and `too_many_chunks` (over `max_chunks_per_document`).
   */
  error: ItemError;
}

/**
 * Where to resume an ingest: the first `position` documents of the input are done. Plain JSON;
 * store it anywhere (a file, a database row, localStorage) and pass it back as `resumeFrom`
 * with the same input in the same order.
 */
export interface IngestCheckpoint {
  version: 1;
  /** The index ref as passed to `ingest`. */
  index: string;
  position: number;
  /** Batches done (the next batch's number). */
  batches: number;
  /** Batch limits in effect; reused on resume so batches, and their idempotency keys, are identical. */
  batchSize: number;
  maxBatchBytes: number;
  /** Totals over the first `position` documents. */
  counts: IngestCounts;
  inputTokens: number;
  chunksWritten: number;
}

export interface IngestBatchInfo {
  /** Batch number over the whole ingest (0-based). */
  number: number;
  /** Input positions covered, end-exclusive. */
  start: number;
  end: number;
  operationId: string | null;
  /** Failures of this batch (on `completed`). */
  failed: IngestFailure[];
}

export interface IngestProgress {
  event: 'submitted' | 'completed';
  batch: IngestBatchInfo;
  /** Documents read from the input in this run. */
  read: number;
  /** Documents whose batch finished in this run. */
  completed: number;
  /** Operations in flight. */
  inFlight: number;
  /** Totals over every finished batch, including those before `resumeFrom`. */
  counts: IngestCounts;
  /** The checkpoint position: the first `position` documents are done. */
  position: number;
}

export interface IngestOptions {
  /** Documents per batch request (default and maximum: the model's `max_documents_per_batch`, else 1000). */
  batchSize?: number | undefined;
  /** Serialized UTF-8 bytes per batch request (default and maximum: `max_batch_request_bytes`, else 32 MiB). */
  maxBatchBytes?: number | undefined;
  /** Operations in flight at once (default 4). */
  concurrency?: number | undefined;
  /** Required when documents carry precomputed `chunks`: the index's representation id. */
  representation_id?: string | undefined;
  /** Re-encode documents even when they are unchanged. */
  force?: boolean | undefined;
  /** Continue a previous ingest of the same input. */
  resumeFrom?: IngestCheckpoint | null | undefined;
  /** Called (and awaited, in order) each time the checkpoint advances. A throw stops the ingest. */
  onCheckpoint?: ((checkpoint: IngestCheckpoint) => void | Promise<void>) | undefined;
  /** Called when a batch is submitted and when it finishes. A throw stops the ingest. */
  onProgress?: ((progress: IngestProgress) => void) | undefined;
  signal?: AbortSignal | undefined;
  /**
   * The model's limits (for example `model.limits`). By default they are read from the index's
   * model; if that fails, 1000 documents and 32 MiB per batch are used.
   */
  limits?: Partial<ModelLimits> | undefined;
  /** Options for every request (timeouts, retries, headers). */
  requestOptions?: Omit<RequestOptions, 'signal'> | undefined;
}

export interface IngestResult {
  index: string;
  /** Documents read from the input in this run (not counting those skipped by `resumeFrom`). */
  documents: number;
  /** Batches finished in this run. */
  batches: number;
  /** Operations created (or replayed) in this run, in batch order. */
  operationIds: string[];
  /** Totals over the whole input, including documents before `resumeFrom`. */
  counts: IngestCounts;
  inputTokens: number;
  chunksWritten: number;
  /** Failures seen in this run, by position. */
  failed: IngestFailure[];
  checkpoint: IngestCheckpoint;
}

/**
 * The ingest stopped: a request failed after its retries, an operation failed or was cancelled,
 * a callback threw, the input was invalid, or the signal aborted (`cause` says which).
 * Operations already submitted keep running on the server; resume from `checkpoint` with the
 * same input and the same batches are sent again with the same idempotency keys.
 */
export class IngestError extends BreadBowlError {
  readonly checkpoint: IngestCheckpoint;
  readonly result: IngestResult;
  constructor(cause: unknown, result: IngestResult) {
    const reason = cause instanceof Error ? cause.message : String(cause);
    super(`ingest stopped with the first ${result.checkpoint.position} documents done: ${reason}`, { cause });
    this.checkpoint = result.checkpoint;
    this.result = result;
  }
}

export const DEFAULT_LIMITS = {
  max_documents_per_batch: 1000,
  max_batch_request_bytes: 32 * 1024 * 1024,
  max_document_bytes: 1024 * 1024,
  max_chunks_per_document: 4096,
} as const;

type Limits = { -readonly [K in keyof typeof DEFAULT_LIMITS]: number };

const QUEUE_PATIENCE = 10;

function positiveInt(name: string, value: number | undefined): number | undefined {
  if (value !== undefined && (!Number.isInteger(value) || value < 1)) {
    throw new RangeError(`${name} must be a positive integer, got ${String(value)}`);
  }
  return value;
}

function mergeLimits(from: Partial<ModelLimits> | undefined): Limits {
  const out: Limits = { ...DEFAULT_LIMITS };
  for (const key of Object.keys(out) as (keyof Limits)[]) {
    const v = from?.[key];
    if (typeof v === 'number' && Number.isInteger(v) && v > 0) out[key] = v;
  }
  return out;
}

async function resolveLimits(client: BreadBowl, index: string, options: IngestOptions): Promise<Limits> {
  if (options.limits) return mergeLimits(options.limits);
  const requestOptions = { ...options.requestOptions, signal: options.signal };
  try {
    const idx = await client.indexes.get(index, requestOptions);
    const model = await client.models.get(idx.model.id, requestOptions);
    return mergeLimits(model.limits);
  } catch (err) {
    if (err instanceof APIUserAbortError) throw err;
    return mergeLimits(undefined); // the upserts will report a real problem (auth, missing index)
  }
}

function checkCheckpoint(checkpoint: IngestCheckpoint, index: string): void {
  const c = checkpoint as Partial<IngestCheckpoint> | null;
  if (!c || c.version !== 1 || typeof c.position !== 'number' || typeof c.batches !== 'number' || !c.counts) {
    throw new TypeError('resumeFrom is not an ingest checkpoint (version 1)');
  }
  if (c.index !== index) {
    throw new TypeError(`resumeFrom is a checkpoint of index ${JSON.stringify(c.index)}, not ${JSON.stringify(index)}`);
  }
}

function checkSource(source: unknown): asserts source is IngestSource {
  if (source === null || typeof source !== 'object' || !(Symbol.asyncIterator in source || Symbol.iterator in source)) {
    throw new TypeError('documents must be an array, an iterable or an async iterable of documents');
  }
}

function iterate(source: IngestSource): AsyncIterator<DocumentInput> {
  if (Symbol.asyncIterator in source) return source[Symbol.asyncIterator]();
  const it = source[Symbol.iterator]();
  return {
    next: () => Promise.resolve(it.next()),
    return: (value?: unknown) => Promise.resolve(it.return?.(value) ?? { done: true as const, value: undefined }),
  };
}

function checkDocument(doc: unknown, position: number): DocumentInput {
  const d = doc as Partial<DocumentInput> | null;
  if (d === null || typeof d !== 'object' || Array.isArray(d)) {
    throw new TypeError(`document at position ${position} is not an object`);
  }
  if (typeof d.doc_id !== 'string' || d.doc_id.length === 0) {
    throw new TypeError(`document at position ${position} has no doc_id (a non-empty string)`);
  }
  const hasText = typeof d.text === 'string';
  const hasChunks = Array.isArray(d.chunks);
  if (!hasText && !hasChunks) {
    throw new TypeError(`document ${JSON.stringify(d.doc_id)} at position ${position} needs text or chunks`);
  }
  return d as DocumentInput;
}

interface Pulled {
  doc: DocumentInput;
  position: number;
  bytes: number;
  /** Why the SDK will not send it, if it will not. */
  reject: ItemError | null;
}

interface Batch {
  number: number;
  start: number;
  end: number;
  docs: DocumentInput[];
  /** Input position of each sent document (request position -> input position). */
  positions: number[];
  rejected: Pulled[];
  /** The request body and its idempotency key; null when every document was rejected. */
  request: { body: UpsertDocumentsRequest; key: string } | null;
  /** Counted in `active` (submitted, not finished). */
  active: boolean;
}

interface BatchOutcome {
  end: number;
  counts: IngestCounts;
  inputTokens: number;
  chunksWritten: number;
}

const addCounts = (a: IngestCounts, b: IngestCounts): IngestCounts => ({
  upserted: a.upserted + b.upserted,
  unchanged: a.unchanged + b.unchanged,
  failed: a.failed + b.failed,
});

class IngestRun {
  private readonly controller = new AbortController();
  private readonly iterator: AsyncIterator<DocumentInput>;
  private exhausted = false;
  private carry: Pulled | null = null;
  private nextPosition: number;
  private nextBatchNumber: number;
  private readonly overhead: number;
  private readonly envelope: Omit<UpsertDocumentsRequest, 'documents'>;
  private readonly requestOptions: RequestOptions;

  private readonly inFlight = new Set<Promise<void>>();
  /** doc_ids of the batches in flight. */
  private readonly inFlightIds = new Set<string>();
  /** Batches started and not finished (for progress reports). */
  private active = 0;
  private readonly finished = new Map<number, BatchOutcome>();
  private checkpoint: IngestCheckpoint;
  private checkpointChain: Promise<void> = Promise.resolve();
  private fatal: { error: unknown } | null = null;

  private read = 0;
  private completedDocs = 0;
  private batchesDone = 0;
  private runCounts: IngestCounts = { upserted: 0, unchanged: 0, failed: 0 };
  private runTokens = 0;
  private runChunks = 0;
  private readonly startCounts: IngestCounts;
  private readonly startTokens: number;
  private readonly startChunks: number;
  private readonly failures: IngestFailure[] = [];
  private readonly operationIds = new Map<number, string>();

  constructor(
    private readonly client: BreadBowl,
    private readonly index: string,
    source: IngestSource,
    private readonly options: IngestOptions,
    private readonly limits: Limits,
    private readonly batchSize: number,
    private readonly maxBatchBytes: number,
    private readonly concurrency: number,
  ) {
    this.iterator = iterate(source);
    const resume = options.resumeFrom ?? null;
    this.nextPosition = resume?.position ?? 0;
    this.nextBatchNumber = resume?.batches ?? 0;
    this.startCounts = { ...(resume?.counts ?? { upserted: 0, unchanged: 0, failed: 0 }) };
    this.startTokens = resume?.inputTokens ?? 0;
    this.startChunks = resume?.chunksWritten ?? 0;
    this.checkpoint = {
      version: 1,
      index,
      position: this.nextPosition,
      batches: this.nextBatchNumber,
      batchSize,
      maxBatchBytes,
      counts: { ...this.startCounts },
      inputTokens: this.startTokens,
      chunksWritten: this.startChunks,
    };
    const envelope: Omit<UpsertDocumentsRequest, 'documents'> = {};
    if (options.representation_id !== undefined) envelope.representation_id = options.representation_id;
    if (options.force !== undefined) envelope.force = options.force;
    this.envelope = envelope;
    this.overhead = utf8Length(JSON.stringify({ documents: [], ...envelope }));
    this.requestOptions = { ...options.requestOptions, signal: this.controller.signal };
    const signal = options.signal;
    if (signal) {
      if (signal.aborted) this.controller.abort(signal.reason);
      else {
        signal.addEventListener(
          'abort',
          () => {
            this.controller.abort(signal.reason);
          },
          { once: true },
        );
      }
    }
  }

  async execute(): Promise<IngestResult> {
    try {
      await this.skipDone();
      while (!this.stopped()) {
        const batch = await this.nextBatch();
        if (!batch || this.stopped()) break;
        if (batch.docs.length > 0) {
          const body: UpsertDocumentsRequest = { documents: batch.docs, ...this.envelope };
          batch.request = { body, key: `ingest-${await sha256Hex(canonicalJson({ index: this.index, request: body }))}` };
        }
        // A newer version of a document waits until the batch with the older one has finished.
        while (!this.stopped() && batch.docs.some((d) => this.inFlightIds.has(d.doc_id))) await Promise.race(this.inFlight);
        if (this.stopped()) break;
        for (const d of batch.docs) this.inFlightIds.add(d.doc_id);
        batch.active = true;
        this.active++;
        const task: Promise<void> = this.runBatch(batch)
          .catch((err: unknown) => {
            this.fail(err);
          })
          .finally(() => {
            this.inFlight.delete(task);
            for (const d of batch.docs) this.inFlightIds.delete(d.doc_id);
            this.settle(batch);
          });
        this.inFlight.add(task);
        while (this.inFlight.size >= this.concurrency && !this.stopped()) await Promise.race(this.inFlight);
      }
    } catch (err) {
      this.fail(err);
    }
    await Promise.all(this.inFlight);
    await this.checkpointChain;
    if (!this.exhausted) await this.closeSource();
    const result = this.result();
    if (this.fatal) throw new IngestError(this.fatal.error, result);
    return result;
  }

  // A method, so narrowing does not assume `fatal` is unchanged across awaits.
  private stopped(): boolean {
    return this.fatal !== null;
  }

  private fail(err: unknown): void {
    if (this.fatal) return;
    const userSignal = this.options.signal;
    this.fatal = {
      error: isAborted(userSignal) && !(err instanceof APIUserAbortError) ? new APIUserAbortError('ingest aborted', { cause: userSignal?.reason }) : err,
    };
    this.controller.abort(err);
  }

  private async closeSource(): Promise<void> {
    try {
      await this.iterator.return?.();
    } catch {
      // closing a source that failed is best effort
    }
  }

  private checkAborted(): void {
    if (isAborted(this.options.signal)) throw new APIUserAbortError('ingest aborted', { cause: this.options.signal?.reason });
  }

  private async pull(): Promise<Pulled | null> {
    if (this.carry) {
      const c = this.carry;
      this.carry = null;
      return c;
    }
    if (this.exhausted) return null;
    this.checkAborted();
    const next = await this.iterator.next();
    if (next.done) {
      this.exhausted = true;
      return null;
    }
    const position = this.nextPosition++;
    this.read++;
    const doc = checkDocument(next.value, position);
    const bytes = utf8Length(JSON.stringify(doc));
    return { doc, position, bytes, reject: this.rejection(doc, bytes) };
  }

  private rejection(doc: DocumentInput, bytes: number): ItemError | null {
    if (typeof doc.text === 'string' && utf8Length(doc.text) > this.limits.max_document_bytes) {
      return {
        code: 'document_too_large',
        message: `text has more than max_document_bytes (${this.limits.max_document_bytes}) UTF-8 bytes`,
        retryable: false,
      };
    }
    if (Array.isArray(doc.chunks) && doc.chunks.length > this.limits.max_chunks_per_document) {
      return {
        code: 'too_many_chunks',
        message: `${doc.chunks.length} chunks; max_chunks_per_document is ${this.limits.max_chunks_per_document}`,
        retryable: false,
      };
    }
    if (this.overhead + bytes > this.maxBatchBytes) {
      return {
        code: 'document_too_large',
        message: `a request with this document alone has ${this.overhead + bytes} bytes; the limit is ${this.maxBatchBytes}`,
        retryable: false,
      };
    }
    return null;
  }

  /** Skip the documents a checkpoint says are done. */
  private async skipDone(): Promise<void> {
    const target = this.options.resumeFrom?.position ?? 0;
    for (let skipped = 0; skipped < target; skipped++) {
      this.checkAborted();
      const next = await this.iterator.next();
      if (next.done) {
        this.exhausted = true;
        throw new TypeError(`the input has ${skipped} documents but the checkpoint says ${target} are done; is it the same input?`);
      }
    }
  }

  /** The next batch: up to batchSize documents and maxBatchBytes, cut before a repeated doc_id. */
  private async nextBatch(): Promise<Batch | null> {
    const docs: DocumentInput[] = [];
    const positions: number[] = [];
    const rejected: Pulled[] = [];
    const ids = new Set<string>();
    let bytes = this.overhead;
    let start = -1;
    let end = -1;
    while (docs.length + rejected.length < this.batchSize && !this.fatal) {
      const item = await this.pull();
      if (!item) break;
      if (item.reject) {
        rejected.push(item);
      } else {
        const extra = item.bytes + (docs.length > 0 ? 1 : 0);
        if (docs.length > 0 && (bytes + extra > this.maxBatchBytes || ids.has(item.doc.doc_id))) {
          this.carry = item;
          break;
        }
        docs.push(item.doc);
        positions.push(item.position);
        ids.add(item.doc.doc_id);
        bytes += extra;
      }
      if (start < 0) start = item.position;
      end = item.position + 1;
    }
    if (start < 0) return null;
    return { number: this.nextBatchNumber++, start, end, docs, positions, rejected, request: null, active: false };
  }

  private async submit(body: UpsertDocumentsRequest, key: string): Promise<WithMeta<Operation>> {
    for (let attempt = 0; ; attempt++) {
      try {
        return await this.client.indexes.documents.upsert(this.index, body, { ...this.requestOptions, idempotencyKey: key });
      } catch (err) {
        // The transport already retried these; a bulk load can afford to be more patient while
        // the organization's queue drains (our own operations are among the pending items).
        const patient = err instanceof QueueFullError || err instanceof IdempotencyRequestInProgressError;
        if (!patient || attempt >= QUEUE_PATIENCE) throw err;
        const seconds = Math.min(60, Math.max(1, err.retryAfter ?? 5));
        await this.client._sleep(seconds * 1000, this.controller.signal);
      }
    }
  }

  private async runBatch(batch: Batch): Promise<void> {
    const failed: IngestFailure[] = batch.rejected.map((r) => ({
      position: r.position,
      docId: r.doc.doc_id,
      operationId: null,
      error: r.reject as ItemError,
    }));
    let outcome: BatchOutcome = { end: batch.end, counts: { upserted: 0, unchanged: 0, failed: 0 }, inputTokens: 0, chunksWritten: 0 };
    let operationId: string | null = null;
    if (batch.request) {
      const submitted = await this.submit(batch.request.body, batch.request.key);
      operationId = submitted.id;
      this.operationIds.set(batch.number, submitted.id);
      this.progress('submitted', batch, operationId, []);
      const op = await this.client.operations.wait(submitted, {
        signal: this.controller.signal,
        requestOptions: this.options.requestOptions,
      });
      if (op.status !== 'completed') throw new OperationFailedError(op, []);
      if (op.counts.failed > 0) {
        const items = await this.client.operations.failedItems(op, this.requestOptions);
        for (const item of items) {
          failed.push({
            position: batch.positions[item.position] ?? batch.start + item.position,
            docId: item.doc_id,
            operationId: op.id,
            error: item.error ?? { code: 'unknown', message: 'the item failed without an error', retryable: false },
          });
        }
      }
      outcome = {
        end: batch.end,
        counts: { upserted: op.counts.upserted, unchanged: op.counts.unchanged, failed: 0 },
        inputTokens: op.usage.input_tokens,
        chunksWritten: op.usage.chunks_written,
      };
    }
    failed.sort((a, b) => a.position - b.position);
    outcome.counts.failed = failed.length;
    this.failures.push(...failed);
    this.runCounts = addCounts(this.runCounts, outcome.counts);
    this.runTokens += outcome.inputTokens;
    this.runChunks += outcome.chunksWritten;
    this.completedDocs += batch.end - batch.start;
    this.batchesDone++;
    this.finished.set(batch.number, outcome);
    const snapshot = this.advanceCheckpoint();
    this.settle(batch);
    this.progress('completed', batch, operationId, failed);
    if (snapshot) await this.saveCheckpoint(snapshot);
  }

  /** Move the checkpoint over the finished prefix; a copy of it when it moved. */
  private advanceCheckpoint(): IngestCheckpoint | null {
    let advanced = false;
    for (let next = this.finished.get(this.checkpoint.batches); next; next = this.finished.get(this.checkpoint.batches)) {
      this.finished.delete(this.checkpoint.batches);
      this.checkpoint = {
        ...this.checkpoint,
        position: next.end,
        batches: this.checkpoint.batches + 1,
        counts: addCounts(this.checkpoint.counts, next.counts),
        inputTokens: this.checkpoint.inputTokens + next.inputTokens,
        chunksWritten: this.checkpoint.chunksWritten + next.chunksWritten,
      };
      advanced = true;
    }
    return advanced ? { ...this.checkpoint, counts: { ...this.checkpoint.counts } } : null;
  }

  /** Hand a checkpoint to onCheckpoint, after the ones before it (calls never overlap). */
  private async saveCheckpoint(checkpoint: IngestCheckpoint): Promise<void> {
    const callback = this.options.onCheckpoint;
    if (!callback) return;
    const save = this.checkpointChain.then(() => callback(checkpoint));
    this.checkpointChain = save.catch(() => undefined);
    await save;
  }

  private settle(batch: Batch): void {
    if (!batch.active) return;
    batch.active = false;
    this.active--;
  }

  private progress(event: IngestProgress['event'], batch: Batch, operationId: string | null, failed: IngestFailure[]): void {
    this.options.onProgress?.({
      event,
      batch: { number: batch.number, start: batch.start, end: batch.end, operationId, failed },
      read: this.read,
      completed: this.completedDocs,
      inFlight: this.active,
      counts: addCounts(this.startCounts, this.runCounts),
      position: this.checkpoint.position,
    });
  }

  private result(): IngestResult {
    return {
      index: this.index,
      documents: this.read,
      batches: this.batchesDone,
      operationIds: [...this.operationIds].sort(([a], [b]) => a - b).map(([, id]) => id),
      counts: addCounts(this.startCounts, this.runCounts),
      inputTokens: this.startTokens + this.runTokens,
      chunksWritten: this.startChunks + this.runChunks,
      failed: [...this.failures].sort((a, b) => a.position - b.position),
      checkpoint: { ...this.checkpoint, counts: { ...this.checkpoint.counts } },
    };
  }
}

/** See `BreadBowl.ingest`. */
export async function ingest(client: BreadBowl, index: string, source: IngestSource, options: IngestOptions = {}): Promise<IngestResult> {
  checkSource(source);
  const concurrency = positiveInt('concurrency', options.concurrency) ?? 4;
  positiveInt('batchSize', options.batchSize);
  positiveInt('maxBatchBytes', options.maxBatchBytes);
  const resume = options.resumeFrom ?? null;
  if (resume) checkCheckpoint(resume, index);
  const limits = await resolveLimits(client, index, options);
  const batchSize = Math.min(options.batchSize ?? resume?.batchSize ?? limits.max_documents_per_batch, limits.max_documents_per_batch);
  const maxBatchBytes = Math.min(
    options.maxBatchBytes ?? resume?.maxBatchBytes ?? limits.max_batch_request_bytes,
    limits.max_batch_request_bytes,
  );
  const run = new IngestRun(client, index, source, options, limits, batchSize, maxBatchBytes, concurrency);
  return run.execute();
}
