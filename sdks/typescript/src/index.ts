export {
  ApiKeysResource,
  BoundDocuments,
  BreadBowl,
  DocumentsResource,
  HealthResource,
  IndexHandle,
  IndexesResource,
  ModelsResource,
  OrganizationResource,
  UsageResource,
} from './client.js';
export type {
  DailyUsageParams,
  DocumentIncludePart,
  GetDocumentParams,
  ListApiKeysParams,
  ListDocumentsParams,
  ListIndexesParams,
} from './client.js';
export { OperationsResource, isFinished, isSuccessful } from './operations.js';
export type { GetOperationOptions, ListOperationItemsParams, ListOperationsParams, WaitOptions } from './operations.js';
export type { IndexRef, ListParams, OperationRef } from './resource.js';
export { DEFAULT_LIMITS, IngestError } from './ingest.js';
export type {
  IngestBatchInfo,
  IngestCheckpoint,
  IngestCounts,
  IngestFailure,
  IngestOptions,
  IngestProgress,
  IngestResult,
  IngestSource,
} from './ingest.js';
export { MAX_WAIT_SECONDS, parseRetryAfter, randomUUID } from './core.js';
export type {
  ClientOptions,
  FetchLike,
  MutationOptions,
  OperationRequestOptions,
  RequestOptions,
  ResponseMeta,
  WithMeta,
} from './core.js';
export { Page, PagePromise } from './pagination.js';
export type { PageBody } from './pagination.js';
export {
  DecodedTensor,
  base64ToBytes,
  bytesToBase64,
  decodeTensor,
  defaultAxes,
  encodeTensor,
  float16BitsToNumber,
  numberToFloat16Bits,
  roundToDtype,
  tensorSize,
} from './tensor.js';
export type { EncodeTensorOptions, Nested, TensorValues } from './tensor.js';
export { decodeSlots, precomputedChunk, queryVectors } from './vectors.js';
export type { SlotMatrix, VectorEncodingOptions } from './vectors.js';
export { canonicalJson, sha256Hex } from './hash.js';
export { CodePointIndex, mergeOffsetRanges, sliceCodePoints, tokenSpans } from './offsets.js';
export type { MergedRange, OffsetRange, TokenSpan } from './offsets.js';
export { attentionMatrix, explanationScores, tokenAttribution } from './attribution.js';
export type { AttributionOptions, Coupling, SpanWeight, TokenAttribution, TokenWeight } from './attribution.js';
export { parseCounter, parseCounters } from './counters.js';
export type { CounterFields } from './counters.js';
export * from './errors.js';
export { DEFAULT_BASE_URL, ERROR_CODES, ERROR_DETAILS, OPERATIONS, SPEC_SHA256, SPEC_VERSION } from './generated/meta.js';
export type { ErrorCode, ErrorDetailsByCode, OperationId, OperationInfo } from './generated/meta.js';
export { VERSION } from './version.js';
export type * from './types.js';
