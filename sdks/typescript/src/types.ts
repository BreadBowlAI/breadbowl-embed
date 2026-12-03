// Friendly names for the generated contract types. Field names are the wire names (snake_case).
import type { components } from './generated/openapi.js';

type S = components['schemas'];

export type { components, operations, paths } from './generated/openapi.js';

// ------------------------------------------------------------------ tensors
export type Tensor = S['Tensor'];
export type Base64Tensor = S['Base64Tensor'];
export type FloatTensor = S['FloatTensor'];
/** Explanation tensors: always float32. */
export type Float32Tensor = S['Float32Tensor'];
export type TensorDtype = S['TensorDtype'];
export type TensorAxis = S['TensorAxes'][number];
export type EncodingFormat = S['EncodingFormat'];
export type AttentionHeads = S['AttentionHeads'];
export type SlotVectors = S['SlotVectors'];

// ------------------------------------------------------------------ models
export type ModelRef = S['ModelRef'];
export type Model = S['Model'];
export type ModelLifecycle = S['ModelLifecycle'];
export type ModelDeprecation = S['ModelDeprecation'];
export type ModelIdentity = S['ModelIdentity'];
export type ModelCapabilities = S['ModelCapabilities'];
export type ModelLimits = S['ModelLimits'];
export type ModelDimensions = S['ModelDimensions'];
export type Representation = S['Representation'];
export type TokenLimits = S['TokenLimits'];
export type TextFormats = S['TextFormats'];
export type SearchProfile = S['SearchProfile'];
export type ScoringParameters = S['ScoringParameters'];

// ------------------------------------------------------------------ inference
export type InputType = S['InputType'];
export type EncodeInclude = S['EncodeInclude'];
export type EncodeRequest = S['EncodeRequest'];
export type EncodeResponse = S['EncodeResponse'];
export type EncodedText = S['EncodedText'];
export type TextEncoding = S['TextEncoding'];
export type Token = S['Token'];
export type Explanation = S['Explanation'];
export type Usage = S['Usage'];
export type RerankRequest = S['RerankRequest'];
export type RerankDocument = S['RerankDocument'];
export type RerankResponse = S['RerankResponse'];
export type RerankResult = S['RerankResult'];
export type TokenizeRequest = S['TokenizeRequest'];
export type TokenizeResponse = S['TokenizeResponse'];
export type TokenizedText = S['TokenizeResponse']['data'][number];

// ------------------------------------------------------------------ indexes
export type Index = S['Index'];
export type IndexStats = S['IndexStats'];
export type IndexModelStatus = S['Index']['model_status'];
export type CreateIndexRequest = S['CreateIndexRequest'];
export type UpdateIndexRequest = S['UpdateIndexRequest'];
export type DeleteIndexResponse = S['DeleteIndexResponse'];
export type ChunkingConfig = S['ChunkingConfig'];
export type ResolvedChunkingConfig = S['ResolvedChunkingConfig'];
export type TextRetention = S['TextRetention'];
export type Labels = S['Labels'];

// ------------------------------------------------------------------ documents
export type Metadata = S['Metadata'];
export type MetadataValue = S['MetadataValue'];
export type MetadataSchema = S['MetadataSchema'];
export type PrecomputedChunk = S['PrecomputedChunk'];

interface DocumentFields {
  /** Document text: chunked and encoded with the index's settings and model. */
  text?: S['DocumentText'];
  metadata?: Metadata;
  /** Chunks you encoded yourself with the open-source library (needs `representation_id`). */
  chunks?: PrecomputedChunk[];
}

/**
 * A document to upsert: `text` to be chunked and encoded, or precomputed `chunks` (with `text`
 * optionally, for stored text and offsets).
 */
export type DocumentInput = { doc_id: S['DocId'] } & DocumentFields & ({ text: string } | { chunks: PrecomputedChunk[] });

export type UpsertDocumentsRequest = Omit<S['UpsertDocumentsRequest'], 'documents'> & { documents: DocumentInput[] };

/** The body of `PUT /v2/indexes/{index}/documents/{doc_id}`. */
export type PutDocumentRequest = DocumentFields &
  Pick<S['PutDocumentRequest'], 'representation_id' | 'force'> &
  ({ text: string } | { chunks: PrecomputedChunk[] });

export type UpdateDocumentRequest = S['UpdateDocumentRequest'];

/** Delete the listed documents, or every document whose metadata matches `filter`. */
export type DeleteDocumentsRequest = { doc_ids: S['DocId'][]; filter?: never } | { filter: Filter; doc_ids?: never };

export type Document = S['Document'];
export type DocumentSummary = S['DocumentSummary'];
export type StoredChunk = S['StoredChunk'];
export type DeleteDocumentResponse = S['DeleteDocumentResponse'];

// ------------------------------------------------------------------ filters and search
export type Filter = S['Filter'];
export type FilterCondition = S['FilterCondition'];
export type FilterOperator = S['FilterOperator'];
export type QueryVectors = S['QueryVectors'];
export type SearchInclude = S['SearchInclude'];
export type SearchRequest = S['SearchRequest'];
export type SearchResponse = S['SearchResponse'];
export type SearchResult = S['SearchResult'];

// ------------------------------------------------------------------ operations
export type Operation = S['Operation'];
export type OperationType = S['OperationType'];
export type OperationStatus = S['OperationStatus'];
export type OperationCounts = S['OperationCounts'];
export type OperationItem = S['OperationItem'];
export type OperationItemStatus = S['OperationItemStatus'];
export type ItemError = S['ItemError'];

// ------------------------------------------------------------------ account
export type Organization = S['Organization'];
export type OrganizationLimits = S['OrganizationLimits'];
export type UsageSummary = S['UsageSummary'];
export type UsageMeters = S['UsageMeters'];
export type StorageTotals = S['StorageTotals'];
export type DailyUsage = S['DailyUsage'];
export type DailyUsageRow = S['DailyUsageRow'];
export type ApiKey = S['ApiKey'];
export type CreatedApiKey = S['CreatedApiKey'];
export type ApiKeyScope = S['ApiKeyScope'];
export type ApiKeyStatus = S['ApiKeyStatus'];
export type ApiKeyRateLimits = S['ApiKeyRateLimits'];
export type CreateApiKeyRequest = S['CreateApiKeyRequest'];
export type UpdateApiKeyRequest = S['UpdateApiKeyRequest'];
export type RotateApiKeyRequest = S['RotateApiKeyRequest'];
export type CounterString = S['CounterString'];

// ------------------------------------------------------------------ health and errors
export type HealthStatus = S['HealthStatus'];
export type ReadinessStatus = S['ReadinessStatus'];
export type ErrorResponse = S['ErrorResponse'];
export type ErrorBody = S['Error'];
export type ErrorDetails = NonNullable<S['Error']['details']>;
export type ValidationIssue = S['ValidationIssue'];
