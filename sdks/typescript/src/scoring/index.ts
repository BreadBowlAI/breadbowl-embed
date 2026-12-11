// The local scorer, importable alone as `breadbowl/scoring`: score stored slot vectors and read
// and write int8 storage, with no HTTP client, network or Node code. The package root exports
// the same names.
export {
  MODEL_DEFAULTS,
  ROUTING_AGGREGATIONS,
  Scorer,
  concatMatrices,
  documentMatrix,
  documentMatrixFromInt8,
  queryMatrix,
} from './scorer.js';
export type {
  BatchRows,
  DocumentMatrix,
  ModelScoringDefaults,
  PairScore,
  QueryMatrix,
  RoutingAggregation,
  ScoreMatrix,
} from './scorer.js';
export { INT8_LAYOUT, dequantizeInt8, quantizeInt8 } from './int8.js';
export type { Int8Slots } from './int8.js';
export { stackSlots } from './slots.js';
export type { Float32Slots, SlotDimensions, SlotTensors } from './slots.js';
export type { ScoringParameters } from '../types.js';
