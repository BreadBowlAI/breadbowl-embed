// Synthetic explanation data for the attribution tests (the contract has no explained example):
// two query slots, three document slots, and texts whose code points differ from UTF-16 units.
import { encodeTensor, explanationScores, type Explanation, type RerankResponse, type Token } from '../src/index.js';
import { example } from './helpers.js';

export const SCORING = { tau_k: 0.02, tau_v: 0.1, routing_weight: 0.75, value_weight: 0.25 };
export const sum = (xs: number[]): number => xs.reduce((a, b) => a + b, 0);
const softmax = (row: number[], tau: number): number[] => {
  const e = row.map((v) => Math.exp(v / tau));
  return e.map((x) => x / sum(e));
};

export function makeExplanation(): Explanation {
  const sim = [[0.9, 0.1, 0.2], [0.3, 0.8, 0.1]];
  const va = sim.map((r) => softmax(r, SCORING.tau_v));
  const rc = sim.map((r) => SCORING.tau_k * (Math.log(sum(r.map((v) => Math.exp(v / SCORING.tau_k)))) - Math.log(3)));
  return {
    slot_similarity: encodeTensor(sim, { axes: ['query_slot', 'document_slot'], dtype: 'float32' }),
    routing_contribution: encodeTensor(rc, { axes: ['query_slot'], dtype: 'float32', encoding: 'float' }),
    value_attention: encodeTensor(va, { axes: ['query_slot', 'document_slot'], dtype: 'float32' }),
    value_slot_cosine: encodeTensor([0.5, -0.2], { axes: ['query_slot'], dtype: 'float32', encoding: 'float' }),
  };
}

export const tok = (spec: [string, Token['segment'], number | null, number | null][]): Token[] =>
  spec.map(([text, segment, start, end], id) => ({ id, text, segment, start, end }));

// Non-BMP and accented characters: code points differ from UTF-16 units.
export const QUERY_TEXT = 'héllo \u{1F44B} world';
export const QUERY_TOKENS = tok([
  ['Query:', 'template', null, null],
  ['h', 'input', 0, 1],
  ['é', 'input', 1, 2],
  ['llo', 'input', 2, 5],
  [' 👋', 'input', 5, 7],
  [' world', 'input', 7, 13],
]);
const Q_ATT = [
  [[0.1, 0.4, 0.1, 0.1, 0.2, 0.1], [0, 0, 0, 0, 1, 0]],
  [[0.1, 0.2, 0.1, 0.3, 0.2, 0.1], [0.2, 0, 0, 0, 0.8, 0]],
].flat(2);
const DOC_TOKENS = tok([
  ['a1', 'input', 0, 1],
  ['a2', 'input', 0, 1],
  ['b', 'input', 1, 2],
]);
const D_ATT = [0.5, 0.25, 0.25, 0, 0, 1, 0.2, 0.2, 0.6];

export const query = { tokens: QUERY_TOKENS, attention: encodeTensor(Q_ATT, { shape: [2, 2, 6], dtype: 'float32' }) };
export const document = { tokens: DOC_TOKENS, attention: encodeTensor(D_ATT, { shape: [1, 3, 3], dtype: 'float32', encoding: 'float' }) };

/** A rerank response with an explanation, attention and tokens for one document `ab`. */
export function explainedRerank(): RerankResponse {
  const base = example('rerank') as RerankResponse;
  const scoring = { ...base.scoring, ...SCORING };
  const explanation = makeExplanation();
  const scores = explanationScores(explanation, scoring);
  return {
    ...base,
    scoring,
    query: { token_count: QUERY_TOKENS.length, truncated: false, ...query },
    results: [
      {
        index: 0,
        id: null,
        score: scores.score,
        routing_score: scores.routingScore,
        value_score: scores.valueScore,
        encoding: { token_count: document.tokens.length, truncated: false, ...document },
        explanation,
      },
    ],
  };
}
