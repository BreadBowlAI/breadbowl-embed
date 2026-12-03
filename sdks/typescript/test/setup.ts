// Tests must only use the injected mock fetch. The default base URL is a live service. The opt-in
// live test (test/live.test.ts) passes the real fetch, kept here, to its clients explicitly.
(globalThis as { __realFetch?: typeof fetch }).__realFetch = globalThis.fetch;
globalThis.fetch = (input: unknown) => {
  throw new Error(`real network request attempted: ${String(input)}`);
};
