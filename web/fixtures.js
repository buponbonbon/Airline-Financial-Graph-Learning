"use strict";

// Deterministic fictional cases and scores for the offline demo.
globalThis.CLOSE_SOURCE = "synthetic";
globalThis.CLOSE_FIXTURES = Object.fromEntries(
  ["A", "B", "C"].map((batch, batchIndex) => [
    batch,
    Array.from({ length: 24 }, (_, index) => {
      const seed = index + batchIndex * 24;
      const month = (offset) =>
        `2025-${String(2 + (seed % 8) + offset).padStart(2, "0")}`;
      const candidates = [-1, 0, 1].map(month);
      return {
        id: `${batch}-${String(index + 1).padStart(3, "0")}`,
        receipt: month(0),
        truth: month(seed % 5 === 0 ? -1 : seed % 7 === 0 ? 1 : 0),
        prediction: month(seed % 4 === 0 ? -1 : 0),
        confidence: (48 + ((seed * 17) % 50)) / 100,
        ai: (10 + ((seed * 23) % 82)) / 100,
        amount:
          (35 + ((seed * seed * 61) % 21500)) * (seed % 11 === 0 ? -100 : 100),
        candidates,
        evidence: candidates.map((candidate, position) => ({
          month: candidate,
          count: 1 + ((seed + position * 2) % 5),
          gap: (position === 1 ? 2 : 18) + ((seed * 3 + position * 7) % 17),
        })),
      };
    }),
  ]),
);
