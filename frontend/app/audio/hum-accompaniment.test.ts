import assert from "node:assert/strict";
import test from "node:test";
import { accompanimentPlan } from "./hum-accompaniment.ts";

test("backing preserves the original recording timeline and stops at its duration", () => {
  assert.deepEqual(accompanimentPlan([
    { start_seconds: 1.2, end_seconds: 3, pitches: [48, 52, 55] },
    { start_seconds: 3, end_seconds: 8, pitches: [50] },
    { start_seconds: 9, end_seconds: 10, pitches: [60] },
  ], 5), [
    { pitch: 48, start: 1.2, end: 3 }, { pitch: 52, start: 1.2, end: 3 },
    { pitch: 55, start: 1.2, end: 3 }, { pitch: 50, start: 3, end: 5 },
  ]);
});
