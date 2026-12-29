import assert from "node:assert/strict";
import test from "node:test";
import { pianoPlan, schedulePiano } from "./sampled-piano.ts";

const note = (pitch: number, start: number, end: number) => ({ pitch, start_seconds: start, end_seconds: end, duration_seconds: end - start, velocity: 100 });

test("piano preserves rests and repeated attacks with correct sample pitch", () => {
  const input = [note(61, 1.2, 1.5), note(61, 1.5, 2), note(54, 2.6, 3)];
  const before = structuredClone(input);
  const plan = pianoPlan(input);
  assert.deepEqual(input, before);
  assert.deepEqual(plan.map(n => [n.pitch, n.start, n.end]), [[61, 1.2, 1.5], [61, 1.5, 2], [54, 2.6, 3]]);
  assert.equal(plan[0].sample, "/audio/piano/C4.mp3");
  assert.ok(Math.abs(plan[0].rate - 2 ** (1 / 12)) < 1e-12);
  assert.equal(plan[0].releaseEnd, 1.5); // No previous tail over the repeated attack.
  assert.equal(plan[1].releaseEnd, 2.12);
  assert.equal(plan[2].sample, "/audio/piano/Fs3.mp3");
  assert.throws(() => pianoPlan([note(60, 1, 0.5)]), /Invalid/);
});

test("sample scheduler starts each attack on its absolute timeline and fails before partial playback", () => {
  const scheduled: { start?: number; stop?: number; playbackRate: { value: number }; buffer?: unknown }[] = [];
  const context = {
    destination: {},
    createBufferSource() {
      const record = { playbackRate: { value: 0 } } as typeof scheduled[number];
      scheduled.push(record);
      return Object.assign(record, {
        connect: () => ({ connect: () => {} }),
        start: (time: number) => { record.start = time; },
        stop: (time: number) => { record.stop = time; },
      });
    },
    createGain: () => ({ gain: { setValueAtTime() {}, linearRampToValueAtTime() {} } }),
  } as unknown as BaseAudioContext;
  const plan = pianoPlan([note(60, 1, 1.5), note(60, 1.5, 2)]);
  assert.throws(() => schedulePiano(context, plan, new Map(), 10), /Missing/);
  assert.equal(scheduled.length, 0);
  const buffer = {} as AudioBuffer;
  const playback = schedulePiano(context, plan, new Map([[plan[0].sample, buffer]]), 10);
  assert.equal(playback.sources.length, 2);
  assert.deepEqual(scheduled.map(n => n.start), [11, 11.5]);
  assert.ok(scheduled.every((n, i) => Math.abs(n.stop! - [11.5, 12.12][i]) < 1e-9));
  assert.ok(scheduled.every(n => n.buffer === buffer && n.playbackRate.value === 1));
});
