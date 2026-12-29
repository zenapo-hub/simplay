import assert from "node:assert/strict";
import test from "node:test";

import {
  buildSmoothedPlaybackPlan,
  buildSmoothedPlaybackTimeline,
  inspectMonophonicTimeline,
  scheduleSmoothedPlayback,
  type PlaybackNote,
} from "./clean-melody-playback.ts";

function note(pitch: number, start: number, end: number): PlaybackNote {
  return {
    pitch,
    start_seconds: start,
    end_seconds: end,
    duration_seconds: end - start,
    velocity: 100,
  };
}

test("accepts ordered adjacent monophonic notes", () => {
  assert.deepEqual(inspectMonophonicTimeline([note(60, 0, 0.5), note(62, 0.5, 1)]), []);
});

test("accepts one millisecond duration tolerance despite float rounding", () => {
  const rounded = note(60, 0.929, 1.3);
  rounded.duration_seconds = 0.372;

  assert.deepEqual(inspectMonophonicTimeline([rounded]), []);
});

test("detects overlap and duplicate simultaneous notes", () => {
  const issues = inspectMonophonicTimeline([note(60, 0, 0.5), note(60, 0, 0.7)]);
  assert.deepEqual(issues.map((issue) => issue.kind), [
    "OVERLAPPING_NOTES",
    "DUPLICATE_SIMULTANEOUS_NOTE",
  ]);
});

test("detects zero or near-zero and isolated ghost notes", () => {
  const issues = inspectMonophonicTimeline([
    note(60, 0, 0.5),
    note(72, 0.7, 0.76),
    note(62, 1, 1.004),
  ]);
  assert.ok(issues.some((issue) => issue.kind === "VERY_SHORT_ISOLATED_NOTE"));
  assert.ok(issues.some((issue) => issue.kind === "ZERO_OR_NEAR_ZERO_DURATION"));
});

test("smoothed plan bridges only tiny gaps and preserves every note identity", () => {
  const notes = [note(60, 0, 0.5), note(62, 0.52, 1), note(64, 1.1, 1.5)];
  const plan = buildSmoothedPlaybackPlan(notes);

  assert.deepEqual(plan.map((item) => item.pitch), [60, 62, 64]);
  assert.deepEqual(plan.map((item) => item.connectedToPrevious), [false, true, false]);
  assert.deepEqual(
    plan.map(({ pitch, start_seconds, end_seconds }) => ({ pitch, start_seconds, end_seconds })),
    notes.map(({ pitch, start_seconds, end_seconds }) => ({ pitch, start_seconds, end_seconds })),
  );
});

test("smoothed plan articulates repeated notes without adding another note", () => {
  const plan = buildSmoothedPlaybackPlan([note(60, 0, 0.5), note(60, 0.5, 1)]);

  assert.equal(plan.length, 2);
  assert.equal(plan[1].repeatedArticulation, true);
});

test("smoothed plan rejects overlapping playback data", () => {
  assert.throws(
    () => buildSmoothedPlaybackPlan([note(60, 0, 0.6), note(62, 0.5, 1)]),
    /OVERLAPPING_NOTES/,
  );
});

test("smoothed plan rejects even a one millisecond overlap", () => {
  assert.throws(
    () => buildSmoothedPlaybackPlan([note(60, 0, 0.5), note(62, 0.499, 1)]),
    /OVERLAPPING_NOTES/,
  );
});

test("connected pitch changes receive independent audible envelopes", () => {
  const timeline = buildSmoothedPlaybackTimeline([
    note(48, 0.441, 0.836),
    note(50, 0.836, 1.184),
    note(52, 1.184, 1.532),
  ], 0.08);

  assert.equal(timeline.length, 3);
  assert.deepEqual(timeline.map((item) => item.pitch), [48, 50, 52]);
  assert.deepEqual(timeline.map((item) => Number(item.audibleStart.toFixed(3))), [0.08, 0.475, 0.823]);
  assert.ok(timeline.every((item) => item.attackEnd > item.audibleStart));
  assert.ok(timeline.every((item) => item.releaseStart < item.audibleEnd));
});

test("smoothed scheduler creates one oscillator and complete envelope per note", () => {
  const oscillators: Array<{
    frequencyEvents: Array<[number, number]>;
    startTime?: number;
    stopTime?: number;
  }> = [];
  const gainEvents: Array<Array<[string, number, number]>> = [];
  const context = {
    destination: {},
    createOscillator() {
      const record: typeof oscillators[number] = { frequencyEvents: [] };
      oscillators.push(record);
      return {
        type: "sine",
        frequency: {
          value: 0,
          setValueAtTime(value: number, time: number) { record.frequencyEvents.push([value, time]); },
        },
        connect(node: unknown) { return node; },
        start(time: number) { record.startTime = time; },
        stop(time: number) { record.stopTime = time; },
      };
    },
    createGain() {
      const events: Array<[string, number, number]> = [];
      gainEvents.push(events);
      return {
        gain: {
          setValueAtTime(value: number, time: number) { events.push(["set", value, time]); },
          linearRampToValueAtTime(value: number, time: number) { events.push(["ramp", value, time]); },
        },
        connect(node: unknown) { return node; },
      };
    },
  } as unknown as AudioContext;
  const notes = [
    note(48, 0.441, 0.836),
    note(50, 0.836, 1.184),
    note(52, 1.184, 1.532),
    note(53, 1.532, 1.846),
    note(55, 1.846, 2.206),
    note(57, 2.206, 2.67),
  ];

  const handle = scheduleSmoothedPlayback(context, notes, 0.08);

  assert.equal(handle.sources.length, 6);
  assert.equal(oscillators.length, 6);
  assert.deepEqual(
    oscillators.map((item) => Number(item.startTime?.toFixed(3))),
    [0.08, 0.475, 0.823, 1.171, 1.485, 1.845],
  );
  assert.deepEqual(oscillators.map((item) => item.frequencyEvents.length), [1, 1, 1, 1, 1, 1]);
  assert.deepEqual(gainEvents.map((events) => events.map(([kind]) => kind)), [
    ["set", "ramp", "set", "ramp"],
    ["set", "ramp", "set", "ramp"],
    ["set", "ramp", "set", "ramp"],
    ["set", "ramp", "set", "ramp"],
    ["set", "ramp", "set", "ramp"],
    ["set", "ramp", "set", "ramp"],
  ]);
  assert.ok(oscillators.every((item) => (item.stopTime ?? 0) > (item.startTime ?? 0)));
});

test("all c688 variants schedule all six notes", () => {
  const variants = [
    [
      note(48, 0.569, 0.697), note(50, 0.848, 1.068), note(52, 1.277, 1.416),
      note(53, 1.567, 1.683), note(55, 1.846, 2.078), note(57, 2.217, 2.67),
    ],
    [
      note(48, 0.569, 0.697), note(50, 0.848, 1.068), note(52, 1.196, 1.416),
      note(53, 1.532, 1.683), note(55, 1.846, 2.078), note(57, 2.206, 2.67),
    ],
    [
      note(48, 0.441, 0.836), note(50, 0.836, 1.184), note(52, 1.184, 1.532),
      note(53, 1.532, 1.846), note(55, 1.846, 2.206), note(57, 2.206, 2.67),
    ],
  ];

  variants.forEach((variant) => {
    const timeline = buildSmoothedPlaybackTimeline(variant, 0.08);
    assert.deepEqual(timeline.map((item) => item.pitch), [48, 50, 52, 53, 55, 57]);
    assert.equal(timeline.filter((item) => item.attackEnd > item.audibleStart).length, 6);
    assert.equal(timeline.filter((item) => item.oscillatorStop > item.audibleEnd).length, 6);
  });
});
