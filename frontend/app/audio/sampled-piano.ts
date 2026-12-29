import type { PlaybackNote } from "./clean-melody-playback";

const ROOTS = Array.from({ length: 25 }, (_, i) => 24 + i * 3);
const NAMES = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"];

export type SungPitch = readonly [seconds: number, midi: number | null];

export function pianoPlan(notes: PlaybackNote[], contour: readonly SungPitch[] = []) {
  const ordered = notes.map(note => ({ ...note })).sort((a, b) => a.start_seconds - b.start_seconds);
  return ordered.map((note, i) => {
    if (![note.pitch, note.start_seconds, note.end_seconds, note.velocity].every(Number.isFinite)
      || note.start_seconds < 0 || note.end_seconds <= note.start_seconds || !Number.isInteger(note.pitch)
      || note.pitch < 0 || note.pitch > 127) throw new Error("Invalid piano note timeline");
    const root = ROOTS.reduce((best, candidate) => Math.abs(candidate - note.pitch) < Math.abs(best - note.pitch) ? candidate : best);
    const nextStart = ordered[i + 1]?.start_seconds ?? Infinity;
    const releaseEnd = note.end_seconds + Math.min(0.12, Math.max(0, nextStart - note.end_seconds));
    const frames = contour.filter(([time]) => time >= note.start_seconds && time < note.end_seconds);
    let lastSupportedTime = -Infinity;
    let lastSupportedCents = 0;
    const bends = frames.map(([time, midi], index) => {
      if (midi === null) {
        // Hold the last supported bend through short confidence gaps, then
        // ease back to the key. Each strike starts with fresh pitch evidence.
        const age = time - lastSupportedTime;
        const remaining = Math.min(1, Math.max(0, (.09 - age) / .03));
        return { time, cents: lastSupportedCents * remaining };
      }
      const nearby = frames.slice(Math.max(0, index - 1), index + 2)
        .map(([, value]) => value)
        .filter((value): value is number => value !== null && Math.abs(value - note.pitch) <= 2)
        .sort((a, b) => a - b);
      if (Math.abs(midi - note.pitch) > 2 || nearby.length < 2) {
        lastSupportedCents = 0;
        return { time, cents: 0 };
      }
      const smoothed = nearby.length === 3 ? nearby[1] : (nearby[0] + nearby[1]) / 2;
      lastSupportedTime = time;
      lastSupportedCents = 100 * (smoothed - note.pitch);
      return { time, cents: lastSupportedCents };
    });
    return {
      bends,
      pitch: note.pitch, start: note.start_seconds, end: note.end_seconds,
      root, sample: `/audio/piano/${NAMES[root % 12]}${Math.floor(root / 12) - 1}.mp3`,
      rate: 2 ** ((note.pitch - root) / 12),
      gain: 0.65 * (Math.max(0, Math.min(127, note.velocity)) / 127) ** 0.7,
      releaseStart: Math.max(note.start_seconds, note.end_seconds - 0.005), releaseEnd,
    };
  });
}

type PianoPlan = ReturnType<typeof pianoPlan>;
const encodedSamples = new Map<string, Promise<ArrayBuffer>>();

export async function loadPianoSamples(context: BaseAudioContext, plan: PianoPlan) {
  const decoded = new Map<string, AudioBuffer>();
  await Promise.all([...new Set(plan.map(note => note.sample))].map(async url => {
    let encoded = encodedSamples.get(url);
    if (!encoded) {
      encoded = fetch(url).then(response => {
        if (!response.ok) throw new Error("Piano samples could not be loaded. Please retry.");
        return response.arrayBuffer();
      }).catch(error => { encodedSamples.delete(url); throw error; });
      encodedSamples.set(url, encoded);
    }
    decoded.set(url, await context.decodeAudioData((await encoded).slice(0)));
  }));
  return decoded;
}

export function schedulePiano(context: BaseAudioContext, plan: PianoPlan, samples: Map<string, AudioBuffer>, startAt: number) {
  // Validate every buffer before scheduling any sound.
  if (plan.some(note => !samples.has(note.sample))) throw new Error("Missing piano sample");
  const sources = plan.map(note => {
    const source = context.createBufferSource();
    source.buffer = samples.get(note.sample)!;
    source.playbackRate.value = note.rate;
    if (note.bends.length) {
      source.detune.setValueAtTime(0, startAt + note.start);
      for (const bend of note.bends) {
        source.detune.linearRampToValueAtTime(bend.cents, startAt + bend.time);
      }
    }
    const gain = context.createGain();
    const start = startAt + note.start;
    const release = startAt + note.releaseStart;
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(note.gain, Math.min(start + 0.003, release));
    gain.gain.setValueAtTime(note.gain, release);
    gain.gain.linearRampToValueAtTime(0, startAt + note.releaseEnd);
    source.connect(gain).connect(context.destination);
    source.start(start);
    source.stop(startAt + note.releaseEnd);
    return source;
  });
  return { sources, durationSeconds: Math.max(0, ...plan.map(note => note.releaseEnd)) };
}
