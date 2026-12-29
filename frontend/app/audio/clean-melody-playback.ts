export type PlaybackNote = {
  pitch: number;
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  velocity: number;
};

export type TimelineIssue = {
  kind:
    | "NON_FINITE_TIME"
    | "ZERO_OR_NEAR_ZERO_DURATION"
    | "INCONSISTENT_DURATION"
    | "OVERLAPPING_NOTES"
    | "DUPLICATE_SIMULTANEOUS_NOTE"
    | "VERY_SHORT_ISOLATED_NOTE";
  noteIndex: number;
};

export type SmoothedPlaybackNote = PlaybackNote & {
  connectedToPrevious: boolean;
  repeatedArticulation: boolean;
};

export type ScheduledPlaybackNote = SmoothedPlaybackNote & {
  audibleStart: number;
  audibleEnd: number;
  frequencyHz: number;
  gainLevel: number;
  attackEnd: number;
  releaseStart: number;
  oscillatorStop: number;
};

const TIMING_TOLERANCE_SECONDS = 0.001;
const OVERLAP_EPSILON_SECONDS = 1e-9;
const MIN_PLAYABLE_DURATION_SECONDS = 0.005;
const VERY_SHORT_ISOLATED_SECONDS = 0.08;
const ISOLATION_GAP_SECONDS = 0.05;
const LEGATO_GAP_SECONDS = 0.03;

export function inspectMonophonicTimeline(notes: PlaybackNote[]): TimelineIssue[] {
  const indexed = notes
    .map((note, noteIndex) => ({ note, noteIndex }))
    .sort((left, right) =>
      left.note.start_seconds - right.note.start_seconds
      || left.note.end_seconds - right.note.end_seconds
      || left.note.pitch - right.note.pitch,
    );
  const issues: TimelineIssue[] = [];

  indexed.forEach(({ note, noteIndex }, sortedIndex) => {
    const span = note.end_seconds - note.start_seconds;
    if (![note.start_seconds, note.end_seconds, note.duration_seconds].every(Number.isFinite)) {
      issues.push({ kind: "NON_FINITE_TIME", noteIndex });
      return;
    }
    if (span <= MIN_PLAYABLE_DURATION_SECONDS) {
      issues.push({ kind: "ZERO_OR_NEAR_ZERO_DURATION", noteIndex });
    }
    if (Math.abs(note.duration_seconds - span) > TIMING_TOLERANCE_SECONDS + OVERLAP_EPSILON_SECONDS) {
      issues.push({ kind: "INCONSISTENT_DURATION", noteIndex });
    }

    const earlier = indexed.slice(0, sortedIndex).map((item) => item.note);
    const previous = earlier.at(-1);
    const following = indexed[sortedIndex + 1]?.note;
    if (earlier.some((item) => note.start_seconds < item.end_seconds - OVERLAP_EPSILON_SECONDS)) {
      issues.push({ kind: "OVERLAPPING_NOTES", noteIndex });
    }
    if (
      earlier.some((item) =>
        note.pitch === item.pitch
        && Math.abs(note.start_seconds - item.start_seconds) <= TIMING_TOLERANCE_SECONDS,
      )
    ) {
      issues.push({ kind: "DUPLICATE_SIMULTANEOUS_NOTE", noteIndex });
    }

    const previousGap = previous ? note.start_seconds - previous.end_seconds : Infinity;
    const followingGap = following ? following.start_seconds - note.end_seconds : Infinity;
    if (
      span > 0
      && span < VERY_SHORT_ISOLATED_SECONDS
      && previousGap > ISOLATION_GAP_SECONDS
      && followingGap > ISOLATION_GAP_SECONDS
    ) {
      issues.push({ kind: "VERY_SHORT_ISOLATED_NOTE", noteIndex });
    }
  });

  return issues;
}

export function buildSmoothedPlaybackPlan(notes: PlaybackNote[]): SmoothedPlaybackNote[] {
  const blockingIssues = inspectMonophonicTimeline(notes).filter(
    (issue) => issue.kind !== "VERY_SHORT_ISOLATED_NOTE",
  );
  if (blockingIssues.length) {
    throw new Error(`Invalid monophonic note timeline: ${blockingIssues.map((issue) => issue.kind).join(", ")}`);
  }

  return [...notes]
    .sort((left, right) => left.start_seconds - right.start_seconds || left.pitch - right.pitch)
    .map((note, index, ordered) => {
      const previous = ordered[index - 1];
      const gap = previous ? note.start_seconds - previous.end_seconds : Infinity;
      return {
        ...note,
        connectedToPrevious: gap <= LEGATO_GAP_SECONDS,
        repeatedArticulation: Boolean(previous && gap <= LEGATO_GAP_SECONDS && previous.pitch === note.pitch),
      };
    });
}

function frequencyForPitch(pitch: number): number {
  return 440 * 2 ** ((pitch - 69) / 12);
}

export function buildSmoothedPlaybackTimeline(
  notes: PlaybackNote[],
  startAt: number,
): ScheduledPlaybackNote[] {
  const plan = buildSmoothedPlaybackPlan(notes);
  const firstStart = plan[0].start_seconds;

  return plan.map((note) => {
    const audibleStart = startAt + note.start_seconds - firstStart;
    const audibleEnd = startAt + note.end_seconds - firstStart;
    const span = audibleEnd - audibleStart;
    const articulationDuration = note.connectedToPrevious ? 0.004 : 0.008;
    const attackDuration = Math.min(articulationDuration, span / 3);
    const releaseDuration = Math.min(note.connectedToPrevious ? 0.004 : 0.02, span / 3);

    return {
      ...note,
      audibleStart,
      audibleEnd,
      frequencyHz: frequencyForPitch(note.pitch),
      gainLevel: (note.velocity / 127) * 0.18,
      attackEnd: audibleStart + attackDuration,
      releaseStart: Math.max(audibleStart + attackDuration, audibleEnd - releaseDuration),
      oscillatorStop: audibleEnd + 0.01,
    };
  });
}

export type PlaybackHandle = {
  sources: OscillatorNode[];
  durationSeconds: number;
};

export function scheduleCurrentPlayback(
  context: AudioContext,
  notes: PlaybackNote[],
  startAt: number,
): PlaybackHandle {
  const firstStart = Math.min(...notes.map((note) => note.start_seconds));
  const lastEnd = Math.max(...notes.map((note) => note.end_seconds));
  const sources = notes.map((note) => {
    const start = startAt + note.start_seconds - firstStart;
    const duration = Math.max(0.05, note.duration_seconds);
    const level = (note.velocity / 127) * 0.22;
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.type = "sine";
    oscillator.frequency.value = frequencyForPitch(note.pitch);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(level, start + 0.015);
    gain.gain.setValueAtTime(level, start + Math.max(0.015, duration - 0.04));
    gain.gain.linearRampToValueAtTime(0, start + duration);
    oscillator.connect(gain).connect(context.destination);
    oscillator.start(start);
    oscillator.stop(start + duration + 0.01);
    return oscillator;
  });
  return { sources, durationSeconds: lastEnd - firstStart };
}

export function scheduleSmoothedPlayback(
  context: AudioContext,
  notes: PlaybackNote[],
  startAt: number,
): PlaybackHandle {
  const timeline = buildSmoothedPlaybackTimeline(notes, startAt);
  const firstStart = timeline[0].start_seconds;
  const lastEnd = timeline.at(-1)?.end_seconds ?? firstStart;
  const sources = timeline.map((note) => {
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.type = "triangle";
    oscillator.connect(gain).connect(context.destination);
    oscillator.frequency.setValueAtTime(note.frequencyHz, note.audibleStart);
    gain.gain.setValueAtTime(0, note.audibleStart);
    gain.gain.linearRampToValueAtTime(note.gainLevel, note.attackEnd);
    gain.gain.setValueAtTime(note.gainLevel, note.releaseStart);
    gain.gain.linearRampToValueAtTime(0, note.audibleEnd);
    oscillator.start(note.audibleStart);
    oscillator.stop(note.oscillatorStop);
    return oscillator;
  });

  return { sources, durationSeconds: lastEnd - firstStart };
}
