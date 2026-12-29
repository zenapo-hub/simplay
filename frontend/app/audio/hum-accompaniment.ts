export type Chord = { start_seconds: number; end_seconds: number; pitches: number[] };

// Keep source timestamps: leading silence in the original hum is intentional.
export function accompanimentPlan(chords: Chord[], duration: number) {
  return chords.flatMap(chord => {
    const start = Math.max(0, chord.start_seconds);
    const end = Math.min(duration, chord.end_seconds);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return [];
    return chord.pitches.filter(pitch => Number.isInteger(pitch) && pitch >= 0 && pitch <= 127)
      .map(pitch => ({ pitch, start, end }));
  });
}

export function scheduleAccompaniment(context: AudioContext, chords: Chord[], duration: number, startAt: number): OscillatorNode[] {
  return accompanimentPlan(chords, duration).map(note => {
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.type = "sine";
    oscillator.frequency.value = 440 * 2 ** ((note.pitch - 69) / 12);
    const start = startAt + note.start;
    const end = startAt + note.end;
    const fade = Math.min(0.08, (end - start) / 3);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(0.035, start + fade);
    gain.gain.setValueAtTime(0.035, end - fade);
    gain.gain.linearRampToValueAtTime(0, end);
    oscillator.connect(gain).connect(context.destination);
    oscillator.start(start);
    oscillator.stop(end);
    return oscillator;
  });
}
