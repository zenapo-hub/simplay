"use client";

import { useEffect, useRef, useState } from "react";

import {
  scheduleCurrentPlayback,
  scheduleSmoothedPlayback,
} from "../../audio/clean-melody-playback";

type DetectedNote = {
  name: string;
  pitch: number;
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  velocity: number;
};

type MidiTranscription = {
  midi_filename: string;
  midi_base64: string;
  notes: DetectedNote[];
};

type PitchFrame = {
  time_seconds: number;
  frequency_hz: number | null;
  midi: number | null;
  voiced: boolean;
  voiced_probability: number;
};

type MelodySettings = {
  voiced_probability_threshold: number;
  median_filter_frames: number;
  pitch_tolerance_semitones: number;
  stable_pitch_duration_seconds: number;
  max_unvoiced_gap_seconds: number;
  minimum_note_duration_seconds: number;
  merge_gap_seconds: number;
};

type Transcription = {
  basic_pitch: MidiTranscription;
  pyin_frames: PitchFrame[];
  clean_melody: MidiTranscription;
  settings: MelodySettings;
};

type ChordEvent = {
  label: string;
  roman_numeral: string;
  start_seconds: number;
  end_seconds: number;
  pitches: number[];
};

type HarmonyOption = {
  id: string;
  name: string;
  chords: ChordEvent[];
  harmony_midi: MidiTranscription;
  score: number;
  chord_tone_coverage: number;
  harmonic_compatibility: number;
  explanation: string;
};

type Harmonization = {
  source_melody: DetectedNote[];
  key: { selected: { tonic_name: string; mode: "major" | "minor"; score: number } };
  options: HarmonyOption[];
};

type Status = "idle" | "requesting" | "recording" | "transcribing" | "harmonizing" | "ready" | "error";
type Playback = "original" | "basic" | "clean-current" | "clean-smoothed" | `harmony-${string}` | null;

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

function recorderMimeType(): string | undefined {
  const candidates = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"];
  return candidates.find((candidate) => MediaRecorder.isTypeSupported(candidate));
}

function extensionForMimeType(mimeType: string): string {
  if (mimeType.includes("mp4")) return "mp4";
  if (mimeType.includes("ogg")) return "ogg";
  return "webm";
}

function midiName(pitch: number): string {
  return `${NOTE_NAMES[((pitch % 12) + 12) % 12]}${Math.floor(pitch / 12) - 1}`;
}

function MidiDownload({ transcription }: { transcription: MidiTranscription }) {
  return (
    <a
      className="text-link"
      href={`data:audio/midi;base64,${transcription.midi_base64}`}
      download={transcription.midi_filename}
    >
      Download MIDI
    </a>
  );
}

function NotesTable({ notes }: { notes: DetectedNote[] }) {
  if (!notes.length) {
    return <p className="empty">No notes detected.</p>;
  }

  return (
    <div className="notes-table">
      <div className="note-row note-header"><span>Note</span><span>Start</span><span>Duration</span></div>
      {notes.map((note, index) => (
        <div className="note-row" key={`${note.pitch}-${note.start_seconds}-${index}`}>
          <strong>{note.name}</strong>
          <span>{note.start_seconds.toFixed(2)}s</span>
          <span>{note.duration_seconds.toFixed(2)}s</span>
        </div>
      ))}
    </div>
  );
}

function PitchChart({ frames, threshold }: { frames: PitchFrame[]; threshold: number }) {
  const pitchedFrames = frames.filter((frame) => frame.midi !== null);
  if (!pitchedFrames.length) {
    return <p className="empty">pYIN found no voiced pitch frames.</p>;
  }

  const width = 900;
  const height = 280;
  const left = 48;
  const top = 18;
  const bottom = 32;
  const duration = Math.max(...frames.map((frame) => frame.time_seconds), 0.1);
  const pitches = pitchedFrames.map((frame) => frame.midi as number);
  const minPitch = Math.floor(Math.min(...pitches)) - 1;
  const maxPitch = Math.ceil(Math.max(...pitches)) + 1;
  const pitchRange = Math.max(1, maxPitch - minPitch);
  const x = (time: number) => left + (time / duration) * (width - left - 12);
  const y = (pitch: number) => top + ((maxPitch - pitch) / pitchRange) * (height - top - bottom);

  const path = frames
    .map((frame, index) => {
      if (frame.midi === null) return "";
      const command = index > 0 && frames[index - 1].midi !== null ? "L" : "M";
      return `${command}${x(frame.time_seconds).toFixed(1)},${y(frame.midi).toFixed(1)}`;
    })
    .join(" ");
  const tickStep = pitchRange > 18 ? 3 : pitchRange > 10 ? 2 : 1;
  const ticks = Array.from(
    { length: Math.floor(pitchRange / tickStep) + 1 },
    (_, index) => minPitch + index * tickStep,
  );

  return (
    <div className="pitch-chart-wrap">
      <svg className="pitch-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Raw pYIN pitch over time">
        {ticks.map((pitch) => (
          <g key={pitch}>
            <line x1={left} x2={width - 12} y1={y(pitch)} y2={y(pitch)} className="pitch-grid" />
            <text x={left - 8} y={y(pitch) + 4} textAnchor="end">{midiName(pitch)}</text>
          </g>
        ))}
        <line x1={left} x2={width - 12} y1={height - bottom} y2={height - bottom} className="pitch-axis" />
        <path d={path} className="pitch-path" />
        {pitchedFrames.map((frame, index) => (
          <circle
            key={`${frame.time_seconds}-${index}`}
            cx={x(frame.time_seconds)}
            cy={y(frame.midi as number)}
            r="2.4"
            className={frame.voiced_probability >= threshold ? "pitch-point accepted" : "pitch-point rejected"}
            opacity={Math.max(0.2, frame.voiced_probability)}
          >
            <title>{`${frame.time_seconds.toFixed(2)}s · ${(frame.midi as number).toFixed(2)} MIDI · ${(frame.frequency_hz ?? 0).toFixed(1)} Hz · ${(frame.voiced_probability * 100).toFixed(0)}% confidence`}</title>
          </circle>
        ))}
        <text x={width - 12} y={height - 8} textAnchor="end" className="axis-label">Time · {duration.toFixed(1)}s</text>
      </svg>
      <div className="legend"><span><i className="accepted" />Accepted confidence</span><span><i className="rejected" />Below threshold</span></div>
    </div>
  );
}

export default function Home() {
  const [status, setStatus] = useState<Status>("idle");
  const [result, setResult] = useState<Transcription | null>(null);
  const [harmonization, setHarmonization] = useState<Harmonization | null>(null);
  const [harmonyError, setHarmonyError] = useState("");
  const [recordingUrl, setRecordingUrl] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [playback, setPlayback] = useState<Playback>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const originalAudioRef = useRef<HTMLAudioElement | null>(null);
  const oscillatorsRef = useRef<OscillatorNode[]>([]);
  const audioContextRef = useRef<AudioContext | null>(null);
  const playbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const playbackGenerationRef = useRef(0);

  useEffect(() => () => {
    playbackGenerationRef.current += 1;
    originalAudioRef.current?.pause();
    oscillatorsRef.current.forEach((oscillator) => {
      try {
        oscillator.stop();
      } catch {
        // Playback may already have ended before unmount.
      }
    });
    if (playbackTimerRef.current) clearTimeout(playbackTimerRef.current);
    if (audioContextRef.current) void audioContextRef.current.close();
  }, []);

  async function uploadRecording(blob: Blob) {
    setStatus("transcribing");
    const form = new FormData();
    form.append("audio", blob, `recording.${extensionForMimeType(blob.type)}`);

    try {
      const response = await fetch(`${API_URL}/transcribe`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Transcription failed");
      const transcription = body as Transcription;
      setResult(transcription);
      setStatus("harmonizing");
      if (transcription.clean_melody.notes.length < 2) {
        setHarmonyError("At least two clean melody notes are needed for harmonization.");
        setStatus("ready");
        return;
      }
      const harmonyResponse = await fetch(`${API_URL}/harmonize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notes: transcription.clean_melody.notes }),
      });
      const harmonyBody = await harmonyResponse.json();
      if (!harmonyResponse.ok) throw new Error(harmonyBody.detail ?? "Harmonization failed");
      setHarmonization(harmonyBody as Harmonization);
      setStatus("ready");
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "Transcription failed");
      setStatus("error");
    }
  }

  async function startRecording() {
    setError("");
    setHarmonyError("");
    setResult(null);
    setHarmonization(null);
    stopPlayback();
    if (recordingUrl) URL.revokeObjectURL(recordingUrl);
    setRecordingUrl(null);
    setStatus("requesting");

    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = recorderMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        stream?.getTracks().forEach((track) => track.stop());
        const recording = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        setRecordingUrl(URL.createObjectURL(recording));
        void uploadRecording(recording);
      };
      recorder.start();
      setStatus("recording");
    } catch (recordingError) {
      stream?.getTracks().forEach((track) => track.stop());
      setError(
        recordingError instanceof Error
          ? recordingError.message
          : "Microphone access could not be started",
      );
      setStatus("error");
    }
  }

  function stopRecording() {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  }

  function stopPlayback() {
    playbackGenerationRef.current += 1;
    originalAudioRef.current?.pause();
    originalAudioRef.current = null;
    oscillatorsRef.current.forEach((oscillator) => {
      try {
        oscillator.stop();
      } catch {
        // Already stopped oscillators can be safely ignored.
      }
    });
    oscillatorsRef.current = [];
    if (playbackTimerRef.current) clearTimeout(playbackTimerRef.current);
    if (audioContextRef.current) void audioContextRef.current.close();
    audioContextRef.current = null;
    setPlayback(null);
  }

  async function playOriginal() {
    if (!recordingUrl) return;
    stopPlayback();
    const generation = playbackGenerationRef.current;
    const audio = new Audio(recordingUrl);
    originalAudioRef.current = audio;
    audio.onended = () => {
      if (generation === playbackGenerationRef.current && originalAudioRef.current === audio) {
        originalAudioRef.current = null;
        setPlayback(null);
      }
    };
    setPlayback("original");
    try {
      await audio.play();
      if (generation !== playbackGenerationRef.current) audio.pause();
    } catch {
      if (generation === playbackGenerationRef.current && originalAudioRef.current === audio) {
        originalAudioRef.current = null;
        setPlayback(null);
        setError("The browser could not play the original recording");
      }
    }
  }

  async function playNotes(
    notes: DetectedNote[],
    source: Exclude<Playback, "original" | null>,
    rendering: "current" | "smoothed" = "current",
  ) {
    if (!notes.length) return;
    stopPlayback();
    const generation = playbackGenerationRef.current;

    const context = new AudioContext();
    audioContextRef.current = context;
    try {
      await context.resume();
      if (generation !== playbackGenerationRef.current || audioContextRef.current !== context) {
        void context.close();
        return;
      }
      const startAt = context.currentTime + 0.08;
      const handle = rendering === "smoothed"
        ? scheduleSmoothedPlayback(context, notes, startAt)
        : scheduleCurrentPlayback(context, notes, startAt);
      oscillatorsRef.current = handle.sources;

      setPlayback(source);
      playbackTimerRef.current = setTimeout(
        () => {
          if (generation !== playbackGenerationRef.current || audioContextRef.current !== context) return;
          oscillatorsRef.current = [];
          setPlayback(null);
          void context.close();
          audioContextRef.current = null;
        },
        (handle.durationSeconds + 0.2) * 1000,
      );
    } catch (playbackError) {
      void context.close();
      if (generation === playbackGenerationRef.current && audioContextRef.current === context) {
        audioContextRef.current = null;
        setError(playbackError instanceof Error ? playbackError.message : "Clean Melody playback failed");
      }
    }
  }

  const isBusy = status === "requesting" || status === "transcribing" || status === "harmonizing";

  return (
    <main>
      <section className="studio-card">
        <header>
          <p className="eyebrow">MYPRODUCER / MELODY LAB</p>
          <h1>Hum it.<br />Inspect it.</h1>
          <p className="intro">Compare polyphonic transcription with a monophonic pYIN pitch tracker tuned for humming.</p>
        </header>

        <div className={`recorder ${status === "recording" ? "is-recording" : ""}`}>
          <span className="record-light" aria-hidden="true" />
          <div>
            <strong>{status === "recording" ? "Listening" : status === "transcribing" ? "Tracing pitch" : status === "harmonizing" ? "Finding chords" : "Ready to record"}</strong>
            <small>{status === "recording" ? "Hum clearly, then press Stop" : "Use one voice and a quiet room"}</small>
          </div>
          {status === "recording" ? (
            <button className="primary stop" onClick={stopRecording}>Stop</button>
          ) : (
            <button className="primary" onClick={startRecording} disabled={isBusy}>
              {isBusy ? "Working..." : "Record"}
            </button>
          )}
        </div>

        {error && <p className="error" role="alert">{error}</p>}

        {recordingUrl && (
          <section className="comparison first-comparison">
            <div className="section-heading"><div><p className="step">01</p><h2>Original Recording</h2></div>
              <button className="secondary" onClick={playback === "original" ? stopPlayback : playOriginal}>
                {playback === "original" ? "Stop" : "Play original"}
              </button>
            </div>
            <p className="section-copy">The untouched browser recording used by both transcription pipelines.</p>
          </section>
        )}

        {result && (
          <div aria-live="polite">
            <section className="comparison">
              <div className="section-heading"><div><p className="step">02</p><h2>Basic Pitch</h2></div><div className="actions">
                <button className="secondary" onClick={playback === "basic" ? stopPlayback : () => playNotes(result.basic_pitch.notes, "basic")} disabled={!result.basic_pitch.notes.length}>
                  {playback === "basic" ? "Stop" : "A · Basic Pitch"}
                </button>
                <MidiDownload transcription={result.basic_pitch} />
              </div></div>
              <p className="section-copy">Spotify Basic Pitch, kept unchanged as the polyphonic comparison baseline.</p>
              <NotesTable notes={result.basic_pitch.notes} />
            </section>

            <section className="comparison raw-section">
              <div className="section-heading"><div><p className="step">03</p><h2>pYIN Raw Pitch</h2></div><span className="metric">{result.pyin_frames.filter((frame) => frame.voiced).length} voiced frames</span></div>
              <p className="section-copy">Fractional MIDI pitch before quantization or melody cleaning. Hover points for frequency and confidence.</p>
              <PitchChart frames={result.pyin_frames} threshold={result.settings.voiced_probability_threshold} />
              <details className="settings"><summary>Active cleaning settings</summary><dl>
                <div><dt>Confidence</dt><dd>{result.settings.voiced_probability_threshold}</dd></div>
                <div><dt>Median window</dt><dd>{result.settings.median_filter_frames} frames</dd></div>
                <div><dt>Pitch tolerance</dt><dd>{result.settings.pitch_tolerance_semitones} semitones</dd></div>
                <div><dt>Stable pitch</dt><dd>{result.settings.stable_pitch_duration_seconds}s</dd></div>
                <div><dt>Voicing gap</dt><dd>{result.settings.max_unvoiced_gap_seconds}s</dd></div>
                <div><dt>Min note</dt><dd>{result.settings.minimum_note_duration_seconds}s</dd></div>
                <div><dt>Merge gap</dt><dd>{result.settings.merge_gap_seconds}s</dd></div>
              </dl></details>
            </section>

            <section className="comparison clean-section">
              <div className="section-heading"><div><p className="step">04</p><h2>Clean Melody</h2></div><div className="actions">
                <button className="secondary" onClick={playback === "clean-current" ? stopPlayback : () => void playNotes(result.clean_melody.notes, "clean-current")} disabled={!result.clean_melody.notes.length}>
                  {playback === "clean-current" ? "Stop" : "B · Clean Melody"}
                </button>
                <button className="secondary featured" onClick={playback === "clean-smoothed" ? stopPlayback : () => void playNotes(result.clean_melody.notes, "clean-smoothed", "smoothed")} disabled={!result.clean_melody.notes.length}>
                  {playback === "clean-smoothed" ? "Stop" : "C · Smoothed Clean"}
                </button>
                <MidiDownload transcription={result.clean_melody} />
              </div></div>
              <p className="section-copy">Compare the current per-note synth with a single-voice smoothed renderer. Both play the same Clean Melody notes and MIDI.</p>
              <NotesTable notes={result.clean_melody.notes} />
            </section>

            <section className="comparison harmony-section">
              <div className="section-heading"><div><p className="step">05</p><h2>Harmony Options</h2></div>
                {harmonization && <span className="metric dark-metric">{harmonization.key.selected.tonic_name} {harmonization.key.selected.mode}</span>}
              </div>
              <p className="section-copy">Three deterministic chord paths built around the locked Clean Melody. Melody notes and timing remain unchanged.</p>
              {status === "harmonizing" && <p className="empty">Finding compatible chords…</p>}
              {harmonyError && <p className="error" role="alert">{harmonyError}</p>}
              {harmonization && <div className="harmony-options">
                {harmonization.options.map((option) => {
                  const playbackId = `harmony-${option.id}` as const;
                  return <article className="harmony-option" key={option.id}>
                    <div className="harmony-title"><div><p className="step">{option.score.toFixed(0)} / 100</p><h3>{option.name}</h3></div><div className="actions">
                      <button className="secondary featured" onClick={playback === playbackId ? stopPlayback : () => playNotes([...result.clean_melody.notes, ...option.harmony_midi.notes], playbackId)}>
                        {playback === playbackId ? "Stop" : "Play melody + chords"}
                      </button>
                      <MidiDownload transcription={option.harmony_midi} />
                    </div></div>
                    <p>{option.explanation}</p>
                    <div className="chord-line">{option.chords.map((chord, index) => <span key={`${chord.start_seconds}-${index}`}><strong>{chord.label}</strong><small>{chord.roman_numeral} · {chord.start_seconds.toFixed(2)}–{chord.end_seconds.toFixed(2)}s</small></span>)}</div>
                    <p className="harmony-metrics">Chord tones {option.chord_tone_coverage.toFixed(0)}% · Compatibility {option.harmonic_compatibility.toFixed(0)}%</p>
                  </article>;
                })}
              </div>}
            </section>
          </div>
        )}
      </section>
      <footer>LOCAL POC · AUDIO STAYS ON YOUR MACHINE</footer>
    </main>
  );
}
