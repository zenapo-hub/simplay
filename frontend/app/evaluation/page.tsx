"use client";

import { useEffect, useRef, useState } from "react";

import {
  scheduleCurrentPlayback,
  scheduleSmoothedPlayback,
  type PlaybackNote,
} from "../audio/clean-melody-playback";

type DetectedNote = {
  name: string;
  pitch: number;
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  velocity: number;
  boundary_reason: "pitch" | "onset" | "voicing" | null;
};

type PitchFrame = {
  time_seconds: number;
  frequency_hz: number | null;
  midi: number | null;
  voiced: boolean;
  voiced_probability: number;
  onset_strength: number;
  rms: number;
};

type MelodySettings = {
  sample_rate: number;
  frame_length: number;
  hop_length: number;
  fmin_hz: number;
  fmax_hz: number;
  voiced_probability_threshold: number;
  median_filter_frames: number;
  pitch_tolerance_semitones: number;
  stable_pitch_duration_seconds: number;
  max_unvoiced_gap_seconds: number;
  minimum_note_duration_seconds: number;
  merge_gap_seconds: number;
  repeated_note_onset_threshold: number;
  repeated_note_min_interval_seconds: number;
  repeated_note_rms_dip_ratio: number;
  repeated_note_energy_lookback_seconds: number;
};

type MidiTranscription = {
  midi_filename: string;
  midi_base64: string;
  notes: DetectedNote[];
};

type Transcription = {
  basic_pitch: MidiTranscription;
  pyin_frames: PitchFrame[];
  clean_melody: MidiTranscription;
  settings: MelodySettings;
};

type ReferenceMelody = {
  id: string;
  name: string;
  notes: number[];
  durations: number[];
  category: string;
  description: string | null;
  bpm: number;
};

type AlignmentEntry = {
  operation: "MATCH" | "PITCH_SUBSTITUTION" | "INSERTION" | "DELETION";
  reference_index: number | null;
  reference_pitch: number | null;
  detected_index: number | null;
  detected_pitch: number | null;
  normalized_pitch_error: number | null;
};

type EvaluationMetrics = {
  melody_match: number;
  absolute_pitch: number;
  normalized_pitch: number;
  interval: number;
  sequence: number;
  segmentation: number;
  duration: number;
  extra_notes: number;
  missing_notes: number;
  substitutions: number;
  transposition_semitones: number;
  mir_eval: { precision: number; recall: number; f1: number; average_overlap: number; label: string };
};

type Evaluation = {
  reference: ReferenceMelody;
  clean_melody: MidiTranscription;
  timing_improved_clean_melody?: MidiTranscription | null;
  fast_phrase_candidate_clean_melody?: MidiTranscription | null;
  metrics: EvaluationMetrics;
  alignment: AlignmentEntry[];
  segmentation_issues: { type: string; message: string }[];
  octave_diagnostics: { expected_note: string; detected_note: string; error_semitones: number }[];
  weights: Record<string, number>;
  basic_pitch_metrics: EvaluationMetrics | null;
};

type EvaluationRun = {
  id: string;
  recording_id: string;
  analysis_id: string;
  created_at: string;
  reference_id: string;
  reference_name: string;
  settings: MelodySettings;
  metrics: EvaluationMetrics;
};

type StoredEvaluationDetail = {
  recording: { id: string; created_at: string; original_filename: string };
  analysis: { id: string; basic_pitch: MidiTranscription; pyin_frames: PitchFrame[]; settings: MelodySettings };
  evaluation: { id: string; settings: MelodySettings; result: Evaluation };
  audio_url: string;
};

type Status = "idle" | "requesting" | "recording" | "transcribing" | "evaluating" | "ready" | "error";
type Playback = "reference" | "original" | "basic" | "timing-current" | "timing-improved" | "fast-phrase-candidate" | null;

type TimingComparison = {
  current: MidiTranscription;
  rejectedTiming: MidiTranscription;
  fastPhraseCandidate: MidiTranscription;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const EDITABLE_SETTINGS: { key: keyof MelodySettings; label: string; step: number }[] = [
  { key: "voiced_probability_threshold", label: "Voiced confidence", step: 0.05 },
  { key: "median_filter_frames", label: "Median window (frames)", step: 1 },
  { key: "pitch_tolerance_semitones", label: "Pitch tolerance (semitones)", step: 0.05 },
  { key: "stable_pitch_duration_seconds", label: "Stable pitch (seconds)", step: 0.01 },
  { key: "max_unvoiced_gap_seconds", label: "Max unvoiced gap (seconds)", step: 0.01 },
  { key: "minimum_note_duration_seconds", label: "Minimum note (seconds)", step: 0.01 },
  { key: "merge_gap_seconds", label: "Merge gap (seconds)", step: 0.01 },
  { key: "repeated_note_onset_threshold", label: "Repeated onset threshold", step: 0.05 },
  { key: "repeated_note_min_interval_seconds", label: "Repeated note spacing (seconds)", step: 0.01 },
  { key: "repeated_note_rms_dip_ratio", label: "Repeated RMS dip ratio", step: 0.05 },
  { key: "repeated_note_energy_lookback_seconds", label: "Energy lookback (seconds)", step: 0.01 },
];

function midiName(pitch: number): string {
  return `${NOTE_NAMES[((pitch % 12) + 12) % 12]}${Math.floor(pitch / 12) - 1}`;
}

function recorderMimeType(): string | undefined {
  return ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"].find((candidate) =>
    MediaRecorder.isTypeSupported(candidate),
  );
}

function extensionForMimeType(mimeType: string): string {
  if (mimeType.includes("mp4")) return "mp4";
  if (mimeType.includes("ogg")) return "ogg";
  return "webm";
}

function Score({ label, value, primary = false }: { label: string; value: number; primary?: boolean }) {
  return <div className={primary ? "score primary-score" : "score"}><span>{label}</span><strong>{value.toFixed(0)}%</strong></div>;
}

function EvaluationChart({ frames, notes, reference, transposition }: {
  frames: PitchFrame[];
  notes: DetectedNote[];
  reference: ReferenceMelody;
  transposition: number;
}) {
  const width = 960;
  const height = 330;
  const left = 52;
  const top = 22;
  const bottom = 34;
  const pitchedFrames = frames.filter((frame) => frame.midi !== null);
  const performanceStart = notes[0]?.start_seconds ?? 0;
  const performanceEnd = notes.at(-1)?.end_seconds ?? Math.max(...frames.map((frame) => frame.time_seconds), 1);
  const duration = Math.max(performanceEnd, 0.1);
  const referencePitches = reference.notes.map((pitch) => pitch + transposition);
  const allPitches = [
    ...pitchedFrames.map((frame) => frame.midi as number),
    ...notes.map((note) => note.pitch),
    ...referencePitches,
  ];
  const minPitch = Math.floor(Math.min(...allPitches)) - 1;
  const maxPitch = Math.ceil(Math.max(...allPitches)) + 1;
  const pitchRange = Math.max(1, maxPitch - minPitch);
  const x = (time: number) => left + (time / duration) * (width - left - 14);
  const y = (pitch: number) => top + ((maxPitch - pitch) / pitchRange) * (height - top - bottom);
  const rawPath = frames.map((frame, index) => {
    if (frame.midi === null) return "";
    const command = index > 0 && frames[index - 1].midi !== null ? "L" : "M";
    return `${command}${x(frame.time_seconds).toFixed(1)},${y(frame.midi).toFixed(1)}`;
  }).join(" ");

  const referenceTotal = reference.durations.reduce((total, value) => total + value, 0);
  const referenceBlocks = reference.notes.map((pitch, index) => {
    const startBeat = reference.durations.slice(0, index).reduce((total, value) => total + value, 0);
    const endBeat = startBeat + reference.durations[index];
    const start = performanceStart + (startBeat / referenceTotal) * (performanceEnd - performanceStart);
    const end = performanceStart + (endBeat / referenceTotal) * (performanceEnd - performanceStart);
    return { pitch: pitch + transposition, start, end };
  });
  const tickStep = pitchRange > 18 ? 3 : pitchRange > 10 ? 2 : 1;
  const ticks = Array.from({ length: Math.floor(pitchRange / tickStep) + 1 }, (_, index) => minPitch + index * tickStep);

  return <div className="eval-chart-wrap"><svg className="eval-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Reference, raw pitch, and cleaned note overlay">
    {ticks.map((pitch) => <g key={pitch}><line x1={left} x2={width - 14} y1={y(pitch)} y2={y(pitch)} className="eval-grid" /><text x={left - 8} y={y(pitch) + 4} textAnchor="end">{midiName(pitch)}</text></g>)}
    {referenceBlocks.map((note, index) => <line key={`ref-${index}`} x1={x(note.start)} x2={x(note.end)} y1={y(note.pitch)} y2={y(note.pitch)} className="reference-contour" />)}
    {notes.map((note, index) => <rect key={`clean-${index}`} x={x(note.start_seconds)} y={y(note.pitch) - 5} width={Math.max(2, x(note.end_seconds) - x(note.start_seconds))} height="10" className="clean-note-block" />)}
    <path d={rawPath} className="raw-pitch-line" />
    {pitchedFrames.map((frame, index) => <circle key={`raw-${index}`} cx={x(frame.time_seconds)} cy={y(frame.midi as number)} r="1.7" className="raw-pitch-point"><title>{`${frame.time_seconds.toFixed(2)}s · ${(frame.midi as number).toFixed(2)} MIDI · ${(frame.voiced_probability * 100).toFixed(0)}%`}</title></circle>)}
    <text x={width - 14} y={height - 9} textAnchor="end">Time · {duration.toFixed(1)}s</text>
  </svg><div className="eval-legend"><span><i className="raw" />Raw pYIN</span><span><i className="clean" />Clean notes</span><span><i className="reference" />Reference contour ({transposition >= 0 ? "+" : ""}{transposition} st)</span></div></div>;
}

export default function EvaluationPage() {
  const [references, setReferences] = useState<ReferenceMelody[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [transcription, setTranscription] = useState<Transcription | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [settings, setSettings] = useState<MelodySettings | null>(null);
  const [recordingUrl, setRecordingUrl] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [playback, setPlayback] = useState<Playback>(null);
  const [timingComparison, setTimingComparison] = useState<TimingComparison | null>(null);
  const [history, setHistory] = useState<EvaluationRun[]>([]);
  const [currentRunId, setCurrentRunId] = useState<string | null>(null);
  const [currentRecordingId, setCurrentRecordingId] = useState<string | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const originalAudioRef = useRef<HTMLAudioElement | null>(null);
  const oscillatorsRef = useRef<OscillatorNode[]>([]);
  const audioContextRef = useRef<AudioContext | null>(null);
  const playbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const playbackGenerationRef = useRef(0);
  const comparisonGenerationRef = useRef(0);

  useEffect(() => {
    fetch(`${API_URL}/evaluation/references`)
      .then((response) => response.json())
      .then((items: ReferenceMelody[]) => {
        setReferences(items);
        setSelectedId((current) => current || items[0]?.id || "");
      })
      .catch(() => setError("Reference melodies could not be loaded"));
    void loadHistory();
  }, []);

  useEffect(() => () => {
    playbackGenerationRef.current += 1;
    comparisonGenerationRef.current += 1;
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

  const selectedReference = references.find((reference) => reference.id === selectedId) ?? null;

  function stopPlayback() {
    playbackGenerationRef.current += 1;
    originalAudioRef.current?.pause();
    originalAudioRef.current = null;
    oscillatorsRef.current.forEach((oscillator) => {
      try {
        oscillator.stop();
      } catch {
        // An oscillator that already ended needs no further cleanup.
      }
    });
    oscillatorsRef.current = [];
    if (playbackTimerRef.current) clearTimeout(playbackTimerRef.current);
    if (audioContextRef.current) void audioContextRef.current.close();
    audioContextRef.current = null;
    setPlayback(null);
  }

  async function scheduleNotes(
    notes: PlaybackNote[],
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
      playbackTimerRef.current = setTimeout(() => {
        if (generation !== playbackGenerationRef.current || audioContextRef.current !== context) return;
        oscillatorsRef.current = [];
        audioContextRef.current = null;
        setPlayback(null);
        void context.close();
      }, (handle.durationSeconds + 0.2) * 1000);
    } catch (playbackError) {
      void context.close();
      if (generation === playbackGenerationRef.current && audioContextRef.current === context) {
        audioContextRef.current = null;
        setError(playbackError instanceof Error ? playbackError.message : "Clean Melody playback failed");
      }
    }
  }

  function playReference() {
    if (!selectedReference) return;
    let start = 0;
    const secondsPerBeat = 60 / selectedReference.bpm;
    void scheduleNotes(selectedReference.notes.map((pitch, index) => {
      const duration = selectedReference.durations[index] * secondsPerBeat;
      const note = {
        pitch,
        start_seconds: start,
        end_seconds: start + duration,
        duration_seconds: duration,
        velocity: 100,
      };
      start += duration;
      return note;
    }), "reference");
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

  async function loadHistory() {
    try {
      const response = await fetch(`${API_URL}/evaluation/runs`);
      if (!response.ok) throw new Error();
      setHistory(await response.json() as EvaluationRun[]);
    } catch {
      setError("Evaluation history could not be loaded");
    }
  }

  function applyStoredDetail(detail: StoredEvaluationDetail) {
    setTranscription({
      basic_pitch: detail.analysis.basic_pitch,
      pyin_frames: detail.analysis.pyin_frames,
      clean_melody: detail.evaluation.result.clean_melody,
      settings: detail.analysis.settings,
    });
    setEvaluation(detail.evaluation.result);
    setSettings(detail.evaluation.settings);
    setSelectedId(detail.evaluation.result.reference.id);
    setCurrentRunId(detail.evaluation.id);
    setCurrentRecordingId(detail.recording.id);
    setRecordingUrl(`${API_URL}${detail.audio_url}`);
    setStatus("ready");
    const generation = ++comparisonGenerationRef.current;
    setTimingComparison(null);
    void fetch(`${API_URL}/evaluation/evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        reference_id: detail.evaluation.result.reference.id,
        pyin_frames: detail.analysis.pyin_frames,
        settings: detail.evaluation.settings,
        basic_pitch_notes: detail.analysis.basic_pitch.notes,
      }),
    })
      .then((response) => {
        if (!response.ok) throw new Error();
        return response.json() as Promise<Evaluation>;
      })
      .then((comparison) => {
        if (generation !== comparisonGenerationRef.current) return;
        setTimingComparison({
          current: comparison.clean_melody,
          rejectedTiming: comparison.timing_improved_clean_melody ?? comparison.clean_melody,
          fastPhraseCandidate: comparison.fast_phrase_candidate_clean_melody ?? comparison.clean_melody,
        });
      })
      .catch(() => {
        if (generation === comparisonGenerationRef.current) setTimingComparison(null);
      });
  }

  async function runStoredEvaluation(url: string, cleanerSettings: MelodySettings, referenceId: string, nextStatus: "evaluating" | "transcribing") {
    setStatus(nextStatus);
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference_id: referenceId, settings: cleanerSettings }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail ?? "Evaluation failed");
    applyStoredDetail(body as StoredEvaluationDetail);
    await loadHistory();
  }

  async function uploadRecording(blob: Blob) {
    if (!selectedId) return;
    setStatus("transcribing");
    const form = new FormData();
    form.append("audio", blob, `recording.${extensionForMimeType(blob.type)}`);
    form.append("reference_id", selectedId);
    try {
      const response = await fetch(`${API_URL}/evaluation/recordings`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Transcription failed");
      applyStoredDetail(body as StoredEvaluationDetail);
      await loadHistory();
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "Transcription failed");
      setStatus("error");
    }
  }

  async function startRecording() {
    setError("");
    setTranscription(null);
    setEvaluation(null);
    setCurrentRunId(null);
    setCurrentRecordingId(null);
    stopPlayback();
    if (recordingUrl) URL.revokeObjectURL(recordingUrl);
    setRecordingUrl(null);
    setStatus("requesting");
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = recorderMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recorderRef.current = recorder;
      chunksRef.current = [];
      recorder.ondataavailable = (event) => { if (event.data.size) chunksRef.current.push(event.data); };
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
      setError(recordingError instanceof Error ? recordingError.message : "Microphone access failed");
      setStatus("error");
    }
  }

  async function rerunEvaluation() {
    if (!currentRunId || !settings || !selectedId) return;
    setError("");
    try { await runStoredEvaluation(`${API_URL}/evaluation/runs/${currentRunId}/reclean`, settings, selectedId, "evaluating"); }
    catch (evaluationError) {
      setError(evaluationError instanceof Error ? evaluationError.message : "Evaluation failed");
      setStatus("error");
    }
  }

  async function changeReference(referenceId: string) {
    setSelectedId(referenceId);
    setEvaluation(null);
    if (!currentRunId || !settings) return;
    setError("");
    try {
      await runStoredEvaluation(`${API_URL}/evaluation/runs/${currentRunId}/reclean`, settings, referenceId, "evaluating");
    } catch (evaluationError) {
      setError(evaluationError instanceof Error ? evaluationError.message : "Evaluation failed");
      setStatus("error");
    }
  }

  async function retranscribeRecording() {
    if (!currentRecordingId || !settings || !selectedId) return;
    setError("");
    try {
      await runStoredEvaluation(`${API_URL}/evaluation/recordings/${currentRecordingId}/retranscribe`, settings, selectedId, "transcribing");
    } catch (transcriptionError) {
      setError(transcriptionError instanceof Error ? transcriptionError.message : "Transcription failed");
      setStatus("error");
    }
  }

  async function openHistoryRun(runId: string) {
    setError("");
    setStatus("evaluating");
    try {
      const response = await fetch(`${API_URL}/evaluation/runs/${runId}`);
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Evaluation run could not be loaded");
      applyStoredDetail(body as StoredEvaluationDetail);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (historyError) {
      setError(historyError instanceof Error ? historyError.message : "Evaluation run could not be loaded");
      setStatus("error");
    }
  }

  const busy = ["requesting", "transcribing", "evaluating"].includes(status);

  return <main className="evaluation-main"><section className="studio-card evaluation-card">
    <header><p className="eyebrow">MYPRODUCER / EVALUATION MODE</p><h1>Test the<br />melody.</h1><p className="intro">Use repeatable references and measurable scores instead of tuning the cleaner by ear alone.</p></header>

    <section className="eval-reference-picker">
      <label htmlFor="reference">Reference Melody</label>
      <select id="reference" value={selectedId} onChange={(event) => void changeReference(event.target.value)}>{references.map((reference) => <option key={reference.id} value={reference.id}>{reference.name} · {reference.category}</option>)}</select>
      {selectedReference && <><p>{selectedReference.description}</p><div className="reference-notes">{selectedReference.notes.map((pitch, index) => <span key={`${pitch}-${index}`}>{midiName(pitch)}<small>{selectedReference.durations[index]} beat{selectedReference.durations[index] === 1 ? "" : "s"}</small></span>)}</div><button className="secondary" onClick={playback === "reference" ? stopPlayback : playReference}>{playback === "reference" ? "Stop" : "Play Reference"}</button></>}
    </section>

    <div className={`recorder eval-recorder ${status === "recording" ? "is-recording" : ""}`}><span className="record-light" /><div><strong>{status === "recording" ? "Listening" : status === "transcribing" ? "Extracting pitch" : status === "evaluating" ? "Scoring melody" : "Hum the reference"}</strong><small>{status === "recording" ? "Press Stop when finished" : "Listen first, then record"}</small></div>{status === "recording" ? <button className="primary stop" onClick={() => recorderRef.current?.stop()}>Stop</button> : <button className="primary" onClick={startRecording} disabled={busy || !selectedReference}>{busy ? "Working..." : "Record Hum"}</button>}</div>
    {error && <p className="error" role="alert">{error}</p>}

    {recordingUrl && <section className="eval-section"><div className="section-heading"><div><p className="step">01</p><h2>Original Recording</h2></div><button className="secondary" onClick={playback === "original" ? stopPlayback : playOriginal}>{playback === "original" ? "Stop" : "Play Original"}</button></div></section>}

    {evaluation && transcription && settings && <>
      <section className="eval-section result-score"><div className="section-heading"><div><p className="step">02</p><h2>Melody Match</h2></div><strong className="hero-score">{evaluation.metrics.melody_match.toFixed(0)}%</strong></div><div className="score-grid"><Score label="Normalized pitch" value={evaluation.metrics.normalized_pitch} primary /><Score label="Interval" value={evaluation.metrics.interval} primary /><Score label="Sequence" value={evaluation.metrics.sequence} primary /><Score label="Segmentation" value={evaluation.metrics.segmentation} /><Score label="Relative duration" value={evaluation.metrics.duration} /><Score label="Absolute pitch" value={evaluation.metrics.absolute_pitch} /></div><div className="count-grid"><span>Extra notes <strong>{evaluation.metrics.extra_notes}</strong></span><span>Missing notes <strong>{evaluation.metrics.missing_notes}</strong></span><span>Substitutions <strong>{evaluation.metrics.substitutions}</strong></span><span>Detected shift <strong>{evaluation.metrics.transposition_semitones >= 0 ? "+" : ""}{evaluation.metrics.transposition_semitones} st</strong></span></div>{evaluation.basic_pitch_metrics && <p className="basic-comparison">pYIN + Cleaner: <strong>{evaluation.metrics.melody_match.toFixed(0)}%</strong> · Basic Pitch diagnostic: <strong>{evaluation.basic_pitch_metrics.melody_match.toFixed(0)}%</strong></p>}</section>

      <section className="eval-section chart-section"><div className="section-heading"><div><p className="step">03</p><h2>Pitch / Time Debug</h2></div></div><EvaluationChart frames={transcription.pyin_frames} notes={evaluation.clean_melody.notes} reference={evaluation.reference} transposition={evaluation.metrics.transposition_semitones} /></section>

      <section className="eval-section">
        <div className="section-heading">
          <div><p className="step">04</p><h2>Performance Comparison</h2></div>
          <div className="actions">
            <button className="secondary" disabled={!recordingUrl} onClick={playback === "original" ? stopPlayback : () => void playOriginal()}>{playback === "original" ? "Stop" : "Original"}</button>
            <button className="secondary" disabled={!transcription.basic_pitch.notes.length} onClick={playback === "basic" ? stopPlayback : () => void scheduleNotes(transcription.basic_pitch.notes, "basic")}>{playback === "basic" ? "Stop" : "A · Basic Pitch"}</button>
            <button className="secondary" disabled={!timingComparison?.current.notes.length} onClick={playback === "timing-current" ? stopPlayback : () => void scheduleNotes(timingComparison?.current.notes ?? [], "timing-current", "smoothed")}>{playback === "timing-current" ? "Stop" : "A · Production Cleaner v2"}</button>
            <button className="secondary featured" disabled={!timingComparison?.fastPhraseCandidate.notes.length} onClick={playback === "fast-phrase-candidate" ? stopPlayback : () => void scheduleNotes(timingComparison?.fastPhraseCandidate.notes ?? [], "fast-phrase-candidate", "smoothed")}>{playback === "fast-phrase-candidate" ? "Stop" : "B · Playback-Isolated Candidate"}</button>
          </div>
        </div>
        <p className="section-copy">A remains the production cleaner. This new A/B check uses one oscillator and gain envelope per note so every scheduled pitch has an independent audible attack; B is a listening-only candidate and is not promoted.</p>
        <div className="sequence-lines"><p><strong>REF</strong>{evaluation.reference.notes.map((pitch, index) => <span key={index}>{midiName(pitch)}</span>)}</p><p><strong>DET</strong>{evaluation.clean_melody.notes.map((note, index) => <span key={index}>{note.name}</span>)}</p></div>
        <div className="detected-table"><div className="detected-row header"><span>Note</span><span>Start</span><span>Duration</span><span>Boundary</span></div>{evaluation.clean_melody.notes.map((note, index) => <div className="detected-row" key={`${note.pitch}-${index}`}><strong>{note.name}</strong><span>{note.start_seconds.toFixed(2)}s</span><span>{note.duration_seconds.toFixed(2)}s</span><span>{note.boundary_reason ?? "-"}</span></div>)}</div>
      </section>

      <section className="eval-section"><div className="section-heading"><div><p className="step">05</p><h2>Sequence Alignment</h2></div></div><div className="alignment-grid">{evaluation.alignment.map((entry, index) => <div className={`alignment-cell ${entry.operation.toLowerCase()}`} key={index}><small>{entry.operation.replace("PITCH_", "")}</small><strong>{entry.reference_pitch === null ? "-" : midiName(entry.reference_pitch)}</strong><i /><strong>{entry.detected_pitch === null ? "-" : midiName(entry.detected_pitch)}</strong></div>)}</div>{evaluation.segmentation_issues.map((issue, index) => <p className="diagnostic warning" key={index}>{issue.message}</p>)}{evaluation.octave_diagnostics.map((issue, index) => <p className="diagnostic warning" key={index}>Likely octave error: expected {issue.expected_note}, detected {issue.detected_note} ({issue.error_semitones > 0 ? "+" : ""}{issue.error_semitones} semitones after global shift)</p>)}</section>

      <details className="eval-section advanced" open><summary>Advanced / Cleaner Configuration</summary><p>Re-clean creates a new evaluation from the persisted raw pYIN/onset/RMS frames without decoding audio or rerunning extraction. Re-transcribe starts from the persisted original recording and creates a new analysis and evaluation.</p><div className="config-grid">{EDITABLE_SETTINGS.map(({ key, label, step }) => <label key={key}>{label}<input type="number" step={step} min="0" value={settings[key]} onChange={(event) => setSettings({ ...settings, [key]: Number(event.target.value) })} /></label>)}</div><div className="fixed-settings">Extraction: {settings.sample_rate} Hz · frame {settings.frame_length} · hop {settings.hop_length} · F0 {settings.fmin_hz}–{settings.fmax_hz} Hz</div><div className="advanced-actions"><button className="primary rerun" onClick={rerunEvaluation} disabled={busy}>{status === "evaluating" ? "Evaluating..." : "Re-clean Saved Analysis"}</button><button className="secondary" onClick={retranscribeRecording} disabled={busy}>{status === "transcribing" ? "Transcribing..." : "Re-transcribe Original"}</button></div><p className="weights">Overall weights: {Object.entries(evaluation.weights).map(([name, value]) => `${name} ${Math.round(value * 100)}%`).join(" · ")}</p><p className="mir-diagnostic">mir_eval diagnostic (tempo-normalized sequential timing): precision {evaluation.metrics.mir_eval.precision.toFixed(0)}%, recall {evaluation.metrics.mir_eval.recall.toFixed(0)}%, F1 {evaluation.metrics.mir_eval.f1.toFixed(0)}%. This is diagnostic, not the primary product score.</p></details>
    </>}

    {history.length > 0 && <section className="eval-section history-section"><div className="section-heading"><div><p className="step">RUNS</p><h2>Local Evaluation History</h2></div></div><div className="history-table"><div className="history-row header"><span>Test</span><span>Match</span><span>Interval</span><span>Sequence</span><span>Extra</span><span>Missing</span></div>{history.map((run) => <button type="button" className={`history-row history-run ${run.id === currentRunId ? "selected" : ""}`} key={run.id} onClick={() => void openHistoryRun(run.id)}><span><strong>{run.reference_name}</strong><small>{new Date(run.created_at).toLocaleString()}</small></span><span>{run.metrics.melody_match.toFixed(0)}%</span><span>{run.metrics.interval.toFixed(0)}%</span><span>{run.metrics.sequence.toFixed(0)}%</span><span>{run.metrics.extra_notes}</span><span>{run.metrics.missing_notes}</span></button>)}</div></section>}
  </section><footer>LOCAL EVALUATION · RECORDINGS AND RUNS SAVED ON THIS DEVICE</footer></main>;
}
