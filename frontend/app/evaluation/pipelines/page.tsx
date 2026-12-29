"use client";

import { useEffect, useRef, useState } from "react";

import { scheduleSmoothedPlayback, type PlaybackNote } from "../../audio/clean-melody-playback";

type Choice = "A_BETTER" | "B_BETTER" | "SAME" | "NEITHER";
type Metrics = { melody_match: number; extra_notes: number; missing_notes: number; substitutions: number };
type Signals = {
  duration_seconds: number;
  production_note_density: number;
  basic_note_density: number;
  onset_density: number;
  average_production_note_duration: number;
  average_basic_note_duration: number;
  pyin_confidence_continuity: number;
  pyin_gap_ratio: number;
  basic_pitch_polyphony_ratio: number;
  basic_pitch_harmonic_density: number;
  production_activity_coverage: number;
  basic_activity_coverage: number;
};
type Summary = {
  recording_id: string;
  evaluation_id: string;
  recorded_at: string;
  reference_id: string;
  reference_name: string;
  category: string;
  production_note_count: number;
  basic_raw_note_count: number;
  basic_candidate_note_count: number;
  production_metrics: Metrics;
  basic_candidate_metrics: Metrics;
  signals: Signals;
  first_limiting_stage: string | null;
  production_limiting_stage: string | null;
  basic_limiting_stage: string | null;
  listening_choice: Choice | null;
};
type Dataset = {
  recording_count: number;
  fast_recording_count: number;
  control_recording_count: number;
  listening_counts: Record<string, number>;
  recordings: Summary[];
};
type Note = PlaybackNote & { name: string };
type PitchFrame = {
  time_seconds: number;
  midi: number | null;
  voiced_probability: number;
  onset_strength: number;
  rms: number;
};
type Transcription = { notes: Note[] };
type Detail = {
  summary: Summary;
  audio_url: string;
  production_clean_melody: Transcription;
  basic_pitch_raw: Transcription;
  basic_pitch_candidate: Transcription;
  pyin_frames: PitchFrame[];
};
type Reference = { id: string; name: string; category: string; description: string | null };
type Playback = "original" | "production" | "basic" | null;
type Stage = "loading" | "ready" | "requesting" | "recording" | "analyzing" | "error";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const PRIORITY: Record<string, number> = { fast: 0, jumps: 1, repeated: 2, sustained: 3 };
const CHOICES: Array<{ value: Choice; label: string }> = [
  { value: "A_BETTER", label: "A better" },
  { value: "B_BETTER", label: "B better" },
  { value: "SAME", label: "Same" },
  { value: "NEITHER", label: "Neither is good enough" },
];

function extensionForMimeType(mimeType: string): string {
  if (mimeType.includes("mp4")) return "mp4";
  if (mimeType.includes("ogg")) return "ogg";
  return "webm";
}

function recorderMimeType(): string | undefined {
  return ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"].find((candidate) =>
    MediaRecorder.isTypeSupported(candidate),
  );
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function EvidenceChart({ detail }: { detail: Detail }) {
  const width = 960;
  const height = 300;
  const left = 42;
  const right = 12;
  const pitchTop = 18;
  const pitchBottom = 220;
  const frames = detail.pyin_frames;
  const notes = [...detail.production_clean_melody.notes, ...detail.basic_pitch_candidate.notes];
  const duration = Math.max(
    frames.at(-1)?.time_seconds ?? 0,
    ...notes.map((note) => note.end_seconds),
    0.1,
  );
  const pitches = [...frames.flatMap((frame) => frame.midi === null ? [] : [frame.midi]), ...notes.map((note) => note.pitch)];
  const minPitch = Math.floor(Math.min(...pitches, 48)) - 1;
  const maxPitch = Math.ceil(Math.max(...pitches, 60)) + 1;
  const maxRms = Math.max(...frames.map((frame) => frame.rms), 0.001);
  const x = (time: number) => left + time / duration * (width - left - right);
  const y = (pitch: number) => pitchTop + (maxPitch - pitch) / (maxPitch - minPitch) * (pitchBottom - pitchTop);
  const rawPath = frames.map((frame, index) => frame.midi === null
    ? ""
    : `${index > 0 && frames[index - 1].midi !== null ? "L" : "M"}${x(frame.time_seconds).toFixed(1)},${y(frame.midi).toFixed(1)}`,
  ).join(" ");

  return <div className="pipeline-chart-wrap"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Raw pYIN pitch, onset strength, RMS activity, and both candidate timelines">
    {frames.filter((frame) => frame.onset_strength >= 0.25).map((frame, index) => <line key={`onset-${index}`} x1={x(frame.time_seconds)} x2={x(frame.time_seconds)} y1={pitchTop} y2={pitchBottom} className="pipeline-onset"><title>{`Onset ${frame.onset_strength.toFixed(2)} at ${frame.time_seconds.toFixed(2)}s`}</title></line>)}
    <path d={rawPath} className="pipeline-raw-pitch" />
    {detail.production_clean_melody.notes.map((note, index) => <line key={`a-${index}`} x1={x(note.start_seconds)} x2={x(note.end_seconds)} y1={y(note.pitch) - 3} y2={y(note.pitch) - 3} className="pipeline-a-note" />)}
    {detail.basic_pitch_candidate.notes.map((note, index) => <line key={`b-${index}`} x1={x(note.start_seconds)} x2={x(note.end_seconds)} y1={y(note.pitch) + 3} y2={y(note.pitch) + 3} className="pipeline-b-note" />)}
    {frames.map((frame, index) => <rect key={`rms-${index}`} x={x(frame.time_seconds)} y={height - 12 - frame.rms / maxRms * 48} width="2" height={frame.rms / maxRms * 48} className="pipeline-rms" />)}
    <text x={left} y={height - 2}>RMS / ORIGINAL ACTIVITY</text><text x={width - right} y={height - 2} textAnchor="end">{duration.toFixed(2)}s</text>
  </svg><div className="pipeline-chart-legend"><span className="raw">Raw pYIN</span><span className="onset">Onset</span><span className="a">A production</span><span className="b">B experimental</span><span className="rms">RMS activity</span></div></div>;
}

export default function PipelineEvaluationPage() {
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [references, setReferences] = useState<Reference[]>([]);
  const [collectionReference, setCollectionReference] = useState("quick_steps");
  const [stage, setStage] = useState<Stage>("loading");
  const [error, setError] = useState("");
  const [playback, setPlayback] = useState<Playback>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const originalRef = useRef<HTMLAudioElement | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const sourcesRef = useRef<OscillatorNode[]>([]);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  function stopPlayback() {
    originalRef.current?.pause();
    originalRef.current = null;
    sourcesRef.current.forEach((source) => {
      try { source.stop(); } catch { /* Source already ended. */ }
    });
    sourcesRef.current = [];
    if (timerRef.current) clearTimeout(timerRef.current);
    if (contextRef.current) void contextRef.current.close();
    contextRef.current = null;
    setPlayback(null);
  }

  async function loadDetail(recordingId: string) {
    stopPlayback();
    const response = await fetch(`${API_URL}/evaluation/pipelines/${recordingId}`);
    if (!response.ok) throw new Error("Pipeline comparison could not be loaded");
    setDetail(await response.json() as Detail);
  }

  async function loadDataset(preferredRecordingId?: string) {
    const response = await fetch(`${API_URL}/evaluation/pipelines`);
    if (!response.ok) throw new Error("Pipeline dataset could not be loaded");
    const loaded = await response.json() as Dataset;
    loaded.recordings.sort((left, right) =>
      Number(Boolean(left.listening_choice)) - Number(Boolean(right.listening_choice))
      || (PRIORITY[left.category] ?? 9) - (PRIORITY[right.category] ?? 9)
      || right.recorded_at.localeCompare(left.recorded_at),
    );
    setDataset(loaded);
    const recordingId = preferredRecordingId ?? detail?.summary.recording_id ?? loaded.recordings[0]?.recording_id;
    if (recordingId) await loadDetail(recordingId);
  }

  useEffect(() => {
    Promise.all([
      fetch(`${API_URL}/evaluation/references`).then((response) => response.json() as Promise<Reference[]>),
      fetch(`${API_URL}/evaluation/pipelines`).then((response) => response.json() as Promise<Dataset>),
    ]).then(async ([loadedReferences, loadedDataset]) => {
      loadedDataset.recordings.sort((left, right) =>
        Number(Boolean(left.listening_choice)) - Number(Boolean(right.listening_choice))
        || (PRIORITY[left.category] ?? 9) - (PRIORITY[right.category] ?? 9)
        || right.recorded_at.localeCompare(left.recorded_at),
      );
      setReferences(loadedReferences);
      setDataset(loadedDataset);
      if (loadedDataset.recordings[0]) {
        const response = await fetch(
          `${API_URL}/evaluation/pipelines/${loadedDataset.recordings[0].recording_id}`,
        );
        if (!response.ok) throw new Error("Pipeline comparison could not be loaded");
        setDetail(await response.json() as Detail);
      }
      setStage("ready");
    }).catch((loadError: unknown) => {
      setError(loadError instanceof Error ? loadError.message : "Pipeline evaluation could not be loaded");
      setStage("error");
    });
    return stopPlayback;
  }, []);

  async function playOriginal() {
    if (!detail) return;
    stopPlayback();
    const audio = new Audio(`${API_URL}${detail.audio_url}`);
    originalRef.current = audio;
    audio.onended = () => setPlayback(null);
    setPlayback("original");
    await audio.play();
  }

  async function playNotes(notes: Note[], source: Exclude<Playback, "original" | null>) {
    if (!notes.length) return;
    stopPlayback();
    const context = new AudioContext();
    contextRef.current = context;
    await context.resume();
    const handle = scheduleSmoothedPlayback(context, notes, context.currentTime + 0.08);
    sourcesRef.current = handle.sources;
    setPlayback(source);
    timerRef.current = setTimeout(stopPlayback, (handle.durationSeconds + 0.2) * 1000);
  }

  async function saveChoice(choice: Choice) {
    if (!detail) return;
    setError("");
    const response = await fetch(`${API_URL}/evaluation/pipelines/judgments`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        recording_id: detail.summary.recording_id,
        evaluation_id: detail.summary.evaluation_id,
        choice,
      }),
    });
    if (!response.ok) {
      setError("Listening judgment could not be saved");
      return;
    }
    await loadDataset(detail.summary.recording_id);
  }

  async function nextRecording() {
    if (!dataset || !detail) return;
    const index = dataset.recordings.findIndex((item) => item.recording_id === detail.summary.recording_id);
    const next = dataset.recordings[index + 1] ?? dataset.recordings[0];
    if (next) await loadDetail(next.recording_id);
  }

  async function uploadRecording(blob: Blob) {
    setStage("analyzing");
    const form = new FormData();
    form.append("audio", blob, `pipeline.${extensionForMimeType(blob.type)}`);
    form.append("reference_id", collectionReference);
    try {
      const response = await fetch(`${API_URL}/evaluation/recordings`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Recording could not be analyzed");
      await loadDataset(body.recording.id as string);
      setStage("ready");
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "Recording could not be analyzed");
      setStage("error");
    }
  }

  async function startRecording() {
    setError("");
    stopPlayback();
    setStage("requesting");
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
        void uploadRecording(new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" }));
      };
      recorder.start();
      setStage("recording");
    } catch (recordingError) {
      stream?.getTracks().forEach((track) => track.stop());
      setError(recordingError instanceof Error ? recordingError.message : "Microphone access failed");
      setStage("error");
    }
  }

  if (stage === "loading") return <main><p>Loading pipeline evidence...</p></main>;
  const summary = detail?.summary;
  return <main className="pipeline-main"><section className="studio-card pipeline-card">
    <header><p className="eyebrow">POC #1.3 / NATURAL MELODY PIPELINES</p><h1>Listen.<br />Then decide.</h1><p className="intro">A product-level comparison of production pYIN + Cleaner v2 against an experimental monophonic Basic Pitch line. No automatic routing or promotion.</p></header>
    {dataset && <div className="pipeline-overview"><div><strong>{dataset.recording_count}</strong><span>natural recordings</span></div><div><strong>{dataset.fast_recording_count}</strong><span>fast recordings</span></div><div><strong>{dataset.control_recording_count}</strong><span>sustained controls</span></div><div><strong>{Object.values(dataset.listening_counts).reduce((total, count) => total + count, 0)}</strong><span>listening votes</span></div></div>}
    <section className="pipeline-collection"><div><p className="step">GUIDED COLLECTION</p><h2>Record → Listen → Next</h2><p>Three fast takes are not enough for routing evidence. Target at least eight fast takes, including natural steps, jumps, and repeats, plus four sustained controls.</p></div><select value={collectionReference} onChange={(event) => setCollectionReference(event.target.value)}>{references.filter((item) => ["fast", "jumps", "repeated", "sustained"].includes(item.category)).map((item) => <option key={item.id} value={item.id}>{item.name} · {item.category}</option>)}</select>{stage === "recording" ? <button className="primary stop" onClick={() => recorderRef.current?.stop()}>Stop</button> : <button className="primary" disabled={stage === "requesting" || stage === "analyzing"} onClick={startRecording}>{stage === "analyzing" ? "Analyzing..." : "Record"}</button>}</section>
    {error && <p className="error" role="alert">{error}</p>}
    {dataset && <section className="pipeline-browser"><label htmlFor="pipeline-recording">Natural recording</label><select id="pipeline-recording" value={summary?.recording_id ?? ""} onChange={(event) => void loadDetail(event.target.value)}>{dataset.recordings.map((item) => <option key={item.recording_id} value={item.recording_id}>{item.listening_choice ? "✓" : "○"} {item.reference_name} · {item.category} · {new Date(item.recorded_at).toLocaleString()}</option>)}</select></section>}
    {detail && summary && <>
      <section className="pipeline-listening"><div className="section-heading"><div><p className="step">LISTENING GATE</p><h2>{summary.reference_name}</h2></div><span className="pipeline-category">{summary.category}</span></div><p className="section-copy">Judge only which output sounds most like the melody actually hummed. B is selected exclusively from emitted Basic Pitch notes and remains experimental.</p><div className="pipeline-players"><button className="secondary" onClick={playback === "original" ? stopPlayback : () => void playOriginal()}>{playback === "original" ? "Stop" : "Original"}</button><button className="secondary" onClick={playback === "production" ? stopPlayback : () => void playNotes(detail.production_clean_melody.notes, "production")}>{playback === "production" ? "Stop" : "A · Production Clean Melody"}</button><button className="secondary featured" onClick={playback === "basic" ? stopPlayback : () => void playNotes(detail.basic_pitch_candidate.notes, "basic")}>{playback === "basic" ? "Stop" : "B · Basic Pitch Monophonic"}</button></div><div className="pipeline-votes">{CHOICES.map((choice) => <button key={choice.value} className={summary.listening_choice === choice.value ? "selected" : ""} onClick={() => void saveChoice(choice.value)}>{choice.label}</button>)}</div><button className="text-link pipeline-next" onClick={() => void nextRecording()}>Next recording</button></section>
      <section className="pipeline-diagnostics"><div className="section-heading"><div><p className="step">TECHNICAL EVIDENCE</p><h2>What each pipeline retained</h2></div><strong>{summary.first_limiting_stage?.replaceAll("_", " ") ?? "NO SYMBOLIC FAILURE"}</strong></div><EvidenceChart detail={detail} /><div className="pipeline-columns"><article><h3>A · pYIN + Cleaner v2</h3><p><strong>{summary.production_metrics.melody_match.toFixed(1)}%</strong> symbolic match</p><p className="pipeline-stage">{summary.production_limiting_stage?.replaceAll("_", " ") ?? "No symbolic failure"}</p><dl><div><dt>Notes</dt><dd>{summary.production_note_count}</dd></div><div><dt>Missing / extra</dt><dd>{summary.production_metrics.missing_notes} / {summary.production_metrics.extra_notes}</dd></div><div><dt>Activity coverage</dt><dd>{percent(summary.signals.production_activity_coverage)}</dd></div><div><dt>Gap ratio</dt><dd>{percent(summary.signals.pyin_gap_ratio)}</dd></div><div><dt>Confidence continuity</dt><dd>{percent(summary.signals.pyin_confidence_continuity)}</dd></div></dl><p className="pipeline-note-line">{detail.production_clean_melody.notes.map((note) => `${note.name} ${note.start_seconds.toFixed(2)}–${note.end_seconds.toFixed(2)}`).join(" · ") || "No notes"}</p></article><article><h3>B · Basic Pitch Monophonic</h3><p><strong>{summary.basic_candidate_metrics.melody_match.toFixed(1)}%</strong> symbolic match</p><p className="pipeline-stage">{summary.basic_limiting_stage?.replaceAll("_", " ") ?? "No symbolic failure"}</p><dl><div><dt>Raw → selected</dt><dd>{summary.basic_raw_note_count} → {summary.basic_candidate_note_count}</dd></div><div><dt>Missing / extra</dt><dd>{summary.basic_candidate_metrics.missing_notes} / {summary.basic_candidate_metrics.extra_notes}</dd></div><div><dt>Activity coverage</dt><dd>{percent(summary.signals.basic_activity_coverage)}</dd></div><div><dt>Raw polyphony</dt><dd>{percent(summary.signals.basic_pitch_polyphony_ratio)}</dd></div><div><dt>Harmonic density</dt><dd>{percent(summary.signals.basic_pitch_harmonic_density)}</dd></div></dl><p className="pipeline-note-line">{detail.basic_pitch_candidate.notes.map((note) => `${note.name} ${note.start_seconds.toFixed(2)}–${note.end_seconds.toFixed(2)}`).join(" · ") || "No notes"}</p></article></div><details><summary>Raw Basic Pitch events ({detail.basic_pitch_raw.notes.length})</summary><p className="pipeline-note-line">{detail.basic_pitch_raw.notes.map((note) => `${note.name} ${note.start_seconds.toFixed(2)}–${note.end_seconds.toFixed(2)}`).join(" · ") || "No notes"}</p></details></section>
    </>}
  </section><footer>POC #1.3 · LISTENING JUDGMENTS ARE PERSISTED LOCALLY · PRODUCTION UNCHANGED</footer></main>;
}
