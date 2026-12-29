"use client";

import { useEffect, useRef, useState } from "react";

import { scheduleSmoothedPlayback, type PlaybackNote } from "../../audio/clean-melody-playback";

type Choice = "A_BETTER" | "C_BETTER" | "SAME" | "NEITHER";
type Metrics = { melody_match: number; extra_notes: number; missing_notes: number; substitutions: number };
type Summary = {
  recording_id: string;
  evaluation_id: string;
  recorded_at: string;
  reference_name: string;
  category: string;
  production_note_count: number;
  hybrid_note_count: number;
  production_metrics: Metrics;
  hybrid_metrics: Metrics;
  production_limiting_stage: string | null;
  missing_pyin_pitch_out_of_scope: boolean;
  changed: boolean;
  note_identity_changed: boolean;
  note_count_changed: boolean;
  change_count: number;
  listening_choice: Choice | null;
};
type Dataset = {
  recording_count: number;
  fast_recording_count: number;
  changed_fast_count: number;
  changed_control_count: number;
  missing_pyin_pitch_out_of_scope: number;
  listening_counts: Record<string, number>;
  recordings: Summary[];
};
type Note = PlaybackNote & { name: string };
type PitchFrame = { time_seconds: number; midi: number | null; onset_strength: number; rms: number };
type Change = {
  kind: string;
  note_index: number;
  pitch: number;
  basic_pitch_time: number;
  pyin_supporting_frames: number;
  before_start: number;
  before_end: number;
  after_start: number;
  after_end: number;
  reason: string;
};
type Detail = {
  summary: Summary;
  audio_url: string;
  production_clean_melody: { notes: Note[] };
  hybrid_clean_melody: { notes: Note[] };
  pyin_frames: PitchFrame[];
  changes: Change[];
};
type Playback = "original" | "production" | "hybrid" | null;

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const CHOICES: Array<{ value: Choice; label: string }> = [
  { value: "A_BETTER", label: "A better" },
  { value: "C_BETTER", label: "C better" },
  { value: "SAME", label: "Same" },
  { value: "NEITHER", label: "Neither is good enough" },
];

function seconds(value: number | undefined): string {
  return Number.isFinite(value) ? (value as number).toFixed(2) : "n/a";
}

function EvidenceChart({ detail }: { detail: Detail }) {
  const width = 960;
  const height = 270;
  const left = 42;
  const top = 18;
  const bottom = 58;
  const notes = [...detail.production_clean_melody.notes, ...detail.hybrid_clean_melody.notes];
  const duration = Math.max(detail.pyin_frames.at(-1)?.time_seconds ?? 0, ...notes.map((note) => note.end_seconds), 0.1);
  const pitches = [...detail.pyin_frames.flatMap((frame) => frame.midi === null ? [] : [frame.midi]), ...notes.map((note) => note.pitch)];
  const minPitch = Math.floor(Math.min(...pitches, 48)) - 1;
  const maxPitch = Math.ceil(Math.max(...pitches, 60)) + 1;
  const x = (time: number) => left + time / duration * (width - left - 12);
  const y = (pitch: number) => top + (maxPitch - pitch) / (maxPitch - minPitch) * (height - top - bottom);
  const rawPath = detail.pyin_frames.map((frame, index) => frame.midi === null
    ? ""
    : `${index > 0 && detail.pyin_frames[index - 1].midi !== null ? "L" : "M"}${x(frame.time_seconds).toFixed(1)},${y(frame.midi).toFixed(1)}`,
  ).join(" ");

  return <div className="pipeline-chart-wrap"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Raw pYIN pitch with production and hybrid note timelines">
    {detail.changes.map((change, index) => <line key={index} x1={x(change.basic_pitch_time)} x2={x(change.basic_pitch_time)} y1={top} y2={height - bottom} className="pipeline-onset"><title>{change.reason}</title></line>)}
    <path d={rawPath} className="pipeline-raw-pitch" />
    {detail.production_clean_melody.notes.map((note, index) => <line key={`a-${index}`} x1={x(note.start_seconds)} x2={x(note.end_seconds)} y1={y(note.pitch) - 3} y2={y(note.pitch) - 3} className="pipeline-a-note" />)}
    {detail.hybrid_clean_melody.notes.map((note, index) => <line key={`c-${index}`} x1={x(note.start_seconds)} x2={x(note.end_seconds)} y1={y(note.pitch) + 3} y2={y(note.pitch) + 3} className="pipeline-b-note" />)}
    <text x={left} y={height - 12}>pYIN pitch only</text><text x={width - 12} y={height - 12} textAnchor="end">{duration.toFixed(2)}s</text>
  </svg><div className="pipeline-chart-legend"><span className="raw">Raw pYIN</span><span className="onset">Basic Pitch attack used</span><span className="a">A production</span><span className="b">C hybrid</span></div></div>;
}

export default function HybridEvaluationPage() {
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [error, setError] = useState("");
  const [playback, setPlayback] = useState<Playback>(null);
  const originalRef = useRef<HTMLAudioElement | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const sourcesRef = useRef<OscillatorNode[]>([]);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  function stopPlayback() {
    originalRef.current?.pause();
    originalRef.current = null;
    sourcesRef.current.forEach((source) => { try { source.stop(); } catch { /* Already ended. */ } });
    sourcesRef.current = [];
    if (timerRef.current) clearTimeout(timerRef.current);
    if (contextRef.current) void contextRef.current.close();
    contextRef.current = null;
    setPlayback(null);
  }

  async function loadDetail(recordingId: string) {
    stopPlayback();
    const response = await fetch(`${API_URL}/evaluation/hybrid/${recordingId}`);
    if (!response.ok) throw new Error("Hybrid comparison could not be loaded");
    setDetail(await response.json() as Detail);
  }

  async function loadDataset(preferredRecordingId?: string) {
    const response = await fetch(`${API_URL}/evaluation/hybrid`);
    if (!response.ok) throw new Error("Hybrid dataset could not be loaded");
    const loaded = await response.json() as Dataset;
    loaded.recordings.sort((left, right) =>
      Number(Boolean(left.listening_choice)) - Number(Boolean(right.listening_choice))
      || Number(right.changed) - Number(left.changed)
      || Number(right.category === "fast") - Number(left.category === "fast")
      || right.recorded_at.localeCompare(left.recorded_at),
    );
    setDataset(loaded);
    const recordingId = preferredRecordingId ?? detail?.summary.recording_id ?? loaded.recordings[0]?.recording_id;
    if (recordingId) await loadDetail(recordingId);
  }

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_URL}/evaluation/hybrid`)
      .then(async (response) => {
        if (!response.ok) throw new Error("Hybrid dataset could not be loaded");
        const loaded = await response.json() as Dataset;
        loaded.recordings.sort((left, right) =>
          Number(Boolean(left.listening_choice)) - Number(Boolean(right.listening_choice))
          || Number(right.changed) - Number(left.changed)
          || Number(right.category === "fast") - Number(left.category === "fast")
          || right.recorded_at.localeCompare(left.recorded_at),
        );
        const first = loaded.recordings[0];
        const detailResponse = first
          ? await fetch(`${API_URL}/evaluation/hybrid/${first.recording_id}`)
          : null;
        if (detailResponse && !detailResponse.ok) throw new Error("Hybrid comparison could not be loaded");
        const loadedDetail = detailResponse ? await detailResponse.json() as Detail : null;
        if (!cancelled) {
          setDataset(loaded);
          setDetail(loadedDetail);
        }
      })
      .catch((loadError: unknown) => {
        if (!cancelled) setError(loadError instanceof Error ? loadError.message : "Hybrid evaluation could not be loaded");
      });
    return () => {
      cancelled = true;
      stopPlayback();
    };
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
    const response = await fetch(`${API_URL}/evaluation/hybrid/judgments`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ recording_id: detail.summary.recording_id, evaluation_id: detail.summary.evaluation_id, choice }),
    });
    if (!response.ok) { setError("Listening judgment could not be saved"); return; }
    await loadDataset(detail.summary.recording_id);
  }

  async function nextRecording() {
    if (!dataset || !detail) return;
    const index = dataset.recordings.findIndex((item) => item.recording_id === detail.summary.recording_id);
    const next = dataset.recordings[index + 1] ?? dataset.recordings[0];
    if (next) await loadDetail(next.recording_id);
  }

  if (!dataset || !detail) return <main><p>{error || "Loading hybrid evidence..."}</p></main>;
  const summary = detail.summary;
  const voteCount = Object.values(dataset.listening_counts).reduce((total, count) => total + count, 0);
  return <main className="pipeline-main"><section className="studio-card pipeline-card">
    <header><p className="eyebrow">C / HYBRID SECONDARY SIGNAL</p><h1>Pitch stays pYIN.<br />Timing gets a witness.</h1><p className="intro">Basic Pitch contributes attack and activity evidence only. Every emitted pitch remains independently supported by pYIN, and production is unchanged.</p></header>
    <div className="pipeline-overview"><div><strong>{dataset.changed_fast_count}</strong><span>fast candidates changed</span></div><div><strong>{dataset.changed_control_count}</strong><span>control changes</span></div><div><strong>{dataset.missing_pyin_pitch_out_of_scope}</strong><span>missing-pitch cases locked</span></div><div><strong>{voteCount}</strong><span>A/C listening votes</span></div></div>
    {error && <p className="error" role="alert">{error}</p>}
    <section className="pipeline-browser"><label htmlFor="hybrid-recording">Persisted recording</label><select id="hybrid-recording" value={summary.recording_id} onChange={(event) => void loadDetail(event.target.value)}>{dataset.recordings.map((item) => <option key={item.recording_id} value={item.recording_id}>{item.listening_choice ? "✓" : "○"} {item.changed ? "CΔ" : "C="} · {item.reference_name} · {item.category}</option>)}</select></section>
    <section className="pipeline-listening"><div className="section-heading"><div><p className="step">SEPARATE LISTENING GATE</p><h2>{summary.reference_name}</h2></div><span className="pipeline-category">{summary.category}</span></div><p className="section-copy">Judge which synthesized line sounds most like the original humming. Symbolic scores are shown below only after this listening decision.</p><div className="pipeline-players"><button className="secondary" onClick={playback === "original" ? stopPlayback : () => void playOriginal()}>{playback === "original" ? "Stop" : "Original"}</button><button className="secondary" onClick={playback === "production" ? stopPlayback : () => void playNotes(detail.production_clean_melody.notes, "production")}>{playback === "production" ? "Stop" : "A · Production pYIN + Cleaner v2"}</button><button className="secondary featured" onClick={playback === "hybrid" ? stopPlayback : () => void playNotes(detail.hybrid_clean_melody.notes, "hybrid")}>{playback === "hybrid" ? "Stop" : "C · Hybrid Secondary Signal"}</button></div><div className="pipeline-votes">{CHOICES.map((choice) => <button key={choice.value} className={summary.listening_choice === choice.value ? "selected" : ""} onClick={() => void saveChoice(choice.value)}>{choice.label}</button>)}</div><button className="text-link pipeline-next" onClick={() => void nextRecording()}>Next recording</button></section>
    <section className="pipeline-diagnostics"><div className="section-heading"><div><p className="step">CHANGE EVIDENCE</p><h2>{summary.changed ? `${summary.change_count} evidence-backed changes` : "Production preserved"}</h2></div><strong>{summary.missing_pyin_pitch_out_of_scope ? "OUT OF SCOPE: PITCH ABSENT" : summary.production_limiting_stage?.replaceAll("_", " ") ?? "NO CLASSIFIED FAILURE"}</strong></div><EvidenceChart detail={detail} /><div className="pipeline-columns"><article><h3>A · Production</h3><p><strong>{summary.production_metrics.melody_match.toFixed(1)}%</strong> symbolic match</p><dl><div><dt>Notes</dt><dd>{summary.production_note_count}</dd></div><div><dt>Missing / extra</dt><dd>{summary.production_metrics.missing_notes} / {summary.production_metrics.extra_notes}</dd></div></dl><p className="pipeline-note-line">{detail.production_clean_melody.notes.map((note) => `${note.name} ${note.start_seconds.toFixed(2)}–${note.end_seconds.toFixed(2)}`).join(" · ") || "No notes"}</p></article><article><h3>C · Hybrid</h3><p><strong>{summary.hybrid_metrics.melody_match.toFixed(1)}%</strong> symbolic match</p><dl><div><dt>Notes</dt><dd>{summary.hybrid_note_count}</dd></div><div><dt>Missing / extra</dt><dd>{summary.hybrid_metrics.missing_notes} / {summary.hybrid_metrics.extra_notes}</dd></div><div><dt>Pitch identity changed</dt><dd>{summary.note_identity_changed ? "Yes" : "No"}</dd></div></dl><p className="pipeline-note-line">{detail.hybrid_clean_melody.notes.map((note) => `${note.name} ${note.start_seconds.toFixed(2)}–${note.end_seconds.toFixed(2)}`).join(" · ") || "No notes"}</p></article></div>{detail.changes.length > 0 && <div className="pipeline-failure-list">{detail.changes.map((change, index) => <article key={`${change.kind}-${index}`}><strong>{change.kind.replaceAll("_", " ")}</strong><span>{change.reason}</span><small>Pitch {change.pitch} · Basic attack {seconds(change.basic_pitch_time)}s · pYIN frames {change.pyin_supporting_frames} · {seconds(change.before_start)}–{seconds(change.before_end)} → {seconds(change.after_start)}–{seconds(change.after_end)}</small></article>)}</div>}</section>
  </section><footer>EXPERIMENTAL CANDIDATE · BASIC PITCH NEVER SUPPLIES PITCH · PRODUCTION UNCHANGED</footer></main>;
}
