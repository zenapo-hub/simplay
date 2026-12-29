"use client";

import { useEffect, useRef, useState } from "react";

import { scheduleSmoothedPlayback, type PlaybackNote } from "../../audio/clean-melody-playback";

type Choice = "A_BETTER" | "E_BETTER" | "SAME" | "NEITHER";
type Metrics = {
  melody_match: number;
  extra_notes: number;
  missing_notes: number;
  substitutions: number;
};
type Settings = { version: string };
type Summary = {
  recording_id: string;
  evaluation_id: string;
  recorded_at: string;
  reference_name: string;
  category: string;
  locked_missing_pyin_pitch: boolean;
  changed: boolean;
  accepted_recovery_count: number;
  rejected_proposal_count: number;
  production_note_count: number;
  recovery_note_count: number;
  production_notes_preserved: boolean;
  monophonic: boolean;
  production_metrics: Metrics;
  recovery_metrics: Metrics;
  production_octave_errors: number;
  recovery_octave_errors: number;
  settings: Settings;
  listening_choice: Choice | null;
};
type Dataset = {
  recording_count: number;
  locked_failure_count: number;
  locked_cases_changed: number;
  changed_fast_count: number;
  changed_control_count: number;
  control_regressions: number;
  sustained_control_changes: number;
  new_octave_errors: number;
  extra_notes_delta: number;
  substitutions_delta: number;
  monophonic_failures: number;
  production_preservation_failures: number;
  listening_gate_open: boolean;
  listening_counts: Record<string, number>;
  recordings: Summary[];
};
type Note = PlaybackNote & { name: string };
type Proposal = {
  pitch: number;
  proposed_start_seconds: number;
  proposed_end_seconds: number;
  duration_seconds: number;
  crepe_supporting_frames: number;
  crepe_longest_stable_run_frames: number;
  median_periodicity: number;
  maximum_periodicity: number;
  pyin_stable_run_frames: number;
  rms_activity_coverage: number;
  onset_strength: number;
  octave_harmonic_risk: boolean;
  accepted: boolean;
  rejection_reasons: string[];
};
type Detail = {
  summary: Summary;
  audio_url: string;
  production_clean_melody: { notes: Note[] };
  recovery_clean_melody: { notes: Note[] };
  proposals: Proposal[];
};
type Playback = "original" | "production" | "recovery" | null;

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const CHOICES: Array<{ value: Choice; label: string }> = [
  { value: "A_BETTER", label: "A better" },
  { value: "E_BETTER", label: "E better" },
  { value: "SAME", label: "Same" },
  { value: "NEITHER", label: "Neither is good enough" },
];

function percent(value: number): string {
  return `${(value * 100).toFixed(0)}%`;
}

export default function CrepeRecoveryEvaluationPage() {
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
    const response = await fetch(`${API_URL}/evaluation/crepe-recovery/${recordingId}`);
    if (!response.ok) throw new Error("CREPE recovery comparison could not be loaded");
    setDetail(await response.json() as Detail);
  }

  function prioritize(loaded: Dataset) {
    loaded.recordings.sort((left, right) =>
      Number(Boolean(left.listening_choice)) - Number(Boolean(right.listening_choice))
      || Number(right.locked_missing_pyin_pitch && right.changed) - Number(left.locked_missing_pyin_pitch && left.changed)
      || Number(right.changed) - Number(left.changed)
      || Number(right.category === "fast") - Number(left.category === "fast")
      || right.recorded_at.localeCompare(left.recorded_at),
    );
  }

  async function loadDataset(preferredRecordingId?: string) {
    const response = await fetch(`${API_URL}/evaluation/crepe-recovery`);
    if (!response.ok) throw new Error("CREPE recovery dataset could not be loaded");
    const loaded = await response.json() as Dataset;
    prioritize(loaded);
    setDataset(loaded);
    const recordingId = preferredRecordingId ?? detail?.summary.recording_id ?? loaded.recordings[0]?.recording_id;
    if (recordingId) await loadDetail(recordingId);
  }

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_URL}/evaluation/crepe-recovery`)
      .then(async (response) => {
        if (!response.ok) throw new Error("CREPE recovery dataset could not be loaded");
        const loaded = await response.json() as Dataset;
        prioritize(loaded);
        const first = loaded.recordings[0];
        const detailResponse = first
          ? await fetch(`${API_URL}/evaluation/crepe-recovery/${first.recording_id}`)
          : null;
        if (detailResponse && !detailResponse.ok) throw new Error("CREPE recovery comparison could not be loaded");
        if (!cancelled) {
          setDataset(loaded);
          setDetail(detailResponse ? await detailResponse.json() as Detail : null);
        }
      })
      .catch((loadError: unknown) => {
        if (!cancelled) setError(loadError instanceof Error ? loadError.message : "Recovery evaluation could not be loaded");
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
    if (!detail || !dataset?.listening_gate_open) return;
    const response = await fetch(`${API_URL}/evaluation/crepe-recovery/judgments`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        recording_id: detail.summary.recording_id,
        evaluation_id: detail.summary.evaluation_id,
        candidate_version: detail.summary.settings.version,
        choice,
      }),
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

  if (!dataset || !detail) return <main><p>{error || "Loading CREPE recovery evidence..."}</p></main>;
  const summary = detail.summary;
  const accepted = detail.proposals.filter((proposal) => proposal.accepted);
  const voteCount = Object.values(dataset.listening_counts).reduce((total, count) => total + count, 0);

  return <main className="pipeline-main"><section className="studio-card pipeline-card">
    <header><p className="eyebrow">E / CREPE MISSING-PITCH RECOVERY</p><h1>pYIN stays authoritative.<br />CREPE fills only proven gaps.</h1><p className="intro">Candidate E preserves every production note and admits CREPE pitch only where pYIN has no stable evidence, independent activity exists, and strict monophonic safety checks pass.</p></header>
    <div className="pipeline-overview"><div><strong>{dataset.locked_cases_changed}/{dataset.locked_failure_count}</strong><span>locked cases changed</span></div><div><strong>{dataset.changed_control_count}</strong><span>control changes</span></div><div><strong>{dataset.new_octave_errors}</strong><span>new octave errors</span></div><div><strong>{voteCount}</strong><span>A/E listening votes</span></div></div>
    {error && <p className="error" role="alert">{error}</p>}
    {!dataset.listening_gate_open && <p className="error" role="alert">Automated safety gates failed. Candidate E listening is disabled.</p>}
    <section className="pipeline-browser"><label htmlFor="recovery-recording">Persisted recording</label><select id="recovery-recording" value={summary.recording_id} onChange={(event) => void loadDetail(event.target.value)}>{dataset.recordings.map((item) => <option key={item.recording_id} value={item.recording_id}>{item.listening_choice ? "✓" : "○"} {item.locked_missing_pyin_pitch ? "LOCKED" : item.category} · {item.changed ? `E+${item.accepted_recovery_count}` : "E="} · {item.reference_name}</option>)}</select></section>
    <section className="pipeline-listening"><div className="section-heading"><div><p className="step">LISTENING GATE</p><h2>{summary.reference_name}</h2></div><span className="pipeline-category">{summary.locked_missing_pyin_pitch ? "LOCKED MISSING-PITCH" : summary.category}</span></div><p className="section-copy">Judge against the original humming before using the symbolic diagnostics below.</p><div className="pipeline-players"><button className="secondary" onClick={playback === "original" ? stopPlayback : () => void playOriginal()}>{playback === "original" ? "Stop" : "Original"}</button><button className="secondary" onClick={playback === "production" ? stopPlayback : () => void playNotes(detail.production_clean_melody.notes, "production")}>{playback === "production" ? "Stop" : "A · Production"}</button><button className="secondary featured" onClick={playback === "recovery" ? stopPlayback : () => void playNotes(detail.recovery_clean_melody.notes, "recovery")}>{playback === "recovery" ? "Stop" : "E · Missing-Pitch Recovery"}</button></div>{dataset.listening_gate_open && <div className="pipeline-votes">{CHOICES.map((choice) => <button key={choice.value} className={summary.listening_choice === choice.value ? "selected" : ""} onClick={() => void saveChoice(choice.value)}>{choice.label}</button>)}</div>}<button className="text-link pipeline-next" onClick={() => void nextRecording()}>Next recording</button></section>
    <section className="pipeline-diagnostics"><div className="section-heading"><div><p className="step">REFERENCE-BLIND SAFETY EVIDENCE</p><h2>{accepted.length ? `${accepted.length} accepted recovery proposal${accepted.length === 1 ? "" : "s"}` : "Production preserved"}</h2></div><strong>{summary.production_notes_preserved && summary.monophonic ? "INVARIANTS PASS" : "INVARIANT FAILURE"}</strong></div><div className="pipeline-columns"><article><h3>A · Production</h3><p><strong>{summary.production_metrics.melody_match.toFixed(1)}%</strong> symbolic match</p><dl><div><dt>Notes</dt><dd>{summary.production_note_count}</dd></div><div><dt>Missing / extra / substitutions</dt><dd>{summary.production_metrics.missing_notes} / {summary.production_metrics.extra_notes} / {summary.production_metrics.substitutions}</dd></div></dl><p className="pipeline-note-line">{detail.production_clean_melody.notes.map((note) => `${note.name} ${note.start_seconds.toFixed(2)}–${note.end_seconds.toFixed(2)}`).join(" · ") || "No notes"}</p></article><article><h3>E · Recovery</h3><p><strong>{summary.recovery_metrics.melody_match.toFixed(1)}%</strong> symbolic match</p><dl><div><dt>Notes</dt><dd>{summary.recovery_note_count}</dd></div><div><dt>Missing / extra / substitutions</dt><dd>{summary.recovery_metrics.missing_notes} / {summary.recovery_metrics.extra_notes} / {summary.recovery_metrics.substitutions}</dd></div><div><dt>New octave errors</dt><dd>{Math.max(0, summary.recovery_octave_errors - summary.production_octave_errors)}</dd></div></dl><p className="pipeline-note-line">{detail.recovery_clean_melody.notes.map((note) => `${note.name} ${note.start_seconds.toFixed(2)}–${note.end_seconds.toFixed(2)}`).join(" · ") || "No notes"}</p></article></div>{detail.proposals.length > 0 && <div className="pipeline-failure-list">{detail.proposals.map((proposal, index) => <article key={`${proposal.pitch}-${proposal.proposed_start_seconds}-${index}`}><strong>{proposal.accepted ? "ACCEPTED" : "REJECTED"} · MIDI {proposal.pitch}</strong><span>{proposal.proposed_start_seconds.toFixed(2)}–{proposal.proposed_end_seconds.toFixed(2)}s · stable run {proposal.crepe_longest_stable_run_frames} frames · median periodicity {proposal.median_periodicity.toFixed(3)}</span><small>RMS activity {percent(proposal.rms_activity_coverage)} · onset {proposal.onset_strength.toFixed(3)} · pYIN stable run {proposal.pyin_stable_run_frames} · harmonic risk {proposal.octave_harmonic_risk ? "yes" : "no"}{proposal.rejection_reasons.length ? ` · ${proposal.rejection_reasons.join(", ")}` : ""}</small></article>)}</div>}</section>
    <footer>EXPERIMENTAL FALLBACK · PYIN NOTES IMMUTABLE · REFERENCE-BLIND INSERTIONS ONLY · PRODUCTION UNCHANGED</footer>
  </section></main>;
}
