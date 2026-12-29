"use client";

import { useEffect, useRef, useState } from "react";

type ReferenceMelody = {
  id: string;
  name: string;
  notes: number[];
  durations: number[];
  category: string;
  description: string | null;
  bpm: number;
};

type Aggregate = {
  recording_count: number;
  average_melody_match: number;
  median_melody_match: number;
};

type Classification = {
  recording_id: string;
  reference_name: string;
  category: string;
  score: number;
  classification: string;
  reason: string;
};

type FinalReport = {
  experiment_id: string;
  total_recordings: number;
  conservative_recordings: number;
  category_counts: Record<string, number>;
  full_aggregate: Aggregate;
  conservative_aggregate: Aggregate;
  conservative_per_category: Record<string, Aggregate>;
  classifications: Classification[];
  likely_human_mismatches: number;
  likely_algorithm_failures: number;
  ambiguous_low_scores: number;
  status: "PASS" | "FAIL";
  decision_reasons: string[];
};

type ValidationTask = {
  id: string;
  category: string;
  reference_id: string;
  reference_name: string;
  status: "pending" | "accepted";
};

type ValidationSession = {
  id: string;
  status: "active" | "complete";
  target_per_category: number;
  plan: ValidationTask[];
  current_index: number;
  rejected_attempts: number;
  final_report: FinalReport | null;
};

type Quality = {
  accepted: boolean;
  reasons: string[];
  duration_seconds: number;
  voiced_ratio: number;
};

type UploadResult = {
  accepted: boolean;
  quality: Quality;
  session: ValidationSession;
};

type Stage = "loading" | "ready" | "requesting" | "recording" | "analyzing" | "error";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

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

export default function ValidationPage() {
  const [references, setReferences] = useState<ReferenceMelody[]>([]);
  const [session, setSession] = useState<ValidationSession | null>(null);
  const [stage, setStage] = useState<Stage>("loading");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [playing, setPlaying] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const oscillatorsRef = useRef<OscillatorNode[]>([]);
  const audioContextRef = useRef<AudioContext | null>(null);
  const playbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    Promise.all([
      fetch(`${API_URL}/evaluation/references`).then((response) => {
        if (!response.ok) throw new Error("References could not be loaded");
        return response.json() as Promise<ReferenceMelody[]>;
      }),
      fetch(`${API_URL}/evaluation/validation/sessions`, { method: "POST" }).then((response) => {
        if (!response.ok) throw new Error("Validation session could not be started");
        return response.json() as Promise<ValidationSession>;
      }),
    ]).then(([loadedReferences, loadedSession]) => {
      setReferences(loadedReferences);
      setSession(loadedSession);
      setStage("ready");
    }).catch((loadError: unknown) => {
      setError(loadError instanceof Error ? loadError.message : "Validation could not be loaded");
      setStage("error");
    });
    return () => {
      oscillatorsRef.current.forEach((oscillator) => {
        try { oscillator.stop(); } catch { /* Already stopped. */ }
      });
      if (playbackTimerRef.current) clearTimeout(playbackTimerRef.current);
      if (audioContextRef.current) void audioContextRef.current.close();
    };
  }, []);

  const task = session?.plan[session.current_index] ?? null;
  const reference = references.find((item) => item.id === task?.reference_id) ?? null;
  const completed = session?.plan.filter((item) => item.status === "accepted").length ?? 0;
  const lowScoreClassifications = session?.final_report?.classifications.filter(
    (item) => item.classification !== "CLEAN",
  ) ?? [];

  function stopReference() {
    oscillatorsRef.current.forEach((oscillator) => {
      try { oscillator.stop(); } catch { /* Already stopped. */ }
    });
    oscillatorsRef.current = [];
    if (playbackTimerRef.current) clearTimeout(playbackTimerRef.current);
    if (audioContextRef.current) void audioContextRef.current.close();
    audioContextRef.current = null;
    setPlaying(false);
  }

  function playReference() {
    if (!reference) return;
    stopReference();
    const context = new AudioContext();
    audioContextRef.current = context;
    const now = context.currentTime + 0.08;
    const secondsPerBeat = 60 / reference.bpm;
    let elapsed = 0;
    oscillatorsRef.current = reference.notes.map((pitch, index) => {
      const start = now + elapsed;
      const duration = reference.durations[index] * secondsPerBeat;
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      oscillator.type = "sine";
      oscillator.frequency.value = 440 * 2 ** ((pitch - 69) / 12);
      gain.gain.setValueAtTime(0, start);
      gain.gain.linearRampToValueAtTime(0.18, start + 0.02);
      gain.gain.setValueAtTime(0.18, start + Math.max(0.02, duration - 0.05));
      gain.gain.linearRampToValueAtTime(0, start + duration);
      oscillator.connect(gain).connect(context.destination);
      oscillator.start(start);
      oscillator.stop(start + duration + 0.01);
      elapsed += duration;
      return oscillator;
    });
    setPlaying(true);
    playbackTimerRef.current = setTimeout(stopReference, (elapsed + 0.2) * 1000);
  }

  async function uploadRecording(blob: Blob) {
    if (!session) return;
    setStage("analyzing");
    const form = new FormData();
    form.append("audio", blob, `validation.${extensionForMimeType(blob.type)}`);
    try {
      const response = await fetch(
        `${API_URL}/evaluation/validation/sessions/${session.id}/recordings`,
        { method: "POST", body: form },
      );
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Recording could not be analyzed");
      const result = body as UploadResult;
      setSession(result.session);
      setNotice(result.accepted
        ? (result.session.status === "complete" ? "Validation complete." : "Take accepted. Loading the next reference.")
        : result.quality.reasons.join(" "));
      setStage("ready");
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "Recording could not be analyzed");
      setStage("error");
    }
  }

  async function startRecording() {
    setError("");
    setNotice("");
    stopReference();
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
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        void uploadRecording(blob);
      };
      recorder.start();
      setStage("recording");
    } catch (recordingError) {
      stream?.getTracks().forEach((track) => track.stop());
      setError(recordingError instanceof Error ? recordingError.message : "Microphone access failed");
      setStage("error");
    }
  }

  if (stage === "loading") return <main className="validation-main"><p className="validation-loading">Preparing guided validation...</p></main>;

  const report = session?.final_report;
  return <main className="validation-main"><section className="studio-card validation-card">
    <header><p className="eyebrow">MYPRODUCER / GUIDED VALIDATION</p><h1>Prove the<br />melody.</h1><p className="intro">A focused microphone run to close category gaps and make the final POC decision. Every accepted take is saved locally.</p></header>

    {session && !report && <>
      <div className="validation-progress" aria-label={`${completed} of ${session.plan.length} recordings accepted`}><span style={{ width: `${session.plan.length ? completed / session.plan.length * 100 : 100}%` }} /></div>
      <div className="validation-counter"><strong>{completed + 1}</strong><span>of {session.plan.length}</span><small>{task?.category}</small></div>
      {reference && <section className="validation-reference"><div><p className="step">CURRENT REFERENCE</p><h2>{reference.name}</h2><p>{reference.description}</p></div><div className="reference-notes">{reference.notes.map((pitch, index) => <span key={`${pitch}-${index}`}>{midiName(pitch)}<small>{reference.durations[index]} beat{reference.durations[index] === 1 ? "" : "s"}</small></span>)}</div><button className="secondary validation-play" onClick={playing ? stopReference : playReference}>{playing ? "Stop Reference" : "Play Reference"}</button></section>}
      <div className={`recorder validation-recorder ${stage === "recording" ? "is-recording" : ""}`}><span className="record-light" /><div><strong>{stage === "recording" ? "Hum now" : stage === "analyzing" ? "Checking this take" : "Ready for your take"}</strong><small>{stage === "recording" ? "Press Stop after the final note" : stage === "analyzing" ? "Quality guard, transcription, and evaluation" : "Listen to the reference, then record"}</small></div>{stage === "recording" ? <button className="primary stop" onClick={() => recorderRef.current?.stop()}>Stop</button> : <button className="primary" onClick={startRecording} disabled={stage === "requesting" || stage === "analyzing"}>{stage === "requesting" || stage === "analyzing" ? "Working..." : "Record Hum"}</button>}</div>
      {notice && <p className={notice.startsWith("Take accepted") ? "validation-notice accepted" : "validation-notice"}>{notice}</p>}
      <p className="validation-resume">Safe to leave and return. Progress resumes automatically. Rejected attempts: {session.rejected_attempts}.</p>
    </>}

    {report && <section className={`validation-report ${report.status.toLowerCase()}`}><p className="step">FINAL DECISION</p><div className="decision-heading"><h2>{report.status}</h2><strong>{report.conservative_aggregate.average_melody_match.toFixed(1)}%</strong></div><p className="decision-label">Conservative average melody match</p><div className="validation-summary"><div><strong>{report.total_recordings}</strong><span>Full dataset</span></div><div><strong>{report.conservative_recordings}</strong><span>Conservative set</span></div><div><strong>{report.conservative_aggregate.median_melody_match.toFixed(1)}%</strong><span>Median match</span></div><div><strong>{report.likely_algorithm_failures}</strong><span>Likely cleaner failures</span></div></div><div className="decision-reasons">{report.decision_reasons.map((reason) => <p key={reason}>{reason}</p>)}</div><h3>Category results</h3><div className="category-grid">{Object.entries(report.conservative_per_category).map(([category, aggregate]) => <div key={category}><strong>{category}</strong><span>{aggregate.average_melody_match.toFixed(1)}%</span><small>{aggregate.recording_count} usable takes / {report.category_counts[category]} total</small></div>)}</div>{lowScoreClassifications.length > 0 && <details className="validation-diagnostics"><summary>Low-score diagnostics ({lowScoreClassifications.length})</summary>{lowScoreClassifications.map((item) => <div key={item.recording_id}><strong>{item.reference_name} · {item.score.toFixed(1)}%</strong><span>{item.classification.replaceAll("_", " ")}</span><p>{item.reason}</p></div>)}</details>}<p className="validation-resume">Immutable batch experiment: {report.experiment_id}</p></section>}
    {error && <p className="error" role="alert">{error}</p>}
  </section><footer>GUIDED VALIDATION · LOCAL RECORDINGS ONLY</footer></main>;
}
