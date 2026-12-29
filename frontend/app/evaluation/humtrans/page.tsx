"use client";

import { useEffect, useRef, useState } from "react";
import {
  fetchHumtransAudit,
  fetchHumtransAuditCase,
  fetchHumtransAuditCorrelation,
  humtransAudioUrl,
  saveHumtransAuditJudgments,
  type AlignmentJudgment,
  type AuditCase,
  type AuditCaseDetail,
  type BenchmarkNote,
  type MelodyJudgment,
  type PipelineEvidence,
} from "./api";

const PIPELINES = ["pyin", "crepe", "basic_pitch"] as const;
const LABEL: Record<string, string> = { pyin: "pYIN", crepe: "CREPE", basic_pitch: "Basic Pitch", reference: "Reference" };
const COLOR: Record<string, string> = { reference: "#eee5d4", pyin: "#65c89e", crepe: "#f1b84b", basic_pitch: "#ef6a50" };
const ALIGNMENTS: AlignmentJudgment[] = ["ALIGNMENT GOOD", "ALIGNMENT TOO EARLY", "ALIGNMENT TOO LATE", "ALIGNMENT CLEARLY WRONG", "UNSURE"];
const MELODIES: MelodyJudgment[] = ["GOOD", "RECOGNIZABLE BUT WRONG", "BAD"];

function start(note: BenchmarkNote) { return note.start ?? note.onset_seconds ?? note.start_seconds ?? 0; }
function end(note: BenchmarkNote) { return note.end ?? note.offset_seconds ?? note.end_seconds ?? start(note); }
function evidence(detail: AuditCaseDetail): Record<string, PipelineEvidence> {
  const source = detail.pipelines ?? detail.estimates;
  if (source) return Object.fromEntries(Object.entries(source).map(([name, item]) => [name, { ...item, estimated_notes: item.estimated_notes ?? item.notes }]));
  return Object.fromEntries((detail.results ?? []).map((item) => [item.pipeline ?? "", item]));
}
function percent(value: unknown) { return typeof value === "number" && Number.isFinite(value) ? `${(value <= 1 ? value * 100 : value).toFixed(1)}%` : "—"; }
function f1(item?: PipelineEvidence, variant?: "raw" | "aligned") {
  if (!variant) return item?.metrics?.notes?.onset_pitch?.f1 ?? item?.metrics?.notes?.exact?.f1;
  return item?.alignment?.metrics?.[variant]?.onset_pitch?.f1
    ?? (variant === "raw" ? item?.alignment?.raw_onset_pitch_f1 : item?.alignment?.aligned_onset_pitch_f1);
}

function PlaybackButton({ label, notes }: { label: string; notes: BenchmarkNote[] }) {
  const context = useRef<AudioContext | null>(null);
  const [playing, setPlaying] = useState(false);
  useEffect(() => () => { void context.current?.close(); }, []);
  const play = () => {
    void context.current?.close();
    const audio = new AudioContext(); context.current = audio;
    const origin = audio.currentTime + 0.04;
    notes.slice(0, 250).forEach((note) => {
      const oscillator = audio.createOscillator(); const gain = audio.createGain();
      oscillator.type = "sine"; oscillator.frequency.value = 440 * 2 ** ((note.pitch - 69) / 12);
      gain.gain.setValueAtTime(0.0001, origin + start(note)); gain.gain.exponentialRampToValueAtTime(0.09, origin + start(note) + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, origin + Math.max(start(note) + 0.03, end(note)));
      oscillator.connect(gain).connect(audio.destination); oscillator.start(origin + start(note)); oscillator.stop(origin + Math.max(start(note) + 0.04, end(note)) + 0.015);
    });
    const length = Math.max(0.1, ...notes.map(end)); setPlaying(true);
    window.setTimeout(() => setPlaying(false), Math.min((length + .2) * 1000, 30000));
  };
  return <button type="button" className="audit-play" onClick={play} disabled={!notes.length} aria-label={`Play synthesised ${label}`}>{playing ? "Playing…" : `▶ ${label}`}</button>;
}

function Timeline({ detail, aligned }: { detail: AuditCaseDetail; aligned: boolean }) {
  const byPipeline = evidence(detail); const reference = detail.reference_notes ?? detail.reference?.notes ?? [];
  const shift = aligned ? detail.alignment?.reference_shift_seconds ?? 0 : 0;
  const rows: Array<[string, BenchmarkNote[]]> = [["reference", reference.map((note) => ({ ...note, start: start(note) + shift, end: end(note) + shift }))], ...PIPELINES.map((name) => [name, byPipeline[name]?.estimated_notes ?? []] as [string, BenchmarkNote[]])];
  const duration = Math.max(.1, detail.audio_duration_seconds ?? 0, ...rows.flatMap(([, notes]) => notes.map(end)));
  return <figure className="audit-timeline"><figcaption>{aligned ? "Aligned timeline overlay" : "Raw timeline overlay"}<span>{duration.toFixed(2)}s</span></figcaption><svg viewBox={`0 0 900 ${rows.length * 36 + 28}`} role="img" aria-label={`${aligned ? "Aligned" : "Raw"} reference and estimated note timeline`}>
    {rows.map(([name, notes], row) => <g key={name}><text x="0" y={row * 36 + 23}>{LABEL[name]}</text><line x1="110" x2="900" y1={row * 36 + 18} y2={row * 36 + 18} stroke="#4b4944" strokeWidth="1" />{notes.map((note, index) => <rect key={index} x={110 + Math.max(0, start(note)) / duration * 790} y={row * 36 + 10} width={Math.max(2, (end(note) - start(note)) / duration * 790)} height="16" fill={COLOR[name]}><title>{`MIDI ${note.pitch}, ${start(note).toFixed(2)}–${end(note).toFixed(2)} seconds`}</title></rect>)}</g>)}
  </svg></figure>;
}

function Metrics({ detail }: { detail: AuditCaseDetail }) {
  const byPipeline = evidence(detail); const free = detail.audit_metrics?.timing_free ?? detail.timing_free_metrics;
  return <section className="audit-metrics" aria-labelledby="audit-metrics-title"><div className="section-heading"><div><p className="step">METRICS</p><h3 id="audit-metrics-title">Timing-sensitive and timing-free evidence</h3></div></div><div className="audit-metric-grid">{["pyin", "crepe"].map((name) => <article key={name} style={{ borderTopColor: COLOR[name] }}><h4>{LABEL[name]}</h4><dl><div><dt>Raw onset + pitch</dt><dd>{percent(f1(byPipeline[name], "raw") ?? f1(byPipeline[name]))}</dd></div><div><dt>Aligned onset + pitch</dt><dd>{percent(f1(byPipeline[name], "aligned"))}</dd></div><div><dt>Timing-free</dt><dd>{percent((free?.[name] as { f1?: number } | undefined)?.f1 ?? byPipeline[name]?.metrics?.notes?.pitch?.f1)}</dd></div></dl></article>)}</div></section>;
}

function JudgmentForm({ detail, onSaved }: { detail: AuditCaseDetail; onSaved: (judgments: AuditCaseDetail["judgments"]) => void }) {
  const existing = detail.judgments;
  const [alignment, setAlignment] = useState<AlignmentJudgment>(existing?.alignment ?? "UNSURE");
  const [pyin, setPyin] = useState<MelodyJudgment>(existing?.melodies?.pyin ?? "GOOD");
  const [crepe, setCrepe] = useState<MelodyJudgment>(existing?.melodies?.crepe ?? "GOOD");
  const [notes, setNotes] = useState(existing?.notes ?? ""); const [state, setState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const save = async () => { setState("saving"); try { const saved = await saveHumtransAuditJudgments(detail.key, { alignment, melodies: { pyin, crepe }, notes: notes.trim() || undefined }); onSaved(saved.judgments ?? { alignment, melodies: { pyin, crepe }, notes }); setState("saved"); } catch { setState("error"); } };
  const choices = <T extends string,>(label: string, value: T, values: readonly T[], update: (next: T) => void) => <fieldset><legend>{label}</legend><div className="audit-choice-row">{values.map((item) => <label key={item}><input type="radio" name={`${detail.key}-${label}`} checked={value === item} onChange={() => update(item)} />{item}</label>)}</div></fieldset>;
  return <section className="audit-judgments" aria-labelledby="audit-judgments-title"><p className="step">HUMAN AUDIT</p><h3 id="audit-judgments-title">Record independent judgments</h3>{choices("Alignment", alignment, ALIGNMENTS, setAlignment)}{choices("pYIN melody", pyin, MELODIES, setPyin)}{choices("CREPE melody", crepe, MELODIES, setCrepe)}<label className="audit-notes" htmlFor="audit-notes">Notes <span>optional</span><textarea id="audit-notes" value={notes} onChange={(event) => setNotes(event.target.value)} /></label><div className="audit-save"><button type="button" onClick={save} disabled={state === "saving"}>{state === "saving" ? "Saving…" : "Save judgments"}</button><span role={state === "error" ? "alert" : "status"}>{state === "saved" ? "Saved" : state === "error" ? "Could not save. Try again." : ""}</span></div></section>;
}

export default function HumTransReviewPage() {
  const [cases, setCases] = useState<AuditCase[]>([]); const [selected, setSelected] = useState(""); const [detail, setDetail] = useState<AuditCaseDetail | null>(null); const [loading, setLoading] = useState(true); const [error, setError] = useState(""); const [correlation, setCorrelation] = useState<Record<string, unknown> | null>(null);
  useEffect(() => { let cancelled = false; Promise.all([fetchHumtransAudit(), fetchHumtransAuditCorrelation().catch(() => null)]).then(([manifest, correlations]) => { if (!cancelled) { setCases(manifest.cases); setSelected(manifest.cases[0]?.key ?? ""); setCorrelation(correlations); } }).catch((caught: unknown) => !cancelled && setError(caught instanceof Error ? caught.message : "Audit could not be loaded")).finally(() => !cancelled && setLoading(false)); return () => { cancelled = true; }; }, []);
  useEffect(() => { if (!selected) return; let cancelled = false; fetchHumtransAuditCase(selected).then((item) => !cancelled && setDetail(item)).catch((caught: unknown) => !cancelled && setError(caught instanceof Error ? caught.message : "Audit case could not be loaded")); return () => { cancelled = true; }; }, [selected]);
  const updateJudgments = (judgments: AuditCaseDetail["judgments"]) => { setDetail((current) => current ? { ...current, judgments } : current); setCases((current) => current.map((item) => item.key === selected ? { ...item, judgments } : item)); };
  const byPipeline = detail ? evidence(detail) : {};
  const reference = detail?.reference_notes ?? detail?.reference?.notes ?? [];
  const alignedReference = reference.map((note) => ({ ...note, start: start(note) + (detail?.alignment?.reference_shift_seconds ?? 0), end: end(note) + (detail?.alignment?.reference_shift_seconds ?? 0) }));
  return <main className="pipeline-main humtrans-main"><section className="studio-card pipeline-card"><header className="audit-header"><div><p className="eyebrow">HUMTRANS / POC 1.6.2</p><h1>Focused<br />human audit.</h1><p className="intro">Review the deterministic 20-case audit set: hear the source, compare timing bases, and judge alignment and melodies independently.</p></div><aside><strong>20 DETERMINISTIC CASES</strong><span>{cases.filter((item) => item.judgments).length} judged</span><small>Audit mode · no generic ranking</small></aside></header>{error && <p className="error" role="alert">{error}</p>}{correlation && <p className="audit-correlation">Correlation evidence loaded · {Object.keys(correlation).length} fields available</p>}
    {loading ? <p className="humtrans-loading" role="status">Loading 20-case audit manifest…</p> : <div className="audit-layout"><nav className="audit-case-list" aria-label="Deterministic audit cases">{cases.map((item, index) => <button key={item.key} type="button" className={selected === item.key ? "selected" : ""} aria-current={selected === item.key ? "true" : undefined} onClick={() => { setError(""); setSelected(item.key); }}><b>{String(index + 1).padStart(2, "0")}</b><span>{item.key}<small>{item.judgments ? "Judged" : "Needs review"}</small></span></button>)}</nav><section className="audit-detail" aria-live="polite">{!detail || detail.key !== selected ? <p className="humtrans-loading" role="status">Loading audit evidence…</p> : <><div className="audit-case-heading"><div><p className="step">AUDIT CASE</p><h2>{detail.key}</h2></div><span>{detail.split ?? "VALID"}</span></div><section className="audit-listening" aria-labelledby="listening-title"><h3 id="listening-title">Listen and compare</h3><p id="original-audio">Original audio</p><audio controls preload="metadata" aria-labelledby="original-audio" src={humtransAudioUrl(detail.key)}>Audio playback is not supported in this browser.</audio><div className="audit-playback"><PlaybackButton label="raw reference" notes={reference} /><PlaybackButton label="aligned reference" notes={alignedReference} /><PlaybackButton label="pYIN" notes={byPipeline.pyin?.estimated_notes ?? []} /><PlaybackButton label="CREPE" notes={byPipeline.crepe?.estimated_notes ?? []} />{byPipeline.basic_pitch && <PlaybackButton label="Basic Pitch" notes={byPipeline.basic_pitch.estimated_notes ?? []} />}</div></section><section className="audit-overlays" aria-labelledby="overlays-title"><div className="section-heading"><div><p className="step">TIMING OVERLAYS</p><h3 id="overlays-title">Before and after alignment</h3></div><span>Reference shift {typeof detail.alignment?.reference_shift_seconds === "number" ? `${detail.alignment.reference_shift_seconds >= 0 ? "+" : ""}${detail.alignment.reference_shift_seconds.toFixed(3)}s` : "—"}</span></div><Timeline detail={detail} aligned={false} /><Timeline detail={detail} aligned /></section><Metrics detail={detail} /><JudgmentForm key={detail.key} detail={detail} onSaved={updateJudgments} /></>}</section></div>}</section><footer>HUMTRANS AUDIT · DETERMINISTIC 20-CASE SET · HUMAN JUDGMENTS</footer>
    <style jsx global>{`
      .audit-header{display:grid;grid-template-columns:1fr auto;gap:32px}.audit-header aside{min-width:230px;padding:18px;border:1px solid var(--ink);border-top:5px solid var(--green);background:#fff}.audit-header aside>*{display:block;font:600 .62rem/1.6 ui-monospace,SFMono-Regular,monospace;letter-spacing:.08em;text-transform:uppercase}.audit-header aside span{margin-top:8px;color:var(--green);font-size:1rem}.audit-header aside small{margin-top:14px;color:#6f695e}.audit-correlation{margin:22px 0 0;padding:10px 12px;background:var(--panel);font:.6rem ui-monospace,SFMono-Regular,monospace}.audit-layout{display:grid;grid-template-columns:250px minmax(0,1fr);margin-top:34px;border:1px solid var(--rule)}.audit-case-list{max-height:760px;overflow:auto;background:#22211e}.audit-case-list button{display:flex;width:100%;min-height:57px;padding:10px;border:0;border-bottom:1px solid #55504a;background:transparent;color:#f0eadc;text-align:left;gap:12px;cursor:pointer}.audit-case-list button.selected{background:var(--green);color:#17241e}.audit-case-list b{font:600 .65rem ui-monospace,SFMono-Regular,monospace}.audit-case-list span{font-size:.82rem}.audit-case-list small{display:block;margin-top:4px;font:.52rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.audit-detail{padding:26px;min-width:0}.audit-case-heading,.section-heading{display:flex;justify-content:space-between;gap:18px;align-items:start}.audit-case-heading h2{margin:2px 0 0}.audit-case-heading>span,.audit-overlays .section-heading>span{padding:5px 8px;background:#22211e;color:#f0eadc;font:.56rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.audit-listening{margin-top:24px;padding:18px;background:var(--panel);border:1px solid var(--rule)}.audit-listening h3{margin:0 0 15px;font-size:1rem}.audit-listening p{margin:0 0 6px;font:.58rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.audit-listening audio{width:100%;min-height:44px}.audit-playback{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}.audit-play,.audit-save button{min-height:44px;padding:0 13px;border:1px solid var(--ink);background:#fff;color:var(--ink);font:600 .62rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase;cursor:pointer}.audit-play:hover,.audit-play:focus-visible{background:#eee5d4}.audit-play:disabled{opacity:.5;cursor:not-allowed}.audit-overlays,.audit-metrics,.audit-judgments{margin-top:28px;padding-top:24px;border-top:1px solid var(--ink)}.audit-timeline{margin:14px 0;border:1px solid var(--rule);overflow-x:auto;background:#fff}.audit-timeline figcaption{display:flex;justify-content:space-between;padding:9px 12px;border-bottom:1px solid var(--rule);font:.58rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.audit-timeline svg{display:block;width:100%;min-width:700px}.audit-timeline text{font:11px ui-monospace,SFMono-Regular,monospace;fill:#3f3c37}.audit-metrics h3,.audit-judgments h3{margin:4px 0 0;font-size:1.1rem;font-weight:400}.audit-metric-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:16px}.audit-metric-grid article{padding:16px;border:1px solid var(--rule);border-top:5px solid;background:#fff}.audit-metric-grid h4{margin:0;font-size:1rem;font-weight:400}.audit-metric-grid dl{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;margin:14px 0 0;background:var(--rule)}.audit-metric-grid dl div{padding:9px;background:var(--panel)}.audit-metric-grid dt{font:.5rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.audit-metric-grid dd{margin:5px 0 0}.audit-judgments fieldset{margin:18px 0 0;padding:0;border:0}.audit-judgments legend,.audit-notes{font:600 .59rem ui-monospace,SFMono-Regular,monospace;letter-spacing:.06em;text-transform:uppercase}.audit-choice-row{display:flex;flex-wrap:wrap;gap:7px;margin-top:8px}.audit-choice-row label{display:flex;align-items:center;min-height:44px;padding:5px 9px;border:1px solid var(--rule);background:#fff;font:.56rem ui-monospace,SFMono-Regular,monospace;cursor:pointer}.audit-choice-row input{width:16px;height:16px;margin-right:6px;accent-color:var(--green)}.audit-notes{display:block;margin-top:20px}.audit-notes span{color:#6f695e}.audit-notes textarea{display:block;width:100%;min-height:88px;margin-top:8px;padding:10px;border:1px solid var(--ink);font:inherit;resize:vertical}.audit-save{display:flex;align-items:center;gap:12px;margin-top:14px}.audit-save button{background:var(--green)}.audit-save button:disabled{opacity:.65}.audit-save span{font:.62rem ui-monospace,SFMono-Regular,monospace}.humtrans-loading{padding:30px;text-align:center}@media(max-width:900px){.audit-header{grid-template-columns:1fr}.audit-header aside{min-width:0}.audit-layout{grid-template-columns:1fr}.audit-case-list{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(200px,60vw);max-height:none;overflow-x:auto}.audit-case-list button{border-right:1px solid #55504a}.audit-metric-grid{grid-template-columns:1fr}}@media(max-width:650px){.audit-detail{padding:16px}.audit-case-heading,.section-heading{flex-direction:column}.audit-metric-grid dl{grid-template-columns:1fr}.audit-playback{display:grid;grid-template-columns:1fr}.audit-play{width:100%}}
    `}</style></main>;
}
