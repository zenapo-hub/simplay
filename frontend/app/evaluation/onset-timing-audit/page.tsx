"use client";

import { useEffect, useRef, useState } from "react";

const COMPARISONS = ["REFERENCE BETTER", "MODEL PEAK BETTER", "BOTH ACCEPTABLE", "NEITHER / UNCLEAR"] as const;
const REARTICULATIONS = ["YES", "NO", "UNCLEAR"] as const;
type Comparison = (typeof COMPARISONS)[number];
type Rearticulation = (typeof REARTICULATIONS)[number];
type Decision = { comparison: Comparison; audible_rearticulation: Rearticulation };
type AuditCase = {
  id: string; recording_id: string; onset_type: string; audit_group: string;
  reference_onset_time_seconds: number | null; nearest_peak_time_seconds: number | null;
  offset_ms: number | null; baseline_onset_probability: number; nearby_pitch_sequence: number[];
  audio_url: string; plot_url: string; decision: Decision | null;
};
type ReviewSummary = { reviewed: number };
type Summary = { total_cases: number; overall: ReviewSummary };

function api(path: string) { return `/api/evaluation/onset-timing-audit${path}`; }
function timestamp(value: number | null) { return value === null ? "--" : `${value.toFixed(3)} s`; }
function label(value: string) { return value.replaceAll("_", " "); }

export default function OnsetTimingAuditPage() {
  const audio = useRef<HTMLAudioElement>(null);
  const [cases, setCases] = useState<AuditCase[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [rearticulation, setRearticulation] = useState<Rearticulation | null>(null);
  const [comparison, setComparison] = useState<Comparison>("NEITHER / UNCLEAR");
  const [state, setState] = useState<"loading" | "ready" | "saving" | "error">("loading");
  const selectedIndex = cases.findIndex((item) => item.id === selectedId);
  const selected = selectedIndex >= 0 ? cases[selectedIndex] : null;
  const reviewed = summary?.overall.reviewed ?? 0;

  useEffect(() => {
    fetch(api("/cases")).then(async (response) => {
      if (!response.ok) throw new Error("Could not load onset timing audit");
      return response.json() as Promise<{ cases: AuditCase[]; summary: Summary }>;
    }).then((result) => {
      const first = result.cases[0];
      setCases(result.cases); setSummary(result.summary); setSelectedId(first?.id ?? "");
      setRearticulation(first?.decision?.audible_rearticulation ?? null);
      setComparison(first?.decision?.comparison ?? "NEITHER / UNCLEAR"); setState("ready");
    }).catch(() => setState("error"));
  }, []);

  function selectCase(next: AuditCase) {
    setSelectedId(next.id);
    setRearticulation(next.decision?.audible_rearticulation ?? null);
    setComparison(next.decision?.comparison ?? "NEITHER / UNCLEAR");
    audio.current?.pause();
  }

  function move(direction: -1 | 1, skipReviewed = false) {
    if (!cases.length || selectedIndex < 0) return;
    for (let step = 1; step <= cases.length; step += 1) {
      const next = cases[(selectedIndex + direction * step + cases.length) % cases.length];
      if (!skipReviewed || !next.decision) { selectCase(next); return; }
    }
  }

  function play(position?: number) {
    if (!audio.current) return;
    audio.current.pause();
    audio.current.currentTime = Math.max(0, position ?? 0);
    void audio.current.play();
  }

  function chooseRearticulation(choice: Rearticulation) {
    setRearticulation(choice);
    if (choice === "NO") setComparison("NEITHER / UNCLEAR");
  }

  async function save() {
    if (!selected || !rearticulation) return;
    setState("saving");
    try {
      const response = await fetch(api(`/cases/${selected.id}/decision`), {
        method: "PUT", headers: { "content-type": "application/json" },
        body: JSON.stringify({ comparison: rearticulation === "NO" ? "NEITHER / UNCLEAR" : comparison, audible_rearticulation: rearticulation }),
      });
      if (!response.ok) throw new Error("Could not save review");
      const result = await response.json() as { case: AuditCase; summary: Summary };
      const updated = cases.map((item) => item.id === result.case.id ? result.case : item);
      setCases(updated); setSummary(result.summary); setState("ready");
      const next = [...updated.slice(selectedIndex + 1), ...updated.slice(0, selectedIndex + 1)].find((item) => !item.decision);
      if (next) selectCase(next);
    } catch { setState("error"); }
  }

  const referencePosition = 0.5;
  const modelPosition = selected?.offset_ms === null || selected?.offset_ms === undefined ? null : 0.5 + selected.offset_ms / 1000;
  const canCompare = rearticulation === "YES" && selected?.reference_onset_time_seconds !== null && selected?.nearest_peak_time_seconds !== null && modelPosition !== null;

  return <main className="timing-audit-main"><section className="timing-audit-card">
    <header className="timing-header"><div><p className="eyebrow">ONSET TIMING AUDIT</p><h1>Listen. Decide.<br />Keep it human.</h1><p>Use your ears, not the technical plot. Each clip is the original humming around one possible note boundary.</p></div><aside><strong>Case {selectedIndex + 1 || 0} of {cases.length || 80}</strong><span>{reviewed} reviewed</span><small>{Math.max((cases.length || 80) - reviewed, 0)} remaining</small></aside></header>
    {state === "error" ? <p className="error" role="alert">The audit could not be loaded or saved. Your last unsaved choice was not recorded.</p> : null}
    {state === "loading" ? <p className="timing-loading" role="status">Loading short humming clips…</p> : null}
    {selected && <section className="guided-review" aria-live="polite">
      <section className="guided-step"><p className="step">STEP 1 — LISTEN</p><h2>Listen to this short humming clip</h2><button type="button" className="play-full" onClick={() => play()}>▶ Play full excerpt</button><p>Listen for the moment when a new note starts or the same note is started again.</p><audio ref={audio} preload="metadata" src={api(selected.audio_url.replace("/evaluation/onset-timing-audit", ""))}>Audio playback is not supported in this browser.</audio></section>
      <section className="guided-step"><p className="step">STEP 2 — DID A NEW NOTE START?</p><h2>Did you hear a clear new note start?</h2><div className="choice-row" role="group" aria-label="Audible re-articulation"><button type="button" className={rearticulation === "YES" ? "chosen" : ""} onClick={() => chooseRearticulation("YES")}>Yes</button><button type="button" className={rearticulation === "NO" ? "chosen" : ""} onClick={() => chooseRearticulation("NO")}>No</button><button type="button" className={rearticulation === "UNCLEAR" ? "chosen" : ""} onClick={() => chooseRearticulation("UNCLEAR")}>Not sure</button></div><dl className="helper-copy"><div><dt>YES</dt><dd>You hear a new attack or restart, even if the pitch stays the same.</dd></div><div><dt>NO</dt><dd>It sounds like one continuous held note.</dd></div><div><dt>NOT SURE</dt><dd>You cannot confidently hear a new note boundary.</dd></div></dl></section>
      {rearticulation === "YES" && <section className="guided-step timing-choice"><p className="step">STEP 3 — WHICH TIMING SOUNDS BETTER?</p>{canCompare ? <><h2>Which timing better matches when you hear the note start?</h2><div className="timing-options"><article><b>A</b><span>Reference timing</span><strong>{timestamp(selected.reference_onset_time_seconds)}</strong><button type="button" onClick={() => play(referencePosition - 0.25)}>▶ Play around A</button></article><article><b>B</b><span>Model timing</span><strong>{timestamp(selected.nearest_peak_time_seconds)}</strong><button type="button" onClick={() => play(modelPosition - 0.25)}>▶ Play around B</button></article></div><p className="difference">Difference: {Math.abs(selected.offset_ms ?? 0)} ms</p><div className="simple-timeline" aria-label="Excerpt timing markers"><span className="track" /><i className="marker a" style={{ left: `${Math.max(4, Math.min(96, referencePosition / 1.2 * 100))}%` }}>A</i><i className="marker b" style={{ left: `${Math.max(4, Math.min(96, modelPosition / 1.2 * 100))}%` }}>B</i></div><p className="timeline-legend">A = Reference · B = Model</p><div className="choice-row comparison-row" role="group" aria-label="Timing preference"><button type="button" className={comparison === "REFERENCE BETTER" ? "chosen" : ""} onClick={() => setComparison("REFERENCE BETTER")}>A sounds better</button><button type="button" className={comparison === "MODEL PEAK BETTER" ? "chosen" : ""} onClick={() => setComparison("MODEL PEAK BETTER")}>B sounds better</button><button type="button" className={comparison === "BOTH ACCEPTABLE" ? "chosen" : ""} onClick={() => setComparison("BOTH ACCEPTABLE")}>Both are acceptable</button><button type="button" className={comparison === "NEITHER / UNCLEAR" ? "chosen" : ""} onClick={() => setComparison("NEITHER / UNCLEAR")}>I can&apos;t tell</button></div></> : <><h2>No A/B comparison is available for this case.</h2><p>This is a model-only false positive. You can save your listening decision without choosing a timing.</p></>}</section>}
      {rearticulation === "NO" && <p className="review-note">No timing choice is needed because you heard one continuous note.</p>}
      {rearticulation === "UNCLEAR" && <p className="review-note">You can save this review now. A timing choice is optional when the boundary is unclear.</p>}
      <section className="review-actions"><button type="button" className="save-review" onClick={() => void save()} disabled={!rearticulation || state === "saving"}>{state === "saving" ? "Saving…" : "Save review"}</button><button type="button" onClick={() => move(-1)}>Previous</button><button type="button" onClick={() => move(1, true)}>Skip</button><button type="button" onClick={() => move(1)}>Next</button></section>
      <details className="technical-details"><summary>Show technical details</summary><dl><div><dt>Recording ID</dt><dd>{selected.recording_id}</dd></div><div><dt>Onset probability</dt><dd>{selected.baseline_onset_probability.toFixed(3)}</dd></div><div><dt>Nearby pitch sequence</dt><dd>{selected.nearby_pitch_sequence.length ? selected.nearby_pitch_sequence.join(" · ") : "--"}</dd></div><div><dt>Audit case</dt><dd>{label(selected.audit_group)}</dd></div></dl><img src={api(selected.plot_url.replace("/evaluation/onset-timing-audit", ""))} alt={`Technical timing plot for ${selected.recording_id}`} /></details>
    </section>}
    <style jsx>{`
      .timing-audit-main{width:min(960px,calc(100% - 32px));padding-top:56px}.timing-audit-card{padding:clamp(24px,6vw,64px);border:1px solid var(--ink);background:var(--panel);box-shadow:10px 10px 0 var(--ink)}.timing-header{display:grid;grid-template-columns:1fr auto;gap:30px}.timing-header h1{font-size:clamp(3rem,8vw,6.5rem)}.timing-header p{max-width:550px;margin:28px 0 0;font-size:1.05rem;line-height:1.5}.timing-header aside{align-self:start;min-width:170px;padding:17px;border:1px solid var(--ink);border-top:5px solid var(--signal);background:#fff}.timing-header aside>*{display:block;font:600 .62rem/1.6 ui-monospace,SFMono-Regular,monospace;letter-spacing:.08em;text-transform:uppercase}.timing-header aside span{margin-top:7px;color:var(--green);font-size:1.1rem}.timing-header aside small{margin-top:10px;color:#6f695e}.timing-loading{margin:38px 0}.guided-review{margin-top:42px;border-top:1px solid var(--ink)}.guided-step{padding:28px 0;border-bottom:1px solid var(--rule)}.guided-step h2{margin:5px 0 18px;font-size:clamp(1.5rem,3vw,2.2rem);font-weight:400}.guided-step>p:not(.step){max-width:560px;line-height:1.5}.play-full,.save-review{padding:15px 22px;border:1px solid var(--ink);background:var(--ink);color:#fff;box-shadow:4px 4px 0 var(--signal);cursor:pointer}.choice-row{display:flex;flex-wrap:wrap;gap:9px}.choice-row button,.review-actions button,.timing-options button{padding:10px 14px;border:1px solid var(--ink);background:#fff;cursor:pointer}.choice-row button.chosen{background:var(--green);color:#fff;box-shadow:3px 3px 0 var(--ink)}.helper-copy{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;margin:22px 0 0;border:1px solid var(--rule);background:var(--rule)}.helper-copy div{padding:12px;background:#fff}.helper-copy dt{font:.62rem ui-monospace,SFMono-Regular,monospace;letter-spacing:.1em;color:var(--signal)}.helper-copy dd{margin:7px 0 0;line-height:1.35;font-size:.84rem}.timing-options{display:grid;grid-template-columns:1fr 1fr;gap:12px}.timing-options article{display:grid;gap:8px;padding:15px;border:1px solid var(--ink);background:#fff}.timing-options b{font:1.4rem Georgia,serif;color:var(--signal)}.timing-options span{font:.65rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.timing-options strong{font-size:1.1rem}.difference{margin:18px 0 10px;font:.7rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.simple-timeline{position:relative;height:42px;margin:0 12px}.track{position:absolute;top:20px;right:0;left:0;border-top:2px solid var(--ink)}.marker{position:absolute;top:4px;transform:translateX(-50%);padding:2px 6px;background:var(--signal);color:#fff;font:700 .7rem ui-monospace,SFMono-Regular,monospace;font-style:normal}.marker.b{top:24px;background:var(--green)}.timeline-legend{margin:4px 0 20px;font:.65rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.comparison-row button{font-size:.82rem}.review-note{margin:24px 0;padding:14px;border-left:4px solid var(--signal);background:#fff}.review-actions{display:flex;flex-wrap:wrap;gap:10px;padding:28px 0 18px}.review-actions button{background:#fff}.review-actions .save-review{background:var(--ink)}.review-actions button:disabled{opacity:.5;cursor:not-allowed}.technical-details{margin-top:16px;padding-top:16px;border-top:1px solid var(--rule)}.technical-details summary{cursor:pointer;font:.7rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.technical-details dl{display:grid;grid-template-columns:repeat(2,1fr);gap:1px;margin:16px 0;border:1px solid var(--rule);background:var(--rule)}.technical-details dl div{padding:10px;background:#fff}.technical-details dt{font:.56rem ui-monospace,SFMono-Regular,monospace;text-transform:uppercase}.technical-details dd{margin:4px 0 0;font-size:.82rem}.technical-details img{display:block;width:100%;border:1px solid var(--ink)}@media(max-width:650px){.timing-header{grid-template-columns:1fr}.timing-header aside{width:100%}.helper-copy,.timing-options,.technical-details dl{grid-template-columns:1fr}.timing-audit-main{width:min(100% - 20px,960px)}.timing-audit-card{padding:20px}.choice-row button{flex:1 1 140px}}
    `}</style>
  </section></main>;
}
