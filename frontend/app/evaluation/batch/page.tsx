"use client";

import { useEffect, useState } from "react";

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
};

type DatasetRecording = {
  recording_id: string;
  analysis_id: string;
  evaluation_id: string;
  recorded_at: string;
  reference_id: string;
  reference_name: string;
  category: string;
  latest_metrics: EvaluationMetrics;
  octave_diagnostics: { expected_note: string; detected_note: string; error_semitones: number }[];
};

type Dataset = {
  recording_count: number;
  reference_count: number;
  categories: string[];
  current_defaults: MelodySettings;
  recordings: DatasetRecording[];
};

type Aggregate = {
  recording_count: number;
  average_melody_match: number;
  median_melody_match: number;
  melody_match_standard_deviation: number;
  average_normalized_pitch: number;
  average_interval: number;
  average_sequence: number;
  average_segmentation: number;
  average_duration: number;
  total_extra_notes: number;
  total_missing_notes: number;
  total_substitutions: number;
};

type RegressionEntry = {
  recording_id: string;
  reference_name: string;
  category: string;
  baseline_score: number;
  candidate_score: number;
  difference: number;
};

type ConfigurationResult = {
  id: string;
  name: string;
  settings: MelodySettings;
  aggregate: Aggregate;
  per_category: Record<string, Aggregate>;
  per_recording: {
    recording_id: string;
    reference_name: string;
    category: string;
    metrics: EvaluationMetrics;
    detected_notes: { name: string }[];
    segmentation_issues: { message: string }[];
    octave_diagnostics: { expected_note: string; detected_note: string; error_semitones: number }[];
  }[];
  comparison_to_defaults: {
    improved: number;
    unchanged: number;
    regressed: number;
    largest_improvements: RegressionEntry[];
    largest_regressions: RegressionEntry[];
  } | null;
};

type Experiment = {
  id: string;
  created_at: string;
  code_version: string | null;
  dataset: { recording_id: string; analysis_id: string; reference_id: string }[];
  baseline: MelodySettings;
  configurations: ConfigurationResult[];
};

type ExperimentSummary = {
  id: string;
  created_at: string;
  recording_count: number;
  configuration_count: number;
  top_configuration_name: string;
  top_average_melody_match: number;
};

type Candidate = { name: string; settings: MelodySettings };
type Mode = "manual" | "sweep";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const CLEANER_FIELDS: { key: keyof MelodySettings; label: string; step: number }[] = [
  { key: "voiced_probability_threshold", label: "Voiced confidence", step: 0.05 },
  { key: "median_filter_frames", label: "Median window", step: 1 },
  { key: "pitch_tolerance_semitones", label: "Pitch tolerance", step: 0.05 },
  { key: "stable_pitch_duration_seconds", label: "Stable pitch", step: 0.01 },
  { key: "max_unvoiced_gap_seconds", label: "Max unvoiced gap", step: 0.01 },
  { key: "minimum_note_duration_seconds", label: "Minimum note", step: 0.01 },
  { key: "merge_gap_seconds", label: "Merge gap", step: 0.01 },
  { key: "repeated_note_onset_threshold", label: "Repeated onset", step: 0.05 },
  { key: "repeated_note_min_interval_seconds", label: "Repeated spacing", step: 0.01 },
  { key: "repeated_note_rms_dip_ratio", label: "RMS dip ratio", step: 0.05 },
  { key: "repeated_note_energy_lookback_seconds", label: "Energy lookback", step: 0.01 },
];

function settingsLines(settings: MelodySettings) {
  return CLEANER_FIELDS.map(({ key }) => `${key}: ${settings[key]}`);
}

export default function BatchEvaluationPage() {
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [mode, setMode] = useState<Mode>("manual");
  const [referenceFilter, setReferenceFilter] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("");
  const [selectedRecordings, setSelectedRecordings] = useState<string[]>([]);
  const [sweepParameterOne, setSweepParameterOne] = useState("minimum_note_duration_seconds");
  const [sweepValuesOne, setSweepValuesOne] = useState("0.08, 0.10, 0.12, 0.14");
  const [sweepParameterTwo, setSweepParameterTwo] = useState("repeated_note_onset_threshold");
  const [sweepValuesTwo, setSweepValuesTwo] = useState("0.25, 0.35, 0.45");
  const [experiment, setExperiment] = useState<Experiment | null>(null);
  const [history, setHistory] = useState<ExperimentSummary[]>([]);
  const [selectedConfigurationId, setSelectedConfigurationId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    void Promise.all([
      fetch(`${API_URL}/evaluation/batch/dataset`).then(async (response) => {
        if (!response.ok) throw new Error("Dataset could not be loaded");
        const loaded = await response.json() as Dataset;
        setDataset(loaded);
        setCandidates(["Candidate A", "Candidate B", "Candidate C"].map((name) => ({
          name,
          settings: { ...loaded.current_defaults },
        })));
      }),
      loadHistory(),
    ]).catch((loadError) => setError(loadError instanceof Error ? loadError.message : "Batch evaluation could not be loaded"));
  }, []);

  async function loadHistory() {
    const response = await fetch(`${API_URL}/evaluation/batch/experiments`);
    if (!response.ok) throw new Error("Experiment history could not be loaded");
    setHistory(await response.json() as ExperimentSummary[]);
  }

  function updateCandidate(index: number, key: keyof MelodySettings, value: number) {
    setCandidates((current) => current.map((candidate, candidateIndex) => candidateIndex === index
      ? { ...candidate, settings: { ...candidate.settings, [key]: value } }
      : candidate));
  }

  function toggleRecording(recordingId: string) {
    setSelectedRecordings((current) => current.includes(recordingId)
      ? current.filter((id) => id !== recordingId)
      : [...current, recordingId]);
  }

  function parseValues(value: string): number[] {
    const values = value.split(",").map((item) => Number(item.trim())).filter(Number.isFinite);
    if (!values.length) throw new Error("Each sweep parameter needs at least one numeric value");
    return values;
  }

  async function runBatch() {
    if (!dataset) return;
    setBusy(true);
    setError("");
    try {
      const body = {
        dataset_filter: {
          reference_id: referenceFilter || null,
          category: categoryFilter || null,
          recording_ids: selectedRecordings,
        },
        candidates: mode === "manual" ? candidates : [],
        sweep: mode === "sweep" ? {
          base_settings: dataset.current_defaults,
          values: {
            [sweepParameterOne]: parseValues(sweepValuesOne),
            ...(sweepParameterTwo ? { [sweepParameterTwo]: parseValues(sweepValuesTwo) } : {}),
          },
        } : null,
      };
      const response = await fetch(`${API_URL}/evaluation/batch/experiments`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Batch evaluation failed");
      setExperiment(result as Experiment);
      setSelectedConfigurationId((result as Experiment).configurations[0]?.id ?? "");
      await loadHistory();
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "Batch evaluation failed");
    } finally {
      setBusy(false);
    }
  }

  async function openExperiment(id: string) {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API_URL}/evaluation/batch/experiments/${id}`);
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Experiment could not be loaded");
      setExperiment(result as Experiment);
      setSelectedConfigurationId((result as Experiment).configurations[0]?.id ?? "");
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Experiment could not be loaded");
    } finally {
      setBusy(false);
    }
  }

  const references = dataset ? Array.from(new Map(dataset.recordings.map((item) => [item.reference_id, item.reference_name])).entries()) : [];
  const filteredRecordings = dataset?.recordings.filter((item) =>
    (!referenceFilter || item.reference_id === referenceFilter) &&
    (!categoryFilter || item.category === categoryFilter)) ?? [];
  const includedCount = selectedRecordings.length || filteredRecordings.length;
  const ranked = experiment ? [...experiment.configurations].sort((left, right) =>
    right.aggregate.average_melody_match - left.aggregate.average_melody_match ||
    (left.comparison_to_defaults?.regressed ?? 0) - (right.comparison_to_defaults?.regressed ?? 0)) : [];
  const selectedConfiguration = experiment?.configurations.find((item) => item.id === selectedConfigurationId) ?? ranked[0] ?? null;
  const baselineResult = experiment?.configurations.find((item) => item.name === "Current Defaults") ?? null;
  const recommended = ranked.find((item) => item.name !== "Current Defaults" &&
    item.aggregate.average_melody_match > (baselineResult?.aggregate.average_melody_match ?? 0) &&
    (item.comparison_to_defaults?.improved ?? 0) >= (item.comparison_to_defaults?.regressed ?? 0)) ?? null;
  const sweepCount = (() => {
    try {
      return parseValues(sweepValuesOne).length * (sweepParameterTwo ? parseValues(sweepValuesTwo).length : 1);
    } catch {
      return 0;
    }
  })();

  return <main className="evaluation-main batch-main"><section className="studio-card evaluation-card">
    <header><p className="eyebrow">MYPRODUCER / BATCH EVALUATION</p><h1>Test the<br />cleaner.</h1><p className="intro">Compare cleaner configurations against the same persisted raw analyses. No recording, decoding, or pYIN extraction occurs during a batch run.</p></header>

    {error && <p className="error" role="alert">{error}</p>}

    <section className="batch-dataset">
      <div><p className="step">DATASET</p><strong>{dataset?.recording_count ?? 0}</strong><span>recordings</span></div>
      <div><strong>{dataset?.reference_count ?? 0}</strong><span>reference melody types</span></div>
      <div><strong>{dataset?.categories.length ?? 0}</strong><span>categories</span></div>
      <div><strong>{includedCount}</strong><span>currently included</span></div>
    </section>

    <section className="eval-section"><div className="section-heading"><div><p className="step">01</p><h2>Filter Dataset</h2></div></div>
      <div className="batch-filters"><label>Reference<select value={referenceFilter} onChange={(event) => { setReferenceFilter(event.target.value); setSelectedRecordings([]); }}><option value="">All references</option>{references.map(([id, name]) => <option value={id} key={id}>{name}</option>)}</select></label><label>Category<select value={categoryFilter} onChange={(event) => { setCategoryFilter(event.target.value); setSelectedRecordings([]); }}><option value="">All categories</option>{dataset?.categories.map((category) => <option key={category}>{category}</option>)}</select></label></div>
      <details className="recording-selector"><summary>Select individual recordings ({selectedRecordings.length ? `${selectedRecordings.length} selected` : "all filtered recordings"})</summary><div>{filteredRecordings.map((item) => <label key={item.recording_id}><input type="checkbox" checked={selectedRecordings.includes(item.recording_id)} onChange={() => toggleRecording(item.recording_id)} /><span><strong>{item.reference_name}</strong><small>{item.category} · {new Date(item.recorded_at).toLocaleString()} · latest {item.latest_metrics.melody_match.toFixed(0)}%</small></span></label>)}</div></details>
    </section>

    <section className="eval-section"><div className="section-heading"><div><p className="step">02</p><h2>Configure Comparison</h2></div></div>
      <div className="mode-switch"><button className={mode === "manual" ? "active" : ""} onClick={() => setMode("manual")}>Manual Candidates</button><button className={mode === "sweep" ? "active" : ""} onClick={() => setMode("sweep")}>Parameter Sweep</button></div>
      {dataset && <div className="baseline-callout"><strong>Current Defaults</strong><span>Loaded from the active backend environment and always included as the baseline.</span><code>{settingsLines(dataset.current_defaults).join(" · ")}</code></div>}
      {mode === "manual" && <div className="candidate-grid">{candidates.map((candidate, index) => <details open={index === 0} key={candidate.name} className="candidate-card"><summary>{candidate.name}</summary><div className="config-grid">{CLEANER_FIELDS.map(({ key, label, step }) => <label key={key}>{label}<input type="number" min="0" step={step} value={candidate.settings[key]} onChange={(event) => updateCandidate(index, key, Number(event.target.value))} /></label>)}</div></details>)}</div>}
      {mode === "sweep" && <div className="sweep-panel"><p>Vary one or two cleaner parameters. The backend generates and validates at most 50 Cartesian combinations.</p><div className="sweep-row"><select value={sweepParameterOne} onChange={(event) => { setSweepParameterOne(event.target.value); if (event.target.value === sweepParameterTwo) setSweepParameterTwo(""); }}>{CLEANER_FIELDS.map((field) => <option value={field.key} key={field.key}>{field.label}</option>)}</select><input value={sweepValuesOne} onChange={(event) => setSweepValuesOne(event.target.value)} aria-label="First sweep values" /></div><div className="sweep-row"><select value={sweepParameterTwo} onChange={(event) => setSweepParameterTwo(event.target.value)}><option value="">No second parameter</option>{CLEANER_FIELDS.filter((field) => field.key !== sweepParameterOne).map((field) => <option value={field.key} key={field.key}>{field.label}</option>)}</select><input value={sweepValuesTwo} onChange={(event) => setSweepValuesTwo(event.target.value)} disabled={!sweepParameterTwo} aria-label="Second sweep values" /></div><strong>{sweepCount} candidate configurations</strong></div>}
      <button className="primary batch-run" onClick={() => void runBatch()} disabled={busy || !includedCount || (mode === "sweep" && (!sweepCount || sweepCount > 50))}>{busy ? "Evaluating dataset..." : `Run Against ${includedCount} Recordings`}</button>
    </section>

    {experiment && <><section className="eval-section"><div className="section-heading"><div><p className="step">03</p><h2>Ranked Results</h2></div><small>{experiment.dataset.length} recordings · {new Date(experiment.created_at).toLocaleString()}</small></div><div className="ranking-table"><div className="ranking-row header"><span>Configuration</span><span>Avg</span><span>Median</span><span>Std dev</span><span>Interval</span><span>Sequence</span><span>Segment</span><span>Regressions</span></div>{ranked.map((configuration, index) => <button className={`ranking-row ${configuration.id === selectedConfiguration?.id ? "selected" : ""}`} key={configuration.id} onClick={() => setSelectedConfigurationId(configuration.id)}><span><b>#{index + 1}</b> {configuration.name}</span><span>{configuration.aggregate.average_melody_match.toFixed(1)}%</span><span>{configuration.aggregate.median_melody_match.toFixed(1)}%</span><span>{configuration.aggregate.melody_match_standard_deviation.toFixed(1)}</span><span>{configuration.aggregate.average_interval.toFixed(1)}%</span><span>{configuration.aggregate.average_sequence.toFixed(1)}%</span><span>{configuration.aggregate.average_segmentation.toFixed(1)}%</span><span>{configuration.comparison_to_defaults?.regressed ?? "-"}</span></button>)}</div></section>

    {recommended && <section className="recommended-candidate"><p className="step">LEADING CANDIDATE FOR REVIEW</p><h2>{recommended.name}</h2><p>{recommended.aggregate.average_melody_match.toFixed(1)}% average with {recommended.comparison_to_defaults?.improved ?? 0} improvements and {recommended.comparison_to_defaults?.regressed ?? 0} regressions. It clears the guardrails of beating the default average and not regressing more recordings than it improves; category and recording-level review is still required.</p><pre>{settingsLines(recommended.settings).join("\n")}</pre></section>}

    {selectedConfiguration && <section className="eval-section configuration-detail"><div className="section-heading"><div><p className="step">04</p><h2>{selectedConfiguration.name}</h2></div></div>
      <div className="category-grid"><div><strong>Overall</strong><span>{selectedConfiguration.aggregate.average_melody_match.toFixed(1)}%</span></div>{Object.entries(selectedConfiguration.per_category).map(([category, aggregate]) => <div key={category}><strong>{category}</strong><span>{aggregate.average_melody_match.toFixed(1)}%</span><small>{aggregate.recording_count} recording{aggregate.recording_count === 1 ? "" : "s"}</small></div>)}</div>
      <div className="aggregate-grid"><span>Median<strong>{selectedConfiguration.aggregate.median_melody_match.toFixed(1)}%</strong></span><span>Std deviation<strong>{selectedConfiguration.aggregate.melody_match_standard_deviation.toFixed(1)}</strong></span><span>Normalized pitch<strong>{selectedConfiguration.aggregate.average_normalized_pitch.toFixed(1)}%</strong></span><span>Interval<strong>{selectedConfiguration.aggregate.average_interval.toFixed(1)}%</strong></span><span>Sequence<strong>{selectedConfiguration.aggregate.average_sequence.toFixed(1)}%</strong></span><span>Segmentation<strong>{selectedConfiguration.aggregate.average_segmentation.toFixed(1)}%</strong></span><span>Relative duration<strong>{selectedConfiguration.aggregate.average_duration.toFixed(1)}%</strong></span><span>Extra notes<strong>{selectedConfiguration.aggregate.total_extra_notes}</strong></span><span>Missing notes<strong>{selectedConfiguration.aggregate.total_missing_notes}</strong></span><span>Substitutions<strong>{selectedConfiguration.aggregate.total_substitutions}</strong></span></div>
      {selectedConfiguration.comparison_to_defaults && <div className="regression-summary"><div><strong>{selectedConfiguration.comparison_to_defaults.improved}</strong><span>Improved</span></div><div><strong>{selectedConfiguration.comparison_to_defaults.unchanged}</strong><span>Unchanged</span></div><div className="regressed"><strong>{selectedConfiguration.comparison_to_defaults.regressed}</strong><span>Regressed</span></div></div>}
      {selectedConfiguration.comparison_to_defaults && <div className="change-lists"><div><h3>Largest Improvements</h3>{selectedConfiguration.comparison_to_defaults.largest_improvements.map((item) => <p key={item.recording_id}><span>{item.reference_name} <small>{item.recording_id.slice(0, 8)}</small></span><strong>{item.baseline_score.toFixed(0)}% → {item.candidate_score.toFixed(0)}% (+{item.difference.toFixed(1)})</strong></p>)}</div><div><h3>Largest Regressions</h3>{selectedConfiguration.comparison_to_defaults.largest_regressions.map((item) => <p key={item.recording_id}><span>{item.reference_name} <small>{item.recording_id.slice(0, 8)}</small></span><strong>{item.baseline_score.toFixed(0)}% → {item.candidate_score.toFixed(0)}% ({item.difference.toFixed(1)})</strong></p>)}</div></div>}
      <details className="per-recording"><summary>Inspect all per-recording results</summary>{[...selectedConfiguration.per_recording].sort((left, right) => left.metrics.melody_match - right.metrics.melody_match).map((item) => <details key={item.recording_id}><summary><span>{item.reference_name} <small>{item.category} · {item.recording_id.slice(0, 8)}</small></span><strong>{item.metrics.melody_match.toFixed(1)}%</strong></summary><audio controls preload="none" src={`${API_URL}/evaluation/recordings/${item.recording_id}/audio`} /><div className="recording-metrics"><span>Absolute pitch <strong>{item.metrics.absolute_pitch.toFixed(0)}%</strong></span><span>Normalized pitch <strong>{item.metrics.normalized_pitch.toFixed(0)}%</strong></span><span>Global shift <strong>{item.metrics.transposition_semitones} st</strong></span><span>Extra / missing / substitutions <strong>{item.metrics.extra_notes} / {item.metrics.missing_notes} / {item.metrics.substitutions}</strong></span></div><p>Detected: {item.detected_notes.map((note) => note.name).join(" · ") || "No notes"}</p>{item.metrics.absolute_pitch + 15 < item.metrics.normalized_pitch && <p className="diagnostic warning">Large gap between absolute and normalized pitch suggests the performance may be globally transposed rather than solely a cleaner failure.</p>}{item.segmentation_issues.map((issue, index) => <p className="diagnostic warning" key={index}>{issue.message}</p>)}{item.octave_diagnostics.map((issue, index) => <p className="diagnostic warning" key={index}>Possible octave mismatch: {issue.expected_note} vs {issue.detected_note} ({issue.error_semitones} st)</p>)}</details>)}</details>
    </section>}</>}

    {history.length > 0 && <section className="eval-section"><div className="section-heading"><div><p className="step">HISTORY</p><h2>Batch Experiments</h2></div></div><div className="experiment-history">{history.map((item) => <button key={item.id} onClick={() => void openExperiment(item.id)}><span><strong>{new Date(item.created_at).toLocaleString()}</strong><small>{item.recording_count} recordings · {item.configuration_count} configurations</small></span><span>{item.top_configuration_name}<strong>{item.top_average_melody_match.toFixed(1)}%</strong></span></button>)}</div></section>}
  </section><footer>LOCAL BATCH EVALUATION · DEFAULTS ARE NEVER CHANGED AUTOMATICALLY</footer></main>;
}
