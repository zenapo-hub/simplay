export type BenchmarkNote = {
  pitch: number;
  start?: number;
  end?: number;
  onset_seconds?: number;
  offset_seconds?: number;
  start_seconds?: number;
  end_seconds?: number;
};

export type ContourPoint = { time: number; midi: number | null; confidence?: number; voiced?: boolean };
export type MetricLeaf = { precision?: number; recall?: number; f1?: number; true_positives?: number; false_positives?: number; false_negatives?: number };
export type AlignmentMetrics = {
  raw?: { onset_pitch?: MetricLeaf };
  aligned?: { onset_pitch?: MetricLeaf };
  raw_onset_pitch_f1?: number;
  aligned_onset_pitch_f1?: number;
};
export type EvaluationAlignment = {
  reference_shift_seconds?: number;
  audio_activity_onset_seconds?: number;
  metrics?: AlignmentMetrics;
  raw_onset_pitch_f1?: number;
  aligned_onset_pitch_f1?: number;
};
export type PipelineEvidence = {
  pipeline?: string;
  status?: string;
  estimated_notes?: BenchmarkNote[];
  notes?: BenchmarkNote[];
  contour?: ContourPoint[];
  metrics?: { notes?: Record<string, MetricLeaf>; frames?: { overall_accuracy?: number } };
  failure_buckets?: string[];
  timing?: { wall_seconds?: number; cpu_seconds?: number };
  audio_duration_seconds?: number;
  error?: { type?: string; message?: string };
  alignment?: EvaluationAlignment;
};

export type PipelineSummary = {
  pipeline?: string;
  attempted?: number;
  succeeded?: number;
  failed?: number;
  usable_count?: number;
  real_time_factor?: number | null;
  micro_note_prf?: Record<string, MetricLeaf>;
  failure_buckets?: Record<string, number>;
  runtime?: { p50_wall_seconds?: number | null; p95_wall_seconds?: number | null };
  alignment?: EvaluationAlignment;
};

export type SummaryPayload = {
  dataset_revision?: string;
  splits?: string[];
  groups?: Record<string, PipelineSummary>;
  pipelines?: Record<string, PipelineSummary> | PipelineSummary[];
};

export type BenchmarkCase = {
  key: string;
  rank?: number;
  pipeline?: string;
  status?: string;
  score?: number;
  failure_buckets?: string[];
  metrics?: PipelineEvidence["metrics"];
  timing?: PipelineEvidence["timing"];
  pipelines?: Record<string, PipelineEvidence>;
  alignment?: EvaluationAlignment;
};

export type CaseDetail = BenchmarkCase & {
  split?: string;
  audio_duration_seconds?: number;
  reference_notes?: BenchmarkNote[];
  reference?: { notes?: BenchmarkNote[]; issues?: unknown[] };
  results?: PipelineEvidence[];
  estimates?: Record<string, PipelineEvidence>;
  pipelines?: Record<string, PipelineEvidence>;
  alignment?: EvaluationAlignment;
};

export type AlignmentJudgment = "ALIGNMENT GOOD" | "ALIGNMENT TOO EARLY" | "ALIGNMENT TOO LATE" | "ALIGNMENT CLEARLY WRONG" | "UNSURE";
export type MelodyJudgment = "GOOD" | "RECOGNIZABLE BUT WRONG" | "BAD";

export type AuditJudgments = {
  alignment?: AlignmentJudgment;
  melodies?: { pyin?: MelodyJudgment; crepe?: MelodyJudgment };
  notes?: string;
};

/** The audit manifest is deliberately a fixed, backend-curated set of 20 cases. */
export type AuditCase = BenchmarkCase & {
  judgments?: AuditJudgments;
  split?: string;
  audit_priority?: string[];
};

export type AuditManifest = {
  cases?: AuditCase[];
  items?: AuditCase[];
  total?: number;
  correlation?: unknown;
};

export type AuditCaseDetail = CaseDetail & {
  judgments?: AuditJudgments;
  /** Some backend implementations expose raw/aligned/timing-free metrics at case level. */
  audit_metrics?: { raw?: Record<string, unknown>; aligned?: Record<string, unknown>; timing_free?: Record<string, unknown> };
  timing_free_metrics?: Record<string, unknown>;
  audit_priority?: string[];
};

export type AuditCorrelation = Record<string, unknown>;

export type Sort = "worst_f1" | "runtime" | "key";
type CasesPayload = { cases?: BenchmarkCase[]; items?: BenchmarkCase[]; total?: number };

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function json<T>(response: Response, message: string): Promise<T> {
  if (!response.ok) throw new Error(message);
  return response.json() as Promise<T>;
}

export async function fetchHumtransSummary(fetcher: typeof fetch = fetch): Promise<SummaryPayload> {
  return json<SummaryPayload>(await fetcher(`${API_URL}/evaluation/humtrans/summary`), "HumTrans summary could not be loaded");
}

export async function fetchHumtransCases(
  filters: { pipeline: string; failure: string; sort: Sort },
  fetcher: typeof fetch = fetch,
): Promise<{ cases: BenchmarkCase[]; total?: number }> {
  const query = new URLSearchParams({ split: "VALID" });
  if (filters.pipeline) query.set("pipeline", filters.pipeline);
  if (filters.failure) query.set("failure_bucket", filters.failure);
  if (filters.sort === "worst_f1") {
    query.set("sort_metric", "notes.onset_pitch.f1");
    query.set("sort_direction", "asc");
  } else if (filters.sort === "runtime") {
    query.set("sort_metric", "timing.wall_seconds");
    query.set("sort_direction", "desc");
  }
  const payload = await json<CasesPayload | BenchmarkCase[]>(
    await fetcher(`${API_URL}/evaluation/humtrans/cases?${query.toString()}`),
    "HumTrans cases could not be loaded",
  );
  const normalized = Array.isArray(payload)
    ? { cases: payload, total: payload.length }
    : { ...payload, cases: payload.cases ?? payload.items ?? [] };
  if (filters.sort === "key") normalized.cases.sort((left, right) => left.key.localeCompare(right.key) || (left.pipeline ?? "").localeCompare(right.pipeline ?? ""));
  return normalized;
}

export async function fetchHumtransCase(key: string, fetcher: typeof fetch = fetch): Promise<CaseDetail> {
  return json<CaseDetail>(
    await fetcher(`${API_URL}/evaluation/humtrans/cases/VALID/${encodeURIComponent(key)}`),
    "HumTrans case could not be loaded",
  );
}

export function humtransAudioUrl(key: string): string {
  return `${API_URL}/evaluation/humtrans/cases/VALID/${encodeURIComponent(key)}/audio`;
}

export async function fetchHumtransAudit(fetcher: typeof fetch = fetch): Promise<{ cases: AuditCase[]; total?: number; correlation?: unknown }> {
  const payload = await json<AuditManifest | AuditCase[]>(
    await fetcher(`${API_URL}/evaluation/humtrans/audit`),
    "HumTrans audit cases could not be loaded",
  );
  if (Array.isArray(payload)) return { cases: payload, total: payload.length };
  return { cases: payload.cases ?? payload.items ?? [], total: payload.total, correlation: payload.correlation };
}

export async function fetchHumtransAuditCase(key: string, fetcher: typeof fetch = fetch): Promise<AuditCaseDetail> {
  return json<AuditCaseDetail>(
    await fetcher(`${API_URL}/evaluation/humtrans/audit/${encodeURIComponent(key)}`),
    "HumTrans audit case could not be loaded",
  );
}

export async function saveHumtransAuditJudgments(key: string, judgments: Required<Pick<AuditJudgments, "alignment" | "melodies">> & Pick<AuditJudgments, "notes">, fetcher: typeof fetch = fetch): Promise<AuditCaseDetail> {
  return json<AuditCaseDetail>(
    await fetcher(`${API_URL}/evaluation/humtrans/audit/${encodeURIComponent(key)}/judgments`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(judgments),
    }),
    "HumTrans audit judgments could not be saved",
  );
}

export async function fetchHumtransAuditCorrelation(fetcher: typeof fetch = fetch): Promise<AuditCorrelation> {
  return json<AuditCorrelation>(
    await fetcher(`${API_URL}/evaluation/humtrans/audit/correlation`),
    "HumTrans audit correlation could not be loaded",
  );
}
