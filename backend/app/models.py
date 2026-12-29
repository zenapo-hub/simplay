from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator


class DetectedNote(BaseModel):
    name: str
    pitch: int = Field(ge=0, le=127)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    velocity: int = Field(ge=0, le=127)
    boundary_reason: Literal["pitch", "onset", "voicing"] | None = None


class MidiTranscription(BaseModel):
    midi_filename: str
    midi_base64: str
    notes: list[DetectedNote]


class HarmonizationRequest(BaseModel):
    notes: list[DetectedNote] = Field(min_length=2)

    @model_validator(mode="after")
    def notes_have_positive_timeline_spans(self) -> "HarmonizationRequest":
        if any(note.end_seconds <= note.start_seconds for note in self.notes):
            raise ValueError("Harmony source notes must have positive timeline spans")
        return self


class KeyCandidate(BaseModel):
    tonic_pitch_class: int = Field(ge=0, le=11)
    tonic_name: str
    mode: Literal["major", "minor"]
    score: float = Field(ge=0, le=100)


class KeyMetadata(BaseModel):
    selected: KeyCandidate
    candidates: list[KeyCandidate]


class ChordEvent(BaseModel):
    label: str
    roman_numeral: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    root_pitch_class: int = Field(ge=0, le=11)
    quality: Literal["major", "minor", "diminished"]
    pitches: list[int] = Field(min_length=3, max_length=3)


class ChordOption(BaseModel):
    id: str
    name: str
    chords: list[ChordEvent]
    harmony_midi: MidiTranscription
    score: float = Field(ge=0, le=100)
    chord_tone_coverage: float = Field(ge=0, le=100)
    harmonic_compatibility: float = Field(ge=0, le=100)
    explanation: str


class HarmonizationResponse(BaseModel):
    source_melody: list[DetectedNote]
    key: KeyMetadata
    options: list[ChordOption] = Field(min_length=3, max_length=3)


class ChordAnalysisRequest(BaseModel):
    """Public full-song chord-analysis request; ingestion is not implemented yet."""

    url: HttpUrl


class ChordTimelineSegment(BaseModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    chord: str
    duration_seconds: float = Field(gt=0)
    is_short_terminal_segment: bool


class KeyScoreCandidate(BaseModel):
    key: str
    root_pitch_class: int = Field(ge=0, le=11)
    mode: Literal["major", "minor"]
    raw_chroma_score: float


class RelativeMajorMinorRelationship(BaseModel):
    major_key: KeyScoreCandidate
    minor_key: KeyScoreCandidate


class KeyDetectionDiagnostics(BaseModel):
    best_key: KeyScoreCandidate
    second_best_key: KeyScoreCandidate
    score_margin: float
    relative_major_minor: RelativeMajorMinorRelationship | None = None
    is_relative_major_minor_ambiguous: bool


class ChordContextDiagnostics(BaseModel):
    first_stable_chord: str | None = None
    last_stable_non_terminal_chord: str | None = None
    duration_weighted_chord_prevalence: dict[str, float]
    tonic_candidate_prevalence: dict[str, float]
    cadence_evidence: list[str]


class ChordAnalysisResponse(BaseModel):
    filename: str
    title: str | None = None
    duration_seconds: float = Field(gt=0)
    detected_key: str
    key_display_label: str
    key_detection: KeyDetectionDiagnostics
    chord_context: ChordContextDiagnostics
    analysis_window_seconds: float = Field(gt=0)
    segments: list[ChordTimelineSegment] = Field(min_length=1)


class PitchFrame(BaseModel):
    time_seconds: float = Field(ge=0)
    frequency_hz: float | None
    midi: float | None
    voiced: bool
    voiced_probability: float = Field(ge=0, le=1)
    onset_strength: float = Field(default=0, ge=0, le=1)
    rms: float = Field(default=0, ge=0)


class MelodySettings(BaseModel):
    sample_rate: int = Field(gt=0)
    frame_length: int = Field(gt=0)
    hop_length: int = Field(gt=0)
    fmin_hz: float = Field(gt=0)
    fmax_hz: float = Field(gt=0)
    voiced_probability_threshold: float = Field(ge=0, le=1)
    median_filter_frames: int = Field(ge=1)
    pitch_tolerance_semitones: float = Field(ge=0)
    stable_pitch_duration_seconds: float = Field(ge=0)
    max_unvoiced_gap_seconds: float = Field(ge=0)
    minimum_note_duration_seconds: float = Field(ge=0)
    merge_gap_seconds: float = Field(ge=0)
    repeated_note_onset_threshold: float = Field(ge=0, le=1)
    repeated_note_min_interval_seconds: float = Field(ge=0)
    repeated_note_rms_dip_ratio: float = Field(ge=0, le=1)
    repeated_note_energy_lookback_seconds: float = Field(ge=0)

    @model_validator(mode="after")
    def frequency_range_is_ordered(self) -> "MelodySettings":
        if self.fmax_hz <= self.fmin_hz:
            raise ValueError("fmax_hz must be greater than fmin_hz")
        return self


class TranscriptionResponse(BaseModel):
    basic_pitch: MidiTranscription
    pyin_frames: list[PitchFrame]
    clean_melody: MidiTranscription
    settings: MelodySettings
    source_rms: float | None = None


class ReferenceMelody(BaseModel):
    id: str
    name: str
    notes: list[int]
    durations: list[float]
    category: str
    description: str | None = None
    bpm: int = 90

    @model_validator(mode="after")
    def note_and_duration_counts_match(self) -> "ReferenceMelody":
        if not self.notes or len(self.notes) != len(self.durations):
            raise ValueError("Reference notes and durations must be non-empty and have equal lengths")
        return self


class EvaluationWeights(BaseModel):
    interval: float = Field(default=0.30, ge=0)
    normalized_pitch: float = Field(default=0.25, ge=0)
    sequence: float = Field(default=0.20, ge=0)
    segmentation: float = Field(default=0.15, ge=0)
    duration: float = Field(default=0.10, ge=0)

    @model_validator(mode="after")
    def has_positive_total(self) -> "EvaluationWeights":
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("At least one evaluation weight must be positive")
        return self


class AlignmentEntry(BaseModel):
    operation: Literal["MATCH", "PITCH_SUBSTITUTION", "INSERTION", "DELETION"]
    reference_index: int | None = None
    reference_pitch: int | None = None
    detected_index: int | None = None
    detected_pitch: int | None = None
    normalized_pitch_error: float | None = None


class SegmentationIssue(BaseModel):
    type: Literal["MERGED_REPEATED_NOTES", "SPLIT_NOTE"]
    message: str
    reference_index: int | None = None
    detected_index: int | None = None


class OctaveDiagnostic(BaseModel):
    reference_index: int
    detected_index: int
    expected_note: str
    detected_note: str
    error_semitones: float


class MirEvalMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    average_overlap: float
    label: str = "Diagnostic: tempo-normalized sequential timing"


class EvaluationMetrics(BaseModel):
    melody_match: float
    absolute_pitch: float
    normalized_pitch: float
    interval: float
    sequence: float
    segmentation: float
    duration: float
    extra_notes: int
    missing_notes: int
    substitutions: int
    transposition_semitones: int
    mir_eval: MirEvalMetrics


class EvaluationRequest(BaseModel):
    reference_id: str
    pyin_frames: list[PitchFrame]
    settings: MelodySettings
    basic_pitch_notes: list[DetectedNote] = Field(default_factory=list)


class EvaluationResponse(BaseModel):
    reference: ReferenceMelody
    clean_melody: MidiTranscription
    timing_improved_clean_melody: MidiTranscription | None = None
    fast_phrase_candidate_clean_melody: MidiTranscription | None = None
    metrics: EvaluationMetrics
    alignment: list[AlignmentEntry]
    segmentation_issues: list[SegmentationIssue]
    octave_diagnostics: list[OctaveDiagnostic]
    weights: EvaluationWeights
    basic_pitch_metrics: EvaluationMetrics | None = None


class StoredEvaluationRequest(BaseModel):
    reference_id: str
    settings: MelodySettings


class RecordingMetadata(BaseModel):
    id: str
    created_at: datetime
    original_filename: str
    original_content_type: str
    original_suffix: str


class AnalysisVersion(BaseModel):
    id: str
    recording_id: str
    created_at: datetime
    extractor_version: str
    basic_pitch: MidiTranscription
    pyin_frames: list[PitchFrame]
    settings: MelodySettings


class EvaluationVersion(BaseModel):
    id: str
    recording_id: str
    analysis_id: str
    created_at: datetime
    cleaner_version: str
    settings: MelodySettings
    result: EvaluationResponse


class EvaluationRunSummary(BaseModel):
    id: str
    recording_id: str
    analysis_id: str
    created_at: datetime
    reference_id: str
    reference_name: str
    settings: MelodySettings
    metrics: EvaluationMetrics


class EvaluationRunDetail(BaseModel):
    recording: RecordingMetadata
    analysis: AnalysisVersion
    evaluation: EvaluationVersion
    audio_url: str


FailureCategory = Literal[
    "PYIN_PITCH_MISSING",
    "PYIN_CONFIDENCE_CLIPPING",
    "PYIN_SEGMENTATION",
    "BASIC_PITCH_HARMONIC",
    "BASIC_PITCH_FRAGMENTATION",
    "BASIC_PITCH_WRONG_MELODY_LINE",
    "ONSET_MISSED",
    "TIMING_BOUNDARY_ERROR",
    "REPEATED_NOTE_ERROR",
    "PLAYBACK_ONLY",
    "HUMAN_PERFORMANCE_AMBIGUOUS",
    "OTHER",
]


class PipelineSignals(BaseModel):
    duration_seconds: float
    production_note_density: float
    basic_note_density: float
    onset_density: float
    average_production_note_duration: float
    average_basic_note_duration: float
    pyin_confidence_continuity: float
    pyin_gap_ratio: float
    basic_pitch_polyphony_ratio: float
    basic_pitch_harmonic_density: float
    production_activity_coverage: float
    basic_activity_coverage: float


class PipelineComparisonSummary(BaseModel):
    recording_id: str
    evaluation_id: str
    recorded_at: datetime
    reference_id: str
    reference_name: str
    category: str
    production_note_count: int
    basic_raw_note_count: int
    basic_candidate_note_count: int
    production_metrics: EvaluationMetrics
    basic_candidate_metrics: EvaluationMetrics
    signals: PipelineSignals
    first_limiting_stage: FailureCategory | None = None
    production_limiting_stage: FailureCategory | None = None
    basic_limiting_stage: FailureCategory | None = None
    listening_choice: Literal["A_BETTER", "B_BETTER", "SAME", "NEITHER"] | None = None


class PipelineComparisonDetail(BaseModel):
    summary: PipelineComparisonSummary
    audio_url: str
    production_clean_melody: MidiTranscription
    basic_pitch_raw: MidiTranscription
    basic_pitch_candidate: MidiTranscription
    pyin_frames: list[PitchFrame]


class PipelineDatasetResponse(BaseModel):
    recording_count: int
    fast_recording_count: int
    control_recording_count: int
    listening_counts: dict[str, int]
    recordings: list[PipelineComparisonSummary]


class PipelineListeningJudgmentRequest(BaseModel):
    recording_id: str
    evaluation_id: str
    choice: Literal["A_BETTER", "B_BETTER", "SAME", "NEITHER"]


class PipelineListeningJudgment(BaseModel):
    id: str
    created_at: datetime
    recording_id: str
    evaluation_id: str
    choice: Literal["A_BETTER", "B_BETTER", "SAME", "NEITHER"]


class HybridChangeEvidence(BaseModel):
    kind: Literal["ATTACK_BOUNDARY", "TRANSITION_BOUNDARY", "REPEATED_EVENT"]
    note_index: int
    pitch: int
    basic_pitch_time: float
    pyin_supporting_frames: int
    before_start: float
    before_end: float
    after_start: float
    after_end: float
    reason: str


class HybridComparisonSummary(BaseModel):
    recording_id: str
    evaluation_id: str
    recorded_at: datetime
    reference_id: str
    reference_name: str
    category: str
    changed: bool
    change_count: int
    production_note_count: int
    hybrid_note_count: int
    note_identity_changed: bool
    note_count_changed: bool
    playback_renderer_changed: bool = False
    production_metrics: EvaluationMetrics
    hybrid_metrics: EvaluationMetrics
    production_limiting_stage: FailureCategory | None = None
    missing_pyin_pitch_out_of_scope: bool = False
    listening_choice: Literal["A_BETTER", "C_BETTER", "SAME", "NEITHER"] | None = None


class HybridComparisonDetail(BaseModel):
    summary: HybridComparisonSummary
    audio_url: str
    production_clean_melody: MidiTranscription
    hybrid_clean_melody: MidiTranscription
    basic_pitch_raw: MidiTranscription
    pyin_frames: list[PitchFrame]
    changes: list[HybridChangeEvidence]


class HybridDatasetResponse(BaseModel):
    recording_count: int
    fast_recording_count: int
    changed_fast_count: int
    changed_control_count: int
    missing_pyin_pitch_out_of_scope: int
    listening_counts: dict[str, int]
    recordings: list[HybridComparisonSummary]


class HybridListeningJudgmentRequest(BaseModel):
    recording_id: str
    evaluation_id: str
    choice: Literal["A_BETTER", "C_BETTER", "SAME", "NEITHER"]


class HybridListeningJudgment(BaseModel):
    id: str
    created_at: datetime
    recording_id: str
    evaluation_id: str
    choice: Literal["A_BETTER", "C_BETTER", "SAME", "NEITHER"]


class ExtractorSettings(BaseModel):
    extractor: Literal["crepe"] = "crepe"
    version: str
    sample_rate: int
    hop_length: int
    frame_length: int
    fmin_hz: float
    fmax_hz: float
    model: str
    decoder: str
    periodicity_filter_frames: int
    periodicity_threshold: float


class ExtractorAnalysis(BaseModel):
    recording_id: str
    analysis_id: str
    created_at: datetime
    settings: ExtractorSettings
    frames: list[PitchFrame]


class PitchEvidenceSummary(BaseModel):
    frame_count: int
    temporal_resolution_ms: float
    voiced_continuity: float
    median_periodicity: float
    unstable_f0_jumps: int
    activity_coverage: float
    attack_delay_ms: float
    release_gap_ms: float
    expected_pitch_identities: int
    identities_present: int
    missing_pitch_identities: int
    octave_errors: int
    semitone_errors: int


class LockedPitchEvidence(BaseModel):
    reference_index: int
    expected_pitch: int
    expected_start_seconds: float
    expected_end_seconds: float
    stable_evidence_present: bool
    temporally_aligned: bool
    strong_enough_for_note: bool
    supporting_frames: int
    longest_stable_run_frames: int
    maximum_periodicity: float
    median_periodicity: float


class ExtractorComparisonSummary(BaseModel):
    recording_id: str
    evaluation_id: str
    recorded_at: datetime
    reference_id: str
    reference_name: str
    category: str
    locked_missing_pyin_pitch: bool
    pyin_note_count: int
    crepe_note_count: int
    pyin_metrics: EvaluationMetrics
    crepe_metrics: EvaluationMetrics
    pyin_evidence: PitchEvidenceSummary
    crepe_evidence: PitchEvidenceSummary
    locked_pitches_recovered: int
    locked_pitches_total: int
    listening_choice: Literal["A_BETTER", "D_BETTER", "SAME", "NEITHER"] | None = None


class ExtractorComparisonDetail(BaseModel):
    summary: ExtractorComparisonSummary
    audio_url: str
    pyin_clean_melody: MidiTranscription
    crepe_clean_melody: MidiTranscription
    pyin_frames: list[PitchFrame]
    crepe_frames: list[PitchFrame]
    locked_pitch_evidence: list[LockedPitchEvidence]


class ExtractorDatasetResponse(BaseModel):
    recording_count: int
    extracted_recording_count: int
    fast_recording_count: int
    sustained_control_count: int
    locked_failure_count: int
    locked_failures_with_stable_crepe_evidence: int
    settings: ExtractorSettings | None = None
    listening_counts: dict[str, int]
    recordings: list[ExtractorComparisonSummary]


class ExtractorListeningJudgmentRequest(BaseModel):
    recording_id: str
    evaluation_id: str
    choice: Literal["A_BETTER", "D_BETTER", "SAME", "NEITHER"]


class ExtractorListeningJudgment(BaseModel):
    id: str
    created_at: datetime
    recording_id: str
    evaluation_id: str
    choice: Literal["A_BETTER", "D_BETTER", "SAME", "NEITHER"]


class CrepeRecoverySettings(BaseModel):
    version: str
    periodicity_threshold: float = Field(ge=0, le=1)
    minimum_duration_seconds: float = Field(gt=0)
    minimum_median_periodicity: float = Field(ge=0, le=1)
    minimum_activity_coverage: float = Field(ge=0, le=1)
    onset_threshold: float = Field(ge=0, le=1)


class CrepeRecoveryEvidence(BaseModel):
    pitch: int = Field(ge=0, le=127)
    crepe_start_seconds: float
    crepe_end_seconds: float
    proposed_start_seconds: float
    proposed_end_seconds: float
    duration_seconds: float
    crepe_supporting_frames: int
    crepe_longest_stable_run_frames: int
    median_periodicity: float = Field(ge=0, le=1)
    maximum_periodicity: float = Field(ge=0, le=1)
    pyin_stable_run_frames: int
    rms_activity_coverage: float = Field(ge=0, le=1)
    onset_strength: float = Field(ge=0, le=1)
    octave_harmonic_risk: bool
    accepted: bool
    rejection_reasons: list[str]


class CrepeRecoveryComparisonSummary(BaseModel):
    recording_id: str
    evaluation_id: str
    recorded_at: datetime
    reference_id: str
    reference_name: str
    category: str
    locked_missing_pyin_pitch: bool
    changed: bool
    accepted_recovery_count: int
    rejected_proposal_count: int
    production_note_count: int
    recovery_note_count: int
    production_notes_preserved: bool
    monophonic: bool
    production_metrics: EvaluationMetrics
    recovery_metrics: EvaluationMetrics
    production_octave_errors: int
    recovery_octave_errors: int
    settings: CrepeRecoverySettings
    listening_choice: Literal["A_BETTER", "E_BETTER", "SAME", "NEITHER"] | None = None


class CrepeRecoveryComparisonDetail(BaseModel):
    summary: CrepeRecoveryComparisonSummary
    audio_url: str
    production_clean_melody: MidiTranscription
    recovery_clean_melody: MidiTranscription
    pyin_frames: list[PitchFrame]
    crepe_frames: list[PitchFrame]
    proposals: list[CrepeRecoveryEvidence]


class CrepeRecoveryDatasetResponse(BaseModel):
    recording_count: int
    extracted_recording_count: int
    fast_recording_count: int
    locked_failure_count: int
    locked_cases_changed: int
    changed_fast_count: int
    changed_control_count: int
    control_regressions: int
    sustained_control_changes: int
    new_octave_errors: int
    extra_notes_delta: int
    substitutions_delta: int
    monophonic_failures: int
    production_preservation_failures: int
    listening_gate_open: bool
    listening_counts: dict[str, int]
    recordings: list[CrepeRecoveryComparisonSummary]


class CrepeRecoveryListeningJudgmentRequest(BaseModel):
    recording_id: str
    evaluation_id: str
    candidate_version: str
    choice: Literal["A_BETTER", "E_BETTER", "SAME", "NEITHER"]


class CrepeRecoveryListeningJudgment(BaseModel):
    id: str
    created_at: datetime
    recording_id: str
    evaluation_id: str
    candidate_version: str
    choice: Literal["A_BETTER", "E_BETTER", "SAME", "NEITHER"]


class BatchDatasetFilter(BaseModel):
    reference_id: str | None = None
    category: str | None = None
    recording_ids: list[str] = Field(default_factory=list)


class BatchDatasetItem(BaseModel):
    recording_id: str
    analysis_id: str
    evaluation_id: str
    recorded_at: datetime
    reference_id: str
    reference_name: str
    category: str
    latest_metrics: EvaluationMetrics
    octave_diagnostics: list[OctaveDiagnostic]


class BatchDatasetResponse(BaseModel):
    recording_count: int
    reference_count: int
    categories: list[str]
    current_defaults: MelodySettings
    recordings: list[BatchDatasetItem]


class NamedCleanerConfiguration(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    settings: MelodySettings


class ParameterSweep(BaseModel):
    base_settings: MelodySettings
    values: dict[str, list[float]]


class BatchExperimentRequest(BaseModel):
    dataset_filter: BatchDatasetFilter = Field(default_factory=BatchDatasetFilter)
    candidates: list[NamedCleanerConfiguration] = Field(default_factory=list, max_length=50)
    sweep: ParameterSweep | None = None


class BatchAggregateMetrics(BaseModel):
    recording_count: int
    average_melody_match: float
    median_melody_match: float
    melody_match_standard_deviation: float
    average_normalized_pitch: float
    average_interval: float
    average_sequence: float
    average_segmentation: float
    average_duration: float
    total_extra_notes: int
    total_missing_notes: int
    total_substitutions: int


class BatchRecordingResult(BaseModel):
    recording_id: str
    analysis_id: str
    reference_id: str
    reference_name: str
    category: str
    metrics: EvaluationMetrics
    detected_notes: list[DetectedNote]
    alignment: list[AlignmentEntry]
    segmentation_issues: list[SegmentationIssue]
    octave_diagnostics: list[OctaveDiagnostic]


class BatchRegressionEntry(BaseModel):
    recording_id: str
    reference_id: str
    reference_name: str
    category: str
    baseline_score: float
    candidate_score: float
    difference: float


class BatchRegressionComparison(BaseModel):
    improved: int
    unchanged: int
    regressed: int
    largest_improvements: list[BatchRegressionEntry]
    largest_regressions: list[BatchRegressionEntry]


class BatchConfigurationResult(BaseModel):
    id: str
    name: str
    settings: MelodySettings
    aggregate: BatchAggregateMetrics
    per_category: dict[str, BatchAggregateMetrics]
    per_recording: list[BatchRecordingResult]
    comparison_to_defaults: BatchRegressionComparison | None = None


class BatchDatasetSnapshot(BaseModel):
    recording_id: str
    analysis_id: str
    reference_id: str


class BatchExperiment(BaseModel):
    id: str
    created_at: datetime
    cleaner_version: str
    evaluator_weights: EvaluationWeights
    code_version: str | None = None
    dataset: list[BatchDatasetSnapshot]
    baseline: MelodySettings
    configurations: list[BatchConfigurationResult]


class BatchExperimentSummary(BaseModel):
    id: str
    created_at: datetime
    recording_count: int
    configuration_count: int
    top_configuration_name: str
    top_average_melody_match: float


class ValidationQuality(BaseModel):
    accepted: bool
    reasons: list[str]
    duration_seconds: float
    expected_duration_seconds: float
    voiced_ratio: float
    confident_frame_count: int
    peak_rms: float


class ValidationTask(BaseModel):
    id: str
    category: str
    reference_id: str
    reference_name: str
    status: Literal["pending", "accepted"] = "pending"
    recording_id: str | None = None
    evaluation_id: str | None = None


class ValidationClassification(BaseModel):
    recording_id: str
    reference_id: str
    reference_name: str
    category: str
    score: float
    classification: Literal[
        "CLEAN",
        "LIKELY_HUMAN_PERFORMANCE_MISMATCH",
        "LIKELY_TRANSCRIPTION_OR_CLEANER_FAILURE",
        "AMBIGUOUS",
    ]
    reason: str


class ValidationFinalReport(BaseModel):
    experiment_id: str
    total_recordings: int
    conservative_recordings: int
    category_counts: dict[str, int]
    full_aggregate: BatchAggregateMetrics
    conservative_aggregate: BatchAggregateMetrics
    full_per_category: dict[str, BatchAggregateMetrics]
    conservative_per_category: dict[str, BatchAggregateMetrics]
    classifications: list[ValidationClassification]
    likely_human_mismatches: int
    likely_algorithm_failures: int
    ambiguous_low_scores: int
    status: Literal["PASS", "FAIL"]
    decision_reasons: list[str]


class ValidationSession(BaseModel):
    id: str
    created_at: datetime
    updated_at: datetime
    status: Literal["active", "complete"]
    target_per_category: int
    initial_recording_count: int
    initial_category_counts: dict[str, int]
    plan: list[ValidationTask]
    current_index: int = 0
    rejected_attempts: int = 0
    final_report: ValidationFinalReport | None = None


class ValidationRecordingResponse(BaseModel):
    accepted: bool
    quality: ValidationQuality
    session: ValidationSession
    evaluation: EvaluationRunDetail | None = None
