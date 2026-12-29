import math
from collections import defaultdict

from app.config import MelodyConfig
from app.evaluation import evaluate_notes, evaluation_weights_from_environment, notes_to_midi_transcription
from app.melody import clean_pitch_frames
from app.models import (
    DetectedNote,
    EvaluationRunDetail,
    HybridChangeEvidence,
    HybridComparisonDetail,
    HybridComparisonSummary,
    HybridDatasetResponse,
    HybridListeningJudgment,
    PitchFrame,
)
from app.note_timeline import validate_monophonic_notes
from app.pipeline_evaluation import build_pipeline_detail
from app.storage import EvaluationRepository

MAX_ATTACK_LOOKBACK_SECONDS = 0.25
MAX_TRANSITION_GAP_SECONDS = 0.25
BOUNDARY_CONTEXT_SECONDS = 0.15
MIN_PYIN_SUPPORTING_FRAMES = 2
MIN_REPEATED_SEGMENT_SECONDS = 0.08
BASIC_EVENT_DEDUP_SECONDS = 0.06


def _pitch_support(
    frames: list[PitchFrame], pitch: int, start: float, end: float, tolerance: float
) -> list[PitchFrame]:
    return [
        frame
        for frame in frames
        if start <= frame.time_seconds <= end
        and frame.midi is not None
        and abs(frame.midi - pitch) <= max(0.75, tolerance)
    ]


def _has_activity(frames: list[PitchFrame], time: float) -> bool:
    peak = max((frame.rms for frame in frames), default=0)
    return peak > 0 and any(
        abs(frame.time_seconds - time) <= 0.04 and frame.rms >= peak * 0.1
        for frame in frames
    )


def _deduplicated_basic_starts(notes: list[DetectedNote]) -> list[float]:
    starts = sorted(note.start_seconds for note in notes)
    deduplicated = []
    for start in starts:
        if not deduplicated or start - deduplicated[-1] > BASIC_EVENT_DEDUP_SECONDS:
            deduplicated.append(start)
    return deduplicated


def hybrid_secondary_signal_candidate(
    frames: list[PitchFrame],
    basic_pitch_notes: list[DetectedNote],
    production: list[DetectedNote],
    config: MelodyConfig,
    *,
    missing_pyin_pitch: bool = False,
    allow_repeated_splits: bool = False,
) -> tuple[list[DetectedNote], list[HybridChangeEvidence]]:
    if missing_pyin_pitch or not production:
        return [note.model_copy(deep=True) for note in production], []

    basic_starts = _deduplicated_basic_starts(basic_pitch_notes)
    repaired = [note.model_copy(deep=True) for note in production]
    changes: list[HybridChangeEvidence] = []

    for index, note in enumerate(repaired):
        earliest = max(0, note.start_seconds - MAX_ATTACK_LOOKBACK_SECONDS)
        candidates = [
            start
            for start in basic_starts
            if earliest <= start < note.start_seconds - 0.015
        ]
        if not candidates:
            continue
        boundary = max(candidates)
        right_support = _pitch_support(
            frames,
            note.pitch,
            boundary,
            boundary + BOUNDARY_CONTEXT_SECONDS,
            config.pitch_tolerance_semitones,
        )
        if len(right_support) < MIN_PYIN_SUPPORTING_FRAMES or not _has_activity(frames, boundary):
            continue

        previous = repaired[index - 1] if index else None
        if previous is not None:
            gap = note.start_seconds - previous.end_seconds
            if gap < 0 or gap > MAX_TRANSITION_GAP_SECONDS:
                continue
            left_support = _pitch_support(
                frames,
                previous.pitch,
                boundary - BOUNDARY_CONTEXT_SECONDS,
                boundary,
                config.pitch_tolerance_semitones,
            )
            if len(left_support) < MIN_PYIN_SUPPORTING_FRAMES or boundary <= previous.start_seconds:
                continue
            before_end = previous.end_seconds
            previous.end_seconds = round(boundary, 3)
            previous.duration_seconds = round(previous.end_seconds - previous.start_seconds, 3)
            kind = "TRANSITION_BOUNDARY"
            reason = "Basic Pitch attack aligns adjacent pYIN-supported pitch regions"
        else:
            before_end = note.end_seconds
            kind = "ATTACK_BOUNDARY"
            reason = "Basic Pitch attack backtracks a low-confidence pYIN-supported phrase attack"

        before_start = note.start_seconds
        note.start_seconds = round(boundary, 3)
        note.duration_seconds = round(note.end_seconds - note.start_seconds, 3)
        changes.append(
            HybridChangeEvidence(
                kind=kind,
                note_index=index,
                pitch=note.pitch,
                basic_pitch_time=round(boundary, 3),
                pyin_supporting_frames=len(right_support),
                before_start=before_start,
                before_end=before_end,
                after_start=note.start_seconds,
                after_end=note.end_seconds,
                reason=reason,
            )
        )

    split_notes: list[DetectedNote] = []
    split_changes: list[HybridChangeEvidence] = []
    for note_index, note in enumerate(repaired):
        boundaries = []
        if not allow_repeated_splits:
            split_notes.append(note.model_copy(deep=True))
            continue
        minimum_segment_seconds = max(
            MIN_REPEATED_SEGMENT_SECONDS,
            config.repeated_note_min_interval_seconds * 0.75,
        )
        for boundary in basic_starts:
            if not (
                note.start_seconds + minimum_segment_seconds
                <= boundary
                <= note.end_seconds - minimum_segment_seconds
            ):
                continue
            before = _pitch_support(
                frames,
                note.pitch,
                boundary - BOUNDARY_CONTEXT_SECONDS,
                boundary,
                config.pitch_tolerance_semitones,
            )
            after = _pitch_support(
                frames,
                note.pitch,
                boundary,
                boundary + BOUNDARY_CONTEXT_SECONDS,
                config.pitch_tolerance_semitones,
            )
            nearby_onset = max(
                (
                    frame.onset_strength
                    for frame in frames
                    if abs(frame.time_seconds - boundary) <= 0.05
                ),
                default=0,
            )
            if (
                len(before) >= MIN_PYIN_SUPPORTING_FRAMES
                and len(after) >= MIN_PYIN_SUPPORTING_FRAMES
                and nearby_onset >= config.repeated_note_onset_threshold
                and _has_activity(frames, boundary)
            ):
                boundaries.append((boundary, len(before) + len(after)))

        if not boundaries:
            split_notes.append(note.model_copy(deep=True))
            continue

        segment_start = note.start_seconds
        for boundary, support_count in boundaries:
            segment = note.model_copy(
                update={
                    "start_seconds": round(segment_start, 3),
                    "end_seconds": round(boundary, 3),
                    "duration_seconds": round(boundary - segment_start, 3),
                    "boundary_reason": "onset",
                }
            )
            split_notes.append(segment)
            split_changes.append(
                HybridChangeEvidence(
                    kind="REPEATED_EVENT",
                    note_index=note_index,
                    pitch=note.pitch,
                    basic_pitch_time=round(boundary, 3),
                    pyin_supporting_frames=support_count,
                    before_start=note.start_seconds,
                    before_end=note.end_seconds,
                    after_start=segment.start_seconds,
                    after_end=segment.end_seconds,
                    reason="Basic Pitch attack splits continuous independently supported pYIN pitch evidence",
                )
            )
            segment_start = boundary
        split_notes.append(
            note.model_copy(
                update={
                    "start_seconds": round(segment_start, 3),
                    "duration_seconds": round(note.end_seconds - segment_start, 3),
                    "boundary_reason": "onset",
                }
            )
        )

    validate_monophonic_notes(split_notes)
    return split_notes, changes + split_changes


def _has_missing_pyin_pitch(detail: EvaluationRunDetail, evaluation_details) -> bool:
    config = MelodyConfig.from_settings(detail.evaluation.settings)
    frame_seconds = config.hop_length / config.sample_rate
    stable_frames = max(1, math.ceil(config.stable_pitch_duration_seconds / frame_seconds))
    transposition = evaluation_details.metrics.transposition_semitones
    for entry in evaluation_details.alignment:
        if entry.operation != "DELETION" or entry.reference_pitch is None:
            continue
        expected_pitch = entry.reference_pitch + transposition
        support = sum(
            frame.midi is not None
            and abs(frame.midi - expected_pitch) <= max(0.75, config.pitch_tolerance_semitones)
            for frame in detail.analysis.pyin_frames
        )
        if support < stable_frames:
            return True
    return False


def build_hybrid_detail(
    detail: EvaluationRunDetail,
    judgment: HybridListeningJudgment | None = None,
) -> HybridComparisonDetail:
    config = MelodyConfig.from_settings(detail.evaluation.settings)
    production = clean_pitch_frames(detail.analysis.pyin_frames, config)
    pipeline_detail = build_pipeline_detail(detail)
    production_stage = pipeline_detail.summary.production_limiting_stage
    reference = detail.evaluation.result.reference
    weights = evaluation_weights_from_environment()
    production_details = evaluate_notes(reference, production, weights)
    production_metrics = production_details.metrics
    missing_pyin_pitch = (
        production_stage == "PYIN_PITCH_MISSING"
        or _has_missing_pyin_pitch(detail, production_details)
    )
    signals = pipeline_detail.summary.signals
    eligible_fast_failure = reference.category == "fast" and (
        production_stage
        in {"PYIN_CONFIDENCE_CLIPPING", "PYIN_SEGMENTATION", "REPEATED_NOTE_ERROR"}
        or production_metrics.missing_notes > 0
        or (
            signals.pyin_gap_ratio > 0.2
            and signals.production_activity_coverage < 0.7
        )
    )
    hybrid, changes = hybrid_secondary_signal_candidate(
        detail.analysis.pyin_frames,
        detail.analysis.basic_pitch.notes,
        production,
        config,
        missing_pyin_pitch=missing_pyin_pitch or not eligible_fast_failure,
        allow_repeated_splits=production_stage == "REPEATED_NOTE_ERROR",
    )
    hybrid_metrics = evaluate_notes(reference, hybrid, weights).metrics
    production_pitches = [note.pitch for note in production]
    hybrid_pitches = [note.pitch for note in hybrid]
    summary = HybridComparisonSummary(
        recording_id=detail.recording.id,
        evaluation_id=detail.evaluation.id,
        recorded_at=detail.recording.created_at,
        reference_id=reference.id,
        reference_name=reference.name,
        category=reference.category,
        changed=hybrid != production,
        change_count=len(changes),
        production_note_count=len(production),
        hybrid_note_count=len(hybrid),
        note_identity_changed=set(production_pitches) != set(hybrid_pitches),
        note_count_changed=len(production) != len(hybrid),
        production_metrics=production_metrics,
        hybrid_metrics=hybrid_metrics,
        production_limiting_stage=production_stage,
        missing_pyin_pitch_out_of_scope=missing_pyin_pitch,
        listening_choice=judgment.choice if judgment else None,
    )
    return HybridComparisonDetail(
        summary=summary,
        audio_url=detail.audio_url,
        production_clean_melody=notes_to_midi_transcription(production, "production-clean-v2.mid"),
        hybrid_clean_melody=notes_to_midi_transcription(hybrid, "hybrid-secondary-signal-experimental.mid"),
        basic_pitch_raw=detail.analysis.basic_pitch,
        pyin_frames=detail.analysis.pyin_frames,
        changes=changes,
    )


def load_hybrid_dataset(repository: EvaluationRepository) -> HybridDatasetResponse:
    judgments = {item.recording_id: item for item in repository.list_hybrid_judgments()}
    summaries = []
    seen = set()
    for run in repository.list_runs():
        if run.recording_id in seen:
            continue
        seen.add(run.recording_id)
        detail = repository.detail(repository.get_evaluation(run.id))
        summaries.append(build_hybrid_detail(detail, judgments.get(run.recording_id)).summary)
    counts = defaultdict(int)
    for judgment in judgments.values():
        counts[judgment.choice] += 1
    return HybridDatasetResponse(
        recording_count=len(summaries),
        fast_recording_count=sum(item.category == "fast" for item in summaries),
        changed_fast_count=sum(item.category == "fast" and item.changed for item in summaries),
        changed_control_count=sum(item.category != "fast" and item.changed for item in summaries),
        missing_pyin_pitch_out_of_scope=sum(
            item.category == "fast" and item.missing_pyin_pitch_out_of_scope
            for item in summaries
        ),
        listening_counts=dict(counts),
        recordings=summaries,
    )
