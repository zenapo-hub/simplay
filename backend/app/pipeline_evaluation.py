from collections import defaultdict

from app.config import MelodyConfig
from app.evaluation import evaluate_notes, evaluation_weights_from_environment, notes_to_midi_transcription
from app.melody import clean_pitch_frames
from app.models import (
    DetectedNote,
    EvaluationRunDetail,
    PipelineComparisonDetail,
    PipelineComparisonSummary,
    PipelineDatasetResponse,
    PipelineListeningJudgment,
    PipelineSignals,
)
from app.storage import EvaluationRepository

ONSET_CLUSTER_SECONDS = 0.06
MIN_NOTE_SECONDS = 0.04
FRAGMENT_MERGE_SECONDS = 0.06


def _copy_note(note: DetectedNote, start: float | None = None, end: float | None = None) -> DetectedNote:
    start_seconds = note.start_seconds if start is None else start
    end_seconds = note.end_seconds if end is None else end
    return note.model_copy(
        update={
            "start_seconds": round(start_seconds, 3),
            "end_seconds": round(end_seconds, 3),
            "duration_seconds": round(end_seconds - start_seconds, 3),
        }
    )


def basic_pitch_monophonic_candidate(raw_notes: list[DetectedNote]) -> list[DetectedNote]:
    """Select a deterministic melody line using only emitted Basic Pitch events."""
    usable = sorted(
        (note for note in raw_notes if note.end_seconds - note.start_seconds >= MIN_NOTE_SECONDS),
        key=lambda note: (note.start_seconds, note.pitch, -note.duration_seconds, -note.velocity),
    )
    onset_groups: list[list[DetectedNote]] = []
    for note in usable:
        if not onset_groups or note.start_seconds - onset_groups[-1][0].start_seconds > ONSET_CLUSTER_SECONDS:
            onset_groups.append([note])
        else:
            onset_groups[-1].append(note)

    selected: list[DetectedNote] = []
    for group in onset_groups:
        previous_pitch = selected[-1].pitch if selected else None

        def rank(note: DetectedNote) -> tuple[float, ...]:
            continuity = abs(note.pitch - previous_pitch) if previous_pitch is not None else 0
            large_jump = 1 if previous_pitch is not None and continuity > 12 else 0
            return (large_jump, continuity, note.pitch, -note.duration_seconds, -note.velocity)

        chosen = min(group, key=rank)
        if selected and chosen.pitch == selected[-1].pitch and chosen.start_seconds - selected[-1].end_seconds <= FRAGMENT_MERGE_SECONDS:
            selected[-1] = _copy_note(selected[-1], end=max(selected[-1].end_seconds, chosen.end_seconds))
            continue
        selected.append(_copy_note(chosen))

    monophonic: list[DetectedNote] = []
    for note in selected:
        if monophonic and note.start_seconds < monophonic[-1].end_seconds:
            trimmed = _copy_note(monophonic[-1], end=note.start_seconds)
            if trimmed.duration_seconds >= MIN_NOTE_SECONDS:
                monophonic[-1] = trimmed
            else:
                monophonic.pop()
        if note.duration_seconds >= MIN_NOTE_SECONDS:
            monophonic.append(note)
    return monophonic


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    end = 0.0
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        if start >= end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = max(end, stop)
    return total


def _overlap_duration(notes: list[DetectedNote]) -> float:
    points = sorted({value for note in notes for value in (note.start_seconds, note.end_seconds)})
    return sum(
        stop - start
        for start, stop in zip(points, points[1:])
        if sum(note.start_seconds < stop and note.end_seconds > start for note in notes) > 1
    )


def _harmonic_density(notes: list[DetectedNote]) -> float:
    if not notes:
        return 0.0
    harmonics = 0
    for index, note in enumerate(notes):
        if any(
            abs(note.pitch - other.pitch) >= 12
            and note.start_seconds < other.end_seconds
            and note.end_seconds > other.start_seconds
            for other in notes[:index]
        ):
            harmonics += 1
    return harmonics / len(notes)


def _signals(detail: EvaluationRunDetail, production: list[DetectedNote], candidate: list[DetectedNote]) -> PipelineSignals:
    frames = detail.analysis.pyin_frames
    raw_basic = detail.analysis.basic_pitch.notes
    duration = max(
        [frame.time_seconds for frame in frames]
        + [note.end_seconds for note in raw_basic]
        + [note.end_seconds for note in production]
        + [0.001]
    )
    active_threshold = max((frame.rms for frame in frames), default=0) * 0.1
    active = [frame for frame in frames if frame.rms > active_threshold]
    confident = [
        frame for frame in active
        if frame.midi is not None
        and frame.voiced_probability >= detail.evaluation.settings.voiced_probability_threshold
    ]
    phrase_start = min((frame.time_seconds for frame in active), default=0)
    phrase_end = max((frame.time_seconds for frame in active), default=duration)
    phrase_span = max(0.001, phrase_end - phrase_start)

    def gap_ratio(notes: list[DetectedNote]) -> float:
        if len(notes) < 2:
            return 1.0 if not notes else 0.0
        gaps = sum(max(0, right.start_seconds - left.end_seconds) for left, right in zip(notes, notes[1:]))
        return min(1.0, gaps / phrase_span)

    def coverage(notes: list[DetectedNote]) -> float:
        return min(1.0, _union_duration([(note.start_seconds, note.end_seconds) for note in notes]) / phrase_span)

    onset_count = sum(frame.onset_strength >= detail.evaluation.settings.repeated_note_onset_threshold for frame in frames)
    return PipelineSignals(
        duration_seconds=round(duration, 3),
        production_note_density=round(len(production) / duration, 3),
        basic_note_density=round(len(candidate) / duration, 3),
        onset_density=round(onset_count / duration, 3),
        average_production_note_duration=round(sum(note.duration_seconds for note in production) / max(1, len(production)), 3),
        average_basic_note_duration=round(sum(note.duration_seconds for note in candidate) / max(1, len(candidate)), 3),
        pyin_confidence_continuity=round(len(confident) / max(1, len(active)), 3),
        pyin_gap_ratio=round(gap_ratio(production), 3),
        basic_pitch_polyphony_ratio=round(_overlap_duration(raw_basic) / duration, 3),
        basic_pitch_harmonic_density=round(_harmonic_density(raw_basic), 3),
        production_activity_coverage=round(coverage(production), 3),
        basic_activity_coverage=round(coverage(candidate), 3),
    )


def _production_limiting_stage(detail: EvaluationRunDetail, metrics, signals: PipelineSignals):
    if metrics.melody_match >= 85:
        return None
    if not detail.analysis.pyin_frames or signals.pyin_confidence_continuity < 0.08:
        return "PYIN_PITCH_MISSING"
    if metrics.missing_notes and signals.pyin_confidence_continuity < 0.35:
        return "PYIN_PITCH_MISSING"
    if detail.evaluation.result.segmentation_issues:
        if any(issue.type == "MERGED_REPEATED_NOTES" for issue in detail.evaluation.result.segmentation_issues):
            return "REPEATED_NOTE_ERROR"
        return "PYIN_SEGMENTATION"
    if signals.pyin_gap_ratio > 0.2 and signals.production_activity_coverage < 0.7:
        return "PYIN_CONFIDENCE_CLIPPING"
    if metrics.missing_notes:
        return "PYIN_PITCH_MISSING"
    if metrics.substitutions or metrics.extra_notes:
        return "PYIN_SEGMENTATION"
    if signals.production_activity_coverage < 0.7:
        return "TIMING_BOUNDARY_ERROR"
    return "OTHER"


def _basic_limiting_stage(metrics, signals: PipelineSignals):
    if metrics.melody_match >= 85:
        return None
    if signals.basic_pitch_harmonic_density > 0.1:
        return "BASIC_PITCH_HARMONIC"
    if metrics.extra_notes or metrics.missing_notes:
        return "BASIC_PITCH_FRAGMENTATION"
    if metrics.substitutions:
        return "BASIC_PITCH_WRONG_MELODY_LINE"
    if signals.basic_activity_coverage < 0.7:
        return "TIMING_BOUNDARY_ERROR"
    return "OTHER"


def build_pipeline_detail(
    detail: EvaluationRunDetail,
    judgment: PipelineListeningJudgment | None = None,
) -> PipelineComparisonDetail:
    config = MelodyConfig.from_settings(detail.evaluation.settings)
    production = clean_pitch_frames(detail.analysis.pyin_frames, config)
    candidate = basic_pitch_monophonic_candidate(detail.analysis.basic_pitch.notes)
    reference = detail.evaluation.result.reference
    weights = evaluation_weights_from_environment()
    production_details = evaluate_notes(reference, production, weights)
    candidate_details = evaluate_notes(reference, candidate, weights)
    signals = _signals(detail, production, candidate)
    production_stage = _production_limiting_stage(
        detail, production_details.metrics, signals
    )
    basic_stage = _basic_limiting_stage(candidate_details.metrics, signals)
    summary = PipelineComparisonSummary(
        recording_id=detail.recording.id,
        evaluation_id=detail.evaluation.id,
        recorded_at=detail.recording.created_at,
        reference_id=reference.id,
        reference_name=reference.name,
        category=reference.category,
        production_note_count=len(production),
        basic_raw_note_count=len(detail.analysis.basic_pitch.notes),
        basic_candidate_note_count=len(candidate),
        production_metrics=production_details.metrics,
        basic_candidate_metrics=candidate_details.metrics,
        signals=signals,
        first_limiting_stage=production_stage or basic_stage,
        production_limiting_stage=production_stage,
        basic_limiting_stage=basic_stage,
        listening_choice=judgment.choice if judgment else None,
    )
    return PipelineComparisonDetail(
        summary=summary,
        audio_url=detail.audio_url,
        production_clean_melody=notes_to_midi_transcription(production, "production-clean-v2.mid"),
        basic_pitch_raw=detail.analysis.basic_pitch,
        basic_pitch_candidate=notes_to_midi_transcription(candidate, "basic-pitch-monophonic-experimental.mid"),
        pyin_frames=detail.analysis.pyin_frames,
    )


def load_pipeline_dataset(repository: EvaluationRepository) -> PipelineDatasetResponse:
    judgments = {item.recording_id: item for item in repository.list_pipeline_judgments()}
    summaries = []
    seen = set()
    for run in repository.list_runs():
        if run.recording_id in seen:
            continue
        seen.add(run.recording_id)
        detail = repository.detail(repository.get_evaluation(run.id))
        summaries.append(build_pipeline_detail(detail, judgments.get(run.recording_id)).summary)
    counts = defaultdict(int)
    for judgment in judgments.values():
        counts[judgment.choice] += 1
    return PipelineDatasetResponse(
        recording_count=len(summaries),
        fast_recording_count=sum(item.category == "fast" for item in summaries),
        control_recording_count=sum(item.category == "sustained" for item in summaries),
        listening_counts=dict(counts),
        recordings=summaries,
    )
