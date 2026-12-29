import math
from collections import defaultdict
from statistics import median

import librosa

from app.config import MelodyConfig
from app.evaluation import evaluate_notes, evaluation_weights_from_environment, notes_to_midi_transcription
from app.hybrid import build_hybrid_detail
from app.melody import clean_pitch_frames
from app.models import (
    EvaluationRunDetail,
    ExtractorAnalysis,
    ExtractorComparisonDetail,
    ExtractorComparisonSummary,
    ExtractorDatasetResponse,
    ExtractorListeningJudgment,
    ExtractorSettings,
    LockedPitchEvidence,
    PitchEvidenceSummary,
    PitchFrame,
)
from app.note_timeline import validate_monophonic_notes
from app.pitch_extractors import CrepeExtractorConfig, TorchCrepePitchExtractor
from app.storage import EvaluationRepository, StoredRunNotFoundError


def _settings(config: CrepeExtractorConfig, version: str) -> ExtractorSettings:
    return ExtractorSettings(
        version=version,
        sample_rate=config.sample_rate,
        hop_length=config.hop_length,
        frame_length=config.frame_length,
        fmin_hz=config.fmin_hz,
        fmax_hz=config.fmax_hz,
        model=config.model,
        decoder=config.decoder,
        periodicity_filter_frames=config.periodicity_filter_frames,
        periodicity_threshold=config.periodicity_threshold,
    )


def run_crepe_extraction(
    repository: EvaluationRepository,
    config: CrepeExtractorConfig | None = None,
    *,
    force: bool = False,
) -> int:
    config = config or CrepeExtractorConfig()
    extractor = TorchCrepePitchExtractor(config)
    effective_settings = _settings(config, extractor.version)
    existing = {item.recording_id: item for item in repository.list_extractor_analyses()}
    processed = 0
    seen = set()
    for run in repository.list_runs():
        if run.recording_id in seen:
            continue
        seen.add(run.recording_id)
        cached = existing.get(run.recording_id)
        if (
            not force
            and cached is not None
            and cached.analysis_id == run.analysis_id
            and cached.settings.model == effective_settings.model
            and cached.settings.decoder == effective_settings.decoder
            and cached.settings.sample_rate == effective_settings.sample_rate
            and cached.settings.hop_length == effective_settings.hop_length
        ):
            continue
        samples, sample_rate = librosa.load(
            repository.normalized_audio_path(run.recording_id, run.analysis_id),
            sr=None,
            mono=True,
        )
        frames = extractor.extract(samples, sample_rate)
        repository.save_extractor_analysis(
            run.recording_id, run.analysis_id, effective_settings, frames
        )
        processed += 1
    return processed


def threshold_crepe_frames(
    frames: list[PitchFrame], threshold: float
) -> list[PitchFrame]:
    return [
        frame.model_copy(
            update={
                "voiced": frame.midi is not None
                and frame.voiced_probability >= threshold
            }
        )
        for frame in frames
    ]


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


def _longest_run(frames: list[PitchFrame], frame_seconds: float) -> int:
    longest = 0
    current = 0
    previous_time = None
    for frame in frames:
        if previous_time is not None and frame.time_seconds - previous_time > frame_seconds * 1.5:
            current = 0
        current += 1
        longest = max(longest, current)
        previous_time = frame.time_seconds
    return longest


def _infer_timed_transposition(
    reference_notes: list[int],
    reference_durations: list[float],
    frames: list[PitchFrame],
    active_start: float,
    active_end: float,
    config: MelodyConfig,
) -> int:
    total_duration = sum(reference_durations)
    cumulative = [0.0]
    for duration in reference_durations:
        cumulative.append(cumulative[-1] + duration / total_duration)
    offsets = []
    active_duration = max(0.001, active_end - active_start)
    for frame in frames:
        if (
            not frame.voiced
            or frame.midi is None
            or frame.voiced_probability < config.voiced_probability_threshold
            or not active_start <= frame.time_seconds <= active_end
        ):
            continue
        position = (frame.time_seconds - active_start) / active_duration
        index = next(
            (
                candidate
                for candidate in range(len(reference_notes))
                if cumulative[candidate] <= position <= cumulative[candidate + 1]
            ),
            len(reference_notes) - 1,
        )
        offsets.append(frame.midi - reference_notes[index])
    if not offsets:
        return 0
    return max(
        range(-36, 37),
        key=lambda candidate: (
            sum(
                abs(offset - candidate) <= config.pitch_tolerance_semitones
                for offset in offsets
            ),
            -sum(min(abs(offset - candidate), 6) for offset in offsets),
            -abs(candidate),
        ),
    )


def _active_span(frames: list[PitchFrame]) -> tuple[float, float]:
    threshold = max((frame.rms for frame in frames), default=0) * 0.1
    active = [frame.time_seconds for frame in frames if frame.rms > threshold]
    if not active:
        return 0.0, frames[-1].time_seconds if frames else 0.0
    return min(active), max(active)


def _evidence_summary(
    frames: list[PitchFrame],
    notes,
    detail: EvaluationRunDetail,
    evaluation_details,
    config: MelodyConfig,
) -> PitchEvidenceSummary:
    active_start, active_end = _active_span(frames)
    active_span = max(0.001, active_end - active_start)
    active_threshold = max((frame.rms for frame in frames), default=0) * 0.1
    active_frames = [frame for frame in frames if frame.rms > active_threshold]
    confident = [frame for frame in active_frames if frame.voiced and frame.midi is not None]
    unstable = sum(
        abs(right.midi - left.midi) > 1.5
        for left, right in zip(confident, confident[1:])
        if left.midi is not None and right.midi is not None
    )
    expected = {
        pitch + evaluation_details.metrics.transposition_semitones
        for pitch in detail.evaluation.result.reference.notes
    }
    stable_frames = max(
        1,
        math.ceil(
            config.stable_pitch_duration_seconds
            / (config.hop_length / config.sample_rate)
        ),
    )
    present = 0
    for pitch in expected:
        matching = [
            frame
            for frame in confident
            if frame.midi is not None
            and abs(frame.midi - pitch) <= config.pitch_tolerance_semitones
        ]
        if _longest_run(matching, config.hop_length / config.sample_rate) >= stable_frames:
            present += 1
    coverage = _union_duration(
        [(note.start_seconds, note.end_seconds) for note in notes]
    ) / active_span
    attack_delay = (notes[0].start_seconds - active_start) * 1000 if notes else active_span * 1000
    release_gap = (active_end - notes[-1].end_seconds) * 1000 if notes else active_span * 1000
    return PitchEvidenceSummary(
        frame_count=len(frames),
        temporal_resolution_ms=round(config.hop_length / config.sample_rate * 1000, 2),
        voiced_continuity=round(len(confident) / max(1, len(active_frames)), 3),
        median_periodicity=round(
            median(frame.voiced_probability for frame in active_frames)
            if active_frames
            else 0,
            3,
        ),
        unstable_f0_jumps=unstable,
        activity_coverage=round(min(1.0, coverage), 3),
        attack_delay_ms=round(attack_delay, 1),
        release_gap_ms=round(release_gap, 1),
        expected_pitch_identities=len(expected),
        identities_present=present,
        missing_pitch_identities=len(expected) - present,
        octave_errors=len(evaluation_details.octave_diagnostics),
        semitone_errors=evaluation_details.metrics.substitutions,
    )


def _locked_evidence(
    detail: EvaluationRunDetail,
    crepe_frames: list[PitchFrame],
    production_config: MelodyConfig,
    crepe_config: MelodyConfig,
) -> list[LockedPitchEvidence]:
    reference = detail.evaluation.result.reference
    active_start, active_end = _active_span(detail.analysis.pyin_frames)
    active_duration = max(0.001, active_end - active_start)
    total_reference_duration = sum(reference.durations)
    crepe_frame_seconds = crepe_config.hop_length / crepe_config.sample_rate
    crepe_stable_frames = max(
        1,
        math.ceil(
            crepe_config.stable_pitch_duration_seconds / crepe_frame_seconds
        ),
    )
    pyin_frame_seconds = production_config.hop_length / production_config.sample_rate
    pyin_stable_frames = max(
        1,
        math.ceil(
            production_config.stable_pitch_duration_seconds / pyin_frame_seconds
        ),
    )
    transposition = _infer_timed_transposition(
        reference.notes,
        reference.durations,
        detail.analysis.pyin_frames,
        active_start,
        active_end,
        production_config,
    )
    results = []
    for index, reference_pitch in enumerate(reference.notes):
        expected_pitch = reference_pitch + transposition
        start_fraction = sum(reference.durations[:index]) / total_reference_duration
        end_fraction = sum(reference.durations[: index + 1]) / total_reference_duration
        expected_start = active_start + start_fraction * active_duration
        expected_end = active_start + end_fraction * active_duration
        pyin_matching = [
            frame
            for frame in detail.analysis.pyin_frames
            if frame.voiced
            and frame.midi is not None
            and frame.voiced_probability
            >= production_config.voiced_probability_threshold
            and expected_start - 0.05 <= frame.time_seconds <= expected_end + 0.05
            and abs(frame.midi - expected_pitch)
            <= production_config.pitch_tolerance_semitones
        ]
        if _longest_run(pyin_matching, pyin_frame_seconds) >= pyin_stable_frames:
            continue
        matching_global = [
            frame
            for frame in crepe_frames
            if frame.voiced
            and frame.midi is not None
            and abs(frame.midi - expected_pitch)
            <= crepe_config.pitch_tolerance_semitones
        ]
        matching_aligned = [
            frame
            for frame in matching_global
            if expected_start - 0.05 <= frame.time_seconds <= expected_end + 0.05
        ]
        global_run = _longest_run(matching_global, crepe_frame_seconds)
        aligned_run = _longest_run(matching_aligned, crepe_frame_seconds)
        periodicities = [frame.voiced_probability for frame in matching_aligned]
        results.append(
            LockedPitchEvidence(
                reference_index=index,
                expected_pitch=expected_pitch,
                expected_start_seconds=round(expected_start, 3),
                expected_end_seconds=round(expected_end, 3),
                stable_evidence_present=global_run >= crepe_stable_frames,
                temporally_aligned=aligned_run >= crepe_stable_frames,
                strong_enough_for_note=aligned_run >= crepe_stable_frames,
                supporting_frames=len(matching_aligned),
                longest_stable_run_frames=aligned_run,
                maximum_periodicity=round(max(periodicities), 3) if periodicities else 0,
                median_periodicity=round(median(periodicities), 3) if periodicities else 0,
            )
        )
    return results


def build_extractor_detail(
    detail: EvaluationRunDetail,
    analysis: ExtractorAnalysis,
    threshold: float,
    judgment: ExtractorListeningJudgment | None = None,
) -> ExtractorComparisonDetail:
    production_config = MelodyConfig.from_settings(detail.evaluation.settings)
    crepe_extractor_config = CrepeExtractorConfig(
        sample_rate=analysis.settings.sample_rate,
        hop_length=analysis.settings.hop_length,
        frame_length=analysis.settings.frame_length,
        fmin_hz=analysis.settings.fmin_hz,
        fmax_hz=analysis.settings.fmax_hz,
        model=analysis.settings.model,
        decoder=analysis.settings.decoder,
        periodicity_filter_frames=analysis.settings.periodicity_filter_frames,
        periodicity_threshold=threshold,
    )
    crepe_config = crepe_extractor_config.cleaner_config(production_config)
    crepe_frames = threshold_crepe_frames(analysis.frames, threshold)
    pyin_notes = clean_pitch_frames(detail.analysis.pyin_frames, production_config)
    crepe_notes = clean_pitch_frames(crepe_frames, crepe_config)
    validate_monophonic_notes(pyin_notes)
    validate_monophonic_notes(crepe_notes)
    reference = detail.evaluation.result.reference
    weights = evaluation_weights_from_environment()
    pyin_details = evaluate_notes(reference, pyin_notes, weights)
    crepe_details = evaluate_notes(reference, crepe_notes, weights)
    locked = (
        reference.category == "fast"
        and build_hybrid_detail(detail).summary.missing_pyin_pitch_out_of_scope
    )
    locked_evidence = (
        _locked_evidence(
            detail,
            crepe_frames,
            production_config,
            crepe_config,
        )
        if locked
        else []
    )
    summary = ExtractorComparisonSummary(
        recording_id=detail.recording.id,
        evaluation_id=detail.evaluation.id,
        recorded_at=detail.recording.created_at,
        reference_id=reference.id,
        reference_name=reference.name,
        category=reference.category,
        locked_missing_pyin_pitch=locked,
        pyin_note_count=len(pyin_notes),
        crepe_note_count=len(crepe_notes),
        pyin_metrics=pyin_details.metrics,
        crepe_metrics=crepe_details.metrics,
        pyin_evidence=_evidence_summary(
            detail.analysis.pyin_frames,
            pyin_notes,
            detail,
            pyin_details,
            production_config,
        ),
        crepe_evidence=_evidence_summary(
            crepe_frames, crepe_notes, detail, crepe_details, crepe_config
        ),
        locked_pitches_recovered=sum(
            item.strong_enough_for_note for item in locked_evidence
        ),
        locked_pitches_total=len(locked_evidence),
        listening_choice=judgment.choice if judgment else None,
    )
    return ExtractorComparisonDetail(
        summary=summary,
        audio_url=detail.audio_url,
        pyin_clean_melody=notes_to_midi_transcription(
            pyin_notes, "production-pyin-clean-v2.mid"
        ),
        crepe_clean_melody=notes_to_midi_transcription(
            crepe_notes, "crepe-clean-v2-experimental.mid"
        ),
        pyin_frames=detail.analysis.pyin_frames,
        crepe_frames=crepe_frames,
        locked_pitch_evidence=locked_evidence,
    )


def load_extractor_dataset(
    repository: EvaluationRepository, threshold: float = 0.21
) -> ExtractorDatasetResponse:
    analyses = {item.recording_id: item for item in repository.list_extractor_analyses()}
    judgments = {
        item.recording_id: item for item in repository.list_extractor_judgments()
    }
    summaries = []
    seen = set()
    total_recordings = 0
    for run in repository.list_runs():
        if run.recording_id in seen:
            continue
        seen.add(run.recording_id)
        total_recordings += 1
        analysis = analyses.get(run.recording_id)
        if analysis is None or analysis.analysis_id != run.analysis_id:
            continue
        detail = repository.detail(repository.get_evaluation(run.id))
        summaries.append(
            build_extractor_detail(
                detail, analysis, threshold, judgments.get(run.recording_id)
            ).summary
        )
    counts = defaultdict(int)
    for judgment in judgments.values():
        counts[judgment.choice] += 1
    settings = None
    if analyses:
        first = next(iter(analyses.values())).settings
        settings = first.model_copy(update={"periodicity_threshold": threshold})
    return ExtractorDatasetResponse(
        recording_count=total_recordings,
        extracted_recording_count=len(summaries),
        fast_recording_count=sum(item.category == "fast" for item in summaries),
        sustained_control_count=sum(
            item.category == "sustained" for item in summaries
        ),
        locked_failure_count=sum(
            item.locked_missing_pyin_pitch for item in summaries
        ),
        locked_failures_with_stable_crepe_evidence=sum(
            item.locked_missing_pyin_pitch and item.locked_pitches_recovered > 0
            for item in summaries
        ),
        settings=settings,
        listening_counts=dict(counts),
        recordings=summaries,
    )


def get_extractor_detail(
    repository: EvaluationRepository,
    recording_id: str,
    threshold: float = 0.21,
) -> ExtractorComparisonDetail:
    run = next(
        (item for item in repository.list_runs() if item.recording_id == recording_id),
        None,
    )
    if run is None:
        raise StoredRunNotFoundError(recording_id)
    analysis = repository.get_extractor_analysis(recording_id)
    if analysis.analysis_id != run.analysis_id:
        raise StoredRunNotFoundError(f"Stale CREPE analysis for {recording_id}")
    judgment = next(
        (
            item
            for item in repository.list_extractor_judgments()
            if item.recording_id == recording_id
        ),
        None,
    )
    return build_extractor_detail(
        repository.detail(repository.get_evaluation(run.id)),
        analysis,
        threshold,
        judgment,
    )
