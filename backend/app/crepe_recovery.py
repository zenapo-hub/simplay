import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from app.config import MelodyConfig
from app.evaluation import evaluate_notes, evaluation_weights_from_environment, notes_to_midi_transcription
from app.extractor_evaluation import threshold_crepe_frames
from app.hybrid import build_hybrid_detail
from app.melody import clean_pitch_frames
from app.models import (
    CrepeRecoveryComparisonDetail,
    CrepeRecoveryComparisonSummary,
    CrepeRecoveryDatasetResponse,
    CrepeRecoveryEvidence,
    CrepeRecoveryListeningJudgment,
    CrepeRecoverySettings,
    DetectedNote,
    EvaluationRunDetail,
    ExtractorAnalysis,
    PitchFrame,
)
from app.note_timeline import inspect_monophonic_notes, validate_monophonic_notes
from app.pitch_extractors import CrepeExtractorConfig
from app.storage import EvaluationRepository, StoredRunNotFoundError


@dataclass(frozen=True)
class RecoveryConfig:
    version: str = "crepe-missing-pitch-recovery/1"
    periodicity_threshold: float = 0.55
    minimum_duration_seconds: float = 0.12
    minimum_median_periodicity: float = 0.85
    minimum_activity_coverage: float = 0.40
    onset_threshold: float = 0.25
    boundary_tolerance_seconds: float = 0.015
    weak_pyin_probability: float = 0.20
    transition_guard_seconds: float = 0.15

    def response_model(self) -> CrepeRecoverySettings:
        return CrepeRecoverySettings(
            version=self.version,
            periodicity_threshold=self.periodicity_threshold,
            minimum_duration_seconds=self.minimum_duration_seconds,
            minimum_median_periodicity=self.minimum_median_periodicity,
            minimum_activity_coverage=self.minimum_activity_coverage,
            onset_threshold=self.onset_threshold,
        )


def _longest_pitch_run(
    frames: list[PitchFrame],
    frame_seconds: float,
    *,
    pitch: int | None = None,
    tolerance: float = 0.75,
) -> int:
    return len(
        _longest_pitch_sequence(
            frames,
            frame_seconds,
            pitch=pitch,
            tolerance=tolerance,
        )
    )


def _longest_pitch_sequence(
    frames: list[PitchFrame],
    frame_seconds: float,
    *,
    pitch: int | None = None,
    tolerance: float = 0.75,
) -> list[PitchFrame]:
    longest: list[PitchFrame] = []
    current: list[PitchFrame] = []
    previous: PitchFrame | None = None
    for frame in frames:
        if frame.midi is None or (pitch is not None and abs(frame.midi - pitch) > tolerance):
            current = []
            previous = None
            continue
        contiguous = previous is not None and frame.time_seconds - previous.time_seconds <= frame_seconds * 1.5
        same_pitch = previous is not None and abs(frame.midi - previous.midi) <= tolerance
        current = current + [frame] if contiguous and same_pitch else [frame]
        if len(current) > len(longest):
            longest = current
        previous = frame
    return longest


def _overlaps(left: DetectedNote, right: DetectedNote) -> bool:
    return left.start_seconds < right.end_seconds and right.start_seconds < left.end_seconds


def crepe_missing_pitch_candidate(
    pyin_frames: list[PitchFrame],
    crepe_frames: list[PitchFrame],
    production: list[DetectedNote],
    production_config: MelodyConfig,
    crepe_config: MelodyConfig,
    recovery_config: RecoveryConfig | None = None,
) -> tuple[list[DetectedNote], list[CrepeRecoveryEvidence]]:
    recovery_config = recovery_config or RecoveryConfig()
    production = sorted(
        (note.model_copy(deep=True) for note in production),
        key=lambda note: (note.start_seconds, note.end_seconds, note.pitch),
    )
    candidate = [note.model_copy(deep=True) for note in production]
    proposals: list[CrepeRecoveryEvidence] = []
    crepe_notes = clean_pitch_frames(crepe_frames, crepe_config)
    pyin_frame_seconds = production_config.hop_length / production_config.sample_rate
    crepe_frame_seconds = crepe_config.hop_length / crepe_config.sample_rate
    pyin_required_frames = max(
        1,
        math.ceil(production_config.stable_pitch_duration_seconds / pyin_frame_seconds),
    )
    crepe_required_frames = max(
        1,
        math.ceil(recovery_config.minimum_duration_seconds / crepe_frame_seconds),
    )
    rms_peak = max((frame.rms for frame in pyin_frames), default=0)
    rms_threshold = rms_peak * 0.10

    for crepe_note in crepe_notes:
        previous = max(
            (note for note in production if note.end_seconds <= crepe_note.end_seconds),
            key=lambda note: note.end_seconds,
            default=None,
        )
        following = min(
            (note for note in production if note.start_seconds >= crepe_note.start_seconds),
            key=lambda note: note.start_seconds,
            default=None,
        )
        start = max(crepe_note.start_seconds, previous.end_seconds if previous else 0)
        end = min(
            crepe_note.end_seconds,
            following.start_seconds if following else crepe_note.end_seconds,
        )
        end = max(start, end)
        initial_crepe_support = [
            frame
            for frame in crepe_frames
            if start <= frame.time_seconds <= end
            and frame.voiced
            and frame.midi is not None
            and abs(frame.midi - crepe_note.pitch)
            <= crepe_config.pitch_tolerance_semitones
        ]
        stable_sequence = _longest_pitch_sequence(
            initial_crepe_support,
            crepe_frame_seconds,
            pitch=crepe_note.pitch,
            tolerance=crepe_config.pitch_tolerance_semitones,
        )
        if stable_sequence:
            start = max(start, stable_sequence[0].time_seconds)
            end = min(end, stable_sequence[-1].time_seconds + crepe_frame_seconds)
        duration = max(0.0, end - start)
        pyin_region = [
            frame
            for frame in pyin_frames
            if start <= frame.time_seconds <= end
        ]
        usable_pyin = [
            frame
            for frame in pyin_region
            if frame.voiced
            and frame.midi is not None
            and frame.voiced_probability >= production_config.voiced_probability_threshold
        ]
        pyin_run = _longest_pitch_run(usable_pyin, pyin_frame_seconds)
        crepe_support = [
            frame
            for frame in crepe_frames
            if start <= frame.time_seconds <= end
            and frame.voiced
            and frame.midi is not None
            and abs(frame.midi - crepe_note.pitch)
            <= crepe_config.pitch_tolerance_semitones
        ]
        crepe_run = len(stable_sequence)
        periodicities = [frame.voiced_probability for frame in crepe_support]
        activity_frames = [frame for frame in pyin_region if frame.rms >= rms_threshold]
        activity_coverage = len(activity_frames) / max(1, len(pyin_region))
        onset = max(
            (
                frame.onset_strength
                for frame in pyin_frames
                if start - 0.08 <= frame.time_seconds <= start + 0.10
            ),
            default=0,
        )
        weak_pyin = [
            frame
            for frame in pyin_region
            if frame.midi is not None
            and frame.voiced_probability >= recovery_config.weak_pyin_probability
        ]
        harmonic_support = [
            frame
            for frame in weak_pyin
            if min(
                abs(abs(frame.midi - crepe_note.pitch) - interval)
                for interval in (12, 19, 24)
            )
            <= production_config.pitch_tolerance_semitones
        ]
        harmonic_run = _longest_pitch_run(harmonic_support, pyin_frame_seconds)
        octave_harmonic_risk = harmonic_run >= max(2, pyin_required_frames // 2)
        proposed = crepe_note.model_copy(
            update={
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "duration_seconds": round(duration, 3),
                "boundary_reason": "voicing",
            }
        )
        rejection_reasons = []
        if duration + 1e-9 < recovery_config.minimum_duration_seconds:
            rejection_reasons.append("RECOVERY_TOO_SHORT")
        if pyin_run >= pyin_required_frames:
            rejection_reasons.append("STABLE_PYIN_EVIDENCE_PRESENT")
        if crepe_run < crepe_required_frames:
            rejection_reasons.append("INSUFFICIENT_STABLE_CREPE_EVIDENCE")
        median_periodicity = median(periodicities) if periodicities else 0
        if median_periodicity < recovery_config.minimum_median_periodicity:
            rejection_reasons.append("LOW_CREPE_PERIODICITY")
        if (
            activity_coverage < recovery_config.minimum_activity_coverage
            and onset < recovery_config.onset_threshold
        ):
            rejection_reasons.append("NO_INDEPENDENT_ACTIVITY_EVIDENCE")
        transition_fragment = (
            previous is not None
            and start - previous.end_seconds
            <= recovery_config.transition_guard_seconds + 1e-9
            and abs(crepe_note.pitch - previous.pitch) <= 2
        ) or (
            following is not None
            and following.start_seconds - end
            <= recovery_config.transition_guard_seconds + 1e-9
            and abs(crepe_note.pitch - following.pitch) <= 2
        )
        if transition_fragment:
            rejection_reasons.append("PYIN_BOUNDARY_TRANSITION_FRAGMENT")
        if octave_harmonic_risk:
            rejection_reasons.append("OCTAVE_HARMONIC_RISK")
        if any(_overlaps(proposed, note) for note in production):
            rejection_reasons.append("OVERLAPS_PYIN_NOTE")
        if any(_overlaps(proposed, note) for note in candidate[len(production) :]):
            rejection_reasons.append("OVERLAPS_ACCEPTED_RECOVERY")
        accepted = not rejection_reasons
        if accepted:
            candidate.append(proposed)
        proposals.append(
            CrepeRecoveryEvidence(
                pitch=crepe_note.pitch,
                crepe_start_seconds=crepe_note.start_seconds,
                crepe_end_seconds=crepe_note.end_seconds,
                proposed_start_seconds=round(start, 3),
                proposed_end_seconds=round(end, 3),
                duration_seconds=round(duration, 3),
                crepe_supporting_frames=len(crepe_support),
                crepe_longest_stable_run_frames=crepe_run,
                median_periodicity=round(median_periodicity, 3),
                maximum_periodicity=round(max(periodicities), 3) if periodicities else 0,
                pyin_stable_run_frames=pyin_run,
                rms_activity_coverage=round(activity_coverage, 3),
                onset_strength=round(onset, 3),
                octave_harmonic_risk=octave_harmonic_risk,
                accepted=accepted,
                rejection_reasons=rejection_reasons,
            )
        )

    candidate.sort(key=lambda note: (note.start_seconds, note.end_seconds, note.pitch))
    validate_monophonic_notes(candidate)
    return candidate, proposals


def _production_preserved(
    production: list[DetectedNote], candidate: list[DetectedNote]
) -> bool:
    candidate_dumps = [note.model_dump() for note in candidate]
    return all(note.model_dump() in candidate_dumps for note in production)


def build_crepe_recovery_detail(
    detail: EvaluationRunDetail,
    analysis: ExtractorAnalysis,
    judgment: CrepeRecoveryListeningJudgment | None = None,
    recovery_config: RecoveryConfig | None = None,
) -> CrepeRecoveryComparisonDetail:
    recovery_config = recovery_config or RecoveryConfig()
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
        periodicity_threshold=recovery_config.periodicity_threshold,
    )
    crepe_config = crepe_extractor_config.cleaner_config(production_config)
    crepe_frames = threshold_crepe_frames(
        analysis.frames, recovery_config.periodicity_threshold
    )
    production = clean_pitch_frames(detail.analysis.pyin_frames, production_config)
    recovery, proposals = crepe_missing_pitch_candidate(
        detail.analysis.pyin_frames,
        crepe_frames,
        production,
        production_config,
        crepe_config,
        recovery_config,
    )
    reference = detail.evaluation.result.reference
    weights = evaluation_weights_from_environment()
    production_details = evaluate_notes(reference, production, weights)
    recovery_details = evaluate_notes(reference, recovery, weights)
    monophonic = not any(
        issue.kind in {"OVERLAPPING_NOTES", "DUPLICATE_SIMULTANEOUS_NOTE"}
        for issue in inspect_monophonic_notes(recovery)
    )
    settings = recovery_config.response_model()
    effective_judgment = (
        judgment
        if judgment is not None and judgment.candidate_version == settings.version
        else None
    )
    summary = CrepeRecoveryComparisonSummary(
        recording_id=detail.recording.id,
        evaluation_id=detail.evaluation.id,
        recorded_at=detail.recording.created_at,
        reference_id=reference.id,
        reference_name=reference.name,
        category=reference.category,
        locked_missing_pyin_pitch=(
            reference.category == "fast"
            and build_hybrid_detail(detail).summary.missing_pyin_pitch_out_of_scope
        ),
        changed=recovery != production,
        accepted_recovery_count=sum(item.accepted for item in proposals),
        rejected_proposal_count=sum(not item.accepted for item in proposals),
        production_note_count=len(production),
        recovery_note_count=len(recovery),
        production_notes_preserved=_production_preserved(production, recovery),
        monophonic=monophonic,
        production_metrics=production_details.metrics,
        recovery_metrics=recovery_details.metrics,
        production_octave_errors=len(production_details.octave_diagnostics),
        recovery_octave_errors=len(recovery_details.octave_diagnostics),
        settings=settings,
        listening_choice=effective_judgment.choice if effective_judgment else None,
    )
    return CrepeRecoveryComparisonDetail(
        summary=summary,
        audio_url=detail.audio_url,
        production_clean_melody=notes_to_midi_transcription(
            production, "production-pyin-clean-v2.mid"
        ),
        recovery_clean_melody=notes_to_midi_transcription(
            recovery, "crepe-missing-pitch-recovery-experimental.mid"
        ),
        pyin_frames=detail.analysis.pyin_frames,
        crepe_frames=crepe_frames,
        proposals=proposals,
    )


def load_crepe_recovery_dataset(
    repository: EvaluationRepository,
    recovery_config: RecoveryConfig | None = None,
) -> CrepeRecoveryDatasetResponse:
    recovery_config = recovery_config or RecoveryConfig()
    analyses = {item.recording_id: item for item in repository.list_extractor_analyses()}
    judgments = {
        item.recording_id: item for item in repository.list_crepe_recovery_judgments()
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
            build_crepe_recovery_detail(
                detail,
                analysis,
                judgments.get(run.recording_id),
                recovery_config,
            ).summary
        )
    counts = defaultdict(int)
    for summary in summaries:
        if summary.listening_choice:
            counts[summary.listening_choice] += 1
    changed_controls = sum(item.category != "fast" and item.changed for item in summaries)
    control_regressions = sum(
        item.category != "fast"
        and item.changed
        and (
            item.recovery_metrics.melody_match < item.production_metrics.melody_match
            or item.recovery_metrics.extra_notes > item.production_metrics.extra_notes
            or item.recovery_metrics.substitutions > item.production_metrics.substitutions
            or item.recovery_octave_errors > item.production_octave_errors
        )
        for item in summaries
    )
    new_octaves = sum(
        max(0, item.recovery_octave_errors - item.production_octave_errors)
        for item in summaries
    )
    extra_delta = sum(
        max(0, item.recovery_metrics.extra_notes - item.production_metrics.extra_notes)
        for item in summaries
    )
    substitutions_delta = sum(
        max(0, item.recovery_metrics.substitutions - item.production_metrics.substitutions)
        for item in summaries
    )
    monophonic_failures = sum(not item.monophonic for item in summaries)
    preservation_failures = sum(not item.production_notes_preserved for item in summaries)
    locked_changed = sum(
        item.locked_missing_pyin_pitch and item.changed for item in summaries
    )
    listening_gate_open = (
        locked_changed >= 2
        and control_regressions == 0
        and new_octaves == 0
        and extra_delta <= 1
        and monophonic_failures == 0
        and preservation_failures == 0
    )
    return CrepeRecoveryDatasetResponse(
        recording_count=total_recordings,
        extracted_recording_count=len(summaries),
        fast_recording_count=sum(item.category == "fast" for item in summaries),
        locked_failure_count=sum(item.locked_missing_pyin_pitch for item in summaries),
        locked_cases_changed=locked_changed,
        changed_fast_count=sum(item.category == "fast" and item.changed for item in summaries),
        changed_control_count=changed_controls,
        control_regressions=control_regressions,
        sustained_control_changes=sum(
            item.category == "sustained" and item.changed for item in summaries
        ),
        new_octave_errors=new_octaves,
        extra_notes_delta=extra_delta,
        substitutions_delta=substitutions_delta,
        monophonic_failures=monophonic_failures,
        production_preservation_failures=preservation_failures,
        listening_gate_open=listening_gate_open,
        listening_counts=dict(counts),
        recordings=summaries,
    )


def get_crepe_recovery_detail(
    repository: EvaluationRepository,
    recording_id: str,
    recovery_config: RecoveryConfig | None = None,
) -> CrepeRecoveryComparisonDetail:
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
            for item in repository.list_crepe_recovery_judgments()
            if item.recording_id == recording_id
        ),
        None,
    )
    return build_crepe_recovery_detail(
        repository.detail(repository.get_evaluation(run.id)),
        analysis,
        judgment,
        recovery_config,
    )
