import math
from collections import Counter
from datetime import UTC, datetime
from uuid import uuid4

from app.batch import aggregate_results, load_dataset, run_experiment
from app.models import (
    BatchDatasetResponse,
    BatchExperimentRequest,
    BatchRecordingResult,
    ReferenceMelody,
    TranscriptionResponse,
    ValidationClassification,
    ValidationFinalReport,
    ValidationQuality,
    ValidationSession,
    ValidationTask,
)
from app.references import get_reference_melodies
from app.storage import EvaluationRepository

IMPORTANT_CATEGORIES = (
    "stepwise",
    "repeated",
    "jumps",
    "sustained",
    "fast",
    "duration",
    "direction",
    "returning",
)
TARGET_PER_CATEGORY = 3


def build_validation_plan(
    dataset: BatchDatasetResponse, target_per_category: int = TARGET_PER_CATEGORY
) -> list[ValidationTask]:
    counts = Counter(item.category for item in dataset.recordings)
    references_by_category = {
        category: [reference for reference in get_reference_melodies() if reference.category == category]
        for category in IMPORTANT_CATEGORIES
    }
    plan = []
    for category in IMPORTANT_CATEGORIES:
        references = references_by_category[category]
        missing = max(0, target_per_category - counts[category])
        for index in range(missing):
            reference = references[index % len(references)]
            plan.append(
                ValidationTask(
                    id=str(uuid4()),
                    category=category,
                    reference_id=reference.id,
                    reference_name=reference.name,
                )
            )
    return plan


def create_or_resume_session(repository: EvaluationRepository) -> ValidationSession:
    latest = repository.latest_validation_session()
    if latest is not None:
        return latest
    dataset = load_dataset(repository)
    now = datetime.now(UTC)
    session = ValidationSession(
        id=str(uuid4()),
        created_at=now,
        updated_at=now,
        status="active",
        target_per_category=TARGET_PER_CATEGORY,
        initial_recording_count=dataset.recording_count,
        initial_category_counts=dict(Counter(item.category for item in dataset.recordings)),
        plan=build_validation_plan(dataset),
    )
    repository.save_validation_session(session)
    return session


def rerun_completed_session(
    repository: EvaluationRepository, source: ValidationSession
) -> ValidationSession:
    if source.status != "complete":
        raise ValueError("Only a completed validation session can be rerun")
    now = datetime.now(UTC)
    rerun = source.model_copy(deep=True)
    rerun.id = str(uuid4())
    rerun.created_at = now
    rerun.updated_at = now
    rerun.status = "active"
    rerun.final_report = None
    repository.save_validation_session(rerun)
    return finalize_session(repository, rerun)


def check_recording_quality(
    transcription: TranscriptionResponse, reference: ReferenceMelody
) -> ValidationQuality:
    frames = transcription.pyin_frames
    settings = transcription.settings
    frame_seconds = settings.hop_length / settings.sample_rate
    duration = (frames[-1].time_seconds + frame_seconds) if frames else 0
    expected = sum(reference.durations) * 60 / reference.bpm
    pitched = [frame for frame in frames if frame.voiced and frame.midi is not None]
    confident = [frame for frame in pitched if frame.voiced_probability >= 0.30]
    voiced_ratio = len(pitched) / len(frames) if frames else 0
    peak_rms = transcription.source_rms
    if peak_rms is None:
        peak_rms = max((frame.rms for frame in frames), default=0)
    voiced_span = (
        pitched[-1].time_seconds - pitched[0].time_seconds + frame_seconds if pitched else 0
    )
    reasons = []
    if duration < max(0.75, expected * 0.40):
        reasons.append("Recording ended before enough of the reference could be hummed")
    if len(confident) < max(6, math.ceil(len(frames) * 0.06)):
        reasons.append("Almost no usable voiced pitch was detected")
    if voiced_ratio < 0.08 or voiced_span < max(0.4, expected * 0.20):
        reasons.append("The recording contains too much silence or too little sustained humming")
    if peak_rms < 0.003:
        reasons.append("The microphone signal is too weak")
    return ValidationQuality(
        accepted=not reasons,
        reasons=reasons,
        duration_seconds=round(duration, 3),
        expected_duration_seconds=round(expected, 3),
        voiced_ratio=round(voiced_ratio, 3),
        confident_frame_count=len(confident),
        peak_rms=round(peak_rms, 5),
    )


def _classify_result(
    repository: EvaluationRepository, result: BatchRecordingResult
) -> ValidationClassification:
    analysis = repository.get_analysis(result.recording_id, result.analysis_id)
    reference = next(
        reference for reference in get_reference_melodies() if reference.id == result.reference_id
    )
    quality = check_recording_quality(
        TranscriptionResponse(
            basic_pitch=analysis.basic_pitch,
            pyin_frames=analysis.pyin_frames,
            clean_melody=analysis.basic_pitch.model_copy(update={"notes": result.detected_notes}),
            settings=analysis.settings,
        ),
        reference,
    )
    score = result.metrics.melody_match
    if score >= 70:
        classification = "CLEAN"
        reason = "Melody Match is at least 70%"
    elif not quality.accepted:
        classification = "LIKELY_HUMAN_PERFORMANCE_MISMATCH"
        reason = "; ".join(quality.reasons)
    elif (
        result.metrics.normalized_pitch < 55
        and len(result.detected_notes) >= math.ceil(len(reference.notes) * 0.60)
    ):
        classification = "LIKELY_HUMAN_PERFORMANCE_MISMATCH"
        reason = "A substantial voiced contour was captured, but it differs from the reference pitches"
    elif (
        not result.detected_notes
        or result.segmentation_issues
        or (
            result.metrics.normalized_pitch >= 85
            and (result.metrics.extra_notes + result.metrics.missing_notes >= 2)
        )
    ):
        classification = "LIKELY_TRANSCRIPTION_OR_CLEANER_FAILURE"
        reason = "Raw pitch or normalized pitch is usable, but note segmentation is incomplete"
    else:
        classification = "AMBIGUOUS"
        reason = "Available diagnostics do not confidently separate performance and cleaner error"
    return ValidationClassification(
        recording_id=result.recording_id,
        reference_id=result.reference_id,
        reference_name=result.reference_name,
        category=result.category,
        score=score,
        classification=classification,
        reason=reason,
    )


def finalize_session(
    repository: EvaluationRepository, session: ValidationSession
) -> ValidationSession:
    experiment = run_experiment(repository, BatchExperimentRequest())
    full = experiment.configurations[0]
    classifications = [
        _classify_result(repository, result) for result in full.per_recording
    ]
    classification_by_recording = {
        item.recording_id: item.classification for item in classifications
    }
    conservative_results = [
        result
        for result in full.per_recording
        if classification_by_recording[result.recording_id]
        != "LIKELY_HUMAN_PERFORMANCE_MISMATCH"
    ]
    if not conservative_results:
        conservative_results = full.per_recording
    conservative_per_category = {
        category: aggregate_results(
            [result for result in conservative_results if result.category == category]
        )
        for category in sorted({result.category for result in conservative_results})
    }
    category_counts = dict(Counter(result.category for result in full.per_recording))
    decision_reasons = []
    missing_coverage = [
        category
        for category in IMPORTANT_CATEGORIES
        if category_counts.get(category, 0) < TARGET_PER_CATEGORY
    ]
    conservative_aggregate = aggregate_results(conservative_results)
    if missing_coverage:
        decision_reasons.append(f"Insufficient coverage: {', '.join(missing_coverage)}")
    missing_conservative_categories = [
        category
        for category in IMPORTANT_CATEGORIES
        if category not in conservative_per_category
    ]
    if missing_conservative_categories:
        decision_reasons.append(
            "No usable conservative recording: " + ", ".join(missing_conservative_categories)
        )
    if conservative_aggregate.average_melody_match < 75:
        decision_reasons.append("Conservative average Melody Match is below 75%")
    if conservative_aggregate.median_melody_match < 80:
        decision_reasons.append("Conservative median Melody Match is below 80%")
    weak_categories = [
        category
        for category, aggregate in conservative_per_category.items()
        if aggregate.average_melody_match < 70
    ]
    if weak_categories:
        decision_reasons.append(f"Category average below 70%: {', '.join(weak_categories)}")
    recognizable = sum(result.metrics.melody_match >= 70 for result in conservative_results)
    if recognizable / len(conservative_results) < 0.75:
        decision_reasons.append("Fewer than 75% of conservative recordings reach 70% Melody Match")
    algorithm_failures = sum(
        item.classification == "LIKELY_TRANSCRIPTION_OR_CLEANER_FAILURE"
        for item in classifications
    )
    if algorithm_failures / len(conservative_results) > 0.20:
        decision_reasons.append("Likely cleaner failures exceed 20% of the conservative dataset")

    session.status = "complete"
    session.updated_at = datetime.now(UTC)
    session.final_report = ValidationFinalReport(
        experiment_id=experiment.id,
        total_recordings=len(full.per_recording),
        conservative_recordings=len(conservative_results),
        category_counts=category_counts,
        full_aggregate=full.aggregate,
        conservative_aggregate=conservative_aggregate,
        full_per_category=full.per_category,
        conservative_per_category=conservative_per_category,
        classifications=classifications,
        likely_human_mismatches=sum(
            item.classification == "LIKELY_HUMAN_PERFORMANCE_MISMATCH"
            for item in classifications
        ),
        likely_algorithm_failures=algorithm_failures,
        ambiguous_low_scores=sum(
            item.classification == "AMBIGUOUS" for item in classifications
        ),
        status="FAIL" if decision_reasons else "PASS",
        decision_reasons=decision_reasons or ["All POC #1 validation thresholds passed"],
    )
    repository.save_validation_session(session)
    return session
