import itertools
import math
import os
import statistics
from datetime import UTC, datetime
from uuid import uuid4

from app.config import MelodyConfig
from app.evaluation import evaluate_notes, evaluation_weights_from_environment
from app.melody import clean_pitch_frames
from app.models import (
    AnalysisVersion,
    BatchAggregateMetrics,
    BatchConfigurationResult,
    BatchDatasetFilter,
    BatchDatasetItem,
    BatchDatasetResponse,
    BatchDatasetSnapshot,
    BatchExperiment,
    BatchExperimentRequest,
    BatchRecordingResult,
    BatchRegressionComparison,
    BatchRegressionEntry,
    EvaluationWeights,
    MelodySettings,
    NamedCleanerConfiguration,
    ParameterSweep,
)
from app.storage import CLEANER_VERSION, EvaluationRepository

MAX_SWEEP_CONFIGURATIONS = 50
MAX_SWEEP_PARAMETERS = 2
CLEANER_PARAMETERS = {
    "voiced_probability_threshold",
    "median_filter_frames",
    "pitch_tolerance_semitones",
    "stable_pitch_duration_seconds",
    "max_unvoiced_gap_seconds",
    "minimum_note_duration_seconds",
    "merge_gap_seconds",
    "repeated_note_onset_threshold",
    "repeated_note_min_interval_seconds",
    "repeated_note_rms_dip_ratio",
    "repeated_note_energy_lookback_seconds",
}


class BatchValidationError(ValueError):
    pass


def load_dataset(repository: EvaluationRepository) -> BatchDatasetResponse:
    defaults = MelodyConfig.from_environment().response_model()
    recordings = []
    seen = set()
    for run in repository.list_runs():
        if run.recording_id in seen:
            continue
        try:
            detail = repository.detail(repository.get_evaluation(run.id))
        except (OSError, ValueError):
            continue
        seen.add(run.recording_id)
        recordings.append(
            BatchDatasetItem(
                recording_id=run.recording_id,
                analysis_id=run.analysis_id,
                evaluation_id=run.id,
                recorded_at=detail.recording.created_at,
                reference_id=run.reference_id,
                reference_name=run.reference_name,
                category=detail.evaluation.result.reference.category,
                latest_metrics=run.metrics,
                octave_diagnostics=detail.evaluation.result.octave_diagnostics,
            )
        )
    return BatchDatasetResponse(
        recording_count=len(recordings),
        reference_count=len({item.reference_id for item in recordings}),
        categories=sorted({item.category for item in recordings}),
        current_defaults=defaults,
        recordings=recordings,
    )


def filter_dataset(
    items: list[BatchDatasetItem], dataset_filter: BatchDatasetFilter
) -> list[BatchDatasetItem]:
    selected_ids = set(dataset_filter.recording_ids)
    return [
        item
        for item in items
        if (dataset_filter.reference_id is None or item.reference_id == dataset_filter.reference_id)
        and (dataset_filter.category is None or item.category == dataset_filter.category)
        and (not selected_ids or item.recording_id in selected_ids)
    ]


def generate_sweep(sweep: ParameterSweep) -> list[NamedCleanerConfiguration]:
    if not sweep.values:
        raise BatchValidationError("A sweep must include at least one parameter")
    if len(sweep.values) > MAX_SWEEP_PARAMETERS:
        raise BatchValidationError("A sweep can vary at most two parameters")
    unknown = set(sweep.values) - CLEANER_PARAMETERS
    if unknown:
        raise BatchValidationError(f"Unsupported cleaner parameter: {sorted(unknown)[0]}")
    if any(not values for values in sweep.values.values()):
        raise BatchValidationError("Every sweep parameter must include at least one value")

    keys = list(sweep.values)
    combination_count = math.prod(len(sweep.values[key]) for key in keys)
    if combination_count > MAX_SWEEP_CONFIGURATIONS:
        raise BatchValidationError(
            f"Sweep generates {combination_count} configurations; maximum is {MAX_SWEEP_CONFIGURATIONS}"
        )

    candidates = []
    for values in itertools.product(*(sweep.values[key] for key in keys)):
        updates = dict(zip(keys, values, strict=True))
        if "median_filter_frames" in updates:
            value = updates["median_filter_frames"]
            if not float(value).is_integer():
                raise BatchValidationError("median_filter_frames sweep values must be integers")
            updates["median_filter_frames"] = int(value)
        try:
            settings = sweep.base_settings.model_copy(update=updates)
            settings = MelodySettings.model_validate(settings.model_dump())
        except ValueError as exc:
            raise BatchValidationError(str(exc)) from exc
        label = ", ".join(f"{key}={value:g}" for key, value in zip(keys, values, strict=True))
        candidates.append(NamedCleanerConfiguration(name=f"Sweep: {label}", settings=settings))
    return candidates


def aggregate_results(results: list[BatchRecordingResult]) -> BatchAggregateMetrics:
    if not results:
        raise BatchValidationError("Cannot aggregate an empty result set")
    matches = [result.metrics.melody_match for result in results]
    count = len(results)
    average = lambda values: round(sum(values) / count, 2)
    return BatchAggregateMetrics(
        recording_count=count,
        average_melody_match=average(matches),
        median_melody_match=round(statistics.median(matches), 2),
        melody_match_standard_deviation=round(statistics.pstdev(matches), 2),
        average_normalized_pitch=average([result.metrics.normalized_pitch for result in results]),
        average_interval=average([result.metrics.interval for result in results]),
        average_sequence=average([result.metrics.sequence for result in results]),
        average_segmentation=average([result.metrics.segmentation for result in results]),
        average_duration=average([result.metrics.duration for result in results]),
        total_extra_notes=sum(result.metrics.extra_notes for result in results),
        total_missing_notes=sum(result.metrics.missing_notes for result in results),
        total_substitutions=sum(result.metrics.substitutions for result in results),
    )


def compare_to_baseline(
    baseline: list[BatchRecordingResult], candidate: list[BatchRecordingResult]
) -> BatchRegressionComparison:
    baseline_by_recording = {result.recording_id: result for result in baseline}
    differences = []
    for result in candidate:
        original = baseline_by_recording[result.recording_id]
        difference = round(result.metrics.melody_match - original.metrics.melody_match, 1)
        differences.append(
            BatchRegressionEntry(
                recording_id=result.recording_id,
                reference_id=result.reference_id,
                reference_name=result.reference_name,
                category=result.category,
                baseline_score=original.metrics.melody_match,
                candidate_score=result.metrics.melody_match,
                difference=difference,
            )
        )
    improvements = sorted((item for item in differences if item.difference > 0), key=lambda item: item.difference, reverse=True)
    regressions = sorted((item for item in differences if item.difference < 0), key=lambda item: item.difference)
    return BatchRegressionComparison(
        improved=len(improvements),
        unchanged=sum(item.difference == 0 for item in differences),
        regressed=len(regressions),
        largest_improvements=improvements[:5],
        largest_regressions=regressions[:5],
    )


def _evaluate_configuration(
    repository: EvaluationRepository,
    dataset: list[BatchDatasetItem],
    name: str,
    settings: MelodySettings,
    weights: EvaluationWeights,
) -> BatchConfigurationResult:
    results = []
    for item in dataset:
        analysis: AnalysisVersion = repository.get_analysis(item.recording_id, item.analysis_id)
        reference = repository.get_evaluation(item.evaluation_id).result.reference
        notes = clean_pitch_frames(analysis.pyin_frames, MelodyConfig.from_settings(settings))
        details = evaluate_notes(reference, notes, weights)
        results.append(
            BatchRecordingResult(
                recording_id=item.recording_id,
                analysis_id=item.analysis_id,
                reference_id=item.reference_id,
                reference_name=item.reference_name,
                category=item.category,
                metrics=details.metrics,
                detected_notes=notes,
                alignment=details.alignment,
                segmentation_issues=details.segmentation_issues,
                octave_diagnostics=details.octave_diagnostics,
            )
        )
    categories = {
        category: aggregate_results([result for result in results if result.category == category])
        for category in sorted({result.category for result in results})
    }
    return BatchConfigurationResult(
        id=str(uuid4()),
        name=name,
        settings=settings,
        aggregate=aggregate_results(results),
        per_category=categories,
        per_recording=results,
    )


def run_experiment(
    repository: EvaluationRepository, request: BatchExperimentRequest
) -> BatchExperiment:
    available = load_dataset(repository)
    dataset = filter_dataset(available.recordings, request.dataset_filter)
    if not dataset:
        raise BatchValidationError("No valid persisted recordings match the selected dataset")
    candidates = list(request.candidates)
    if request.sweep is not None:
        candidates.extend(generate_sweep(request.sweep))
    if len(candidates) > MAX_SWEEP_CONFIGURATIONS:
        raise BatchValidationError(f"A batch can include at most {MAX_SWEEP_CONFIGURATIONS} candidates")

    weights = evaluation_weights_from_environment()
    configurations = [
        _evaluate_configuration(
            repository, dataset, "Current Defaults", available.current_defaults, weights
        )
    ]
    configurations.extend(
        _evaluate_configuration(repository, dataset, candidate.name, candidate.settings, weights)
        for candidate in candidates
    )
    baseline_results = configurations[0].per_recording
    for configuration in configurations[1:]:
        configuration.comparison_to_defaults = compare_to_baseline(
            baseline_results, configuration.per_recording
        )
    experiment = BatchExperiment(
        id=str(uuid4()),
        created_at=datetime.now(UTC),
        cleaner_version=CLEANER_VERSION,
        evaluator_weights=weights,
        code_version=os.getenv("GIT_COMMIT") or None,
        dataset=[
            BatchDatasetSnapshot(
                recording_id=item.recording_id,
                analysis_id=item.analysis_id,
                reference_id=item.reference_id,
            )
            for item in dataset
        ],
        baseline=available.current_defaults,
        configurations=configurations,
    )
    repository.save_batch_experiment(experiment)
    return experiment
