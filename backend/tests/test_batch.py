from app.batch import (
    BatchValidationError,
    aggregate_results,
    compare_to_baseline,
    generate_sweep,
    load_dataset,
    run_experiment,
)
from app.config import MelodyConfig
from app.evaluation import evaluate_notes, evaluation_weights_from_environment
from app.models import (
    BatchExperimentRequest,
    BatchRecordingResult,
    DetectedNote,
    EvaluationMetrics,
    EvaluationResponse,
    MidiTranscription,
    MirEvalMetrics,
    NamedCleanerConfiguration,
    ParameterSweep,
    PitchFrame,
    ReferenceMelody,
    TranscriptionResponse,
)
from app.storage import EvaluationRepository


def _metrics(score: float) -> EvaluationMetrics:
    return EvaluationMetrics(
        melody_match=score,
        absolute_pitch=score,
        normalized_pitch=score,
        interval=score,
        sequence=score,
        segmentation=score,
        duration=score,
        extra_notes=0,
        missing_notes=0,
        substitutions=0,
        transposition_semitones=0,
        mir_eval=MirEvalMetrics(precision=score, recall=score, f1=score, average_overlap=score),
    )


def _recording_result(recording_id: str, score: float, category: str = "stepwise") -> BatchRecordingResult:
    return BatchRecordingResult(
        recording_id=recording_id,
        analysis_id="00000000-0000-0000-0000-000000000001",
        reference_id="reference",
        reference_name="Reference",
        category=category,
        metrics=_metrics(score),
        detected_notes=[],
        alignment=[],
        segmentation_issues=[],
        octave_diagnostics=[],
    )


def _seed_recording(repository: EvaluationRepository, reference_id: str, category: str) -> None:
    settings = MelodyConfig(
        sample_rate=100,
        frame_length=20,
        hop_length=10,
        median_filter_frames=1,
        stable_pitch_duration_seconds=0.1,
        minimum_note_duration_seconds=0.1,
    ).response_model()
    frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=261.6,
            midi=60,
            voiced=True,
            voiced_probability=0.95,
        )
        for index in range(5)
    ]
    recording = repository.create_recording(b"audio", "take.webm", "audio/webm", ".webm")
    analysis_id, normalized_path = repository.new_analysis_paths(recording.id)
    normalized_path.write_bytes(b"wav")
    transcription = TranscriptionResponse(
        basic_pitch=MidiTranscription(midi_filename="basic.mid", midi_base64="", notes=[]),
        pyin_frames=frames,
        clean_melody=MidiTranscription(midi_filename="clean.mid", midi_base64="", notes=[]),
        settings=settings,
    )
    analysis = repository.save_analysis(recording.id, analysis_id, transcription)
    reference = ReferenceMelody(
        id=reference_id,
        name=reference_id.title(),
        notes=[60],
        durations=[1],
        category=category,
    )
    note = DetectedNote(
        name="C4",
        pitch=60,
        start_seconds=0,
        end_seconds=0.5,
        duration_seconds=0.5,
        velocity=100,
    )
    details = evaluate_notes(reference, [note])
    result = EvaluationResponse(
        reference=reference,
        clean_melody=MidiTranscription(midi_filename="clean.mid", midi_base64="", notes=[note]),
        metrics=details.metrics,
        alignment=details.alignment,
        segmentation_issues=details.segmentation_issues,
        octave_diagnostics=details.octave_diagnostics,
        weights=evaluation_weights_from_environment(),
    )
    repository.save_evaluation(recording.id, analysis.id, settings, result)


def test_same_dataset_and_configuration_is_deterministic(tmp_path) -> None:
    repository = EvaluationRepository(tmp_path)
    _seed_recording(repository, "first", "stepwise")
    _seed_recording(repository, "second", "repeated")
    defaults = load_dataset(repository).current_defaults
    request = BatchExperimentRequest(
        candidates=[NamedCleanerConfiguration(name="Candidate", settings=defaults)]
    )

    first = run_experiment(repository, request)
    second = run_experiment(repository, request)

    assert first.configurations[0].aggregate == second.configurations[0].aggregate
    assert first.configurations[1].aggregate == second.configurations[1].aggregate


def test_baseline_uses_current_environment_defaults(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PYIN_MIN_NOTE_SECONDS", "0.23")
    repository = EvaluationRepository(tmp_path)
    _seed_recording(repository, "first", "stepwise")

    experiment = run_experiment(repository, BatchExperimentRequest())

    assert experiment.baseline.minimum_note_duration_seconds == 0.23
    assert experiment.configurations[0].name == "Current Defaults"
    assert experiment.configurations[0].settings == experiment.baseline


def test_improved_unchanged_and_regressed_counts_are_correct() -> None:
    baseline = [
        _recording_result("one", 50),
        _recording_result("two", 50),
        _recording_result("three", 50),
    ]
    candidate = [
        _recording_result("one", 60),
        _recording_result("two", 50),
        _recording_result("three", 40),
    ]

    comparison = compare_to_baseline(baseline, candidate)

    assert (comparison.improved, comparison.unchanged, comparison.regressed) == (1, 1, 1)
    assert comparison.largest_improvements[0].recording_id == "one"
    assert comparison.largest_regressions[0].recording_id == "three"


def test_per_category_aggregation_is_independent() -> None:
    results = [
        _recording_result("one", 100, "stepwise"),
        _recording_result("two", 80, "stepwise"),
        _recording_result("three", 40, "repeated"),
    ]

    stepwise = aggregate_results([result for result in results if result.category == "stepwise"])
    repeated = aggregate_results([result for result in results if result.category == "repeated"])

    assert stepwise.average_melody_match == 90
    assert stepwise.recording_count == 2
    assert repeated.average_melody_match == 40
    assert repeated.recording_count == 1


def test_sweep_generates_cartesian_configurations() -> None:
    sweep = ParameterSweep(
        base_settings=MelodyConfig().response_model(),
        values={
            "minimum_note_duration_seconds": [0.08, 0.12],
            "repeated_note_onset_threshold": [0.25, 0.35, 0.45],
        },
    )

    configurations = generate_sweep(sweep)

    assert len(configurations) == 6
    assert configurations[0].settings.minimum_note_duration_seconds == 0.08
    assert configurations[-1].settings.repeated_note_onset_threshold == 0.45


def test_sweep_safety_limit_is_enforced() -> None:
    sweep = ParameterSweep(
        base_settings=MelodyConfig().response_model(),
        values={
            "minimum_note_duration_seconds": [value / 100 for value in range(8)],
            "repeated_note_onset_threshold": [value / 10 for value in range(7)],
        },
    )

    try:
        generate_sweep(sweep)
    except BatchValidationError as exc:
        assert "maximum is 50" in str(exc)
    else:
        raise AssertionError("Expected the sweep safety limit to be enforced")


def test_batch_run_does_not_change_single_run_history(tmp_path) -> None:
    repository = EvaluationRepository(tmp_path)
    _seed_recording(repository, "first", "stepwise")
    original_run_ids = [run.id for run in repository.list_runs()]

    experiment = run_experiment(repository, BatchExperimentRequest())

    assert [run.id for run in repository.list_runs()] == original_run_ids
    assert repository.get_batch_experiment(experiment.id) == experiment
    assert len(repository.list_batch_experiments()) == 1
