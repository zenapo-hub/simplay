from app.config import MelodyConfig
from app.models import (
    CrepeRecoveryListeningJudgmentRequest,
    EvaluationMetrics,
    EvaluationResponse,
    ExtractorListeningJudgmentRequest,
    ExtractorSettings,
    MidiTranscription,
    MirEvalMetrics,
    ReferenceMelody,
    TranscriptionResponse,
)
from app.storage import EvaluationRepository


def test_repository_keeps_immutable_analysis_and_evaluation_versions(tmp_path) -> None:
    repository = EvaluationRepository(tmp_path)
    recording = repository.create_recording(b"audio", "take.webm", "audio/webm", ".webm")
    settings = MelodyConfig().response_model()
    transcription = TranscriptionResponse(
        basic_pitch=MidiTranscription(midi_filename="basic.mid", midi_base64="", notes=[]),
        pyin_frames=[],
        clean_melody=MidiTranscription(midi_filename="clean.mid", midi_base64="", notes=[]),
        settings=settings,
    )
    analysis_id, normalized_path = repository.new_analysis_paths(recording.id)
    normalized_path.write_bytes(b"wav")
    analysis = repository.save_analysis(recording.id, analysis_id, transcription)
    metrics = EvaluationMetrics(
        melody_match=0,
        absolute_pitch=0,
        normalized_pitch=0,
        interval=0,
        sequence=0,
        segmentation=0,
        duration=0,
        extra_notes=0,
        missing_notes=1,
        substitutions=0,
        transposition_semitones=0,
        mir_eval=MirEvalMetrics(precision=0, recall=0, f1=0, average_overlap=0),
    )
    result = EvaluationResponse(
        reference=ReferenceMelody(
            id="reference", name="Reference", notes=[60], durations=[1], category="test"
        ),
        clean_melody=transcription.clean_melody,
        metrics=metrics,
        alignment=[],
        segmentation_issues=[],
        octave_diagnostics=[],
        weights={"interval": 1, "normalized_pitch": 0, "sequence": 0, "segmentation": 0, "duration": 0},
    )

    first = repository.save_evaluation(recording.id, analysis.id, settings, result)
    second = repository.save_evaluation(recording.id, analysis.id, settings, result)

    assert first.id != second.id
    assert repository.original_audio_path(recording.id).read_bytes() == b"audio"
    assert repository.get_analysis(recording.id, analysis.id) == analysis
    assert [run.id for run in repository.list_runs()] == [second.id, first.id]


def test_repository_round_trips_extractor_analysis_and_latest_judgment(tmp_path) -> None:
    repository = EvaluationRepository(tmp_path)
    recording = repository.create_recording(b"audio", "take.wav", "audio/wav", ".wav")
    analysis_id, normalized_path = repository.new_analysis_paths(recording.id)
    normalized_path.write_bytes(b"wav")
    settings = ExtractorSettings(
        version="torchcrepe/0.0.24-full-viterbi",
        sample_rate=16000,
        hop_length=160,
        frame_length=1024,
        fmin_hz=65.4,
        fmax_hz=1046.5,
        model="full",
        decoder="viterbi",
        periodicity_filter_frames=3,
        periodicity_threshold=0.21,
    )

    saved = repository.save_extractor_analysis(
        recording.id, analysis_id, settings, []
    )
    first = repository.save_extractor_judgment(
        ExtractorListeningJudgmentRequest(
            recording_id=recording.id,
            evaluation_id="evaluation-1",
            choice="A_BETTER",
        )
    )
    second = repository.save_extractor_judgment(
        ExtractorListeningJudgmentRequest(
            recording_id=recording.id,
            evaluation_id="evaluation-1",
            choice="D_BETTER",
        )
    )

    assert repository.get_extractor_analysis(recording.id) == saved
    assert repository.normalized_audio_path(recording.id, analysis_id) == normalized_path
    assert repository.list_extractor_judgments() == [second]
    assert first.id != second.id
    assert len(list((tmp_path / "extractor-listening").glob("*.json"))) == 2


def test_repository_keeps_latest_crepe_recovery_judgment_per_recording(tmp_path) -> None:
    repository = EvaluationRepository(tmp_path)
    recording = repository.create_recording(b"audio", "take.wav", "audio/wav", ".wav")
    first = repository.save_crepe_recovery_judgment(
        CrepeRecoveryListeningJudgmentRequest(
            recording_id=recording.id,
            evaluation_id="evaluation-1",
            candidate_version="crepe-missing-pitch-recovery/1",
            choice="A_BETTER",
        )
    )
    second = repository.save_crepe_recovery_judgment(
        CrepeRecoveryListeningJudgmentRequest(
            recording_id=recording.id,
            evaluation_id="evaluation-1",
            candidate_version="crepe-missing-pitch-recovery/1",
            choice="E_BETTER",
        )
    )

    assert repository.list_crepe_recovery_judgments() == [second]
    assert first.id != second.id
    assert len(list((tmp_path / "crepe-recovery-listening").glob("*.json"))) == 2
