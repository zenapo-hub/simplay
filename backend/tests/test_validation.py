from datetime import UTC, datetime

from fastapi.testclient import TestClient

from app.config import MelodyConfig
from app.main import app
from app.models import (
    BatchDatasetItem,
    BatchDatasetResponse,
    EvaluationMetrics,
    MidiTranscription,
    MirEvalMetrics,
    PitchFrame,
    TranscriptionResponse,
)
from app.references import get_reference_melody
from app.storage import EvaluationRepository
from app.validation import build_validation_plan, check_recording_quality, create_or_resume_session

client = TestClient(app)


def _metrics() -> EvaluationMetrics:
    return EvaluationMetrics(
        melody_match=80,
        absolute_pitch=80,
        normalized_pitch=80,
        interval=80,
        sequence=80,
        segmentation=80,
        duration=80,
        extra_notes=0,
        missing_notes=0,
        substitutions=0,
        transposition_semitones=0,
        mir_eval=MirEvalMetrics(precision=80, recall=80, f1=80, average_overlap=80),
    )


def test_plan_only_fills_missing_category_coverage() -> None:
    categories = ["stepwise"] * 3 + ["repeated"] * 3 + ["jumps"] * 3
    recordings = [
        BatchDatasetItem(
            recording_id=f"00000000-0000-0000-0000-{index:012d}",
            analysis_id="00000000-0000-0000-0001-000000000000",
            evaluation_id="00000000-0000-0000-0002-000000000000",
            recorded_at=datetime.now(UTC),
            reference_id="step_up",
            reference_name="Reference",
            category=category,
            latest_metrics=_metrics(),
            octave_diagnostics=[],
        )
        for index, category in enumerate(categories, start=1)
    ]
    dataset = BatchDatasetResponse(
        recording_count=len(recordings),
        reference_count=1,
        categories=sorted(set(categories)),
        current_defaults=MelodyConfig().response_model(),
        recordings=recordings,
    )

    plan = build_validation_plan(dataset)

    assert len(plan) == 15
    assert {task.category for task in plan} == {
        "sustained",
        "fast",
        "duration",
        "direction",
        "returning",
    }
    assert all(sum(task.category == category for task in plan) == 3 for category in {task.category for task in plan})


def test_quality_guard_accepts_humming_and_rejects_nearly_silent_audio() -> None:
    settings = MelodyConfig(sample_rate=100, frame_length=20, hop_length=10).response_model()
    reference = get_reference_melody("quick_steps")
    assert reference is not None
    accepted_frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=261.6,
            midi=60,
            voiced=index < 20,
            voiced_probability=0.95 if index < 20 else 0.1,
            rms=0.1 if index < 20 else 0.01,
        )
        for index in range(25)
    ]
    silent_frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=None,
            midi=None,
            voiced=False,
            voiced_probability=0.01,
            rms=0.0001,
        )
        for index in range(25)
    ]
    midi = MidiTranscription(midi_filename="test.mid", midi_base64="", notes=[])

    accepted = check_recording_quality(
        TranscriptionResponse(
            basic_pitch=midi,
            pyin_frames=accepted_frames,
            clean_melody=midi,
            settings=settings,
            source_rms=0.1,
        ),
        reference,
    )
    rejected = check_recording_quality(
        TranscriptionResponse(
            basic_pitch=midi,
            pyin_frames=silent_frames,
            clean_melody=midi,
            settings=settings,
            source_rms=0.0001,
        ),
        reference,
    )

    assert accepted.accepted is True
    assert rejected.accepted is False
    assert "Almost no usable voiced pitch was detected" in rejected.reasons
    assert "The microphone signal is too weak" in rejected.reasons


def test_active_validation_session_is_resumed(tmp_path) -> None:
    repository = EvaluationRepository(tmp_path)

    first = create_or_resume_session(repository)
    second = create_or_resume_session(repository)

    assert second.id == first.id
    assert repository.get_validation_session(first.id) == first


def test_rejected_guided_take_is_not_persisted_or_advanced(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVALUATION_DATA_ROOT", str(tmp_path))
    settings = MelodyConfig(sample_rate=100, frame_length=20, hop_length=10).response_model()
    frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=None,
            midi=None,
            voiced=False,
            voiced_probability=0.01,
            rms=0.0001,
        )
        for index in range(30)
    ]
    midi = MidiTranscription(midi_filename="test.mid", midi_base64="", notes=[])

    def fake_transcribe(*_args) -> TranscriptionResponse:
        return TranscriptionResponse(
            basic_pitch=midi,
            pyin_frames=frames,
            clean_melody=midi,
            settings=settings,
        )

    monkeypatch.setattr("app.main.transcribe_audio", fake_transcribe)
    session = client.post("/evaluation/validation/sessions").json()

    response = client.post(
        f"/evaluation/validation/sessions/{session['id']}/recordings",
        files={"audio": ("take.webm", b"not-empty", "audio/webm")},
    )

    assert response.status_code == 200
    assert response.json()["accepted"] is False
    assert response.json()["session"]["current_index"] == 0
    assert response.json()["session"]["rejected_attempts"] == 1
    assert not list(tmp_path.glob("*/recording.json"))
