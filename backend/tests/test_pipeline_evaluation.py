from app.models import DetectedNote, PipelineListeningJudgmentRequest
from app.pipeline_evaluation import basic_pitch_monophonic_candidate
from app.storage import EvaluationRepository


def note(pitch: int, start: float, end: float, velocity: int = 100) -> DetectedNote:
    return DetectedNote(
        name=f"n{pitch}",
        pitch=pitch,
        start_seconds=start,
        end_seconds=end,
        duration_seconds=end - start,
        velocity=velocity,
    )


def test_basic_pitch_candidate_removes_harmonic_layer_and_overlap() -> None:
    raw = [
        note(48, 0.1, 0.5),
        note(72, 0.1, 0.42),
        note(50, 0.45, 0.8),
        note(74, 0.45, 0.75),
    ]

    candidate = basic_pitch_monophonic_candidate(raw)

    assert [item.pitch for item in candidate] == [48, 50]
    assert candidate[0].end_seconds == candidate[1].start_seconds == 0.45
    assert all(
        left.end_seconds <= right.start_seconds
        for left, right in zip(candidate, candidate[1:])
    )


def test_basic_pitch_candidate_merges_only_existing_same_pitch_fragments() -> None:
    raw = [note(60, 0.1, 0.3), note(60, 0.34, 0.6), note(62, 0.7, 1.0)]

    candidate = basic_pitch_monophonic_candidate(raw)

    assert [item.pitch for item in candidate] == [60, 62]
    assert (candidate[0].start_seconds, candidate[0].end_seconds) == (0.1, 0.6)
    assert {item.pitch for item in candidate}.issubset({item.pitch for item in raw})


def test_pipeline_judgments_preserve_history_but_return_latest_per_recording(tmp_path) -> None:
    repository = EvaluationRepository(tmp_path)
    first = PipelineListeningJudgmentRequest(
        recording_id="00000000-0000-0000-0000-000000000001",
        evaluation_id="00000000-0000-0000-0000-000000000002",
        choice="A_BETTER",
    )
    second = first.model_copy(update={"choice": "B_BETTER"})

    repository.save_pipeline_judgment(first)
    repository.save_pipeline_judgment(second)

    judgments = repository.list_pipeline_judgments()
    assert len(judgments) == 1
    assert judgments[0].choice == "B_BETTER"
    assert len(list((tmp_path / "pipeline-listening").glob("*.json"))) == 2
