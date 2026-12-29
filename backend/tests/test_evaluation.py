import pytest

from app.evaluation import evaluate_notes
from app.models import DetectedNote, ReferenceMelody


def reference(
    notes: list[int], durations: list[float] | None = None
) -> ReferenceMelody:
    return ReferenceMelody(
        id="test",
        name="Test",
        notes=notes,
        durations=durations or [1] * len(notes),
        category="test",
    )


def detected(notes: list[int], durations: list[float] | None = None) -> list[DetectedNote]:
    durations = durations or [1] * len(notes)
    start = 0.0
    result = []
    for pitch, duration in zip(notes, durations, strict=True):
        result.append(
            DetectedNote(
                name=str(pitch),
                pitch=pitch,
                start_seconds=start,
                end_seconds=start + duration,
                duration_seconds=duration,
                velocity=100,
            )
        )
        start += duration
    return result


def test_identical_sequence_is_near_perfect() -> None:
    result = evaluate_notes(reference([60, 62, 64, 67]), detected([60, 62, 64, 67]))

    assert result.metrics.melody_match == pytest.approx(100)
    assert all(entry.operation == "MATCH" for entry in result.alignment)


@pytest.mark.parametrize("offset", [7, 12, -12])
def test_global_transposition_preserves_normalized_melody_score(offset: int) -> None:
    result = evaluate_notes(
        reference([60, 62, 64, 67]),
        detected([60 + offset, 62 + offset, 64 + offset, 67 + offset]),
    )

    assert result.metrics.normalized_pitch == pytest.approx(100)
    assert result.metrics.interval == pytest.approx(100)
    assert result.metrics.melody_match == pytest.approx(100)
    assert result.metrics.transposition_semitones == offset


def test_wrong_note_lowers_pitch_and_interval_scores() -> None:
    result = evaluate_notes(reference([60, 62, 64, 67]), detected([60, 62, 65, 67]))

    assert result.metrics.normalized_pitch < 100
    assert result.metrics.interval < 100
    assert result.metrics.substitutions == 1


def test_extra_note_is_one_insertion() -> None:
    result = evaluate_notes(reference([60, 62, 64, 67]), detected([60, 62, 64, 65, 67]))

    assert result.metrics.extra_notes == 1
    assert result.metrics.missing_notes == 0
    assert [entry.operation for entry in result.alignment].count("INSERTION") == 1


def test_missing_note_is_one_deletion() -> None:
    result = evaluate_notes(reference([60, 62, 64, 65, 67]), detected([60, 62, 65, 67]))

    assert result.metrics.missing_notes == 1
    assert result.metrics.extra_notes == 0
    assert [entry.operation for entry in result.alignment].count("DELETION") == 1


def test_repeated_notes_preserved_score_perfectly() -> None:
    result = evaluate_notes(reference([60, 60, 60, 62]), detected([60, 60, 60, 62]))

    assert result.metrics.segmentation == pytest.approx(100)
    assert result.segmentation_issues == []


def test_merged_repeated_notes_are_reported_as_segmentation_errors() -> None:
    result = evaluate_notes(reference([60, 60, 60, 62]), detected([60, 62]))

    assert result.metrics.missing_notes == 2
    assert len(result.segmentation_issues) == 2
    assert all(issue.type == "MERGED_REPEATED_NOTES" for issue in result.segmentation_issues)


def test_split_note_is_reported_as_segmentation_error() -> None:
    result = evaluate_notes(reference([60]), detected([60, 60, 60]))

    assert result.metrics.extra_notes == 2
    assert len(result.segmentation_issues) == 2
    assert all(issue.type == "SPLIT_NOTE" for issue in result.segmentation_issues)


def test_overall_tempo_change_preserves_relative_duration_score() -> None:
    result = evaluate_notes(
        reference([60, 62, 64], [1, 2, 1]),
        detected([60, 62, 64], [1.25, 2.5, 1.25]),
    )

    assert result.metrics.duration == pytest.approx(100)


def test_local_octave_error_is_flagged() -> None:
    result = evaluate_notes(reference([60, 62, 64]), detected([60, 74, 64]))

    assert len(result.octave_diagnostics) == 1
    assert result.octave_diagnostics[0].detected_index == 1


def test_completely_different_melody_scores_low() -> None:
    result = evaluate_notes(
        reference([60, 62, 64, 65, 67]),
        detected([72, 61, 70, 63, 69]),
    )

    assert result.metrics.melody_match < 60


def test_no_detected_notes_scores_zero() -> None:
    result = evaluate_notes(reference([60, 62, 64]), [])

    assert result.metrics.melody_match == 0
    assert result.metrics.segmentation == 0
    assert result.metrics.interval == 0
