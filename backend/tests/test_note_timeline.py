import pytest

from app.evaluation import notes_to_midi_transcription
from app.models import DetectedNote
from app.note_timeline import inspect_monophonic_notes, validate_monophonic_notes


def note(pitch: int, start: float, end: float) -> DetectedNote:
    return DetectedNote(
        name=str(pitch),
        pitch=pitch,
        start_seconds=start,
        end_seconds=end,
        duration_seconds=end - start,
        velocity=100,
    )


def issue_kinds(notes: list[DetectedNote]) -> set[str]:
    return {issue.kind for issue in inspect_monophonic_notes(notes)}


def test_adjacent_monophonic_notes_are_valid() -> None:
    notes = [note(60, 0, 0.5), note(62, 0.5, 1.0), note(64, 1.03, 1.5)]

    validate_monophonic_notes(notes)
    transcription = notes_to_midi_transcription(notes)

    assert transcription.notes == notes


def test_one_millisecond_duration_tolerance_handles_float_rounding() -> None:
    rounded = note(60, 0.929, 1.3)
    rounded.duration_seconds = 0.372

    validate_monophonic_notes([rounded])


def test_overlap_is_detected_and_rejected_before_midi_encoding() -> None:
    notes = [note(60, 0, 0.6), note(62, 0.5, 1.0)]

    assert "OVERLAPPING_NOTES" in issue_kinds(notes)
    with pytest.raises(ValueError, match="must not overlap"):
        notes_to_midi_transcription(notes)


def test_one_millisecond_overlap_is_not_treated_as_rounding_noise() -> None:
    notes = [note(60, 0, 0.5), note(62, 0.499, 1.0)]

    assert "OVERLAPPING_NOTES" in issue_kinds(notes)
    with pytest.raises(ValueError, match="must not overlap"):
        validate_monophonic_notes(notes)


def test_duplicate_simultaneous_note_is_detected() -> None:
    notes = [note(60, 0, 0.5), note(60, 0, 0.7)]

    assert {"OVERLAPPING_NOTES", "DUPLICATE_SIMULTANEOUS_NOTE"} <= issue_kinds(notes)


def test_zero_and_near_zero_notes_are_detected() -> None:
    notes = [note(60, 0, 0), note(62, 0.1, 0.104)]

    assert "ZERO_OR_NEAR_ZERO_DURATION" in issue_kinds(notes)
    with pytest.raises(ValueError, match="duration must exceed"):
        validate_monophonic_notes(notes)


def test_very_short_isolated_note_is_reported_without_rewriting_it() -> None:
    notes = [note(60, 0, 0.5), note(72, 0.7, 0.76), note(62, 1.0, 1.5)]

    assert "VERY_SHORT_ISOLATED_NOTE" in issue_kinds(notes)
    validate_monophonic_notes(notes)
