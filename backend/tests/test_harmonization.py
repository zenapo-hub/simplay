import json

import pytest

from app.harmonization import harmonize
from app.harmony_evaluation import HARMONY_FIXTURES, evaluate_harmonizer
from app.models import DetectedNote, HarmonizationRequest


def melody(
    pitches: list[int],
    durations: list[float] | None = None,
    gaps: list[float] | None = None,
) -> list[DetectedNote]:
    durations = durations or [0.5] * len(pitches)
    gaps = gaps or [0.0] * len(pitches)
    start = 0.0
    notes = []
    for pitch, duration, gap in zip(pitches, durations, gaps, strict=True):
        start += gap
        notes.append(
            DetectedNote(
                name=f"locked-{pitch}",
                pitch=pitch,
                start_seconds=start,
                end_seconds=start + duration,
                duration_seconds=duration,
                velocity=91,
                boundary_reason="onset",
            )
        )
        start += duration
    return notes


def test_harmonize_preserves_locked_source_and_returns_three_distinct_options() -> None:
    notes = melody([60, 64, 67, 72], [0.5, 0.5, 0.5, 1.0])
    source_dump = [note.model_dump() for note in notes]

    result = harmonize(HarmonizationRequest(notes=notes))

    assert [note.model_dump() for note in result.source_melody] == source_dump
    assert [note.model_dump() for note in notes] == source_dump
    assert len(result.options) == 3
    signatures = {
        tuple((event.root_pitch_class, event.quality) for event in option.chords)
        for option in result.options
    }
    assert len(signatures) == 3
    assert len({option.harmony_midi.midi_filename for option in result.options}) == 3
    assert all(option.harmony_midi.midi_base64 for option in result.options)


def test_harmony_events_cover_full_timeline_without_crossing_sustained_notes() -> None:
    notes = melody([60, 62, 64], [1.5, 0.25, 0.5], [0, 0, 0.5])

    result = harmonize(HarmonizationRequest(notes=notes))

    for option in result.options:
        assert option.chords[0].start_seconds == notes[0].start_seconds
        assert option.chords[-1].end_seconds == notes[-1].end_seconds
        assert all(
            left.end_seconds == right.start_seconds
            for left, right in zip(option.chords, option.chords[1:])
        )
        for boundary in [event.end_seconds for event in option.chords[:-1]]:
            assert not any(note.start_seconds < boundary < note.end_seconds for note in notes)
        assert all(len(event.pitches) == 3 for event in option.chords)
        assert all(
            midi_note.start_seconds == event.start_seconds
            and midi_note.end_seconds == event.end_seconds
            for event in option.chords
            for midi_note in option.harmony_midi.notes
            if midi_note.start_seconds == event.start_seconds
        )


@pytest.mark.parametrize(
    "pitches,expected_mode",
    [([60, 64, 67, 72], "major"), ([57, 60, 64, 69], "minor")],
)
def test_duration_weighted_key_inference_is_musically_plausible(
    pitches: list[int], expected_mode: str
) -> None:
    result = harmonize(HarmonizationRequest(notes=melody(pitches)))

    assert result.key.selected.tonic_pitch_class == pitches[0] % 12
    assert result.key.selected.mode == expected_mode
    assert len(result.key.candidates) >= 2
    assert all(0 <= option.chord_tone_coverage <= 100 for option in result.options)
    assert all(0 <= option.harmonic_compatibility <= 100 for option in result.options)
    assert any(option.chords[-1].roman_numeral.lower() == "i" for option in result.options)


def test_harmonization_is_deterministic_and_transposition_invariant() -> None:
    notes = melody([60, 62, 64, 65, 67, 72])

    first = harmonize(HarmonizationRequest(notes=notes))
    second = harmonize(HarmonizationRequest(notes=notes))
    transposed = harmonize(
        HarmonizationRequest(
            notes=[note.model_copy(update={"pitch": note.pitch + 5}) for note in notes]
        )
    )

    assert first.model_dump() == second.model_dump()
    assert transposed.key.selected.tonic_pitch_class == (first.key.selected.tonic_pitch_class + 5) % 12
    for original, shifted in zip(first.options, transposed.options, strict=True):
        assert [event.roman_numeral for event in shifted.chords] == [
            event.roman_numeral for event in original.chords
        ]
        assert [event.root_pitch_class for event in shifted.chords] == [
            (event.root_pitch_class + 5) % 12 for event in original.chords
        ]
        assert shifted.score == original.score


def test_formal_harmony_evaluator_runs_all_fixtures_and_transpositions() -> None:
    report = evaluate_harmonizer()

    assert {fixture.name for fixture in HARMONY_FIXTURES} == {
        "major",
        "minor",
        "ambiguous_modal",
        "ambiguous_tritone",
        "repeated",
        "sustained",
        "rests",
        "passing_tones",
        "chromatic",
    }
    assert report.passed
    assert report.total_cases == len(HARMONY_FIXTURES) * 12
    assert report.average_chord_tone_coverage >= 70
    assert report.minimum_case_chord_tone_coverage >= 55
    assert report.average_harmonic_compatibility >= 90
    assert report.minimum_case_harmonic_compatibility >= 75
    assert all(check.passed for case in report.cases for check in case.checks)
    json.dumps(report.model_dump())


def test_ambiguous_key_ties_are_transposition_invariant() -> None:
    notes = melody([60, 66], [1.0, 1.0])
    base = harmonize(HarmonizationRequest(notes=notes))

    for offset in range(12):
        shifted = harmonize(
            HarmonizationRequest(
                notes=[note.model_copy(update={"pitch": note.pitch + offset}) for note in notes]
            )
        )
        assert shifted.key.selected.tonic_pitch_class == (
            base.key.selected.tonic_pitch_class + offset
        ) % 12
        assert shifted.key.selected.mode == base.key.selected.mode
        assert [
            [(event.root_pitch_class, event.quality) for event in option.chords]
            for option in shifted.options
        ] == [
            [((event.root_pitch_class + offset) % 12, event.quality) for event in option.chords]
            for option in base.options
        ]


def test_note_array_order_does_not_change_harmonic_analysis() -> None:
    notes = melody([60, 64, 67, 72])
    ordered = harmonize(HarmonizationRequest(notes=notes))
    reversed_input = harmonize(HarmonizationRequest(notes=list(reversed(notes))))

    assert reversed_input.key == ordered.key
    assert reversed_input.options == ordered.options
    assert reversed_input.source_melody == list(reversed(notes))
