from app.config import MelodyConfig
from app.melody import clean_pitch_frames
from app.models import PitchFrame


def config(**overrides) -> MelodyConfig:
    values = {
        "sample_rate": 100,
        "frame_length": 20,
        "hop_length": 10,
        "voiced_probability_threshold": 0.6,
        "median_filter_frames": 1,
        "pitch_tolerance_semitones": 0.6,
        "stable_pitch_duration_seconds": 0.2,
        "max_unvoiced_gap_seconds": 0.05,
        "minimum_note_duration_seconds": 0.15,
        "merge_gap_seconds": 0.2,
    }
    values.update(overrides)
    return MelodyConfig(**values)


def frames(pitches: list[float | None], probabilities: list[float] | None = None) -> list[PitchFrame]:
    probabilities = probabilities or [0.95] * len(pitches)
    return [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=440 if pitch is not None else None,
            midi=pitch,
            voiced=pitch is not None,
            voiced_probability=probabilities[index],
        )
        for index, pitch in enumerate(pitches)
    ]


def test_vibrato_stays_one_note() -> None:
    notes = clean_pitch_frames(frames([68.75, 69.2, 68.8, 69.25, 68.9]), config())

    assert [(note.name, note.duration_seconds) for note in notes] == [("A4", 0.5)]


def test_brief_pitch_change_is_ignored_but_stable_change_creates_note() -> None:
    notes = clean_pitch_frames(frames([69, 69, 69, 71, 69, 69, 71, 71, 71]), config())

    assert [note.name for note in notes] == ["A4", "B4"]
    assert notes[0].end_seconds == 0.6
    assert notes[1].start_seconds == 0.6


def test_low_confidence_frames_are_ignored() -> None:
    notes = clean_pitch_frames(
        frames([69, 69, 69, 72, 72, 69, 69], [0.95, 0.95, 0.95, 0.2, 0.2, 0.95, 0.95]),
        config(merge_gap_seconds=0.3),
    )

    assert len(notes) == 1
    assert notes[0].name == "A4"


def test_short_notes_are_removed() -> None:
    notes = clean_pitch_frames(
        frames([69, 69]),
        config(stable_pitch_duration_seconds=0.1, minimum_note_duration_seconds=0.25),
    )

    assert notes == []


def test_identical_notes_across_short_gap_are_merged() -> None:
    notes = clean_pitch_frames(frames([69, 69, 69, None, None, 69, 69, 69]), config())

    assert len(notes) == 1
    assert notes[0].name == "A4"
    assert notes[0].duration_seconds == 0.8


def test_repeated_attack_preserves_same_pitch_as_separate_notes() -> None:
    pitch_frames = frames([69, 69, 69, 69, 69, 69])
    rms_values = [0.5, 0.5, 0.08, 0.5, 0.5, 0.5]
    for index, frame in enumerate(pitch_frames):
        frame.rms = rms_values[index]
        frame.onset_strength = 0.9 if index == 3 else 0

    notes = clean_pitch_frames(
        pitch_frames,
        config(
            stable_pitch_duration_seconds=0.1,
            repeated_note_onset_threshold=0.5,
            repeated_note_min_interval_seconds=0.2,
            repeated_note_rms_dip_ratio=0.75,
            repeated_note_energy_lookback_seconds=0.2,
        ),
    )

    assert [
        (note.name, note.start_seconds, note.end_seconds, note.boundary_reason)
        for note in notes
    ] == [
        ("A4", 0.0, 0.3, "pitch"),
        ("A4", 0.3, 0.6, "onset"),
    ]


def test_rapid_different_pitch_sequence_is_preserved() -> None:
    notes = clean_pitch_frames(
        frames([60, 60, 62, 62, 64, 64]),
        config(),
    )

    assert [
        (note.pitch, note.start_seconds, note.end_seconds)
        for note in notes
    ] == [
        (60, 0.0, 0.2),
        (62, 0.2, 0.4),
        (64, 0.4, 0.6),
    ]


def test_short_pitch_noise_does_not_become_a_note() -> None:
    notes = clean_pitch_frames(
        frames([69, 69, 69, 72, 69, 69, 69]),
        config(),
    )

    assert [(note.pitch, note.start_seconds, note.end_seconds) for note in notes] == [
        (69, 0.0, 0.7)
    ]


def test_strong_onset_supports_a_short_legitimate_note() -> None:
    pitch_frames = frames([69, 69, 72, 72, 74, 74, 74])
    pitch_frames[1].rms = 0.08
    pitch_frames[2].rms = 0.5
    pitch_frames[2].onset_strength = 0.9
    pitch_frames[3].rms = 0.08
    pitch_frames[4].rms = 0.5
    pitch_frames[4].onset_strength = 0.9

    notes = clean_pitch_frames(
        pitch_frames,
        config(
            stable_pitch_duration_seconds=0.1,
            minimum_note_duration_seconds=0.25,
            repeated_note_onset_threshold=0.5,
            repeated_note_rms_dip_ratio=0.75,
            repeated_note_energy_lookback_seconds=0.2,
        ),
    )

    assert [note.pitch for note in notes] == [69, 72, 74]
    assert notes[1].duration_seconds == 0.2
    assert notes[1].boundary_reason == "onset"


def test_pitch_start_backtracks_to_nearby_low_confidence_attack() -> None:
    pitch_frames = frames([None, 72, 72, 72], [0, 0.4, 0.95, 0.95])
    pitch_frames[0].rms = 0.05
    pitch_frames[1].rms = 0.5
    pitch_frames[1].onset_strength = 0.9

    notes = clean_pitch_frames(
        pitch_frames,
        config(
            repeated_note_onset_threshold=0.5,
            repeated_note_rms_dip_ratio=0.75,
            repeated_note_energy_lookback_seconds=0.2,
        ),
        backtrack_attacks=True,
    )

    assert [
        (note.pitch, note.start_seconds, note.end_seconds, note.boundary_reason)
        for note in notes
    ] == [(72, 0.1, 0.4, "onset")]


def test_onset_supported_short_note_survives_between_long_notes() -> None:
    pitch_frames = frames([60, 60, 60, 60, 62, None, 64, 64, 64, 64])
    pitch_frames[3].rms = 0.05
    pitch_frames[4].rms = 0.5
    pitch_frames[4].onset_strength = 0.9

    notes = clean_pitch_frames(
        pitch_frames,
        config(
            stable_pitch_duration_seconds=0.1,
            minimum_note_duration_seconds=0.15,
            repeated_note_onset_threshold=0.5,
            repeated_note_rms_dip_ratio=0.75,
            repeated_note_energy_lookback_seconds=0.2,
        ),
        backtrack_attacks=True,
    )

    assert [note.pitch for note in notes] == [60, 62, 64]
    assert notes[1].duration_seconds == 0.1
    assert notes[1].boundary_reason == "onset"


def test_isolated_short_attack_is_rejected() -> None:
    pitch_frames = frames([None, 72, None, None, None, None, None, 60, 60, 60])
    pitch_frames[0].rms = 0.05
    pitch_frames[1].rms = 0.5
    pitch_frames[1].onset_strength = 0.9

    notes = clean_pitch_frames(
        pitch_frames,
        config(
            stable_pitch_duration_seconds=0.1,
            repeated_note_onset_threshold=0.5,
            repeated_note_rms_dip_ratio=0.75,
            repeated_note_energy_lookback_seconds=0.2,
        ),
        backtrack_attacks=True,
    )

    assert [note.pitch for note in notes] == [60]


def test_short_semitone_attack_drift_is_folded_into_sustained_note() -> None:
    pitch_frames = frames([None, 61, None, 60, 60, 60, 60])
    pitch_frames[0].rms = 0.05
    pitch_frames[1].rms = 0.5
    pitch_frames[1].onset_strength = 0.9

    notes = clean_pitch_frames(
        pitch_frames,
        config(
            stable_pitch_duration_seconds=0.1,
            minimum_note_duration_seconds=0.15,
            repeated_note_onset_threshold=0.5,
            repeated_note_rms_dip_ratio=0.75,
            repeated_note_energy_lookback_seconds=0.2,
        ),
        backtrack_attacks=True,
    )

    assert [(note.pitch, note.start_seconds, note.end_seconds) for note in notes] == [
        (60, 0.1, 0.7)
    ]


def test_high_confidence_voicing_boundaries_support_short_notes() -> None:
    notes = clean_pitch_frames(
        frames([60, 60, None, None, 62, 62, None, None, 64, 64, 64]),
        config(stable_pitch_duration_seconds=0.1, minimum_note_duration_seconds=0.25),
    )

    assert [note.pitch for note in notes] == [60, 62, 64]


def test_continuous_semitone_drift_does_not_split_a_sustained_note() -> None:
    notes = clean_pitch_frames(
        frames([60, 60, 61, 61, 61, 60, 60, 60]),
        config(stable_pitch_duration_seconds=0.1),
    )

    assert [(note.pitch, note.duration_seconds) for note in notes] == [(60, 0.8)]
