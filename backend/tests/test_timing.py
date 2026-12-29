from app.config import MelodyConfig
from app.models import DetectedNote, PitchFrame
from app.timing import diagnose_timing, repair_rapid_phrase_boundaries


def test_diagnose_timing_measures_activity_and_onset_delay() -> None:
    config = MelodyConfig(
        sample_rate=100,
        hop_length=10,
        repeated_note_onset_threshold=0.5,
        repeated_note_rms_dip_ratio=0.75,
        repeated_note_energy_lookback_seconds=0.2,
    )
    frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=None,
            midi=None,
            voiced=False,
            voiced_probability=0,
            onset_strength=0.9 if index == 1 else 0,
            rms=value,
        )
        for index, value in enumerate([0.01, 0.5, 0.4, 0.3, 0.01])
    ]
    notes = [
        DetectedNote(
            name="C4",
            pitch=60,
            start_seconds=0.2,
            end_seconds=0.4,
            duration_seconds=0.2,
            velocity=100,
        )
    ]

    diagnostics = diagnose_timing(frames, notes, config)

    assert diagnostics.rapid_note_count == 1
    assert diagnostics.onset_aligned_note_count == 1
    assert diagnostics.mean_onset_delay_seconds == 0.1
    assert diagnostics.activity_recall == 0.6667
    assert diagnostics.timeline_issue_count == 0


def test_diagnose_timing_handles_empty_frames() -> None:
    diagnostics = diagnose_timing([], [], MelodyConfig())

    assert diagnostics.note_count == 0
    assert diagnostics.mean_onset_delay_seconds is None


def test_repair_rapid_phrase_boundaries_uses_consecutive_active_onsets() -> None:
    config = MelodyConfig(
        sample_rate=100,
        hop_length=10,
        repeated_note_onset_threshold=0.5,
        repeated_note_energy_lookback_seconds=0.1,
    )
    frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=None,
            midi=None,
            voiced=False,
            voiced_probability=0,
            onset_strength=0.9 if index in {3, 6} else 0,
            rms=0.5,
        )
        for index in range(9)
    ]
    notes = [
        DetectedNote(name="C4", pitch=60, start_seconds=0, end_seconds=0.2, duration_seconds=0.2, velocity=100),
        DetectedNote(name="D4", pitch=62, start_seconds=0.4, end_seconds=0.5, duration_seconds=0.1, velocity=100),
        DetectedNote(name="E4", pitch=64, start_seconds=0.7, end_seconds=0.9, duration_seconds=0.2, velocity=100),
    ]

    repaired = repair_rapid_phrase_boundaries(frames, notes, config)

    assert [(note.start_seconds, note.end_seconds) for note in repaired] == [
        (0, 0.3),
        (0.3, 0.6),
        (0.6, 0.9),
    ]
    assert [(note.start_seconds, note.end_seconds) for note in notes] == [
        (0, 0.2),
        (0.4, 0.5),
        (0.7, 0.9),
    ]


def test_repair_rapid_phrase_boundaries_does_not_bridge_isolated_transition() -> None:
    config = MelodyConfig(sample_rate=100, hop_length=10, repeated_note_onset_threshold=0.5)
    frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=None,
            midi=None,
            voiced=False,
            voiced_probability=0,
            onset_strength=0.9 if index == 3 else 0,
            rms=0.5,
        )
        for index in range(6)
    ]
    notes = [
        DetectedNote(name="C4", pitch=60, start_seconds=0, end_seconds=0.2, duration_seconds=0.2, velocity=100),
        DetectedNote(name="D4", pitch=62, start_seconds=0.4, end_seconds=0.6, duration_seconds=0.2, velocity=100),
    ]

    repaired = repair_rapid_phrase_boundaries(frames, notes, config)

    assert repaired == notes
