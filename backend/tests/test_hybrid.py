from app.config import MelodyConfig
from app.hybrid import hybrid_secondary_signal_candidate
from app.models import DetectedNote, PitchFrame


def note(pitch: int, start: float, end: float) -> DetectedNote:
    return DetectedNote(
        name=f"n{pitch}",
        pitch=pitch,
        start_seconds=start,
        end_seconds=end,
        duration_seconds=end - start,
        velocity=100,
    )


def frame(time: float, pitch: float | None, *, onset: float = 0) -> PitchFrame:
    return PitchFrame(
        time_seconds=time,
        frequency_hz=440 if pitch is not None else None,
        midi=pitch,
        voiced=pitch is not None,
        voiced_probability=0.3,
        onset_strength=onset,
        rms=0.5,
    )


def config() -> MelodyConfig:
    return MelodyConfig(
        sample_rate=100,
        hop_length=10,
        pitch_tolerance_semitones=0.6,
        repeated_note_onset_threshold=0.5,
    )


def test_hybrid_backtracks_attack_only_with_matching_pyin_support() -> None:
    production = [note(60, 0.3, 0.7)]
    basic = [note(84, 0.1, 0.6)]
    frames = [frame(0.1, 60), frame(0.2, 60), frame(0.3, 60)]

    candidate, changes = hybrid_secondary_signal_candidate(
        frames, basic, production, config()
    )

    assert candidate[0].pitch == 60
    assert candidate[0].start_seconds == 0.1
    assert changes[0].kind == "ATTACK_BOUNDARY"
    assert all(item.pitch != 84 for item in candidate)


def test_hybrid_rejects_basic_attack_without_matching_pyin_pitch() -> None:
    production = [note(60, 0.3, 0.7)]
    basic = [note(84, 0.1, 0.6)]
    frames = [frame(0.1, 64), frame(0.2, 64), frame(0.3, 60)]

    candidate, changes = hybrid_secondary_signal_candidate(
        frames, basic, production, config()
    )

    assert candidate == production
    assert changes == []


def test_hybrid_moves_transition_between_independently_supported_pyin_pitches() -> None:
    production = [note(60, 0, 0.2), note(62, 0.4, 0.7)]
    basic = [note(90, 0.3, 0.6)]
    frames = [
        frame(0.15, 60),
        frame(0.2, 60),
        frame(0.3, 62),
        frame(0.4, 62),
    ]

    candidate, changes = hybrid_secondary_signal_candidate(
        frames, basic, production, config()
    )

    assert [(item.pitch, item.start_seconds, item.end_seconds) for item in candidate] == [
        (60, 0, 0.3),
        (62, 0.3, 0.7),
    ]
    assert changes[0].kind == "TRANSITION_BOUNDARY"


def test_hybrid_splits_repeated_event_only_with_pyin_and_onset_support() -> None:
    production = [note(60, 0, 0.6)]
    basic = [note(84, 0, 0.2), note(72, 0.3, 0.55)]
    frames = [
        frame(0.15, 60),
        frame(0.2, 60),
        frame(0.3, 60, onset=0.9),
        frame(0.4, 60),
    ]

    candidate, changes = hybrid_secondary_signal_candidate(
        frames, basic, production, config(), allow_repeated_splits=True
    )

    assert [(item.pitch, item.start_seconds, item.end_seconds) for item in candidate] == [
        (60, 0, 0.3),
        (60, 0.3, 0.6),
    ]
    assert changes[0].kind == "REPEATED_EVENT"


def test_hybrid_leaves_missing_pyin_pitch_failures_unchanged() -> None:
    production = [note(60, 0.3, 0.7)]
    basic = [note(62, 0.1, 0.6)]
    frames = [frame(0.1, 60), frame(0.2, 60)]

    candidate, changes = hybrid_secondary_signal_candidate(
        frames, basic, production, config(), missing_pyin_pitch=True
    )

    assert candidate == production
    assert changes == []
