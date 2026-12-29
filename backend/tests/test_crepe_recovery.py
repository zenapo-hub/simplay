from app.config import MelodyConfig
from app.crepe_recovery import RecoveryConfig, crepe_missing_pitch_candidate
from app.models import DetectedNote, PitchFrame


def note(pitch: int, start: float, end: float) -> DetectedNote:
    return DetectedNote(
        name=f"N{pitch}",
        pitch=pitch,
        start_seconds=start,
        end_seconds=end,
        duration_seconds=end - start,
        velocity=100,
        boundary_reason="pitch",
    )


def frame(
    time: float,
    pitch: float | None,
    probability: float,
    *,
    rms: float = 1,
    onset: float = 0,
) -> PitchFrame:
    return PitchFrame(
        time_seconds=time,
        frequency_hz=220 if pitch is not None else None,
        midi=pitch,
        voiced=pitch is not None,
        voiced_probability=probability,
        rms=rms,
        onset_strength=onset,
    )


def configs() -> tuple[MelodyConfig, MelodyConfig, RecoveryConfig]:
    production = MelodyConfig(
        sample_rate=1000,
        hop_length=10,
        frame_length=100,
        voiced_probability_threshold=0.6,
        median_filter_frames=1,
        stable_pitch_duration_seconds=0.03,
        max_unvoiced_gap_seconds=0.01,
        minimum_note_duration_seconds=0.05,
    )
    crepe = MelodyConfig(
        sample_rate=1000,
        hop_length=10,
        frame_length=100,
        voiced_probability_threshold=0.55,
        median_filter_frames=1,
        stable_pitch_duration_seconds=0.03,
        max_unvoiced_gap_seconds=0.01,
        minimum_note_duration_seconds=0.05,
    )
    recovery = RecoveryConfig(
        minimum_duration_seconds=0.03,
        transition_guard_seconds=0.04,
    )
    return production, crepe, recovery


def test_recovery_inserts_only_stable_crepe_pitch_in_unsupported_active_gap() -> None:
    production_config, crepe_config, recovery_config = configs()
    production = [note(60, 0.1, 0.3), note(64, 0.7, 0.9)]
    pyin = [frame(index / 100, None, 0, onset=0.8 if index == 40 else 0) for index in range(100)]
    crepe = [frame(index / 100, 62 if 40 <= index <= 54 else None, 0.9) for index in range(100)]

    candidate, proposals = crepe_missing_pitch_candidate(
        pyin, crepe, production, production_config, crepe_config, recovery_config
    )

    assert [item.pitch for item in candidate] == [60, 62, 64]
    assert candidate[0] == production[0]
    assert candidate[2] == production[1]
    assert [item.pitch for item in proposals if item.accepted] == [62]


def test_recovery_rejects_region_with_stable_pyin_evidence() -> None:
    production_config, crepe_config, recovery_config = configs()
    pyin = [frame(index / 100, 62 if 40 <= index <= 54 else None, 0.9) for index in range(100)]
    crepe = [frame(index / 100, 62 if 40 <= index <= 54 else None, 0.9) for index in range(100)]

    candidate, proposals = crepe_missing_pitch_candidate(
        pyin, crepe, [], production_config, crepe_config, recovery_config
    )

    assert candidate == []
    assert "STABLE_PYIN_EVIDENCE_PRESENT" in proposals[0].rejection_reasons


def test_recovery_rejects_neighboring_pitch_transition_fragment() -> None:
    production_config, crepe_config, recovery_config = configs()
    production = [note(60, 0.45, 0.8)]
    pyin = [frame(index / 100, None, 0) for index in range(100)]
    crepe = [frame(index / 100, 61 if 30 <= index <= 40 else None, 0.9) for index in range(100)]

    candidate, proposals = crepe_missing_pitch_candidate(
        pyin, crepe, production, production_config, crepe_config, recovery_config
    )

    assert candidate == production
    assert "PYIN_BOUNDARY_TRANSITION_FRAGMENT" in proposals[0].rejection_reasons


def test_recovery_rejects_crepe_harmonic_of_weak_pyin_track() -> None:
    production_config, crepe_config, recovery_config = configs()
    pyin = [
        frame(index / 100, 60 if 40 <= index <= 54 else None, 0.3)
        for index in range(100)
    ]
    crepe = [frame(index / 100, 72 if 40 <= index <= 54 else None, 0.9) for index in range(100)]

    candidate, proposals = crepe_missing_pitch_candidate(
        pyin, crepe, [], production_config, crepe_config, recovery_config
    )

    assert candidate == []
    assert proposals[0].octave_harmonic_risk
    assert "OCTAVE_HARMONIC_RISK" in proposals[0].rejection_reasons
