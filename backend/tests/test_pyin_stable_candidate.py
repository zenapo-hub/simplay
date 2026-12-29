from app.config import MelodyConfig
from app.models import PitchFrame
from app.pyin_stable_candidate import stabilize_pyin_frames


def test_stable_pyin_candidate_emits_only_persistent_confident_pitch_runs() -> None:
    config = MelodyConfig(
        sample_rate=100,
        hop_length=1,
        stable_pitch_duration_seconds=0.03,
    )
    frames = [
        PitchFrame(time_seconds=index / 100, frequency_hz=261.626, midi=60.0, voiced=True, voiced_probability=0.99)
        for index in range(4)
    ] + [
        PitchFrame(time_seconds=0.04, frequency_hz=293.665, midi=62.0, voiced=True, voiced_probability=0.99),
        PitchFrame(time_seconds=0.05, frequency_hz=293.665, midi=62.0, voiced=True, voiced_probability=0.99),
    ]

    notes = stabilize_pyin_frames(frames, config)

    assert [(note.pitch, note.start_seconds, note.end_seconds) for note in notes] == [
        (60, 0.0, 0.04),
    ]
