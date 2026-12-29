import pytest

from app.config import MelodyConfig
from app.extractor_evaluation import _infer_timed_transposition, threshold_crepe_frames
from app.models import PitchFrame
from app.pitch_extractors import CrepeExtractorConfig, TorchCrepePitchExtractor


def frame(confidence: float) -> PitchFrame:
    return PitchFrame(
        time_seconds=0,
        frequency_hz=261.626,
        midi=60,
        voiced=True,
        voiced_probability=confidence,
    )


def test_crepe_cleaner_config_preserves_downstream_behavior_settings() -> None:
    production = MelodyConfig(
        pitch_tolerance_semitones=0.7,
        stable_pitch_duration_seconds=0.09,
        minimum_note_duration_seconds=0.17,
        merge_gap_seconds=0.13,
    )

    candidate = CrepeExtractorConfig(periodicity_threshold=0.25).cleaner_config(
        production
    )

    assert candidate.sample_rate == 16000
    assert candidate.hop_length == 160
    assert candidate.frame_length == 1024
    assert candidate.voiced_probability_threshold == 0.25
    assert candidate.pitch_tolerance_semitones == production.pitch_tolerance_semitones
    assert candidate.stable_pitch_duration_seconds == production.stable_pitch_duration_seconds
    assert candidate.minimum_note_duration_seconds == production.minimum_note_duration_seconds
    assert candidate.merge_gap_seconds == production.merge_gap_seconds
    assert production.sample_rate == 22050


def test_crepe_periodicity_threshold_is_inclusive() -> None:
    thresholded = threshold_crepe_frames(
        [frame(0.2099), frame(0.21), frame(0.2101)], 0.21
    )

    assert [item.voiced for item in thresholded] == [False, True, True]
    assert [item.midi for item in thresholded] == [60, 60, 60]


def test_crepe_configuration_rejects_invalid_model_and_timing() -> None:
    with pytest.raises(ValueError):
        CrepeExtractorConfig(model="medium")
    with pytest.raises(ValueError):
        CrepeExtractorConfig(hop_length=0)
    with pytest.raises(ValueError):
        CrepeExtractorConfig(periodicity_filter_frames=2)


def test_extractor_version_reflects_effective_configuration() -> None:
    extractor = TorchCrepePitchExtractor(
        CrepeExtractorConfig(model="tiny", decoder="weighted_argmax")
    )

    assert extractor.version == "torchcrepe/0.0.24-tiny-weighted_argmax"


def test_timed_transposition_is_not_biased_by_missing_opening_pitch() -> None:
    frames = [
        PitchFrame(
            time_seconds=time,
            frequency_hz=146.8,
            midi=pitch,
            voiced=True,
            voiced_probability=0.9,
        )
        for time, pitch in [(2.1, 50), (2.6, 50), (3.1, 52), (3.5, 52)]
    ]

    transposition = _infer_timed_transposition(
        [60, 60, 62, 62, 64, 64],
        [1, 1, 1, 1, 1, 1],
        frames,
        1.0,
        4.0,
        MelodyConfig(),
    )

    assert transposition == -12


def test_crepe_repeated_audio_has_identical_pitch_frames():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    t = np.arange(8000) / 16000
    audio = (.2*np.sin(2*np.pi*220*t)).astype(np.float32)
    extractor = TorchCrepePitchExtractor(CrepeExtractorConfig(model='tiny'))
    first = extractor.extract(audio, 16000)
    extractor.extract(audio*.5, 16000)
    second = extractor.extract(audio, 16000)
    assert first == second
