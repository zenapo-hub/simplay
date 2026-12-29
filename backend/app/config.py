import os
from dataclasses import asdict, dataclass

from app.models import MelodySettings


@dataclass(frozen=True)
class MelodyConfig:
    sample_rate: int = 22050
    frame_length: int = 2048
    hop_length: int = 256
    fmin_hz: float = 65.4
    fmax_hz: float = 1046.5
    voiced_probability_threshold: float = 0.60
    median_filter_frames: int = 5
    pitch_tolerance_semitones: float = 0.6
    stable_pitch_duration_seconds: float = 0.08
    max_unvoiced_gap_seconds: float = 0.06
    minimum_note_duration_seconds: float = 0.165
    merge_gap_seconds: float = 0.12
    repeated_note_onset_threshold: float = 0.35
    repeated_note_min_interval_seconds: float = 0.18
    repeated_note_rms_dip_ratio: float = 0.75
    repeated_note_energy_lookback_seconds: float = 0.08

    @classmethod
    def from_environment(cls) -> "MelodyConfig":
        defaults = cls()
        return cls(
            sample_rate=int(os.getenv("PYIN_SAMPLE_RATE", defaults.sample_rate)),
            frame_length=int(os.getenv("PYIN_FRAME_LENGTH", defaults.frame_length)),
            hop_length=int(os.getenv("PYIN_HOP_LENGTH", defaults.hop_length)),
            fmin_hz=float(os.getenv("PYIN_FMIN_HZ", defaults.fmin_hz)),
            fmax_hz=float(os.getenv("PYIN_FMAX_HZ", defaults.fmax_hz)),
            voiced_probability_threshold=float(
                os.getenv("PYIN_VOICED_PROBABILITY", defaults.voiced_probability_threshold)
            ),
            median_filter_frames=int(os.getenv("PYIN_MEDIAN_FILTER_FRAMES", defaults.median_filter_frames)),
            pitch_tolerance_semitones=float(
                os.getenv("PYIN_PITCH_TOLERANCE", defaults.pitch_tolerance_semitones)
            ),
            stable_pitch_duration_seconds=float(
                os.getenv("PYIN_STABLE_PITCH_SECONDS", defaults.stable_pitch_duration_seconds)
            ),
            max_unvoiced_gap_seconds=float(
                os.getenv("PYIN_MAX_UNVOICED_GAP_SECONDS", defaults.max_unvoiced_gap_seconds)
            ),
            minimum_note_duration_seconds=float(
                os.getenv("PYIN_MIN_NOTE_SECONDS", defaults.minimum_note_duration_seconds)
            ),
            merge_gap_seconds=float(os.getenv("PYIN_MERGE_GAP_SECONDS", defaults.merge_gap_seconds)),
            repeated_note_onset_threshold=float(
                os.getenv("PYIN_REPEATED_ONSET_THRESHOLD", defaults.repeated_note_onset_threshold)
            ),
            repeated_note_min_interval_seconds=float(
                os.getenv("PYIN_REPEATED_MIN_INTERVAL_SECONDS", defaults.repeated_note_min_interval_seconds)
            ),
            repeated_note_rms_dip_ratio=float(
                os.getenv("PYIN_REPEATED_RMS_DIP_RATIO", defaults.repeated_note_rms_dip_ratio)
            ),
            repeated_note_energy_lookback_seconds=float(
                os.getenv("PYIN_REPEATED_ENERGY_LOOKBACK_SECONDS", defaults.repeated_note_energy_lookback_seconds)
            ),
        )

    @classmethod
    def from_settings(cls, settings: MelodySettings) -> "MelodyConfig":
        return cls(**settings.model_dump())

    def response_model(self) -> MelodySettings:
        return MelodySettings(**asdict(self))
