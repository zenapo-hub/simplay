from dataclasses import dataclass, replace
from typing import Protocol

import librosa
import numpy as np

from app.config import MelodyConfig
from app.models import PitchFrame


class PitchExtractor(Protocol):
    name: str
    version: str

    def extract(self, audio: np.ndarray, sample_rate: int) -> list[PitchFrame]: ...


@dataclass(frozen=True)
class CrepeExtractorConfig:
    sample_rate: int = 16000
    hop_length: int = 160
    frame_length: int = 1024
    fmin_hz: float = 65.4
    fmax_hz: float = 1046.5
    model: str = "full"
    decoder: str = "viterbi"
    periodicity_filter_frames: int = 3
    periodicity_threshold: float = 0.21

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.hop_length <= 0 or self.frame_length <= 0:
            raise ValueError("CREPE timing settings must be positive")
        if not 0 < self.fmin_hz < self.fmax_hz <= 2006:
            raise ValueError("CREPE frequency range must be ordered and at most 2006 Hz")
        if self.model not in {"tiny", "full"}:
            raise ValueError("CREPE model must be tiny or full")
        if self.decoder not in {"argmax", "viterbi", "weighted_argmax"}:
            raise ValueError("Unsupported CREPE decoder")
        if self.periodicity_filter_frames < 1 or self.periodicity_filter_frames % 2 == 0:
            raise ValueError("CREPE periodicity filter must be a positive odd number")
        if not 0 <= self.periodicity_threshold <= 1:
            raise ValueError("CREPE periodicity threshold must be between zero and one")

    def cleaner_config(self, production: MelodyConfig) -> MelodyConfig:
        return replace(
            production,
            sample_rate=self.sample_rate,
            hop_length=self.hop_length,
            frame_length=self.frame_length,
            fmin_hz=self.fmin_hz,
            fmax_hz=self.fmax_hz,
            voiced_probability_threshold=self.periodicity_threshold,
            median_filter_frames=5,
        )


class PyinPitchExtractor:
    name = "pyin"
    version = "librosa-pyin/1"

    def __init__(self, config: MelodyConfig) -> None:
        self.config = config

    def extract(self, audio: np.ndarray, sample_rate: int) -> list[PitchFrame]:
        if sample_rate != self.config.sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=self.config.sample_rate
            )
        from app.melody import track_pitch

        return track_pitch(audio, self.config)


def _viterbi_bin_centers(logits):
    """Keep CREPE's Viterbi path, but discard random frequency dithering.

    torchcrepe 0.0.24 adds triangular noise in bins_to_cents. The offset
    below is the pinned library's pitch-bin origin, in cents above 10 Hz.
    Using bin centers makes downstream note decisions reproducible without
    seeding or resetting process-wide random generators.
    """
    import torchcrepe
    bins, _ = torchcrepe.decode.viterbi(logits)
    cents = torchcrepe.CENTS_PER_BIN * bins + 1997.3794084376191
    return bins, torchcrepe.convert.cents_to_frequency(cents)


class TorchCrepePitchExtractor:
    name = "crepe"

    def __init__(self, config: CrepeExtractorConfig | None = None) -> None:
        self.config = config or CrepeExtractorConfig()

    @property
    def version(self) -> str:
        suffix = "-bin-centers" if self.config.decoder == "viterbi" else ""
        return f"torchcrepe/0.0.24-{self.config.model}-{self.config.decoder}{suffix}"

    def extract(self, audio: np.ndarray, sample_rate: int) -> list[PitchFrame]:
        import torch
        import torchcrepe

        if sample_rate != self.config.sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=self.config.sample_rate
            )
        samples = np.asarray(audio, dtype=np.float32)
        tensor = torch.from_numpy(samples).unsqueeze(0)
        decoder = _viterbi_bin_centers if self.config.decoder == "viterbi" else getattr(torchcrepe.decode, self.config.decoder)
        with torch.inference_mode():
            pitch, periodicity = torchcrepe.predict(
                tensor,
                self.config.sample_rate,
                self.config.hop_length,
                self.config.fmin_hz,
                self.config.fmax_hz,
                self.config.model,
                decoder=decoder,
                return_periodicity=True,
                batch_size=512,
                device="cpu",
                pad=True,
            )
            periodicity = torchcrepe.filter.median(
                periodicity, self.config.periodicity_filter_frames
            )
        frequencies = pitch.squeeze(0).cpu().numpy()
        confidences = periodicity.squeeze(0).cpu().numpy()
        onset_strengths = librosa.onset.onset_strength(
            y=samples,
            sr=self.config.sample_rate,
            hop_length=self.config.hop_length,
        )
        rms_values = librosa.feature.rms(
            y=samples,
            frame_length=self.config.frame_length,
            hop_length=self.config.hop_length,
        )[0]
        onset_peak = float(np.max(onset_strengths)) if len(onset_strengths) else 0
        if onset_peak > 0:
            onset_strengths = onset_strengths / onset_peak

        frames = []
        for index, (frequency, confidence) in enumerate(
            zip(frequencies, confidences, strict=True)
        ):
            frequency_value = float(frequency)
            confidence_value = float(confidence)
            if not np.isfinite(confidence_value):
                confidence_value = 0.0
            confidence_value = max(0.0, min(1.0, confidence_value))
            has_pitch = np.isfinite(frequency_value) and frequency_value > 0
            frames.append(
                PitchFrame(
                    time_seconds=round(
                        index * self.config.hop_length / self.config.sample_rate, 4
                    ),
                    frequency_hz=round(frequency_value, 3) if has_pitch else None,
                    midi=(
                        round(float(librosa.hz_to_midi(frequency_value)), 3)
                        if has_pitch
                        else None
                    ),
                    voiced=has_pitch,
                    voiced_probability=round(confidence_value, 4),
                    onset_strength=(
                        round(float(onset_strengths[index]), 4)
                        if index < len(onset_strengths)
                        else 0
                    ),
                    rms=(
                        round(float(rms_values[index]), 5)
                        if index < len(rms_values)
                        else 0
                    ),
                )
            )
        return frames
