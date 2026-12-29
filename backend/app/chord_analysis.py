"""Small, deterministic full-track chord timeline analysis for uploaded audio."""

from __future__ import annotations

import tempfile
import logging
import subprocess
from pathlib import Path

import librosa
import numpy as np

from app.hum_chords import reduce_voice, refine


PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MAJOR_INTERVALS = (0, 4, 7)
MINOR_INTERVALS = (0, 3, 7)
ANALYSIS_WINDOW_SECONDS = 4.0
RELATIVE_KEY_AMBIGUITY_RATIO = 0.05
logger = logging.getLogger(__name__)


class ChordAnalysisError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _template(root: int, intervals: tuple[int, ...]) -> np.ndarray:
    value = np.zeros(12, dtype=np.float64)
    value[[(root + interval) % 12 for interval in intervals]] = 1.0
    return value / np.linalg.norm(value)


CHORD_TEMPLATES = tuple(
    (f"{PITCH_NAMES[root]}", _template(root, MAJOR_INTERVALS))
    for root in range(12)
) + tuple(
    (f"{PITCH_NAMES[root]}m", _template(root, MINOR_INTERVALS))
    for root in range(12)
)


def _best_chord(chroma: np.ndarray) -> str:
    normalized = chroma / max(float(np.linalg.norm(chroma)), 1e-12)
    return max(CHORD_TEMPLATES, key=lambda candidate: float(np.dot(normalized, candidate[1])))[0]


def _independent_pitch_classes(audio: np.ndarray, sample_rate: int, hop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure simultaneous pitches while discounting overtones of lower peaks."""
    length = round(0.18 * sample_rate)
    taper = np.hanning(length)
    fft_size = 1 << (4 * length - 1).bit_length()
    padded = np.pad(audio, (length // 2, length))
    strengths = np.zeros((12, (len(audio) + hop - 1) // hop))
    levels = np.zeros(strengths.shape[1])
    rms = np.zeros_like(levels)
    for frame, start in enumerate(range(0, len(audio), hop)):
        window = padded[start:start + length] * taper
        rms[frame] = np.sqrt(np.mean(window ** 2))
        spectrum = np.abs(np.fft.rfft(window, fft_size))
        maximum = spectrum.max()
        levels[frame] = maximum
        peaks = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] >= spectrum[2:])) + 1
        frequencies = peaks * sample_rate / fft_size
        usable = (frequencies >= 65) & (frequencies <= 1400) & (spectrum[peaks] > maximum * 0.025)
        fundamentals: list[float] = []
        for peak in peaks[usable]:
            left, middle, right = spectrum[peak - 1:peak + 2]
            offset = 0.5 * (left - right) / (left - 2 * middle + right)
            frequency = (peak + offset) * sample_rate / fft_size
            ratios = [frequency / lower for lower in fundamentals]
            if any(round(ratio) >= 2 and abs(ratio - round(ratio)) < 0.025 * round(ratio) for ratio in ratios):
                continue
            fundamentals.append(frequency)
            midi = 69 + 12 * np.log2(frequency / 440)
            pitch_class = round(midi) % 12
            if abs(midi - round(midi)) < 0.38:
                strengths[pitch_class, frame] = max(strengths[pitch_class, frame], middle / maximum)
    # Relative peaks in the noise before and after a take can resemble a triad.
    noise_floor = min(2.5 * np.percentile(rms, 10), 0.09 * np.percentile(rms, 95))
    return strengths, strengths * levels, rms >= noise_floor


def _split_chord_attacks(segments, amplitudes: np.ndarray, frame_seconds: float):
    masks = {name: template > 0 for name, template in CHORD_TEMPLATES}
    result = []
    for segment in segments:
        label = segment["chord"]
        start = segment["start_seconds"]
        end = segment["end_seconds"]
        if label in masks:
            tones = amplitudes[masks[label]]
            for frame in range(round(start / frame_seconds) + 3, min(round(end / frame_seconds) - 2, tones.shape[1] - 1)):
                # A fresh attack lifts all three tones together. A loud melody
                # note crossing a held chord usually lifts only one of them.
                before = tones[:, frame - 2]
                after = np.minimum(tones[:, frame], tones[:, frame + 1])
                boundary = (frame - 1) * frame_seconds
                prior = tones[:, max(round(start / frame_seconds), frame - 7):frame - 2]
                sounded_before = np.any(np.all(prior > 0.15 * after[:, None], axis=0))
                if sounded_before and boundary - start >= 0.24 and end - boundary >= 0.16 and np.all(after > 2.5 * before):
                    result.append({"start_seconds": start, "end_seconds": boundary, "chord": label})
                    start = boundary
        result.append({**segment, "start_seconds": start})
    return result


def _supported_triad(frames: np.ndarray) -> str:
    # Score the weakest member in each frame so successive solo notes
    # cannot combine into a chord. Median support suppresses brief transients.
    if frames.shape[1] < 5:  # Less than 200 ms at the detailed analysis hop.
        return "Unclear"
    scores = [np.median(frames[template > 0].min(axis=0)) for _, template in CHORD_TEMPLATES]
    best = int(np.argmax(scores))
    return CHORD_TEMPLATES[best][0] if scores[best] > 0.08 else "Unclear"


def _key_diagnostics(chroma: np.ndarray) -> dict[str, object]:
    major_scale = (0, 2, 4, 5, 7, 9, 11)
    minor_scale = (0, 2, 3, 5, 7, 8, 10)
    candidates: list[dict[str, object]] = []
    for root in range(12):
        candidates.append({
            "key": f"{PITCH_NAMES[root]} major",
            "root_pitch_class": root,
            "mode": "major",
            "raw_chroma_score": float(chroma[[(root + step) % 12 for step in major_scale]].sum()),
        })
        candidates.append({
            "key": f"{PITCH_NAMES[root]} minor",
            "root_pitch_class": root,
            "mode": "minor",
            "raw_chroma_score": float(chroma[[(root + step) % 12 for step in minor_scale]].sum()),
        })
    ranked = sorted(candidates, key=lambda candidate: float(candidate["raw_chroma_score"]), reverse=True)
    best, second = ranked[:2]
    relative = next(
        (
            candidate
            for candidate in ranked
            if candidate["mode"] != best["mode"]
            and (
                (best["mode"] == "major" and candidate["root_pitch_class"] == (int(best["root_pitch_class"]) - 3) % 12)
                or (best["mode"] == "minor" and candidate["root_pitch_class"] == (int(best["root_pitch_class"]) + 3) % 12)
            )
        ),
        None,
    )
    margin = float(best["raw_chroma_score"]) - float(second["raw_chroma_score"])
    relative_margin = (
        float(best["raw_chroma_score"]) - float(relative["raw_chroma_score"])
        if relative is not None
        else None
    )
    is_ambiguous = relative is not None and relative_margin / max(float(best["raw_chroma_score"]), 1e-12) <= RELATIVE_KEY_AMBIGUITY_RATIO
    major, minor = (best, relative) if best["mode"] == "major" else (relative, best)
    return {
        "detected_key": str(best["key"]),
        "key_display_label": f"{best['key']} / {relative['key']}" if is_ambiguous else f"Likely key: {best['key']}",
        "key_detection": {
            "best_key": best,
            "second_best_key": second,
            "score_margin": margin,
            "relative_major_minor": {"major_key": major, "minor_key": minor} if relative is not None else None,
            "is_relative_major_minor_ambiguous": is_ambiguous,
        },
    }


def analyze_uploaded_audio(content: bytes, suffix: str, *, detailed: bool = False, reduce_hum: bool = False) -> dict[str, object]:
    """Normalize supported uploads, then return template-matched chord regions."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as source:
        source.write(content)
        source_path = Path(source.name)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as normalized:
        normalized_path = Path(normalized.name)
    try:
        logger.info("chord_analysis_stage=audio_normalization_started suffix=%s temporary_path=%s", suffix, source_path)
        process = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(source_path), "-vn", "-ac", "1", "-ar", "22050", "-f", "wav", "-y", str(normalized_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if process.returncode:
            logger.error("chord_analysis_stage=audio_normalization_failed stderr=%s", process.stderr.strip())
            raise ChordAnalysisError("audio_decode_failed", "The audio file could not be decoded")
        logger.info("chord_analysis_stage=audio_decode_started normalized_path=%s", normalized_path)
        audio, sample_rate = librosa.load(normalized_path, sr=None, mono=True)
    except ChordAnalysisError:
        raise
    except Exception as exc:  # librosa exposes decoder-specific exception classes.
        logger.exception("chord_analysis_stage=audio_decode_failed")
        raise ChordAnalysisError("audio_decode_failed", "The audio file could not be decoded") from exc
    finally:
        source_path.unlink(missing_ok=True)
        normalized_path.unlink(missing_ok=True)

    if not len(audio):
        raise ChordAnalysisError("invalid_audio_file", "The audio file is empty")
    duration = float(len(audio) / sample_rate)
    logger.info("chord_analysis_stage=audio_decoded sample_rate=%s duration_seconds=%.3f", sample_rate, duration)
    logger.info("chord_analysis_stage=chord_analyzer_invoked")
    chroma = librosa.feature.chroma_cqt(y=audio, sr=sample_rate, hop_length=512)
    if not chroma.size or not np.isfinite(chroma).all() or float(chroma.sum()) == 0:
        raise ChordAnalysisError("chord_analysis_failed", "The audio file has no usable harmonic content")

    hop = round(0.04 * sample_rate) if detailed else 512
    chord_frames = chroma
    if detailed:
        chord_frames, amplitudes, active = _independent_pitch_classes(audio, sample_rate, hop)
    if detailed and reduce_hum:
        residual, _, residual_active = _independent_pitch_classes(reduce_voice(audio, sample_rate), sample_rate, hop)
    frame_seconds = hop / sample_rate
    window_seconds = 0.5 if detailed else ANALYSIS_WINDOW_SECONDS
    window_frames = max(1, round(window_seconds / frame_seconds))
    segments: list[dict[str, float | str]] = []
    for start_frame in range(0, chord_frames.shape[1], window_frames):
        end_frame = min(chord_frames.shape[1], start_frame + window_frames)
        frames = chord_frames[:, start_frame:end_frame]
        chord = (_supported_triad(frames[:, active[start_frame:end_frame]]) if detailed
                 else _best_chord(frames.mean(axis=1)))
        if detailed and reduce_hum and chord == "Unclear":
            block = slice(start_frame, end_frame)
            usable = active[block] & residual_active[block]
            chord = _supported_triad(residual[:, block][:, usable])
        start_seconds = start_frame * frame_seconds
        end_seconds = min(duration, end_frame * frame_seconds)
        if end_seconds <= start_seconds:
            continue
        if segments and segments[-1]["chord"] == chord:
            segments[-1]["end_seconds"] = end_seconds
        else:
            segments.append({"start_seconds": start_seconds, "end_seconds": end_seconds, "chord": chord})

    if detailed:
        segments = _split_chord_attacks(segments, amplitudes, frame_seconds)

        if reduce_hum:
            segments = refine(segments, chord_frames, amplitudes, active, frame_seconds)

    result = {
        "title": "Uploaded audio",
        "duration_seconds": duration,
        "analysis_window_seconds": window_seconds,
        "segments": segments,
    }
    result.update(_key_diagnostics(chroma.mean(axis=1)))
    logger.info("chord_analysis_stage=chord_segments_generated segment_count=%s", len(segments))
    return result
