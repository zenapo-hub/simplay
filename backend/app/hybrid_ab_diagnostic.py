"""Read-only local A/B: pYIN pitch identity with frozen temporal onset splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import torch

from app.config import MelodyConfig
from app.humtrans_metrics import DEFAULT_FRAME_STEP_SECONDS, NoteEvent
from app.learned_transcriber import (
    DECODER_LOCAL_PEAK_RADIUS_FRAMES,
    DECODER_ONSET_THRESHOLD,
    DECODER_REFRACTORY_FRAMES,
    _features,
    _local_infer_model,
    _normalize_recording,
    _write_local_render,
)
from app.melody import clean_pitch_frames, track_pitch


SCHEMA_VERSION = "hybrid-ab/1"
MIN_REPEATED_SEGMENT_SECONDS = 0.08
PYIN_ONLY_FILENAME = "pyin-only.json"
ACOUSTIC_PEAKS_FILENAME = "acoustic-rms-spectral-peaks.json"
TEMPORAL_PEAKS_FILENAME = "temporal-model-onset-peaks.json"
BASIC_PITCH_CANDIDATES_FILENAME = "basic-pitch-onset-candidates.json"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peak_frames(probabilities: Sequence[float]) -> list[int]:
    """Apply the frozen temporal decoder's peak and refractory rules only."""
    peaks: list[int] = []
    for index, value in enumerate(probabilities):
        left = max(0, index - DECODER_LOCAL_PEAK_RADIUS_FRAMES)
        right = min(len(probabilities), index + DECODER_LOCAL_PEAK_RADIUS_FRAMES + 1)
        if value < DECODER_ONSET_THRESHOLD or value < max(probabilities[left:right]):
            continue
        if peaks and index - peaks[-1] < DECODER_REFRACTORY_FRAMES:
            continue
        peaks.append(index)
    return peaks


def temporal_onset_peaks(audio: Path, checkpoint: Path) -> tuple[list[dict[str, float]], float]:
    """Get frozen onset peaks; pitch logits are intentionally ignored."""
    _payload, model = _local_infer_model(checkpoint)
    features = _normalize_recording(_features(audio))
    if not len(features):
        raise ValueError("audio produced no feature frames")
    with torch.inference_mode():
        _pitch_logits, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
    probabilities = torch.sigmoid(onset_logits[0]).cpu().tolist()
    return (
        [
            {
                "frame": frame,
                "time_seconds": frame * DEFAULT_FRAME_STEP_SECONDS,
                "probability": float(probabilities[frame]),
            }
            for frame in _peak_frames(probabilities)
        ],
        len(features) * DEFAULT_FRAME_STEP_SECONDS,
    )


def _acoustic_peaks(audio: Path, config: MelodyConfig) -> dict[str, Any]:
    """Expose fixed RMS and spectral-flux evidence without decoding notes."""
    samples, _sample_rate = librosa.load(audio, sr=config.sample_rate, mono=True)
    rms = librosa.feature.rms(
        y=samples, frame_length=config.frame_length, hop_length=config.hop_length
    )[0]
    flux = librosa.onset.onset_strength(
        y=samples, sr=config.sample_rate, hop_length=config.hop_length
    )
    frame_count = min(len(rms), len(flux))
    rms, flux = rms[:frame_count], flux[:frame_count]
    max_flux = float(flux.max()) if len(flux) else 0.0
    normalized_flux = flux / max_flux if max_flux else flux

    def peaks(values: np.ndarray, minimum: float) -> list[dict[str, float | int]]:
        selected: list[dict[str, float | int]] = []
        for frame, value in enumerate(values):
            left, right = max(0, frame - 3), min(len(values), frame + 4)
            if value < minimum or value < values[left:right].max():
                continue
            selected.append(
                {
                    "frame": frame,
                    "time_seconds": round(frame * config.hop_length / config.sample_rate, 6),
                    "value": float(value),
                }
            )
        return selected

    return {
        "schema_version": "repeated-note-ab-acoustic/1",
        "method": "local maxima only; no threshold selection or note decoding",
        "frame_grid": {
            "sample_rate": config.sample_rate,
            "hop_length": config.hop_length,
            "frame_step_seconds": config.hop_length / config.sample_rate,
        },
        "rms_threshold": float(rms.max() * 0.1) if len(rms) else 0.0,
        "spectral_flux_threshold": 0.35,
        "rms_peaks": peaks(rms, float(rms.max() * 0.1) if len(rms) else 0.0),
        "spectral_flux_peaks": peaks(normalized_flux, 0.35),
    }


def _basic_pitch_onset_candidates(audio: Path) -> dict[str, Any]:
    """Keep Basic Pitch as onset evidence only; it never selects pYIN pitches."""
    from basic_pitch.inference import predict

    _model_output, _midi, events = predict(str(audio))
    candidates = [
        {
            "onset_seconds": float(start),
            "end_seconds": float(end),
            "basic_pitch_midi": float(pitch),
            "amplitude": float(amplitude),
        }
        for start, end, pitch, amplitude, _bends in sorted(events)
    ]
    return {
        "schema_version": "repeated-note-ab-basic-pitch/1",
        "method": "Basic Pitch note starts are onset candidates only; pitches do not alter pYIN",
        "candidates": candidates,
    }


def run_repeated_note_ab(
    *, audio: Path, checkpoint: Path, output_root: Path, pyin_timeline: Path | None = None
) -> dict[str, Any]:
    """Write four local A/B evidence artifacts without production or benchmark paths."""
    if not audio.is_file():
        raise ValueError(f"audio does not exist: {audio}")
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint does not exist: {checkpoint}")

    config = MelodyConfig.from_environment()
    peaks, duration_seconds = temporal_onset_peaks(audio, checkpoint)
    if pyin_timeline is not None:
        if not pyin_timeline.is_file():
            raise ValueError(f"pYIN timeline does not exist: {pyin_timeline}")
        pyin_payload = json.loads(pyin_timeline.read_text(encoding="utf-8"))
        if not isinstance(pyin_payload.get("notes"), list):
            raise ValueError(f"pYIN timeline has no notes list: {pyin_timeline}")
        pyin_note_count = len(pyin_payload["notes"])
    else:
        samples, _sample_rate = librosa.load(audio, sr=config.sample_rate, mono=True)
        pyin_notes = clean_pitch_frames(track_pitch(samples, config), config)
        pyin_payload = _timeline(
            [NoteEvent(float(note.pitch), float(note.start_seconds), float(note.end_seconds)) for note in pyin_notes],
            duration_seconds,
            "librosa.pyin + existing stable cleaner; pitch identity is preserved",
        )
        pyin_note_count = len(pyin_notes)
    artifacts = {
        "pyin_only": output_root / PYIN_ONLY_FILENAME,
        "acoustic_rms_spectral_peaks": output_root / ACOUSTIC_PEAKS_FILENAME,
        "temporal_model_onset_peaks": output_root / TEMPORAL_PEAKS_FILENAME,
        "basic_pitch_onset_candidates": output_root / BASIC_PITCH_CANDIDATES_FILENAME,
    }
    _write_json(artifacts["pyin_only"], pyin_payload)
    _write_json(artifacts["acoustic_rms_spectral_peaks"], _acoustic_peaks(audio, config))
    _write_json(
        artifacts["temporal_model_onset_peaks"],
        {
            "schema_version": SCHEMA_VERSION,
            "method": "frozen temporal model onset peaks; pitch logits ignored",
            "peaks": peaks,
        },
    )
    _write_json(artifacts["basic_pitch_onset_candidates"], _basic_pitch_onset_candidates(audio))
    return {
        "schema_version": "repeated-note-ab/1",
        "purpose": "local evidence only; no production path, benchmark, training, threshold tuning, or pYIN pitch change",
        "input": {"normalized_wav": str(audio), "sha256": _sha256(audio)},
        "checkpoint": {"path": str(checkpoint), "sha256": _sha256(checkpoint)},
        "pyin_note_count": pyin_note_count,
        "temporal_onset_peak_count": len(peaks),
        "artifacts": {name: str(path) for name, path in artifacts.items()},
    }


def split_repeated_pyin_notes(
    notes: Sequence[NoteEvent], peaks: Sequence[dict[str, float]], *, minimum_segment_seconds: float = MIN_REPEATED_SEGMENT_SECONDS
) -> tuple[list[NoteEvent], list[dict[str, float | int]]]:
    """Split only inside one stable pYIN note, so onset evidence never picks pitch."""
    if minimum_segment_seconds <= 0:
        raise ValueError("minimum_segment_seconds must be positive")
    hybrid: list[NoteEvent] = []
    additions: list[dict[str, float | int]] = []
    for note_index, note in enumerate(notes):
        boundaries: list[dict[str, float]] = []
        last_boundary = float(note.start)
        for peak in peaks:
            boundary = float(peak["time_seconds"])
            if boundary - last_boundary < minimum_segment_seconds:
                continue
            if float(note.end) - boundary < minimum_segment_seconds:
                continue
            if not float(note.start) < boundary < float(note.end):
                continue
            boundaries.append(peak)
            last_boundary = boundary
        segment_start = float(note.start)
        for peak in boundaries:
            boundary = float(peak["time_seconds"])
            hybrid.append(NoteEvent(float(note.pitch), segment_start, boundary))
            additions.append(
                {
                    "pyin_note_index": note_index,
                    "pitch": float(note.pitch),
                    "boundary_seconds": boundary,
                    "temporal_peak_frame": int(peak["frame"]),
                    "temporal_peak_probability": float(peak["probability"]),
                }
            )
            segment_start = boundary
        hybrid.append(NoteEvent(float(note.pitch), segment_start, float(note.end)))
    return hybrid, additions


def _timeline(notes: Sequence[NoteEvent], duration_seconds: float, method: str) -> dict[str, Any]:
    return {
        "schema_version": "melody-transcriber-timeline/1",
        "duration_seconds": duration_seconds,
        "method": method,
        "notes": [
            {"pitch": float(note.pitch), "start": float(note.start), "end": float(note.end)}
            for note in notes
        ],
    }


def run(*, audio: Path, checkpoint: Path, output_root: Path) -> dict[str, Any]:
    """Create inspectable artifacts for one local WAV; no training or service path changes."""
    if not audio.is_file():
        raise ValueError(f"audio does not exist: {audio}")
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint does not exist: {checkpoint}")

    config = MelodyConfig.from_environment()
    samples, _sample_rate = librosa.load(audio, sr=config.sample_rate, mono=True)
    cleaned_pyin_notes = clean_pitch_frames(track_pitch(samples, config), config)
    pyin_notes = [
        NoteEvent(float(note.pitch), float(note.start_seconds), float(note.end_seconds))
        for note in cleaned_pyin_notes
    ]
    peaks, temporal_duration = temporal_onset_peaks(audio, checkpoint)
    hybrid_notes, additions = split_repeated_pyin_notes(pyin_notes, peaks)
    duration_seconds = max(
        temporal_duration,
        max((float(note.end) for note in pyin_notes), default=0.0),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    pyin_timeline = output_root / "pyin-stable-timeline.json"
    peaks_json = output_root / "temporal-onset-peaks.json"
    hybrid_timeline = output_root / "hybrid-timeline.json"
    hybrid_wav = output_root / "hybrid.wav"
    comparison_json = output_root / "comparison.json"
    _write_json(pyin_timeline, _timeline(pyin_notes, duration_seconds, "librosa.pyin + existing stable cleaner"))
    _write_json(peaks_json, {"schema_version": SCHEMA_VERSION, "method": "frozen temporal onset peaks; pitch logits ignored", "peaks": peaks})
    _write_json(hybrid_timeline, _timeline(hybrid_notes, duration_seconds, "pYIN stable pitch timeline + frozen temporal onset repeated-boundary splits"))
    _write_local_render(hybrid_notes, duration_seconds, hybrid_wav)
    result = {
        "schema_version": SCHEMA_VERSION,
        "purpose": "read-only local artifact; pYIN alone selects pitch changes and temporal peaks only add repeated same-pitch boundaries",
        "input": {"normalized_wav": str(audio), "sha256": _sha256(audio)},
        "checkpoint": {"path": str(checkpoint), "sha256": _sha256(checkpoint)},
        "stats": {
            "pyin_stable_note_count": len(pyin_notes),
            "temporal_onset_peak_count": len(peaks),
            "repeated_same_pitch_boundaries_added": len(additions),
            "hybrid_note_count": len(hybrid_notes),
            "pitch_change_boundaries_from_temporal": 0,
            "pitch_sequence_unchanged": False,
        },
        "added_boundaries": additions,
        "artifacts": {
            "pyin_stable_timeline": str(pyin_timeline),
            "temporal_onset_peaks": str(peaks_json),
            "hybrid_timeline": str(hybrid_timeline),
            "hybrid_wav": str(hybrid_wav),
            "comparison": str(comparison_json),
        },
    }
    # Repeated boundaries duplicate pitches by design; compare compressed sequences.
    result["stats"]["pitch_sequence_unchanged"] = [float(note.pitch) for note in pyin_notes] == [
        float(note.pitch) for index, note in enumerate(hybrid_notes)
        if not index or note.pitch != hybrid_notes[index - 1].pitch
    ]
    _write_json(comparison_json, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only pYIN plus temporal-onset hybrid artifact")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeated-note-ab", action="store_true")
    parser.add_argument("--pyin-timeline", type=Path)
    args = parser.parse_args(argv)
    runner = run_repeated_note_ab if args.repeated_note_ab else run
    kwargs = {"audio": args.audio, "checkpoint": args.checkpoint, "output_root": args.output}
    if args.repeated_note_ab:
        kwargs["pyin_timeline"] = args.pyin_timeline
    print(json.dumps(runner(**kwargs), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
