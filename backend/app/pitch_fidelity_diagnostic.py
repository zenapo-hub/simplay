"""Local-only POC1.22 pitch-fidelity inspection for ad-hoc recordings.

This module deliberately does not open HumTrans data, train a model, or alter a
decoder.  It only runs the already-frozen local temporal inference and optional
extractor diagnostics over recordings supplied under ``data/local-tests``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import librosa

from app.config import MelodyConfig
from app.learned_transcriber import local_infer
from app.melody import clean_pitch_frames, track_pitch


DEFAULT_INPUT_ROOT = Path("/app/data/local-tests/pitch-fidelity")
DEFAULT_OUTPUT_ROOT = Path("/app/data/local-tests/pitch-fidelity-diagnostics")
REPORT_FILENAME = "report.json"
AUDIO_SUFFIXES = frozenset({".wav", ".webm", ".mp3", ".m4a", ".ogg", ".flac", ".aac"})


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _recordings(input_root: Path, output_root: Path) -> list[Path]:
    if not input_root.is_dir():
        return []
    return sorted(
        path
        for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES and output_root not in path.parents
    )


def _notes_to_dicts(notes: Iterable[Any]) -> list[dict[str, float]]:
    def time(note: Any, primary: str, fallback: str) -> float:
        value = getattr(note, primary, None)
        return float(value if value is not None else getattr(note, fallback))

    return [
        {
            "pitch": float(note.pitch),
            "start": time(note, "start", "start_seconds"),
            "end": time(note, "end", "end_seconds"),
        }
        for note in notes
    ]


def _relative_intervals(notes: Iterable[Any]) -> list[float]:
    pitches = [float(note["pitch"] if isinstance(note, dict) else note.pitch) for note in notes]
    return [round(right - left, 3) for left, right in zip(pitches, pitches[1:])]


def _pyin_diagnostic(audio: Path) -> dict[str, Any]:
    config = MelodyConfig.from_environment()
    samples, _ = librosa.load(audio, sr=config.sample_rate, mono=True)
    frames = track_pitch(samples, config)
    notes = clean_pitch_frames(frames, config)
    return {"frames": frames, "notes": notes}


def _basic_pitch_diagnostic(audio: Path) -> dict[str, Any]:
    # Basic Pitch is optional for this diagnostic, even when it is installed for
    # the service: an arbitrary local input may not be decodable by its runtime.
    from basic_pitch.inference import predict

    _, _, events = predict(str(audio))
    return {
        "notes": [
            {"pitch": float(pitch), "start": float(start), "end": float(end)}
            for start, end, pitch, _amplitude, _bends in sorted(events)
        ]
    }


def _flags(
    temporal_notes: list[dict[str, float]],
    pyin_notes: list[dict[str, float]] | None,
    basic_notes: list[dict[str, float]] | None,
) -> tuple[list[str], list[str]]:
    pitch_flags: list[str] = []
    segmentation_flags: list[str] = []
    temporal_intervals = _relative_intervals(temporal_notes)
    if pyin_notes is not None:
        if temporal_intervals and _relative_intervals(pyin_notes) and temporal_intervals != _relative_intervals(pyin_notes):
            pitch_flags.append("temporal_pyin_interval_mismatch")
        if len(temporal_notes) != len(pyin_notes):
            segmentation_flags.append("temporal_pyin_note_count_disagreement")
    if basic_notes is not None and len(temporal_notes) != len(basic_notes):
        segmentation_flags.append("temporal_basic_pitch_note_count_disagreement")
    if any(left["pitch"] == right["pitch"] for left, right in zip(temporal_notes, temporal_notes[1:])):
        segmentation_flags.insert(0, "temporal_repeated_pitch_boundary")
    return pitch_flags, segmentation_flags


def _unavailable(error: Exception) -> dict[str, str]:
    return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}


def _run_recording(audio: Path, *, input_root: Path, output_root: Path, checkpoint: Path) -> dict[str, Any]:
    relative = audio.relative_to(input_root).with_suffix("")
    recording_root = output_root / relative
    temporal_root = recording_root / "temporal"
    temporal = local_infer(audio=audio, checkpoint=checkpoint, output=temporal_root)
    temporal_notes = list(temporal.get("notes", []))

    pyin: dict[str, Any] | None = None
    try:
        pyin = _pyin_diagnostic(audio)
        _write_json(
            recording_root / "pitch-contours.json",
            {
                "schema_version": "poc-pitch-fidelity-contours/1",
                "pyin_frames": [frame.model_dump() for frame in pyin["frames"]],
                "pyin_notes": _notes_to_dicts(pyin["notes"]),
            },
        )
    except Exception as error:  # Optional local diagnostic; retain temporal artifacts.
        _write_json(recording_root / "pitch-contours.json", _unavailable(error))

    basic: dict[str, Any] | None = None
    try:
        basic = _basic_pitch_diagnostic(audio)
        _write_json(recording_root / "basic-pitch.json", {"schema_version": "poc-pitch-fidelity-basic-pitch/1", **basic})
    except Exception as error:  # Optional local diagnostic; retain temporal artifacts.
        _write_json(recording_root / "basic-pitch.json", _unavailable(error))

    pyin_notes = _notes_to_dicts(pyin["notes"]) if pyin is not None else None
    basic_notes = list(basic["notes"]) if basic is not None else None
    pitch_flags, segmentation_flags = _flags(temporal_notes, pyin_notes, basic_notes)
    result = {
        "recording": str(audio.relative_to(input_root)),
        "relative_intervals": {
            "temporal": _relative_intervals(temporal_notes),
            "pyin": _relative_intervals(pyin_notes or []),
            "basic_pitch": _relative_intervals(basic_notes or []),
        },
        "pitch_flags": pitch_flags,
        "segmentation_flags": segmentation_flags,
        "artifacts": {
            "contours": str(recording_root / "pitch-contours.json"),
            "basic_pitch": str(recording_root / "basic-pitch.json"),
            "timeline": temporal["artifacts"]["timeline"],
            "rendered_melody": temporal["artifacts"]["rendered_melody"],
        },
    }
    _write_json(recording_root / "diagnostic.json", result)
    return result


def run(*, input_root: Path = DEFAULT_INPUT_ROOT, output_root: Path = DEFAULT_OUTPUT_ROOT, checkpoint: Path) -> dict[str, Any]:
    """Inspect local recordings only and write a compact, non-benchmark report."""
    recordings = [
        _run_recording(audio, input_root=input_root, output_root=output_root, checkpoint=checkpoint)
        for audio in _recordings(input_root, output_root)
    ]
    result = {
        "schema_version": "poc-pitch-fidelity-diagnostic/1",
        "recording_count": len(recordings),
        "recordings": recordings,
    }
    _write_json(output_root / REPORT_FILENAME, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local-only POC1.22 pitch-fidelity diagnostic")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(input_root=args.input_root, output_root=args.output_root, checkpoint=args.checkpoint), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
