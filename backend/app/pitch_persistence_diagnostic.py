"""Standalone, local-only diagnostic for temporal-model pitch persistence.

The control result is deliberately the existing frozen ``local_infer`` path.  A
separate inspection pass observes frame pitches and reports only pitches that
remain unchanged for a configured number of frames, backdating their reported
start to the first candidate frame.  It does not alter the production decoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from app.humtrans_metrics import DEFAULT_FRAME_STEP_SECONDS
from app.learned_transcriber import (
    LOW_MIDI,
    SAMPLE_RATE,
    SILENCE,
    MelodyTranscriber,
    _features,
    _normalize_recording,
    local_infer,
)


EXPECTED_CHECKPOINT_SHA256 = "8570a4e2c76bd8329a7ff4e64930fa54e9e7988c1ea4df3aa21bca397c8e8c54"
SCHEMA_VERSION = "poc-pitch-persistence-diagnostic/1"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of the exact local artifact supplied to the run."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backdated_pitch_events(
    pitches: Sequence[int],
    *,
    minimum_persistence_frames: int,
    frame_step_seconds: float = DEFAULT_FRAME_STEP_SECONDS,
) -> list[dict[str, int | float]]:
    """Emit stable non-silent pitch runs, dated from their candidate frame.

    The state machine has three states: idle (silence), candidate (a new pitch
    has not persisted long enough), and confirmed (a reportable pitch).  A
    confirmed event is closed at the first frame whose class changes; a later
    candidate is never emitted unless it itself reaches persistence.
    """
    if minimum_persistence_frames < 1:
        raise ValueError("minimum_persistence_frames must be at least one")
    if frame_step_seconds <= 0:
        raise ValueError("frame_step_seconds must be positive")

    events: list[dict[str, int | float]] = []
    state = "idle"
    candidate_pitch = SILENCE
    candidate_start = 0
    event: dict[str, int | float] | None = None

    def confirm(frame: int) -> dict[str, int | float]:
        return {
            "pitch": candidate_pitch,
            "candidate_start_frame": candidate_start,
            "confirmed_frame": frame,
            "start": candidate_start * frame_step_seconds,
            "end": (frame + 1) * frame_step_seconds,
        }

    for frame, pitch in enumerate(pitches):
        pitch = int(pitch)
        if state == "confirmed" and pitch != candidate_pitch:
            assert event is not None
            event["end"] = frame * frame_step_seconds
            events.append(event)
            event = None
            state = "idle"

        if state == "idle":
            if pitch != SILENCE:
                candidate_pitch = pitch
                candidate_start = frame
                state = "candidate"
                if minimum_persistence_frames == 1:
                    event = confirm(frame)
                    state = "confirmed"
            continue

        if state == "candidate":
            if pitch == candidate_pitch:
                if frame - candidate_start + 1 == minimum_persistence_frames:
                    event = confirm(frame)
                    state = "confirmed"
            elif pitch == SILENCE:
                state = "idle"
            else:
                candidate_pitch = pitch
                candidate_start = frame

    if state == "confirmed":
        assert event is not None
        event["end"] = len(pitches) * frame_step_seconds
        events.append(event)
    return events


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _temporal_frame_pitches(audio: Path, checkpoint: Path) -> list[int]:
    """Read raw temporal-model pitch classes without invoking a decoder."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["training_config"]
    onset_head = str(config.get("onset_head", "linear"))
    if onset_head not in {"temporal_conv", "temporal_conv64"}:
        raise ValueError("pitch persistence diagnostic requires a temporal onset checkpoint")
    model = MelodyTranscriber(int(config["hidden_size"]), onset_head=onset_head)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    features = _normalize_recording(_features(audio))
    if not len(features):
        raise ValueError("audio produced no feature frames")
    with torch.inference_mode():
        pitch_logits, _ = model(torch.from_numpy(features).unsqueeze(0))
    classes = pitch_logits[0].argmax(dim=-1).tolist()
    return [SILENCE if value == SILENCE else int(value + LOW_MIDI - 1) for value in classes]


def _write_render(events: Sequence[dict[str, int | float]], duration_seconds: float, path: Path) -> None:
    samples = np.zeros(max(1, math.ceil(duration_seconds * SAMPLE_RATE)), dtype=np.float32)
    for event in events:
        start = max(0, round(float(event["start"]) * SAMPLE_RATE))
        end = min(len(samples), max(start + 1, round(float(event["end"]) * SAMPLE_RATE)))
        time_axis = np.arange(end - start, dtype=np.float32) / SAMPLE_RATE
        frequency = 440.0 * 2 ** ((float(event["pitch"]) - 69.0) / 12.0)
        samples[start:end] += 0.15 * np.sin(2 * np.pi * frequency * time_axis)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(pcm.tobytes())


def run(
    *,
    audio: Path,
    checkpoint: Path,
    output_root: Path,
    minimum_persistence_frames: int = 3,
) -> dict[str, Any]:
    """Write control and diagnostic JSON/WAV artifacts for one explicit input."""
    if not audio.is_file():
        raise ValueError(f"audio does not exist: {audio}")
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint does not exist: requested={checkpoint} cwd={Path.cwd()}")
    if sha256_file(checkpoint) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"checkpoint hash differs: requested={checkpoint} actual={sha256_file(checkpoint)}")
    if minimum_persistence_frames < 1:
        raise ValueError("minimum_persistence_frames must be at least one")

    control = local_infer(audio=audio, checkpoint=checkpoint, output=output_root / "control")
    if control.get("architecture") not in {"temporal_conv", "temporal_conv64"}:
        raise ValueError("control inference did not use a temporal model")
    frame_pitches = _temporal_frame_pitches(audio, checkpoint)
    events = backdated_pitch_events(
        frame_pitches,
        minimum_persistence_frames=minimum_persistence_frames,
    )
    duration_seconds = len(frame_pitches) * DEFAULT_FRAME_STEP_SECONDS
    output_root.mkdir(parents=True, exist_ok=True)
    control_timeline = output_root / "current-control-timeline.json"
    control_wav = output_root / "current-control.wav"
    diagnostic_json = output_root / f"persistence-{minimum_persistence_frames * 10}-timeline.json"
    diagnostic_wav = output_root / f"persistence-{minimum_persistence_frames * 10}.wav"
    Path(control["artifacts"]["timeline"]).replace(control_timeline)
    Path(control["artifacts"]["rendered_melody"]).replace(control_wav)
    diagnostic = {
        "schema_version": SCHEMA_VERSION,
        "input": {"audio": str(audio), "audio_sha256": sha256_file(audio)},
        "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
        "temporal_model": {"architecture": control["architecture"], "frame_count": len(frame_pitches)},
        "persistence": {
            "minimum_persistence_frames": minimum_persistence_frames,
            "frame_step_seconds": DEFAULT_FRAME_STEP_SECONDS,
            "events": events,
        },
        "control_decode": control,
        "artifacts": {
            "json": str(diagnostic_json),
            "wav": str(diagnostic_wav),
            "control_timeline": str(control_timeline),
            "control_wav": str(control_wav),
        },
    }
    _write_render(events, duration_seconds, diagnostic_wav)
    _write_json(diagnostic_json, diagnostic)
    _write_json(output_root / "comparison.json", diagnostic)
    return diagnostic


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone temporal pitch-persistence diagnostic")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--persistence-ms", type=int, required=True)
    args = parser.parse_args(argv)
    if args.persistence_ms <= 0:
        parser.error("--persistence-ms must be positive")
    print(json.dumps(run(audio=args.audio, checkpoint=args.checkpoint, output_root=args.output, minimum_persistence_frames=math.ceil(args.persistence_ms / (DEFAULT_FRAME_STEP_SECONDS * 1000))), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
