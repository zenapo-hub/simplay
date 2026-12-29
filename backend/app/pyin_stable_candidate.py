"""Local-only pYIN stable-pitch Hum Song candidate.

This path deliberately uses no learned inference, onset decoder, Basic Pitch, or
Cleaner v2 post-processing.  It turns confident pYIN frames into notes only
after a pitch has persisted for the configured stability interval.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import wave
from base64 import b64encode
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import pretty_midi

from app.config import MelodyConfig
from app.melody import track_pitch
from app.models import DetectedNote, MidiTranscription, PitchFrame


MODEL_VERSION = "pyin-stable-beta-candidate"
TIMELINE_METHOD = "librosa.pyin + stable pitch persistence"


def stabilize_pyin_frames(
    frames: Sequence[PitchFrame], config: MelodyConfig
) -> list[DetectedNote]:
    """Backdate only persistent, confident pYIN pitch runs into monophonic notes."""
    stable_frames = max(
        1,
        math.ceil(config.stable_pitch_duration_seconds / (config.hop_length / config.sample_rate)),
    )
    notes: list[DetectedNote] = []
    candidate_pitch: int | None = None
    candidate_start = 0.0
    candidate_probabilities: list[float] = []
    active_pitch: int | None = None
    active_start = 0.0
    active_probabilities: list[float] = []
    active_last_time = 0.0

    def finish_active(end_seconds: float) -> None:
        nonlocal active_pitch, active_probabilities
        if active_pitch is None:
            return
        duration = max(0.0, end_seconds - active_start)
        if duration:
            notes.append(
                DetectedNote(
                    name=librosa.midi_to_note(active_pitch, unicode=False),
                    pitch=active_pitch,
                    start_seconds=round(active_start, 3),
                    end_seconds=round(end_seconds, 3),
                    duration_seconds=round(duration, 3),
                    velocity=max(1, min(127, round(sum(active_probabilities) / len(active_probabilities) * 127))),
                    boundary_reason="pitch",
                )
            )
        active_pitch = None
        active_probabilities = []

    for frame in frames:
        accepted_pitch = (
            round(frame.midi)
            if frame.voiced
            and frame.midi is not None
            and frame.voiced_probability >= config.voiced_probability_threshold
            else None
        )
        if accepted_pitch == active_pitch:
            active_last_time = frame.time_seconds
            active_probabilities.append(frame.voiced_probability)
            candidate_pitch = None
            candidate_probabilities = []
            continue

        if accepted_pitch is None:
            finish_active(active_last_time + config.hop_length / config.sample_rate)
            candidate_pitch = None
            candidate_probabilities = []
            continue

        if accepted_pitch == candidate_pitch:
            candidate_probabilities.append(frame.voiced_probability)
        else:
            candidate_pitch = accepted_pitch
            candidate_start = frame.time_seconds
            candidate_probabilities = [frame.voiced_probability]

        if len(candidate_probabilities) < stable_frames:
            continue

        finish_active(candidate_start)
        active_pitch = candidate_pitch
        active_start = candidate_start
        active_last_time = frame.time_seconds
        active_probabilities = candidate_probabilities.copy()
        candidate_pitch = None
        candidate_probabilities = []

    finish_active(active_last_time + config.hop_length / config.sample_rate)
    return notes


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _write_midi(notes: Sequence[DetectedNote], path: Path) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    instrument = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Electric Piano 1"))
    instrument.notes = [
        pretty_midi.Note(note.velocity, note.pitch, note.start_seconds, note.end_seconds)
        for note in notes
    ]
    midi.instruments.append(instrument)
    midi.write(str(path))


def _write_render(notes: Sequence[DetectedNote], duration_seconds: float, path: Path) -> None:
    sample_rate = 16000
    samples = np.zeros(max(1, math.ceil(duration_seconds * sample_rate)), dtype=np.float32)
    for note in notes:
        start = max(0, round(note.start_seconds * sample_rate))
        end = min(len(samples), max(start + 1, round(note.end_seconds * sample_rate)))
        time_axis = np.arange(end - start, dtype=np.float32) / sample_rate
        frequency = 440.0 * 2 ** ((note.pitch - 69.0) / 12.0)
        samples[start:end] += 0.15 * np.sin(2 * np.pi * frequency * time_axis)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def transcribe(
    *, audio: Path, output: Path, original_audio: Path, config: MelodyConfig | None = None
) -> dict[str, object]:
    """Write the inspectable pYIN request bundle and return its clean melody."""
    config = config or MelodyConfig.from_environment()
    samples, _ = librosa.load(audio, sr=config.sample_rate, mono=True)
    if not samples.size:
        raise ValueError("The recording contains no audio samples")
    notes = stabilize_pyin_frames(track_pitch(samples, config), config)
    duration_seconds = len(samples) / config.sample_rate
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "original_audio": output / f"original{original_audio.suffix or '.audio'}",
        "normalized_audio": output / "normalized.wav",
        "timeline": output / "timeline.json",
        "midi": output / "melody.mid",
        "rendered_melody": output / "melody.wav",
        "metadata": output / "metadata.json",
    }
    shutil.copy2(original_audio, artifacts["original_audio"])
    shutil.copy2(audio, artifacts["normalized_audio"])
    serialized_notes = [
        {"pitch": float(note.pitch), "start": note.start_seconds, "end": note.end_seconds}
        for note in notes
    ]
    _write_json(artifacts["timeline"], {
        "schema_version": "melody-transcriber-timeline/1",
        "duration_seconds": duration_seconds,
        "method": TIMELINE_METHOD,
        "notes": serialized_notes,
    })
    _write_midi(notes, artifacts["midi"])
    _write_render(notes, duration_seconds, artifacts["rendered_melody"])
    metadata = {
        "schema_version": "hum-song-pyin-stable-request/1",
        "model_version": MODEL_VERSION,
        "pitch_source": "pyin",
        "learned": False,
        "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
        "duration_seconds": duration_seconds,
        "note_count": len(notes),
        "notes": serialized_notes,
        "settings": config.response_model().model_dump(),
        "artifacts": {name: str(path) for name, path in artifacts.items()},
    }
    _write_json(artifacts["metadata"], metadata)
    return {
        "notes": notes,
        "model_version": MODEL_VERSION,
        "clean_melody": MidiTranscription(
            midi_filename="hum-song.mid",
            midi_base64=b64encode(artifacts["midi"].read_bytes()).decode("ascii"),
            notes=notes,
        ),
    }
