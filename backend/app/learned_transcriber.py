"""TRAIN-only learned HumTrans melody-transcriber/1 experiment.

This module is deliberately isolated from production transcription.  Labels are
globally aligned only while preparing TRAIN targets; inference accepts audio and
a frozen checkpoint only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import librosa
import numpy as np
import pretty_midi
import torch
from torch import nn
from torch.nn import functional as F

from app.humtrans_dataset import HUMTRANS_REVISION, HumTransDataset, HumTransItem
from app.humtrans_metrics import DEFAULT_FRAME_STEP_SECONDS, NoteEvent, activity_alignment, melody_identity_metrics, shift_timeline


MODEL_VERSION = "melody-transcriber/1"
TARGET_VERSION = "onset-targets/2"
SAMPLE_RATE = 16000
HOP_LENGTH = 160
N_MELS = 80
LOW_MIDI = 36
HIGH_MIDI = 96
SILENCE = 0
CLASS_COUNT = HIGH_MIDI - LOW_MIDI + 2
DEFAULT_ROOT = Path("/app/data/benchmarks/humtrans/learned")
EVENT_SMOOTHMAX_TEMPERATURE = 1.0
EVENT_EXCESS_ACTIVATION_COEFFICIENT = 0.05


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 1701
    epochs: int = 8
    learning_rate: float = 0.001
    hidden_size: int = 96
    patience: int = 3
    gradient_clip_norm: float = 1.0
    onset_pos_weight: float = 1.0
    run_name: str | None = None
    onset_target_kind: str = "hard_3_frame"
    onset_loss: str = "weighted_bce"
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    onset_objective_name: str | None = None
    onset_head: str = "linear"
    event_smoothmax_temperature: float = EVENT_SMOOTHMAX_TEMPERATURE
    event_excess_activation_coefficient: float = EVENT_EXCESS_ACTIVATION_COEFFICIENT
    initialization_checkpoint: str | None = None
    freeze_non_onset_parameters: bool = False
    event_localization_coefficient: float = 0.10
    event_localization_temperature: float = 1.0


FIT_COUNT = 512
TRAIN_DEV_COUNT = 128
VALID_EVAL_COUNT = 128
DECODER_ONSET_THRESHOLD = 0.5
DECODER_REFRACTORY_FRAMES = 3
DECODER_LOCAL_PEAK_RADIUS_FRAMES = 3
DECODER_PITCH_STABILITY_FRAMES = 3
EVENT_WINDOW_RADIUS_FRAMES = 10


def compare_weighted_epoch_metrics(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Return deterministic reproduction differences for the frozen 8-epoch gate."""
    paths = ("learning_rate", "train_dev.pitch_frame_accuracy", "train_dev.onset.f1", "train_dev.onset.pr_auc", "decoded_ordered_pitch_f1")
    differences = []
    for left, right in zip(expected["epochs"], actual["epochs"]):
        for path in paths:
            def value(epoch: dict[str, Any]) -> Any:
                current: Any = epoch
                for part in path.split("."):
                    current = current.get(part) if isinstance(current, dict) else None
                return current
            expected_value, actual_value = value(left), value(right)
            if expected_value != actual_value:
                differences.append(f"epoch {left['epoch']} {path}: expected {expected_value}, got {actual_value}")
    return differences


FRESH_REPRO_PREFIX = "fresh-repro"


def _canonicalize_provenance(value: Any) -> Any:
    """Normalize serialization-only representation differences in provenance."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _canonicalize_provenance(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_provenance(item) for item in value]
    return value


def _canonical_json_hash(value: Any) -> str:
    canonical = _canonicalize_provenance(value)
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_state_hashes(state: dict[str, Any]) -> dict[str, str]:
    """Hash tensors in canonical name/dtype/shape/byte order for reproducibility."""
    result: dict[str, str] = {}
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            continue
        tensor = value.detach().cpu().contiguous()
        identity = f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode("utf-8")
        result[name] = hashlib.sha256(identity + tensor.numpy().tobytes()).hexdigest()
    return result


def _tensor_state_hash(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(tensor_state_hashes(state)):
        value = state[name].detach().cpu().contiguous()
        digest.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _safe_git_provenance() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True).stdout
        return {"sha": sha, "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest()}
    except (OSError, subprocess.SubprocessError):
        return {"sha": "unavailable", "status_sha256": "unavailable"}


def _rng_state_hashes() -> dict[str, str]:
    return _canonicalize_provenance({
        "python": hashlib.sha256(repr(random.getstate()).encode("utf-8")).hexdigest(),
        "numpy": hashlib.sha256(repr(np.random.get_state()).encode("utf-8")).hexdigest(),
        "torch": hashlib.sha256(torch.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
    })


def fresh_repro_config(phase: str, *, epochs: int = 8) -> TrainingConfig:
    """Return the fixed, TRAIN-only configuration for a fresh repro phase."""
    if phase in {
        "baseline-a-v2", "baseline-b-v2",
        "baseline-a-v3", "baseline-b-v3",
        "baseline-a-v4", "baseline-b-v4",
        "baseline-v5",
        "baseline-v6",
        "baseline-v7",
    }:
        return TrainingConfig(epochs=epochs, onset_pos_weight=10.0, run_name=f"{FRESH_REPRO_PREFIX}-{phase}")
    if phase == "temporal-onset-v5":
        return TrainingConfig(
            epochs=epochs,
            onset_pos_weight=10.0,
            onset_head="temporal_conv",
            run_name=f"{FRESH_REPRO_PREFIX}-{phase}",
        )
    if phase == "tolerance-aware-v6":
        return TrainingConfig(
            epochs=epochs,
            onset_pos_weight=10.0,
            onset_target_kind="soft_triangular_100ms",
            run_name=f"{FRESH_REPRO_PREFIX}-{phase}",
        )
    if phase == "event-window-v7":
        return TrainingConfig(epochs=epochs, onset_loss="event_window", onset_pos_weight=1.0, run_name=f"{FRESH_REPRO_PREFIX}-{phase}")
    if phase == "frozen-onset-v7":
        return TrainingConfig(
            epochs=epochs,
            onset_loss="event_window",
            onset_pos_weight=1.0,
            initialization_checkpoint=str(DEFAULT_ROOT / "checkpoints/fresh-repro-baseline-v7-best-joint-min-pitch-accuracy-onset-f1.pt"),
            freeze_non_onset_parameters=True,
            run_name=f"{FRESH_REPRO_PREFIX}-{phase}",
        )
    if phase == "localized-frozen-onset-v7":
        return TrainingConfig(
            epochs=epochs, onset_loss="event_window_localized", onset_pos_weight=1.0,
            initialization_checkpoint=str(DEFAULT_ROOT / "checkpoints/fresh-repro-baseline-v7-best-joint-min-pitch-accuracy-onset-f1.pt"),
            freeze_non_onset_parameters=True, run_name=f"{FRESH_REPRO_PREFIX}-{phase}",
        )
    if phase in {"temporal-frozen-onset-v7", "frozen-temporal-onset-v7"}:
        return TrainingConfig(
            epochs=epochs, onset_loss="event_window", onset_pos_weight=1.0, onset_head="temporal_conv64",
            initialization_checkpoint=str(DEFAULT_ROOT / "checkpoints/fresh-repro-baseline-v7-best-joint-min-pitch-accuracy-onset-f1.pt"),
            freeze_non_onset_parameters=True, run_name=f"{FRESH_REPRO_PREFIX}-{phase}",
        )
    if phase in {"focal-v2", "focal-v4"}:
        return TrainingConfig(
            epochs=epochs,
            onset_pos_weight=1.0,
            onset_loss="focal",
            focal_alpha=0.75,
            focal_gamma=2.0,
            run_name=f"{FRESH_REPRO_PREFIX}-{phase}",
        )
    raise ValueError(f"unknown fresh reproducibility phase: {phase}")


def _compare_recursive(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Compare reproducibility records, ignoring non-deterministic timing fields."""
    if not path:
        expected = _canonicalize_provenance(expected)
        actual = _canonicalize_provenance(actual)
    if path.split(".")[-1] in {"runtime_seconds", "time", "timestamp", "started_at", "finished_at"}:
        return []
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else key
            if key not in expected or key not in actual:
                differences.append(f"{child}: expected {expected.get(key)!r}, got {actual.get(key)!r}")
            else:
                differences.extend(_compare_recursive(expected[key], actual[key], child))
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        differences = []
        if len(expected) != len(actual):
            differences.append(f"{path}: expected length {len(expected)}, got {len(actual)}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            differences.extend(_compare_recursive(left, right, f"{path}[{index}]"))
        return differences
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)) and not isinstance(expected, bool) and not isinstance(actual, bool):
        return [] if abs(expected - actual) <= 1e-12 else [f"{path}: expected {expected!r}, got {actual!r}"]
    return [] if expected == actual else [f"{path}: expected {expected!r}, got {actual!r}"]


def compare_fresh_repro_artifacts(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Compare the deterministic prerequisites, epoch trace, and final tensors."""
    return _compare_recursive(
        {key: expected.get(key) for key in ("prerequisites", "epochs", "final_state_tensor_hashes")},
        {key: actual.get(key) for key in ("prerequisites", "epochs", "final_state_tensor_hashes")},
    )
ONSET_SWEEP_THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def weighted_onset_checkpoint_specs(run_name: str) -> dict[str, dict[str, str]]:
    """Return the three TRAIN-dev selection checkpoints for a weighted run."""
    return {
        "onset_pr_auc": {
            "filename": f"{run_name}-best-onset-pr-auc.pt",
            "metric": "TRAIN-dev onset.pr_auc",
        },
        "decoded_f1": {
            "filename": f"{run_name}-best-decoded-f1.pt",
            "metric": "TRAIN-dev decoded_ordered_pitch_f1",
        },
        "joint": {
            "filename": f"{run_name}-best-joint-min-pitch-accuracy-onset-f1.pt",
            "metric": "min(TRAIN-dev pitch_frame_accuracy, TRAIN-dev onset.f1)",
        },
    }


def bakeoff_objective_configs() -> dict[str, dict[str, float | str]]:
    """Frozen TRAIN-only onset-objective bakeoff definitions.

    All candidates retain the same pitch objective, architecture, optimizer,
    512/128 manifest, seed, and decoder.  Only the onset loss or target changes.
    """
    return {
        "hard-3frame-weighted-bce": {
            "onset_target": "hard_3_frame",
            "onset_loss": "weighted_bce",
            "pos_weight": 10.0,
        },
        "hard-3frame-focal": {
            "onset_target": "hard_3_frame",
            "onset_loss": "focal",
            "alpha": 0.25,
            "gamma": 2.0,
        },
        "soft-centered-weighted-bce": {
            "onset_target": "soft_centered_5_frame",
            "onset_loss": "weighted_bce",
            "pos_weight": 10.0,
        },
    }


def bakeoff_checkpoint_specs(run_name: str) -> dict[str, dict[str, str]]:
    """Independent TRAIN-dev checkpoint trackers required by the bakeoff."""
    return {
        "onset_pr_auc": {"filename": f"{run_name}-best-onset-pr-auc.pt", "metric": "TRAIN-dev onset.pr_auc"},
        "onset_f1": {"filename": f"{run_name}-best-onset-f1.pt", "metric": "TRAIN-dev onset.f1"},
        "decoded_f1": {"filename": f"{run_name}-best-decoded-f1.pt", "metric": "TRAIN-dev decoded_ordered_pitch_f1"},
    }


class MelodyTranscriber(nn.Module):
    """Small Conv1d + bidirectional GRU frame model with a separate onset head."""

    def __init__(self, hidden_size: int = 96, *, onset_head: str = "linear") -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(N_MELS, hidden_size, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.sequence = nn.GRU(hidden_size, hidden_size, batch_first=True, bidirectional=True)
        self.pitch = nn.Linear(hidden_size * 2, CLASS_COUNT)
        self.onset_head_kind = onset_head
        if onset_head == "linear":
            self.onset = nn.Linear(hidden_size * 2, 1)
        elif onset_head == "temporal_conv":
            self.onset = nn.Sequential(
                nn.Conv1d(hidden_size * 2, hidden_size, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(hidden_size, 1, kernel_size=1),
            )
        elif onset_head == "temporal_conv64":
            self.onset = nn.Sequential(
                nn.Conv1d(hidden_size * 2, 64, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(64, 1, kernel_size=1),
            )
        else:
            raise ValueError(f"unknown onset head: {onset_head}")

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stages = self.forward_stages(features)
        return stages["pitch_logits"], stages["onset_logits"]

    def forward_stages(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        conv_input = features.transpose(1, 2)
        conv_output = self.encoder(conv_input).transpose(1, 2)
        gru_output, _ = self.sequence(conv_output)
        onset_input = gru_output.transpose(1, 2) if self.onset_head_kind in {"temporal_conv", "temporal_conv64"} else gru_output
        onset_logits = self.onset(onset_input)
        if self.onset_head_kind in {"temporal_conv", "temporal_conv64"}:
            onset_logits = onset_logits.squeeze(1)
        else:
            onset_logits = onset_logits.squeeze(-1)
        return {"conv_input": conv_input, "conv_output": conv_output, "gru_output": gru_output, "pitch_logits": self.pitch(gru_output), "onset_logits": onset_logits}


def _guard_split(split: str, *, train_only: bool = False) -> str:
    normalized = split.upper()
    if normalized == "TEST":
        raise PermissionError("HumTrans TEST access is disabled for POC #1.7")
    if normalized not in {"TRAIN", "VALID"}:
        raise ValueError(f"Unknown split: {split}")
    if train_only and normalized != "TRAIN":
        raise PermissionError("label alignment preparation is restricted to TRAIN")
    return normalized


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _features(path: Path, *, augment: bool = False, rng: np.random.Generator | None = None) -> np.ndarray:
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if augment:
        assert rng is not None
        audio = audio * float(10 ** (rng.uniform(-3.0, 3.0) / 20.0))
        noise = rng.normal(0.0, max(float(np.max(np.abs(audio))), 1e-6) * rng.uniform(0.0005, 0.003), audio.shape)
        audio = np.clip(audio + noise, -1.0, 1.0)
    mel = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=1024, hop_length=HOP_LENGTH, n_mels=N_MELS, center=False)
    return librosa.power_to_db(mel, ref=np.max).T.astype(np.float32)


def _normalize_recording(features: np.ndarray) -> np.ndarray:
    """Apply the experiment's scalar per-record mean/std normalization."""
    return ((features - features.mean()) / max(float(features.std()), 1e-6)).astype(np.float32)


def build_experiment_manifest(train_keys: Sequence[str], valid_keys: Sequence[str], *, seed: int) -> dict[str, Any]:
    """Choose experiment membership from official keys only, never labels or audio."""
    if len(set(train_keys)) != len(train_keys) or len(set(valid_keys)) != len(valid_keys):
        raise ValueError("official split keys must be unique")
    if len(train_keys) < FIT_COUNT + TRAIN_DEV_COUNT:
        raise ValueError(f"official TRAIN requires at least {FIT_COUNT + TRAIN_DEV_COUNT} items")
    if len(valid_keys) < VALID_EVAL_COUNT:
        raise ValueError(f"official VALID requires at least {VALID_EVAL_COUNT} items")
    rng = random.Random(seed)
    shuffled_train = sorted(train_keys)
    shuffled_valid = sorted(valid_keys)
    rng.shuffle(shuffled_train)
    rng.shuffle(shuffled_valid)
    fit_keys = shuffled_train[:FIT_COUNT]
    train_dev_keys = shuffled_train[FIT_COUNT : FIT_COUNT + TRAIN_DEV_COUNT]
    return {
        "schema_version": "humtrans-learned-manifest/2",
        "dataset_revision": HUMTRANS_REVISION,
        "seed": seed,
        "selection_split": "TRAIN-dev",
        "final_evaluation_split": "VALID",
        "fit_keys": fit_keys,
        "train_dev_keys": train_dev_keys,
        "valid_eval_keys": shuffled_valid[:VALID_EVAL_COUNT],
        "no_test_used": True,
    }


def _alignment_path(root: Path, key: str) -> Path:
    return root / "train_alignment" / f"{key}.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _fresh_prerequisites(*, manifest: dict[str, Any], config: TrainingConfig, model: MelodyTranscriber, optimizer: torch.optim.Optimizer, initial_rng_state_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    """Capture all deterministic inputs immediately after the fresh reset."""
    source_paths = (Path(__file__), Path(__file__).with_name("humtrans_dataset.py"), Path(__file__).with_name("humtrans_metrics.py"))
    ordered_ids = {
        "fit": manifest["fit_keys"],
        "train_dev": manifest["train_dev_keys"],
        "valid_eval": manifest["valid_eval_keys"],
    }
    reproducibility_config = asdict(config)
    # The file label is not a training input; baseline A/B use distinct labels
    # solely so neither fresh artifact overwrites the other.
    reproducibility_config.pop("run_name", None)
    return _canonicalize_provenance({
        "git": _safe_git_provenance(),
        "source_sha256": {path.name: _file_sha256(path) for path in source_paths},
        "versions": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "librosa": librosa.__version__},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(), "architecture": list(platform.architecture())},
        "manifest_sha256": _canonical_json_hash(manifest),
        "ordered_ids": ordered_ids,
        "ordered_ids_sha256": _canonical_json_hash(ordered_ids),
        "config": reproducibility_config,
        "rng_state_sha256": initial_rng_state_hashes or _rng_state_hashes(),
        "initial_state_tensor_hashes": tensor_state_hashes(model.state_dict()),
        "initial_state_sha256": _tensor_state_hash(model.state_dict()),
        "model_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "onset_head": {
            "kind": model.onset_head_kind,
            "layers": [str(layer) for layer in model.onset.children()] or [str(model.onset)],
            "parameter_count": sum(parameter.numel() for parameter in model.onset.parameters()),
        },
        "optimizer": {"class": type(optimizer).__name__, "param_groups": optimizer.state_dict()["param_groups"], "state_sha256": _canonical_json_hash(optimizer.state_dict())},
        "loader": {"type": "manual_sequential", "batch_size": 1, "shuffle": False, "num_workers": 0},
        "decoder": _fixed_decoder_config(),
    })


def prepare_alignment(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, limit: int | None = None) -> dict[str, int]:
    """Persist one audio-activity-derived global shift per TRAIN item."""
    dataset = HumTransDataset(data_root)
    items = list(dataset.iter_items(_guard_split("TRAIN", train_only=True)))[:limit]
    written = skipped = failed = ambiguous = 0
    for item in items:
        path = _alignment_path(artifact_root, item.key)
        if path.exists():
            skipped += 1
            continue
        try:
            reference = dataset.load_reference(item)
            notes = tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in reference.notes)
            audio, _ = librosa.load(item.audio_path, sr=SAMPLE_RATE, mono=True)
            rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=HOP_LENGTH, center=False)[0]
            alignment = activity_alignment(notes, tuple(float(value) for value in rms))
            status = "usable" if alignment.method != "unavailable" else "ambiguous"
            payload = {"schema_version": "humtrans-train-alignment/1", "dataset_revision": HUMTRANS_REVISION, "split": "TRAIN", "key": item.key, "status": status, "activity_alignment": asdict(alignment)}
            ambiguous += status == "ambiguous"
        except Exception as error:
            payload = {"schema_version": "humtrans-train-alignment/1", "dataset_revision": HUMTRANS_REVISION, "split": "TRAIN", "key": item.key, "status": "failed", "error": {"type": type(error).__name__, "message": str(error)}}
            failed += 1
        _write_json(path, payload)
        written += 1
    return {"attempted": len(items), "written": written, "skipped": skipped, "failed": failed, "ambiguous": ambiguous}


def build_onset_target(frames: int, starts: Sequence[int], *, target_kind: str = "hard_3_frame") -> np.ndarray:
    """Build a deterministic onset target without changing pitch labels."""
    onset = np.zeros(frames, dtype=np.float32)
    # Out-of-recording attacks are not partially visible attacks. In particular,
    # negative Python slice endpoints must never turn the whole clip positive.
    starts = sorted({start for start in starts if 0 <= start < frames})
    if target_kind == "single_frame":
        onset[starts] = 1.0
    elif target_kind == "hard_3_frame":
        for start in starts:
            onset[max(0, start):min(frames, start + 3)] = 1.0
    elif target_kind == "soft_centered_5_frame":
        for start in starts:
            for offset, value in ((-2, 0.2), (-1, 0.5), (0, 1.0), (1, 0.5), (2, 0.2)):
                index = start + offset
                if 0 <= index < frames:
                    onset[index] = max(onset[index], value)
    elif target_kind == "soft_triangular_100ms":
        # The fixed 10 ms grid represents -90 through +90 ms around each onset.
        for start in starts:
            for offset in range(-9, 10):
                index = start + offset
                if 0 <= index < frames:
                    onset[index] = max(onset[index], 1.0 - abs(offset) * 0.1)
    else:
        raise ValueError(f"unknown onset target kind: {target_kind}")
    return onset


def _target(dataset: HumTransDataset, item: HumTransItem, frames: int, root: Path, *, onset_target_kind: str = "hard_3_frame") -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(_alignment_path(root, item.key).read_text(encoding="utf-8"))
    if payload.get("split") != "TRAIN" or payload.get("key") != item.key or payload.get("status", "usable") != "usable":
        raise ValueError(f"invalid TRAIN alignment metadata for {item.key}")
    shift = float(payload["activity_alignment"]["reference_shift_seconds"])
    reference = dataset.load_reference(item)
    notes = shift_timeline(tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in reference.notes), shift)
    pitch = np.zeros(frames, dtype=np.int64)
    starts = []
    for note in notes:
        value = int(round(note.pitch)) - LOW_MIDI + 1
        if not 1 <= value < CLASS_COUNT or note.end <= 0:
            continue
        start = max(0, round(note.start / DEFAULT_FRAME_STEP_SECONDS))
        end = min(frames, max(start + 1, round(note.end / DEFAULT_FRAME_STEP_SECONDS)))
        pitch[start:end] = value
        # A carry-in note contributes pitch activity, but its attack occurred
        # before the clip. Do not invent an attack at frame zero.
        if note.start >= 0:
            starts.append(start)
    return pitch, build_onset_target(frames, starts, target_kind=onset_target_kind)


def build_event_windows(frames: int, starts: Sequence[int]) -> tuple[tuple[tuple[int, ...], ...], dict[str, int]]:
    """Assign every ±100 ms frame to its nearest reference onset, breaking ties by event order."""
    owners = np.full(frames, -1, dtype=np.int64)
    edge_truncated = 0
    clipped_lengths = []
    for event_index, start in enumerate(starts):
        low, high = start - EVENT_WINDOW_RADIUS_FRAMES, start + EVENT_WINDOW_RADIUS_FRAMES
        if high < 0 or low >= frames:
            raise ValueError(f"reference onset frame {start} has no audio frame in its event window")
        clipped_low, clipped_high = max(0, low), min(frames - 1, high)
        edge_truncated += int(clipped_low != low or clipped_high != high)
        clipped_lengths.append(clipped_high - clipped_low + 1)
        for frame in range(clipped_low, clipped_high + 1):
            owner = owners[frame]
            if owner < 0 or (abs(frame - start), event_index) < (abs(frame - starts[owner]), owner):
                owners[frame] = event_index
    windows = tuple(tuple(np.flatnonzero(owners == event_index).tolist()) for event_index in range(len(starts)))
    if any(not window for window in windows):
        raise ValueError("overlapping event windows left a reference onset without an assigned frame")
    return windows, {
        "event_count": len(starts),
        "edge_truncated_window_count": edge_truncated,
        "neighbor_truncated_window_count": sum(len(window) < clipped_lengths[index] for index, window in enumerate(windows)),
        "assigned_frame_count": int((owners >= 0).sum()),
    }


def canonical_effective_events(dataset: HumTransDataset, item: HumTransItem, frames: int, root: Path) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Mirror hard-target frame semantics and collapse annotations at one binary target frame."""
    payload = json.loads(_alignment_path(root, item.key).read_text(encoding="utf-8"))
    if payload.get("split") != "TRAIN" or payload.get("key") != item.key or payload.get("status", "usable") != "usable":
        raise ValueError(f"invalid TRAIN alignment metadata for {item.key}")
    shift = float(payload["activity_alignment"]["reference_shift_seconds"])
    raw_notes = [note for note in dataset.load_reference(item).notes if LOW_MIDI <= round(note.pitch) <= HIGH_MIDI]
    notes = shift_timeline(tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in raw_notes), shift)
    raw_frames = [round(note.start / DEFAULT_FRAME_STEP_SECONDS) for note in notes]
    effective_frames = [max(0, frame) for frame in raw_frames]
    excluded = [
        {"recording_id": item.key, "aligned_onset_frame": raw_frames[index], "aligned_onset_seconds": notes[index].start, "audio_final_frame": frames - 1, "audio_duration_seconds": frames * DEFAULT_FRAME_STEP_SECONDS, "raw_onset_seconds": raw_notes[index].onset_seconds, "alignment_shift_seconds": shift, "exclusion_reason": "aligned_onset_before_audio" if notes[index].start < 0 else "aligned_onset_outside_audio_end", "window_intersects_audio": raw_frames[index] + EVENT_WINDOW_RADIUS_FRAMES >= 0 and raw_frames[index] - EVENT_WINDOW_RADIUS_FRAMES < frames}
        for index, frame in enumerate(effective_frames) if frame >= frames
        or notes[index].start < 0
    ]
    canonical: dict[int, dict[str, Any]] = {}
    for index, frame in enumerate(effective_frames):
        if notes[index].start < 0 or frame >= frames or frame in canonical:
            continue
        onset_type = "initial" if not index else "same_pitch_repeated" if round(notes[index - 1].pitch) == round(notes[index].pitch) else "pitch_change"
        canonical[frame] = {"recording_id": item.key, "frame": frame, "onset_type": onset_type}
    return tuple(canonical[frame] for frame in sorted(canonical)), tuple(excluded)


def _event_windows(dataset: HumTransDataset, item: HumTransItem, frames: int, root: Path) -> tuple[tuple[tuple[int, ...], ...], dict[str, Any]]:
    canonical_events, excluded = canonical_effective_events(dataset, item, frames, root)
    canonical_starts = [event["frame"] for event in canonical_events]
    windows, metadata = build_event_windows(frames, canonical_starts)
    metadata.update({
        "total_reference_annotation_count": len(canonical_starts) + len(excluded),
        "canonical_effective_event_count": len(canonical_starts),
        "excluded_aligned_onset_outside_audio_count": sum(event["exclusion_reason"] == "aligned_onset_outside_audio_end" for event in excluded),
        "excluded_aligned_onset_before_audio_count": sum(event["exclusion_reason"] == "aligned_onset_before_audio" for event in excluded),
        "excluded_events": excluded,
    })
    return windows, metadata


def _decode(pitch_logits: torch.Tensor, onset_logits: torch.Tensor, *, onset_threshold: float = DECODER_ONSET_THRESHOLD, onset_refractory_frames: int = DECODER_REFRACTORY_FRAMES, local_peak_radius_frames: int = DECODER_LOCAL_PEAK_RADIUS_FRAMES, pitch_stability_frames: int = DECODER_PITCH_STABILITY_FRAMES, pitch_change_logit_margin: float = 0.0) -> tuple[NoteEvent, ...]:
    """Decode onset regions with onset-protected pitch persistence.

    A broad or ringing onset activation represents one attack, not a new note
    every refractory interval. Choose its strongest frame (earliest on ties),
    then retain the existing local-peak and refractory protections. Brief voiced
    pitch changes need persistence unless supported by a detected onset.
    """
    classes = pitch_logits.argmax(dim=-1).tolist()
    probabilities = torch.sigmoid(onset_logits).tolist()
    onsets = [False] * len(probabilities)
    region_start = 0
    while region_start < len(probabilities):
        if probabilities[region_start] < onset_threshold:
            region_start += 1
            continue
        region_end = region_start + 1
        while region_end < len(probabilities) and probabilities[region_end] >= onset_threshold:
            region_end += 1
        peak = max(range(region_start, region_end), key=probabilities.__getitem__)
        low = max(0, peak - local_peak_radius_frames)
        high = min(len(probabilities), peak + local_peak_radius_frames + 1)
        onsets[peak] = probabilities[peak] >= max(probabilities[low:high])
        region_start = region_end
    if pitch_stability_frames < 1:
        raise ValueError("pitch_stability_frames must be positive")
    if not 0 <= pitch_change_logit_margin < float("inf"):
        raise ValueError("pitch_change_logit_margin must be finite and nonnegative")
    # Backdate persistent pitch changes; suppress short voiced excursions only
    # when they have no attack evidence. Silence and onset-supported notes are
    # never bridged by this rule. Scan original runs while retaining the last accepted pitch.
    stable_classes = classes.copy()
    run_start = 0
    while run_start < len(classes):
        run_end = run_start + 1
        while run_end < len(classes) and classes[run_end] == classes[run_start]:
            run_end += 1
        if (run_start > 0 and classes[run_start] != SILENCE
                and stable_classes[run_start - 1] != SILENCE
                and not any(onsets[run_start:run_end])):
            previous = stable_classes[run_start - 1]
            weak_change = False
            if pitch_change_logit_margin > 0 and classes[run_start] != previous:
                # Experimental offline run-level geometric mean odds criterion.
                # Onset-supported transitions never enter this branch.
                advantage = (pitch_logits[run_start:run_end, classes[run_start]]
                             - pitch_logits[run_start:run_end, previous]).mean().item()
                weak_change = advantage < pitch_change_logit_margin
            if run_end - run_start < pitch_stability_frames or weak_change:
                stable_classes[run_start:run_end] = [previous] * (run_end - run_start)
        run_start = run_end
    classes = stable_classes
    notes: list[NoteEvent] = []
    start = 0
    current = classes[0] if classes else SILENCE
    for index in range(1, len(classes) + 1):
        changed = index == len(classes) or classes[index] != current
        repeated_attack = index < len(classes) and current != SILENCE and classes[index] == current and onsets[index] and index - start >= onset_refractory_frames
        if not changed and not repeated_attack:
            continue
        if current != SILENCE and index > start:
            notes.append(NoteEvent(float(current + LOW_MIDI - 1), start * DEFAULT_FRAME_STEP_SECONDS, index * DEFAULT_FRAME_STEP_SECONDS))
        start = index
        current = classes[index] if index < len(classes) else SILENCE
    return tuple(notes)


def _onset_summary(predicted: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    true_positive = int((predicted & expected).sum())
    false_positive = int((predicted & ~expected).sum())
    false_negative = int((~predicted & expected).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12)}


def _onset_bce_loss(logits: torch.Tensor, targets: torch.Tensor, *, pos_weight: float) -> torch.Tensor:
    """Compute onset BCE with an explicit scalar positive-label weight."""
    return F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device),
    )


def _focal_onset_loss(logits: torch.Tensor, targets: torch.Tensor, *, alpha: float, gamma: float) -> torch.Tensor:
    """Binary focal loss with alpha for positives and 1-alpha for negatives."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    probability_of_target = targets * probabilities + (1 - targets) * (1 - probabilities)
    alpha_of_target = targets * alpha + (1 - targets) * (1 - alpha)
    return (alpha_of_target * (1 - probability_of_target).pow(gamma) * bce).mean()


def _event_window_onset_loss(logits: torch.Tensor, windows: Sequence[Sequence[int]], config: TrainingConfig) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One normalized smooth-max presence loss per event plus outside-window negatives."""
    if config.event_smoothmax_temperature <= 0:
        raise ValueError("event smooth-max temperature must be positive")
    covered = torch.zeros(len(logits), dtype=torch.bool, device=logits.device)
    positive_terms, excess_terms = [], []
    for window in windows:
        indices = torch.tensor(window, dtype=torch.long, device=logits.device)
        values = logits[indices]
        covered[indices] = True
        temperature = config.event_smoothmax_temperature
        score = temperature * (torch.logsumexp(values / temperature, dim=0) - math.log(len(window)))
        positive_terms.append(F.softplus(-score))
        activations = torch.sigmoid(values)
        excess_terms.append((activations.sum() - activations.max()) / max(len(window) - 1, 1))
    if not positive_terms:
        raise ValueError("event-window loss requires at least one reference event")
    positive = torch.stack(positive_terms).mean()
    excess = torch.stack(excess_terms).mean()
    negative = F.softplus(logits[~covered]).mean() if (~covered).any() else logits.new_zeros(())
    total = positive + negative + config.event_excess_activation_coefficient * excess
    return total, {"positive": positive, "negative": negative, "excess": excess, "total": total}


def _localized_event_window_onset_loss(logits: torch.Tensor, windows: Sequence[Sequence[int]], config: TrainingConfig) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Presence plus normalized in-window entropy; entropy has no reference-position target."""
    if config.event_smoothmax_temperature <= 0 or config.event_localization_temperature <= 0:
        raise ValueError("event temperatures must be positive")
    covered = torch.zeros(len(logits), dtype=torch.bool, device=logits.device)
    positive_terms, entropy_terms = [], []
    for window in windows:
        indices = torch.tensor(window, dtype=torch.long, device=logits.device)
        values = logits[indices]
        covered[indices] = True
        presence_temperature = config.event_smoothmax_temperature
        score = presence_temperature * (torch.logsumexp(values / presence_temperature, dim=0) - math.log(len(window)))
        positive_terms.append(F.softplus(-score))
        if len(window) > 1:
            distribution = torch.softmax(values / config.event_localization_temperature, dim=0)
            entropy_terms.append(-(distribution * distribution.clamp_min(1e-12).log()).sum() / math.log(len(window)))
        else:
            entropy_terms.append(logits.new_zeros(()))
    positive = torch.stack(positive_terms).mean()
    entropy = torch.stack(entropy_terms).mean()
    negative = F.softplus(logits[~covered]).mean() if (~covered).any() else logits.new_zeros(())
    total = positive + negative + config.event_localization_coefficient * entropy
    return total, {"positive": positive, "negative": negative, "localization": entropy, "total": total}


def _onset_loss(logits: torch.Tensor, targets: torch.Tensor, config: TrainingConfig, *, windows: Sequence[Sequence[int]] | None = None) -> torch.Tensor:
    if config.onset_loss == "weighted_bce":
        return _onset_bce_loss(logits, targets, pos_weight=config.onset_pos_weight)
    if config.onset_loss == "focal":
        return _focal_onset_loss(logits, targets, alpha=config.focal_alpha, gamma=config.focal_gamma)
    if config.onset_loss == "event_window":
        if windows is None:
            raise ValueError("event-window loss requires assigned event windows")
        return _event_window_onset_loss(logits, windows, config)[0]
    if config.onset_loss == "event_window_localized":
        if windows is None:
            raise ValueError("localized event-window loss requires assigned event windows")
        return _localized_event_window_onset_loss(logits, windows, config)[0]
    raise ValueError(f"unknown onset loss: {config.onset_loss}")


def _aligned_notes(dataset: HumTransDataset, item: HumTransItem, artifact_root: Path) -> tuple[NoteEvent, ...]:
    payload = json.loads(_alignment_path(artifact_root, item.key).read_text(encoding="utf-8"))
    reference = dataset.load_reference(item)
    notes = tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in reference.notes)
    return shift_timeline(notes, float(payload["activity_alignment"]["reference_shift_seconds"]))


def _pitch_target_from_notes(notes: Sequence[NoteEvent], frames: int) -> np.ndarray:
    target = np.zeros(frames, dtype=np.int64)
    for note in notes:
        value = int(round(note.pitch)) - LOW_MIDI + 1
        if 1 <= value < CLASS_COUNT:
            start = max(0, round(note.start / DEFAULT_FRAME_STEP_SECONDS))
            end = min(frames, max(start + 1, round(note.end / DEFAULT_FRAME_STEP_SECONDS)))
            target[start:end] = value
    return target


def _category_for_key(key: str) -> str | None:
    normalized = key.upper()
    return "F02" if "F02" in normalized else "M02" if "M02" in normalized else None


def _evaluate(model: MelodyTranscriber, dataset: HumTransDataset, items: Sequence[HumTransItem], artifact_root: Path, *, aligned_train_labels: bool, config: TrainingConfig = TrainingConfig()) -> dict[str, Any]:
    """Evaluate a fixed set; callers use this for TRAIN-dev and exactly once for VALID."""
    totals = {"frames": 0, "correct": 0, "rest_correct": 0, "rest_frames": 0, "pitch_loss": 0.0, "onset_loss": 0.0, "decoded_f1": [], "target_events": 0, "decoded_events": 0, "matched_boundaries": 0, "missed_boundaries": 0, "extra_boundaries": 0, "repeated_boundaries": 0, "repeated_recovered": 0}
    onset_predicted: list[torch.Tensor] = []
    onset_expected: list[torch.Tensor] = []
    activation_values: list[torch.Tensor] = []
    categories: dict[str, list[float]] = {"F02": [], "M02": []}
    model.eval()
    with torch.inference_mode():
        for item in items:
            features = _normalize_recording(_features(item.audio_path))
            pitch_logits, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
            predicted = pitch_logits[0].argmax(dim=-1)
            activation_values.append(torch.sigmoid(onset_logits[0]))
            if aligned_train_labels:
                # Historical experiments scored their fixed three-frame target.
                # The single-frame recipe must also be scored on single peaks.
                metric_target_kind = "single_frame" if config.onset_target_kind == "single_frame" else "hard_3_frame"
                target, onset = _target(dataset, item, len(features), artifact_root, onset_target_kind=metric_target_kind)
                target_tensor, onset_tensor = torch.from_numpy(target), torch.from_numpy(onset)
                loss_onset_tensor = onset_tensor if config.onset_target_kind == "hard_3_frame" else torch.from_numpy(
                    _target(dataset, item, len(features), artifact_root, onset_target_kind=config.onset_target_kind)[1]
                )
                windows = _event_windows(dataset, item, len(features), artifact_root)[0] if config.onset_loss in {"event_window", "event_window_localized"} else None
                totals["pitch_loss"] += float(F.cross_entropy(pitch_logits[0], target_tensor))
                totals["onset_loss"] += float(_onset_loss(onset_logits[0], loss_onset_tensor, config, windows=windows))
                totals["frames"] += len(target)
                totals["correct"] += int((predicted == target_tensor).sum())
                totals["rest_frames"] += int((target_tensor == SILENCE).sum())
                totals["rest_correct"] += int(((predicted == SILENCE) & (target_tensor == SILENCE)).sum())
                onset_predicted.append(torch.sigmoid(onset_logits[0]) >= DECODER_ONSET_THRESHOLD)
                onset_expected.append(onset_tensor >= DECODER_ONSET_THRESHOLD)
                expected = _aligned_notes(dataset, item, artifact_root)
            else:
                # VALID is not used for selection or alignment; labels are opened here only.
                reference = dataset.load_reference(item)
                expected = tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in reference.notes)
                target_tensor = torch.from_numpy(_pitch_target_from_notes(expected, len(features)))
                totals["rest_frames"] += int((target_tensor == SILENCE).sum())
                totals["rest_correct"] += int(((predicted == SILENCE) & (target_tensor == SILENCE)).sum())
            decoded = _decode(pitch_logits[0], onset_logits[0])
            score = melody_identity_metrics(expected, decoded).ordered_pitch.f1
            totals["decoded_f1"].append(score)
            tolerance = DECODER_REFRACTORY_FRAMES * DEFAULT_FRAME_STEP_SECONDS
            matched = sum(any(note.pitch == target.pitch and abs(note.start - target.start) <= tolerance for note in decoded) for target in expected)
            totals["target_events"] += len(expected)
            totals["decoded_events"] += len(decoded)
            totals["matched_boundaries"] += matched
            totals["missed_boundaries"] += len(expected) - matched
            totals["extra_boundaries"] += max(0, len(decoded) - matched)
            repeated = [note for index, note in enumerate(expected) if index and expected[index - 1].pitch == note.pitch]
            recovered = sum(any(note.pitch == target.pitch and abs(note.start - target.start) <= tolerance for note in decoded) for target in repeated)
            totals["repeated_boundaries"] += len(repeated)
            totals["repeated_recovered"] += recovered
            category = _category_for_key(item.key)
            if category:
                categories[category].append(score)
    activations = torch.cat(activation_values)
    result: dict[str, Any] = {"example_count": len(items), "decoded_ordered_pitch_f1": sum(totals["decoded_f1"]) / len(items), "activation_stats": {"onset_probability_mean": float(activations.mean()), "onset_probability_std": float(activations.std(unbiased=False)), "onset_probability_active_rate": float((activations >= DECODER_ONSET_THRESHOLD).float().mean())}, "event_count": {"target": totals["target_events"], "decoded": totals["decoded_events"]}, "boundary_stats": {"matched": totals["matched_boundaries"], "missed": totals["missed_boundaries"], "extra": totals["extra_boundaries"]}, "repeated_note_boundaries": {"target": totals["repeated_boundaries"], "recovered": totals["repeated_recovered"], "missed": totals["repeated_boundaries"] - totals["repeated_recovered"]}, "rest_accuracy": totals["rest_correct"] / max(totals["rest_frames"], 1), "categories": {name: {"count": len(scores), "decoded_ordered_pitch_f1": sum(scores) / len(scores)} for name, scores in categories.items() if scores}}
    result["decoder"] = _fixed_decoder_config()
    result["target_version"] = TARGET_VERSION
    result["onset_metric_target"] = "single_frame" if config.onset_target_kind == "single_frame" else "hard_3_frame"
    if aligned_train_labels:
        pitch_loss = totals["pitch_loss"] / len(items)
        onset_loss = totals["onset_loss"] / len(items)
        probabilities = torch.cat(activation_values)
        expected_onsets = torch.cat(onset_expected)
        result.update({"loss": pitch_loss + 0.5 * onset_loss, "pitch_loss": pitch_loss, "onset_loss": onset_loss, "pitch_frame_accuracy": totals["correct"] / totals["frames"], "onset": {**_onset_summary(torch.cat(onset_predicted), expected_onsets), "pr_auc": _pr_auc(expected_onsets, probabilities), "roc_auc": _roc_auc(expected_onsets, probabilities)}, "onset_probability_quantiles": {"positive_labels": _probability_quantiles(probabilities[expected_onsets]), "negative_labels": _probability_quantiles(probabilities[~expected_onsets])}})
    return result


def train(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, config: TrainingConfig = TrainingConfig(), evaluate_valid: bool | None = None, manifest_filename: str = "experiment_manifest.json", capture_fresh_prerequisites: bool = False) -> Path:
    """Train on TRAIN-fit and select only on TRAIN-dev.

    A weight of 10 is the dedicated weighted-onset experiment and never opens
    VALID unless the caller explicitly requests the separate final evaluation.
    """
    if config.onset_pos_weight not in {1.0, 10.0}:
        raise ValueError("onset_pos_weight must be 1.0 (unweighted) or 10.0 (weighted onset)")
    if config.onset_target_kind not in {"single_frame", "hard_3_frame", "soft_centered_5_frame", "soft_triangular_100ms"}:
        raise ValueError("unknown onset target kind")
    if config.onset_target_kind == "single_frame" and config.onset_loss not in {"weighted_bce", "focal"}:
        raise ValueError("single_frame requires a framewise loss; event-window losses ignore frame targets")
    if config.onset_loss not in {"weighted_bce", "focal", "event_window", "event_window_localized"}:
        raise ValueError("unknown onset loss")
    weighted_onset = config.onset_pos_weight == 10.0
    event_window_run = config.onset_loss in {"event_window", "event_window_localized"}
    bakeoff_run = config.onset_objective_name is not None
    train_only_onset_run = weighted_onset or bakeoff_run or event_window_run
    if evaluate_valid is None:
        evaluate_valid = not train_only_onset_run
    _seed(config.seed)
    initial_rng_state_hashes = _rng_state_hashes()
    dataset = HumTransDataset(data_root)
    official_train = list(dataset.iter_items("TRAIN"))
    manifest_path = artifact_root / manifest_filename
    if train_only_onset_run:
        if not manifest_path.exists():
            raise ValueError("TRAIN-only onset runs require an existing experiment manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        official_valid = list(dataset.iter_items("VALID"))
        manifest = build_experiment_manifest([item.key for item in official_train], [item.key for item in official_valid], seed=config.seed)
        _write_json(manifest_path, manifest)
    train_by_key = {item.key: item for item in official_train}
    if bakeoff_run:
        if manifest.get("seed") != config.seed or len(manifest.get("fit_keys", [])) != FIT_COUNT or len(manifest.get("train_dev_keys", [])) != TRAIN_DEV_COUNT:
            raise ValueError("onset bakeoff requires the exact persisted 512/128 manifest for its seed")
    fit_items = [train_by_key[key] for key in manifest["fit_keys"]]
    dev_items = [train_by_key[key] for key in manifest["train_dev_keys"]]
    eval_items = []
    if evaluate_valid:
        official_valid = list(dataset.iter_items("VALID"))
        valid_by_key = {item.key: item for item in official_valid}
        eval_items = [valid_by_key[key] for key in manifest["valid_eval_keys"]]
    all_train_items = fit_items + dev_items
    if any(not _alignment_path(artifact_root, item.key).exists() for item in all_train_items):
        raise ValueError("prepare TRAIN alignment for all fit and TRAIN-dev items before training")
    unusable = [item.key for item in all_train_items if json.loads(_alignment_path(artifact_root, item.key).read_text(encoding="utf-8")).get("status", "usable") != "usable"]
    if unusable:
        raise ValueError("manifest contains unusable TRAIN alignment targets: " + ", ".join(unusable))
    from app.alignment_confidence import require_alignment_confidence
    require_alignment_confidence(artifact_root, fit_items, evaluation_items=dev_items)
    model = MelodyTranscriber(config.hidden_size, onset_head=config.onset_head)
    if config.initialization_checkpoint:
        payload = torch.load(config.initialization_checkpoint, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
        if any(not name.startswith("onset.") for name in missing + unexpected):
            raise ValueError(f"baseline initialization does not exactly load shared representation: missing={missing}, unexpected={unexpected}")
    if config.freeze_non_onset_parameters:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith("onset.")
        trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        expected_trainable = ["onset.weight", "onset.bias"] if config.onset_head == "linear" else ["onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"]
        if trainable_names != expected_trainable:
            raise ValueError(f"frozen onset fine-tune may train only its onset head, got {trainable_names}")
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=config.learning_rate)
    fresh_prerequisites = _fresh_prerequisites(manifest=manifest, config=config, model=model, optimizer=optimizer, initial_rng_state_hashes=initial_rng_state_hashes) if capture_fresh_prerequisites else None
    best_score, stale_epochs, history = float("-inf"), 0, []
    default_run_name = f"melody-transcriber-1-onset-bakeoff-{config.onset_objective_name}" if bakeoff_run else "melody-transcriber-1-weighted-onset-train-dev" if weighted_onset else "melody-transcriber-1"
    run_name = config.run_name or default_run_name
    checkpoint = artifact_root / "checkpoints" / f"{run_name}.pt"
    checkpoint_specs = bakeoff_checkpoint_specs(run_name) if bakeoff_run else weighted_onset_checkpoint_specs(run_name) if (weighted_onset or event_window_run) else {}
    best_scores = {name: float("-inf") for name in checkpoint_specs}
    selected_checkpoints: dict[str, dict[str, Any]] = {}

    def save_checkpoint(path: Path, *, metric: str, score: float | None, epoch: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_version": MODEL_VERSION, "target_version": TARGET_VERSION, "dataset_revision": HUMTRANS_REVISION, "code_revision": os.getenv("GIT_COMMIT", "unavailable"), "training_config": asdict(config), "manifest": manifest, "decoder": _fixed_decoder_config(), "run_mode": "fresh_deterministic", "selection_split": "TRAIN-dev", "selection_metric": metric, "selection_score": score, "selected_epoch": epoch, "state_dict": model.state_dict()}, path)

    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        for item in fit_items:
            features = _normalize_recording(_features(item.audio_path))
            targets, onset = _target(dataset, item, len(features), artifact_root)
            loss_onset = onset if config.onset_target_kind == "hard_3_frame" else _target(
                dataset, item, len(features), artifact_root, onset_target_kind=config.onset_target_kind
            )[1]
            logits, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
            windows = _event_windows(dataset, item, len(features), artifact_root)[0] if event_window_run else None
            loss = F.cross_entropy(logits[0], torch.from_numpy(targets)) + 0.5 * _onset_loss(onset_logits[0], torch.from_numpy(loss_onset), config, windows=windows)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
        fit_metrics = _evaluate(model, dataset, fit_items, artifact_root, aligned_train_labels=True, config=config)
        dev_metrics = _evaluate(model, dataset, dev_items, artifact_root, aligned_train_labels=True, config=config)
        selection_metric = min(dev_metrics["pitch_frame_accuracy"], dev_metrics["onset"]["f1"])
        epoch_selection_metrics = {
            "onset_pr_auc": dev_metrics["onset"]["pr_auc"],
            "onset_f1": dev_metrics["onset"]["f1"],
            "decoded_f1": dev_metrics["decoded_ordered_pitch_f1"],
            "joint": selection_metric,
        }
        learning_rate = optimizer.param_groups[0]["lr"]
        joint_improved = selection_metric > best_score
        lr_halved = False
        early_stop_fired = False
        if train_only_onset_run:
            for name, spec in checkpoint_specs.items():
                score = epoch_selection_metrics[name]
                comparable_score = float("-inf") if score is None else float(score)
                if name not in selected_checkpoints or comparable_score > best_scores[name]:
                    best_scores[name] = comparable_score
                    path = checkpoint.parent / spec["filename"]
                    save_checkpoint(path, metric=spec["metric"], score=None if score is None else comparable_score, epoch=epoch)
                    selected_checkpoints[name] = {"path": str(path), "epoch": epoch, "metric": spec["metric"], "score": None if score is None else comparable_score}
            # Checkpoint trackers are independent; this preserves the original
            # joint-metric controller used by the unweighted path.
            if joint_improved:
                best_score, stale_epochs = selection_metric, 0
            else:
                stale_epochs += 1
                optimizer.param_groups[0]["lr"] *= 0.5
                lr_halved = True
                early_stop_fired = stale_epochs >= config.patience
        else:
            if joint_improved:
                best_score, stale_epochs = selection_metric, 0
                save_checkpoint(checkpoint, metric="min(TRAIN-dev pitch_frame_accuracy, TRAIN-dev onset.f1)", score=selection_metric, epoch=epoch)
            else:
                stale_epochs += 1
                optimizer.param_groups[0]["lr"] *= 0.5
                lr_halved = True
                early_stop_fired = stale_epochs >= config.patience
        history.append({"epoch": epoch, "fit": fit_metrics, "train_dev": dev_metrics, "selection_metric": selection_metric, "selection_metrics": epoch_selection_metrics, "learning_rate": learning_rate, "stale_epochs": stale_epochs, "joint_metric_improved": joint_improved, "lr_halved": lr_halved, "early_stop": early_stop_fired, "early_stop_fired": early_stop_fired, "runtime_seconds": time.perf_counter() - started})
        if early_stop_fired:
            break
    if train_only_onset_run:
        checkpoint = Path(selected_checkpoints["decoded_f1" if bakeoff_run else "joint"]["path"])
    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["state_dict"])
    valid_metrics = _evaluate(model, dataset, eval_items, artifact_root, aligned_train_labels=False) if evaluate_valid else None
    history_path = artifact_root / (
        "training_history.json" if not weighted_onset and config.run_name is None else f"{run_name}-training-history.json"
    )
    objective_description = "joint pitch cross-entropy + 0.5 event-window onset loss" if event_window_run else f"joint pitch cross-entropy + 0.5 onset focal loss (alpha={config.focal_alpha}, gamma={config.focal_gamma})" if config.onset_loss == "focal" else f"joint pitch cross-entropy + 0.5 onset BCE (pos_weight={config.onset_pos_weight})"
    history_payload = {"schema_version": "humtrans-training-history/4", "target_version": TARGET_VERSION, "model_version": MODEL_VERSION, "dataset_revision": HUMTRANS_REVISION, "training_config": asdict(config), "manifest": manifest, "run_mode": "fresh_deterministic", "split_policy": "TRAIN-fit optimization and TRAIN-dev checkpoint selection only; VALID and TEST were not opened" if train_only_onset_run else "TRAIN-fit optimization and TRAIN-dev checkpoint selection", "normalization": "per-record scalar mean/std", "augmentation": "none", "objective": objective_description, "onset_target": config.onset_target_kind, "decoder": selected["decoder"], "trainable_parameter_names": [name for name, parameter in model.named_parameters() if parameter.requires_grad], "frozen_parameter_names": [name for name, parameter in model.named_parameters() if not parameter.requires_grad], "epochs": history, "selected_checkpoint": {"path": str(checkpoint), "epoch": selected["selected_epoch"], "metric": selected["selection_metric"], "score": selected["selection_score"]}, "selected_checkpoints": selected_checkpoints, "valid_evaluated_once_after_selection": valid_metrics, "valid_evaluation_deferred": not evaluate_valid}
    if fresh_prerequisites is not None:
        history_payload.update({"fresh_repro": True, "prerequisites": fresh_prerequisites, "final_state_tensor_hashes": tensor_state_hashes(model.state_dict())})
    _write_json(history_path, history_payload)
    return checkpoint


def onset_objective_bakeoff(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, epochs: int = 8) -> dict[str, Any]:
    """Run the frozen onset-loss/target comparison on TRAIN-fit and TRAIN-dev only."""
    if epochs < 1:
        raise ValueError("epochs must be at least one")
    candidates = bakeoff_objective_configs()
    checkpoints: dict[str, str] = {}
    for name, objective in candidates.items():
        # train() reseeds before every candidate, so initialization and the fixed
        # manifest iteration order are identical across this controlled bakeoff.
        config = TrainingConfig(
            epochs=epochs,
            onset_pos_weight=float(objective.get("pos_weight", 1.0)),
            onset_target_kind=str(objective["onset_target"]),
            onset_loss=str(objective["onset_loss"]),
            focal_alpha=float(objective.get("alpha", 0.25)),
            focal_gamma=float(objective.get("gamma", 2.0)),
            onset_objective_name=name,
            run_name=f"melody-transcriber-1-onset-bakeoff-{name}",
        )
        checkpoints[name] = str(train(data_root=data_root, artifact_root=artifact_root, config=config, evaluate_valid=False))
    result = {
        "schema_version": "humtrans-onset-objective-bakeoff/1",
        "split_policy": "TRAIN-fit 512 optimization and TRAIN-dev 128 metrics/checkpoint selection only; VALID and TEST were not opened",
        "controlled_constants": {
            "seed": TrainingConfig().seed,
            "fit_count": FIT_COUNT,
            "train_dev_count": TRAIN_DEV_COUNT,
            "model_version": MODEL_VERSION,
            "decoder": _fixed_decoder_config(),
            "reseed_each_candidate": True,
        },
        "epochs_requested": epochs,
        "candidates": candidates,
        "checkpoint_selection": ["TRAIN-dev onset.pr_auc", "TRAIN-dev onset.f1", "TRAIN-dev decoded_ordered_pitch_f1"],
        "selected_decoded_f1_checkpoints": checkpoints,
    }
    _write_json(artifact_root / "onset-objective-bakeoff.json", result)
    return result


def _fresh_repro_history_path(artifact_root: Path, phase: str) -> Path:
    return artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-training-history.json"


def _fresh_repro_preflight(artifact_root: Path, config: TrainingConfig) -> dict[str, Any]:
    manifest_path = artifact_root / f"{FRESH_REPRO_PREFIX}-manifest.json"
    if not manifest_path.is_file():
        raise ValueError("fresh reproducibility baseline A manifest is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _seed(config.seed)
    initial_rng_state_hashes = _rng_state_hashes()
    model = MelodyTranscriber(config.hidden_size, onset_head=config.onset_head)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    return _fresh_prerequisites(manifest=manifest, config=config, model=model, optimizer=optimizer, initial_rng_state_hashes=initial_rng_state_hashes)


def _frozen_temporal_onset_v7_preflight(artifact_root: Path, config: TrainingConfig) -> dict[str, Any]:
    """Capture POC 1.21 provenance using the same onset-only optimizer route as training."""
    manifest_path = artifact_root / f"{FRESH_REPRO_PREFIX}-manifest.json"
    if not manifest_path.is_file():
        raise ValueError("fresh reproducibility baseline A manifest is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _seed(config.seed)
    initial_rng_state_hashes = _rng_state_hashes()
    model = MelodyTranscriber(config.hidden_size, onset_head=config.onset_head)
    payload = torch.load(config.initialization_checkpoint, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    if sorted(missing) != ["onset.0.bias", "onset.0.weight", "onset.2.bias", "onset.2.weight"] or sorted(unexpected) != ["onset.bias", "onset.weight"]:
        raise ValueError("temporal onset checkpoint load contract failed")
    optimizer = torch.optim.Adam(model.onset.parameters(), lr=config.learning_rate)
    provenance = _fresh_prerequisites(manifest=manifest, config=config, model=model, optimizer=optimizer, initial_rng_state_hashes=initial_rng_state_hashes)
    provenance["optimizer"]["parameter_names"] = [name for name, parameter in model.named_parameters() if name.startswith("onset.")]
    return provenance


def _focal_v4_provenance_report(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """Separate the permitted focal-objective changes from all strict inputs."""
    objective_fields = ("onset_loss", "focal_alpha", "focal_gamma", "onset_pos_weight", "onset_objective_name")
    expected = _canonicalize_provenance(expected)
    actual = _canonicalize_provenance(actual)
    expected_config = expected["config"]
    actual_config = actual["config"]
    expected_differences = [
        {
            "field": f"config.{field}",
            "baseline": expected_config[field],
            "focal": actual_config[field],
        }
        for field in objective_fields
    ]
    for field in objective_fields:
        expected_config.pop(field)
        actual_config.pop(field)
    unexpected_differences = _compare_recursive(expected, actual, "provenance")
    return {
        "schema_version": "humtrans-focal-v4-provenance-diff/1",
        "expected_differences": {
            "summary": "onset objective only",
            "fields": expected_differences,
        },
        "unexpected_differences": unexpected_differences,
    }


def _temporal_onset_v5_provenance_report(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """Allow only the intentional onset-head topology and initialization changes."""
    expected = _canonicalize_provenance(expected)
    actual = _canonicalize_provenance(actual)
    expected_config = expected["config"]
    actual_config = actual["config"]
    expected_differences = {
        "summary": "onset head architecture and onset-head parameter tensors only",
        "baseline_onset_head": expected["onset_head"],
        "temporal_onset_head": actual["onset_head"],
    }
    expected_config.pop("onset_head")
    actual_config.pop("onset_head")
    shared_expected = {name: value for name, value in expected["initial_state_tensor_hashes"].items() if not name.startswith("onset.")}
    shared_actual = {name: value for name, value in actual["initial_state_tensor_hashes"].items() if not name.startswith("onset.")}
    for key in ("onset_head", "initial_state_sha256", "initial_state_tensor_hashes", "model_parameter_count", "optimizer"):
        expected.pop(key)
        actual.pop(key)
    unexpected_differences = _compare_recursive(expected, actual, "provenance")
    unexpected_differences.extend(_compare_recursive(shared_expected, shared_actual, "shared_initial_state_tensor_hashes"))
    return {
        "schema_version": "humtrans-temporal-onset-v5-provenance-diff/1",
        "expected_differences": expected_differences,
        "unexpected_differences": unexpected_differences,
    }


def _baseline_v5_differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Compare the deterministic learning trace while allowing the v5 source provenance."""
    keys = ("epochs", "final_state_tensor_hashes")
    return _compare_recursive(
        {key: expected[key] for key in keys},
        {key: actual[key] for key in keys},
        "baseline_v5",
    )


def _v6_preflight(artifact_root: Path, config: TrainingConfig) -> dict[str, Any]:
    """Bind V6 artifacts to the exact immutable container image that ran them."""
    image_digest = os.getenv("FRESH_REPRO_IMAGE_DIGEST", "")
    if not image_digest.startswith("sha256:"):
        raise ValueError("V6 reproducibility phases require FRESH_REPRO_IMAGE_DIGEST=sha256:...")
    result = _fresh_repro_preflight(artifact_root, config)
    result["execution_image_digest"] = image_digest
    return result


def _tolerance_v6_provenance_report(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """Permit the candidate's target definition and no other training-input change."""
    expected = _canonicalize_provenance(expected)
    actual = _canonicalize_provenance(actual)
    expected_config = expected["config"]
    actual_config = actual["config"]
    expected_config.pop("onset_target_kind")
    actual_config.pop("onset_target_kind")
    return {
        "schema_version": "humtrans-tolerance-aware-v6-provenance-diff/1",
        "expected_differences": {
            "summary": "onset target construction only",
            "baseline_onset_target_kind": "hard_3_frame",
            "candidate_onset_target_kind": "soft_triangular_100ms",
            "candidate_target": {"frame_step_ms": 10, "window_ms": 90, "shape": "triangular", "overlap": "max"},
        },
        "unexpected_differences": _compare_recursive(expected, actual, "provenance"),
    }


def _event_window_v7_provenance_report(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """Permit only the documented onset-loss replacement for the V7 candidate."""
    expected = _canonicalize_provenance(expected)
    actual = _canonicalize_provenance(actual)
    for config in (expected["config"], actual["config"]):
        config.pop("onset_loss")
        config.pop("onset_pos_weight")
    expected.pop("source_sha256")
    actual.pop("source_sha256")
    return {
        "schema_version": "humtrans-event-window-v7-provenance-diff/1",
        "expected_differences": {
            "summary": "onset loss only",
            "baseline": {"onset_loss": "weighted_bce", "onset_pos_weight": 10.0},
            "candidate": {"onset_loss": "event_window", "onset_pos_weight": 1.0, "window_radius_frames": EVENT_WINDOW_RADIUS_FRAMES, "smoothmax_temperature": 1.0, "excess_activation_coefficient": 0.05},
            "reviewed_source_difference": "canonical effective-event construction, event-window loss, and canonical V7 evaluation",
        },
        "unexpected_differences": _compare_recursive(expected, actual, "provenance"),
    }


def _frozen_onset_v7_provenance_report(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    expected = _canonicalize_provenance(expected)
    actual = _canonicalize_provenance(actual)
    localization = actual["config"]
    localization_differences = []
    if localization.get("event_localization_coefficient") != 0.10:
        localization_differences.append(f"candidate.event_localization_coefficient: expected 0.1, got {localization.get('event_localization_coefficient')}")
    if localization.get("event_localization_temperature") != 1.0:
        localization_differences.append(f"candidate.event_localization_temperature: expected 1.0, got {localization.get('event_localization_temperature')}")
    temporal = actual["config"].get("onset_head") == "temporal_conv64"
    for config in (expected["config"], actual["config"]):
        for key in ("onset_loss", "onset_pos_weight", "initialization_checkpoint", "freeze_non_onset_parameters", "onset_head"):
            config.pop(key, None)
        # These are candidate-only POC 1.20 fields. Their values are checked above.
        config.pop("event_localization_coefficient", None)
        config.pop("event_localization_temperature", None)
    expected.pop("source_sha256")
    actual.pop("source_sha256")
    head = {"kind": "temporal_conv64", "parameters": ["onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"]} if temporal else {"kind": "linear", "parameters": ["onset.weight", "onset.bias"]}
    return {"schema_version": "humtrans-frozen-onset-v7-provenance-diff/1", "expected_differences": {"summary": "event-window onset loss with baseline-v7 initialization and onset-head-only optimization", "onset_head": head, "localization": {"coefficient": 0.10, "temperature": 1.0}}, "unexpected_differences": localization_differences + _compare_recursive(expected, actual, "provenance")}


def _frozen_temporal_onset_v7_provenance_report(*, baseline_checkpoint: Path, candidate_provenance: dict[str, Any]) -> dict[str, Any]:
    """Validate that POC 1.21 changes only the frozen temporal onset route."""
    payload = torch.load(baseline_checkpoint, map_location="cpu", weights_only=True)
    baseline_state = payload["state_dict"]
    config = candidate_provenance["config"]
    _seed(1701)
    candidate = MelodyTranscriber(onset_head="temporal_conv64")
    missing, unexpected = candidate.load_state_dict(baseline_state, strict=False)
    expected_missing = ["onset.0.bias", "onset.0.weight", "onset.2.bias", "onset.2.weight"]
    expected_unexpected = ["onset.bias", "onset.weight"]
    checkpoint_key_delta = {"missing": sorted(missing), "unexpected": sorted(unexpected)}
    candidate_hashes = candidate_provenance["initial_state_tensor_hashes"]
    baseline_hashes = tensor_state_hashes(baseline_state)
    _seed(1701)
    generated_hashes = tensor_state_hashes(MelodyTranscriber(onset_head="temporal_conv64").state_dict())
    shared_names = sorted(name for name in baseline_hashes if not name.startswith("onset."))
    shared_baseline_hashes = {name: baseline_hashes[name] for name in shared_names}
    shared_candidate_hashes = {name: candidate_hashes.get(name) for name in shared_names}
    onset_names = ["onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"]
    candidate_onset_hashes = {name: candidate_hashes[name] for name in onset_names}
    generated_onset_hashes = {name: generated_hashes[name] for name in onset_names}
    optimizer_parameter_names = candidate_provenance["optimizer"].get("parameter_names", [])
    expected_optimizer_names = ["onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"]
    architecture = {
        "layers": [str(layer) for layer in candidate.onset.children()],
        "parameter_count": sum(parameter.numel() for parameter in candidate.onset.parameters()),
    }
    parameter_arithmetic = {
        "conv_192_to_64_k5": 192 * 64 * 5 + 64,
        "conv_64_to_1_k1": 64 + 1,
        "total": 192 * 64 * 5 + 64 + 64 + 1,
    }
    expected_config = {
        "seed": 1701,
        "onset_loss": "event_window",
        "onset_pos_weight": 1.0,
        "onset_head": "temporal_conv64",
        "freeze_non_onset_parameters": True,
    }
    differences = [
        f"config.{name}: expected {value!r}, got {config.get(name)!r}"
        for name, value in expected_config.items()
        if config.get(name) != value
    ]
    if Path(config.get("initialization_checkpoint", "")).resolve() != baseline_checkpoint.resolve():
        differences.append("config.initialization_checkpoint does not identify the baseline checkpoint")
    if architecture["layers"] != [
        "Conv1d(192, 64, kernel_size=(5,), stride=(1,), padding=(2,))",
        "GELU(approximate='none')",
        "Conv1d(64, 1, kernel_size=(1,), stride=(1,))",
    ] or architecture["parameter_count"] != 61569:
        differences.append("temporal onset architecture must be Conv1d(192,64,k5,p2), GELU, Conv1d(64,1) with 61569 parameters")
    if checkpoint_key_delta != {"missing": expected_missing, "unexpected": expected_unexpected}:
        differences.append(f"checkpoint onset key delta: expected missing={expected_missing}, unexpected={expected_unexpected}; got {checkpoint_key_delta}")
    if parameter_arithmetic != {"conv_192_to_64_k5": 61504, "conv_64_to_1_k1": 65, "total": 61569}:
        differences.append("temporal onset parameter arithmetic is inconsistent")
    if shared_candidate_hashes != shared_baseline_hashes:
        differences.extend(_compare_recursive(shared_baseline_hashes, shared_candidate_hashes, "shared_checkpoint_tensor_hashes"))
    if candidate_onset_hashes != generated_onset_hashes:
        differences.extend(_compare_recursive(generated_onset_hashes, candidate_onset_hashes, "seed_1701_temporal_onset_hashes"))
    if optimizer_parameter_names != expected_optimizer_names:
        differences.append(f"optimizer_parameter_names: expected {expected_optimizer_names!r}, got {optimizer_parameter_names!r}")
    return {
        "schema_version": "humtrans-frozen-temporal-onset-v7-provenance-diff/1",
        "architecture": architecture,
        "checkpoint_key_delta": checkpoint_key_delta,
        "parameter_arithmetic": parameter_arithmetic,
        "shared_checkpoint_tensor_hashes": shared_candidate_hashes,
        "deterministic_initialization": {"seed": 1701, "temporal_onset_tensor_hashes": candidate_onset_hashes, "matches_second_initialization": candidate_onset_hashes == generated_onset_hashes},
        "optimizer_parameter_names": optimizer_parameter_names,
        "pitch_equivalence": {"shared_pitch_tensor_hashes_match": all(shared_candidate_hashes[name] == shared_baseline_hashes[name] for name in shared_names if name.startswith("pitch."))},
        "unexpected_differences": differences,
    }


def _pitch_prediction_equivalence(*, baseline_checkpoint: Path, candidate_checkpoint: Path, data_root: Path) -> dict[str, Any]:
    baseline_payload = torch.load(baseline_checkpoint, map_location="cpu", weights_only=True)
    candidate_payload = torch.load(candidate_checkpoint, map_location="cpu", weights_only=True)
    baseline = MelodyTranscriber()
    candidate_config = TrainingConfig(**candidate_payload["training_config"])
    candidate = MelodyTranscriber(hidden_size=candidate_config.hidden_size, onset_head=candidate_config.onset_head)
    baseline.load_state_dict(baseline_payload["state_dict"])
    candidate.load_state_dict(candidate_payload["state_dict"])
    dataset = HumTransDataset(data_root)
    by_key = {item.key: item for item in dataset.iter_items("TRAIN")}
    identical_logits = True
    identical_argmax = True
    max_abs_difference = 0.0
    with torch.inference_mode():
        for key in candidate_payload["manifest"]["train_dev_keys"]:
            features = torch.from_numpy(_normalize_recording(_features(by_key[key].audio_path))).unsqueeze(0)
            baseline_logits, _ = baseline(features)
            candidate_logits, _ = candidate(features)
            identical_logits = identical_logits and torch.equal(baseline_logits, candidate_logits)
            identical_argmax = identical_argmax and torch.equal(baseline_logits.argmax(dim=-1), candidate_logits.argmax(dim=-1))
            max_abs_difference = max(max_abs_difference, float((baseline_logits - candidate_logits).abs().max()))
    return {"split": "TRAIN-dev", "identical_pitch_logits": identical_logits, "identical_pitch_argmax": identical_argmax, "max_absolute_logit_difference": max_abs_difference}


def _event_score(counts: dict[str, int]) -> dict[str, int | float]:
    matched, missed, false_positives = counts["matched"], counts["missed"], counts["false_positives"]
    precision = matched / max(matched + false_positives, 1)
    recall = matched / max(matched + missed, 1)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12), **counts}


def _bootstrap_event_f1_ci(per_recording: Sequence[dict[str, int]], *, seed: int = 1701, replicates: int = 1000) -> dict[str, int | float]:
    """Resample TRAIN-dev recordings, preserving each recording's event counts."""
    rng = np.random.default_rng(seed)
    scores = []
    for indices in rng.integers(0, len(per_recording), size=(replicates, len(per_recording))):
        counts = {key: sum(per_recording[index][key] for index in indices) for key in ("matched", "missed", "false_positives")}
        scores.append(_event_score(counts)["f1"])
    return {
        "seed": seed,
        "replicates": replicates,
        "lower_95": float(np.quantile(scores, 0.025)),
        "upper_95": float(np.quantile(scores, 0.975)),
    }


def _fixed_decoder_event_evaluation(*, checkpoint: Path, data_root: Path, artifact_root: Path, canonical_events: bool = False) -> dict[str, Any]:
    """Score one TRAIN-dev checkpoint with the frozen onset decoder at fixed tolerances."""
    from app.onset_timing_audit import _reference_events, _type_event_metrics, event_metrics, frozen_threshold_peaks

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = TrainingConfig(**payload["training_config"])
    model = MelodyTranscriber(hidden_size=config.hidden_size, onset_head=config.onset_head)
    model.load_state_dict(payload["state_dict"])
    dataset = HumTransDataset(data_root)
    by_key = {item.key: item for item in dataset.iter_items("TRAIN")}
    items = [by_key[key] for key in payload["manifest"]["train_dev_keys"]]
    strict = _evaluate(model, dataset, items, artifact_root, aligned_train_labels=True, config=TrainingConfig(onset_pos_weight=10.0))
    tolerances = (20, 50, 75, 100, 150, 200)
    totals = {tolerance: {"matched": 0, "missed": 0, "false_positives": 0} for tolerance in tolerances}
    per_recording = {tolerance: [] for tolerance in tolerances}
    types = {kind: {tolerance: {"matched": 0, "missed": 0, "false_positives": 0} for tolerance in tolerances} for kind in ("initial", "pitch_change", "same_pitch_repeated")}
    model.eval()
    with torch.inference_mode():
        for item in items:
            features = _normalize_recording(_features(item.audio_path))
            _, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
            predicted = frozen_threshold_peaks(torch.sigmoid(onset_logits[0]).numpy())
            events = list(canonical_effective_events(dataset, item, len(features), artifact_root)[0]) if canonical_events else _reference_events(dataset, item, artifact_root, len(features))
            reference = [event["frame"] for event in events]
            for tolerance in tolerances:
                for name, score in (("all", event_metrics(reference, predicted, tolerance)), *( (kind, _type_event_metrics(events, predicted, kind, tolerance)) for kind in types )):
                    destination = totals[tolerance] if name == "all" else types[name][tolerance]
                    for key in destination:
                        destination[key] += int(score[key])
                    if name == "all":
                        per_recording[tolerance].append({key: int(score[key]) for key in ("matched", "missed", "false_positives")})
    return {
        "schema_version": "humtrans-tolerance-aware-v6-event-evaluation/1",
        "split": "TRAIN-dev",
        "event_population": "canonical_effective" if canonical_events else "annotation",
        "checkpoint": str(checkpoint),
        "decoder": {"threshold": DECODER_ONSET_THRESHOLD, "local_peak_radius_frames": DECODER_LOCAL_PEAK_RADIUS_FRAMES, "refractory_frames": DECODER_REFRACTORY_FRAMES},
        "note_decoder": _fixed_decoder_config(),
        "event_f1_by_tolerance_ms": {str(tolerance): _event_score(totals[tolerance]) for tolerance in tolerances},
        "event_f1_ci_95_by_tolerance_ms": {str(tolerance): _bootstrap_event_f1_ci(per_recording[tolerance]) for tolerance in tolerances},
        "event_f1_by_type_at_100ms": {kind: _event_score(types[kind][100]) for kind in types},
        "pitch_frame_accuracy": strict["pitch_frame_accuracy"],
        "decoded_ordered_pitch_f1": strict["decoded_ordered_pitch_f1"],
        "boundary_stats": strict["boundary_stats"],
        "repeated_note_boundaries": strict["repeated_note_boundaries"],
        "strict_frame": {"pr_auc": strict["onset"]["pr_auc"], "f1": strict["onset"]["f1"]},
    }


def fresh_onset_repro(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, phase: str, epochs: int = 8) -> dict[str, Any]:
    """Run one isolated canonical reproducibility phase; never open VALID or TEST."""
    config = fresh_repro_config(phase, epochs=epochs)
    manifest_filename = f"{FRESH_REPRO_PREFIX}-manifest.json"
    version = next((candidate for candidate in ("v2", "v3", "v4", "v5", "v6", "v7") if phase.endswith(f"-{candidate}")), "v2")
    baseline_a_path = _fresh_repro_history_path(artifact_root, f"baseline-a-{version}")
    gate_path = artifact_root / f"{FRESH_REPRO_PREFIX}-{version}-gate.json"

    if phase in {"baseline-b-v2", "baseline-b-v3", "baseline-b-v4"}:
        if not baseline_a_path.is_file():
            raise ValueError("fresh reproducibility baseline B requires successful baseline A")
        expected = json.loads(baseline_a_path.read_text(encoding="utf-8"))
        prerequisite_differences = _compare_recursive(expected.get("prerequisites"), _fresh_repro_preflight(artifact_root, config), "prerequisites")
        if prerequisite_differences:
            raise ValueError("baseline B prerequisites differ from baseline A: " + "; ".join(prerequisite_differences))
    elif phase == "focal-v2":
        if not gate_path.is_file() or not json.loads(gate_path.read_text(encoding="utf-8")).get("successful"):
            raise ValueError("fresh focal run requires a successful fresh reproducibility baseline gate")
        expected = json.loads(baseline_a_path.read_text(encoding="utf-8"))
        reset = _fresh_repro_preflight(artifact_root, config)
        reset_keys = ("manifest_sha256", "ordered_ids_sha256", "rng_state_sha256", "initial_state_tensor_hashes", "loader", "decoder")
        reset_differences = _compare_recursive(
            {key: expected["prerequisites"][key] for key in reset_keys},
            {key: reset[key] for key in reset_keys},
            "reset",
        )
        if reset_differences:
            raise ValueError("fresh focal reset differs from baseline A: " + "; ".join(reset_differences))
    elif phase == "focal-v4":
        if not gate_path.is_file() or not json.loads(gate_path.read_text(encoding="utf-8")).get("successful"):
            raise ValueError("fresh focal run requires a successful fresh reproducibility baseline gate")
        expected = json.loads(baseline_a_path.read_text(encoding="utf-8"))["prerequisites"]
        focal_preflight = _fresh_repro_preflight(artifact_root, config)
        focal_report = _focal_v4_provenance_report(expected, focal_preflight)
        focal_report_path = artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-provenance-diff.json"
        _write_json(focal_report_path, focal_report)
        if focal_report["unexpected_differences"]:
            raise ValueError("focal provenance differs from baseline: " + "; ".join(focal_report["unexpected_differences"]))
    elif phase == "temporal-onset-v5":
        temporal_gate_path = artifact_root / f"{FRESH_REPRO_PREFIX}-v5-baseline-gate.json"
        if not temporal_gate_path.is_file() or not json.loads(temporal_gate_path.read_text(encoding="utf-8")).get("successful"):
            raise ValueError("temporal onset v5 requires a successful baseline v5 safety gate")
        expected = json.loads(_fresh_repro_history_path(artifact_root, "baseline-v5").read_text(encoding="utf-8"))["prerequisites"]
        report = _temporal_onset_v5_provenance_report(expected, _fresh_repro_preflight(artifact_root, config))
        _write_json(artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-provenance-diff.json", report)
        if report["unexpected_differences"]:
            raise ValueError("temporal onset provenance differs from baseline: " + "; ".join(report["unexpected_differences"]))
    elif phase == "tolerance-aware-v6":
        v6_gate_path = artifact_root / f"{FRESH_REPRO_PREFIX}-v6-baseline-gate.json"
        if not v6_gate_path.is_file() or not json.loads(v6_gate_path.read_text(encoding="utf-8")).get("successful"):
            raise ValueError("tolerance-aware v6 requires a successful baseline v6 safety gate")
        expected = json.loads(_fresh_repro_history_path(artifact_root, "baseline-v6").read_text(encoding="utf-8"))["prerequisites"]
        report = _tolerance_v6_provenance_report(expected, _v6_preflight(artifact_root, config))
        _write_json(artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-provenance-diff.json", report)
        if report["unexpected_differences"]:
            raise ValueError("tolerance-aware provenance differs from baseline: " + "; ".join(report["unexpected_differences"]))
    elif phase in {"event-window-v7", "frozen-onset-v7", "localized-frozen-onset-v7", "temporal-frozen-onset-v7", "frozen-temporal-onset-v7"}:
        v7_gate_path = artifact_root / f"{FRESH_REPRO_PREFIX}-v7-baseline-gate.json"
        if not v7_gate_path.is_file() or not json.loads(v7_gate_path.read_text(encoding="utf-8")).get("successful"):
            raise ValueError("event-window v7 requires a successful baseline v7 safety gate")
        accounting_path = artifact_root.parent / "diagnostics" / "onset-event-window-loss-accounting-v1" / "report.json"
        if not accounting_path.is_file() or not json.loads(accounting_path.read_text(encoding="utf-8")).get("successful"):
            raise ValueError("event-window v7 requires a successful TRAIN-fit loss-accounting diagnostic")
        expected = json.loads(_fresh_repro_history_path(artifact_root, "baseline-v7").read_text(encoding="utf-8"))["prerequisites"]
        if phase == "frozen-temporal-onset-v7":
            report = _frozen_temporal_onset_v7_provenance_report(
                baseline_checkpoint=Path(config.initialization_checkpoint or ""),
                candidate_provenance=_frozen_temporal_onset_v7_preflight(artifact_root, config),
            )
        else:
            report = (_frozen_onset_v7_provenance_report if phase in {"frozen-onset-v7", "localized-frozen-onset-v7", "temporal-frozen-onset-v7"} else _event_window_v7_provenance_report)(expected, _fresh_repro_preflight(artifact_root, config))
        _write_json(artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-provenance-diff.json", report)
        if report["unexpected_differences"]:
            raise ValueError("event-window provenance differs from baseline: " + "; ".join(report["unexpected_differences"]))

    provenance = _v6_preflight(artifact_root, config) if phase.endswith("-v6") else _fresh_repro_preflight(artifact_root, config)
    provenance_path = artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-provenance.json"
    _write_json(provenance_path, {"schema_version": "humtrans-fresh-repro-provenance/2", "phase": phase, "pre_optimization": True, "prerequisites": provenance})
    checkpoint = train(
        data_root=data_root,
        artifact_root=artifact_root,
        config=config,
        evaluate_valid=False,
        manifest_filename=manifest_filename,
        capture_fresh_prerequisites=True,
    )
    history_path = _fresh_repro_history_path(artifact_root, phase)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    result: dict[str, Any] = {"phase": phase, "checkpoint": str(checkpoint), "history": str(history_path), "provenance": str(provenance_path), "split_policy": "TRAIN-fit and TRAIN-dev only; VALID and TEST were not opened"}
    if phase in {"baseline-b-v2", "baseline-b-v3", "baseline-b-v4"}:
        differences = compare_fresh_repro_artifacts(json.loads(baseline_a_path.read_text(encoding="utf-8")), history)
        gate = {"schema_version": "humtrans-fresh-repro-gate/1", "baseline_a": str(baseline_a_path), "baseline_b": str(history_path), "tolerance": 1e-12, "successful": not differences, "differences": differences}
        _write_json(gate_path, gate)
        result["gate"] = gate
        if differences:
            raise ValueError("fresh reproducibility gate failed: " + "; ".join(differences))
    elif phase == "baseline-v5":
        v4_path = _fresh_repro_history_path(artifact_root, "baseline-a-v4")
        if not v4_path.is_file():
            raise ValueError("baseline v5 requires the established v4 baseline history")
        differences = _baseline_v5_differences(json.loads(v4_path.read_text(encoding="utf-8")), history)
        gate = {"schema_version": "humtrans-v5-baseline-gate/1", "baseline_v4": str(v4_path), "baseline_v5": str(history_path), "tolerance": 1e-12, "successful": not differences, "differences": differences}
        _write_json(artifact_root / f"{FRESH_REPRO_PREFIX}-v5-baseline-gate.json", gate)
        result["gate"] = gate
        if differences:
            raise ValueError("baseline v5 differs from v4: " + "; ".join(differences))
    elif phase == "baseline-v6":
        v5_path = _fresh_repro_history_path(artifact_root, "baseline-v5")
        if not v5_path.is_file():
            raise ValueError("baseline v6 requires the frozen v5 baseline history")
        differences = _baseline_v5_differences(json.loads(v5_path.read_text(encoding="utf-8")), history)
        gate = {"schema_version": "humtrans-v6-baseline-gate/1", "baseline_v5": str(v5_path), "baseline_v6": str(history_path), "tolerance": 1e-12, "successful": not differences, "differences": differences}
        _write_json(artifact_root / f"{FRESH_REPRO_PREFIX}-v6-baseline-gate.json", gate)
        result["gate"] = gate
        if differences:
            raise ValueError("baseline v6 differs from v5: " + "; ".join(differences))
    elif phase == "baseline-v7":
        v5_path = _fresh_repro_history_path(artifact_root, "baseline-v5")
        if not v5_path.is_file():
            raise ValueError("baseline v7 requires the frozen v5 baseline history")
        differences = _baseline_v5_differences(json.loads(v5_path.read_text(encoding="utf-8")), history)
        gate = {"schema_version": "humtrans-v7-baseline-gate/1", "baseline_v5": str(v5_path), "baseline_v7": str(history_path), "tolerance": 1e-12, "successful": not differences, "differences": differences}
        _write_json(artifact_root / f"{FRESH_REPRO_PREFIX}-v7-baseline-gate.json", gate)
        result["gate"] = gate
        if differences:
            raise ValueError("baseline v7 differs from v5: " + "; ".join(differences))
    if phase in {"baseline-v6", "tolerance-aware-v6"}:
        event_checkpoint = Path(history["selected_checkpoints"]["onset_pr_auc"]["path"])
        event_report = _fixed_decoder_event_evaluation(checkpoint=event_checkpoint, data_root=data_root, artifact_root=artifact_root)
        event_path = artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-event-evaluation.json"
        _write_json(event_path, event_report)
        result["event_evaluation"] = str(event_path)
    if phase in {"baseline-v7", "event-window-v7", "frozen-onset-v7", "localized-frozen-onset-v7", "temporal-frozen-onset-v7", "frozen-temporal-onset-v7"}:
        event_checkpoint = Path(history["selected_checkpoints"]["joint"]["path"])
        event_report = _fixed_decoder_event_evaluation(checkpoint=event_checkpoint, data_root=data_root, artifact_root=artifact_root, canonical_events=True)
        event_path = artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-event-evaluation.json"
        _write_json(event_path, event_report)
        result["event_evaluation"] = str(event_path)
    if phase in {"frozen-onset-v7", "localized-frozen-onset-v7", "temporal-frozen-onset-v7", "frozen-temporal-onset-v7"}:
        baseline_checkpoint = Path(fresh_repro_config(phase).initialization_checkpoint or "")
        equivalence = _pitch_prediction_equivalence(baseline_checkpoint=baseline_checkpoint, candidate_checkpoint=Path(history["selected_checkpoints"]["joint"]["path"]), data_root=data_root)
        equivalence_path = artifact_root / f"{FRESH_REPRO_PREFIX}-{phase}-pitch-equivalence.json"
        _write_json(equivalence_path, equivalence)
        result["pitch_equivalence"] = str(equivalence_path)
        if not equivalence["identical_pitch_logits"] or not equivalence["identical_pitch_argmax"]:
            raise ValueError("frozen onset fine-tune changed pitch predictions")
    return result


def compare_fresh_onset_repro(*, artifact_root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Compare existing fresh baseline histories without training or loading data."""
    baseline_a = _fresh_repro_history_path(artifact_root, "baseline-a")
    baseline_b = _fresh_repro_history_path(artifact_root, "baseline-b")
    if not baseline_a.is_file() or not baseline_b.is_file():
        raise ValueError("fresh reproducibility comparison requires baseline A and baseline B histories")
    differences = compare_fresh_repro_artifacts(
        json.loads(baseline_a.read_text(encoding="utf-8")),
        json.loads(baseline_b.read_text(encoding="utf-8")),
    )
    result = {"schema_version": "humtrans-fresh-repro-comparison/1", "baseline_a": str(baseline_a), "baseline_b": str(baseline_b), "tolerance": 1e-12, "successful": not differences, "differences": differences}
    _write_json(artifact_root / f"{FRESH_REPRO_PREFIX}-comparison.json", result)
    return result


def _fixed_decoder_config() -> dict[str, int | float | str]:
    return {
        "version": "onset-protected-stability/3",
        "onset_selection": "strongest_per_above_threshold_region",
        "threshold": DECODER_ONSET_THRESHOLD,
        "refractory_frames": DECODER_REFRACTORY_FRAMES,
        "local_peak_radius_frames": DECODER_LOCAL_PEAK_RADIUS_FRAMES,
        "pitch_stability_frames": DECODER_PITCH_STABILITY_FRAMES,
        "pitch_stability_onset_protection": "detected_peak_in_pitch_run",
    }


def _load_final_evaluation_model(*, checkpoint: Path, phase: str | None) -> tuple[dict[str, Any], nn.Module]:
    """Load a final-evaluation checkpoint into its phase-specific architecture."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("model_version") != MODEL_VERSION or payload.get("dataset_revision") != HUMTRANS_REVISION:
        raise ValueError("checkpoint identity does not match melody-transcriber/1")
    onset_head = "temporal_conv64" if phase == "frozen-temporal-onset-v7" else "linear"
    model = MelodyTranscriber(int(payload["training_config"]["hidden_size"]), onset_head=onset_head)
    model.load_state_dict(payload["state_dict"], strict=True)
    return payload, model


def final_evaluate(
    *,
    data_root: Path | None,
    artifact_root: Path = DEFAULT_ROOT,
    checkpoint: Path,
    phase: str | None = None,
    checkpoint_load_only: bool = False,
) -> dict[str, Any]:
    """Explicitly evaluate a selected checkpoint on the manifest's held-out VALID set."""
    payload, model = _load_final_evaluation_model(checkpoint=checkpoint, phase=phase)
    if checkpoint_load_only:
        return {
            "schema_version": "humtrans-checkpoint-load/1",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _file_sha256(checkpoint),
            "phase": phase,
            "decoder": _fixed_decoder_config(),
        }
    if data_root is None:
        raise ValueError("--data-root is required unless --checkpoint-load-only is set")
    dataset = HumTransDataset(data_root)
    valid_by_key = {item.key: item for item in dataset.iter_items("VALID")}
    try:
        eval_items = [valid_by_key[key] for key in payload["manifest"]["valid_eval_keys"]]
    except KeyError as error:
        raise ValueError(f"checkpoint VALID manifest key is unavailable: {error.args[0]}") from error
    metrics = _evaluate(model, dataset, eval_items, artifact_root, aligned_train_labels=False)
    result = {"schema_version": "humtrans-final-evaluation/1", "checkpoint": str(checkpoint), "split": "VALID", "decoder": _fixed_decoder_config(), "metrics": metrics}
    _write_json(artifact_root / f"{checkpoint.stem}-final-evaluation.json", result)
    return result


def transcribe(item: HumTransItem, checkpoint: Path) -> tuple[tuple[NoteEvent, ...], float, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("model_version") != MODEL_VERSION or payload.get("dataset_revision") != HUMTRANS_REVISION:
        raise ValueError("checkpoint identity does not match melody-transcriber/1")
    config = payload["training_config"]
    model = MelodyTranscriber(int(config["hidden_size"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    features = _normalize_recording(_features(item.audio_path))
    with torch.inference_mode():
        pitch, onset = model(torch.from_numpy(features).unsqueeze(0))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return _decode(pitch[0], onset[0]), len(features) * DEFAULT_FRAME_STEP_SECONDS, {"sample_rate": SAMPLE_RATE, "hop_length": HOP_LENGTH, "normalization": "per-record scalar mean/std", "decoder": _fixed_decoder_config(), "checkpoint_sha256": digest, "training_config": config}


def _local_infer_model(checkpoint: Path) -> tuple[dict[str, Any], MelodyTranscriber]:
    """Load only the fixed POC1.21 temporal architecture, never a dataset."""
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint does not exist: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("model_version") != MODEL_VERSION or payload.get("dataset_revision") != HUMTRANS_REVISION:
        raise ValueError("checkpoint identity does not match melody-transcriber/1")
    try:
        hidden_size = int(payload["training_config"]["hidden_size"])
        state_dict = payload["state_dict"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("checkpoint is missing local inference model configuration") from error
    model = MelodyTranscriber(hidden_size, onset_head="temporal_conv64")
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError("local inference requires a temporal_conv64 checkpoint") from error
    model.eval()
    return payload, model


def transcribe_local_audio(audio: Path, checkpoint: Path) -> tuple[tuple[NoteEvent, ...], float, dict[str, Any]]:
    """Run the frozen temporal model against local audio without dataset access."""
    if not audio.is_file():
        raise ValueError(f"audio does not exist: {audio}")
    payload, model = _local_infer_model(checkpoint)
    features = _normalize_recording(_features(audio))
    if not len(features):
        raise ValueError("audio produced no feature frames")
    with torch.inference_mode():
        pitch_logits, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
    return (
        _decode(pitch_logits[0], onset_logits[0]),
        len(features) * DEFAULT_FRAME_STEP_SECONDS,
        {
            "model_version": payload["model_version"],
            "checkpoint_sha256": _file_sha256(checkpoint),
            "architecture": "temporal_conv64",
            "feature_shape": list(features.shape),
            "feature_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
            "decoder": _fixed_decoder_config(),
        },
    )


def _write_local_midi(notes: Sequence[NoteEvent], path: Path) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    instrument = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Electric Piano 1"))
    for note in notes:
        instrument.notes.append(pretty_midi.Note(
            velocity=100,
            pitch=int(round(note.pitch)),
            start=float(note.start),
            end=max(float(note.end), float(note.start) + DEFAULT_FRAME_STEP_SECONDS),
        ))
    midi.instruments.append(instrument)
    midi.write(str(path))


def _write_local_render(notes: Sequence[NoteEvent], duration_seconds: float, path: Path) -> None:
    """Render a small deterministic sine-wave preview without external synthesis."""
    import wave

    sample_count = max(1, int(math.ceil(duration_seconds * SAMPLE_RATE)))
    waveform = np.zeros(sample_count, dtype=np.float32)
    for note in notes:
        start = max(0, int(round(note.start * SAMPLE_RATE)))
        end = min(sample_count, max(start + 1, int(round(note.end * SAMPLE_RATE))))
        time_axis = np.arange(end - start, dtype=np.float32) / SAMPLE_RATE
        frequency = 440.0 * 2 ** ((float(note.pitch) - 69.0) / 12.0)
        waveform[start:end] += 0.15 * np.sin(2 * np.pi * frequency * time_axis)
    pcm = (np.clip(waveform, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(pcm.tobytes())


def local_infer(
    *, audio: Path, checkpoint: Path, output: Path, original_audio: Path | None = None
) -> dict[str, Any]:
    """Run frozen POC1.21 inference on local audio and write inspectable artifacts."""
    if not audio.is_file():
        raise ValueError(f"audio does not exist: {audio}")
    notes, duration_seconds, inference = transcribe_local_audio(audio, checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    source = original_audio or audio
    suffix = source.suffix or ".audio"
    artifacts = {
        "original_audio": output / f"original{suffix}",
        "normalized_audio": output / "normalized.wav",
        "timeline": output / "timeline.json",
        "midi": output / "melody.mid",
        "rendered_melody": output / "melody.wav",
        "metadata": output / "metadata.json",
    }
    # Preserve both source and normalized-audio slots locally. The model's actual
    # normalization is feature-domain scalar mean/std, recorded in metadata.
    shutil.copy2(source, artifacts["original_audio"])
    shutil.copy2(audio, artifacts["normalized_audio"])
    serialized_notes = [{"pitch": float(note.pitch), "start": float(note.start), "end": float(note.end)} for note in notes]
    timeline = {
        "schema_version": "melody-transcriber-timeline/1",
        "duration_seconds": duration_seconds,
        "frame_step_seconds": DEFAULT_FRAME_STEP_SECONDS,
        "notes": serialized_notes,
    }
    _write_json(artifacts["timeline"], timeline)
    _write_local_midi(notes, artifacts["midi"])
    _write_local_render(notes, duration_seconds, artifacts["rendered_melody"])
    result = {
        "schema_version": "melody-transcriber-local-infer/1",
        "audio": str(audio),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": inference["checkpoint_sha256"],
        "architecture": inference["architecture"],
        "feature_shape": inference.get("feature_shape"),
        "feature_sha256": inference.get("feature_sha256"),
        "duration_seconds": duration_seconds,
        "note_count": len(notes),
        "notes": serialized_notes,
        "artifacts": {name: str(path) for name, path in artifacts.items()},
    }
    metadata = {
        **result,
        "model_version": inference["model_version"],
        "preprocessing": {
            "audio_loader": "librosa.load(sr=16000, mono=True)",
            "features": "80-bin log-mel, n_fft=1024, hop_length=160, center=False",
            "normalization": "per-record scalar mean/std in feature domain",
        },
        "decoder": inference.get("decoder", _fixed_decoder_config()),
        "dataset_access": "none",
    }
    _write_json(artifacts["metadata"], metadata)
    return result


def _distribution(values: Iterable[int]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = "REST" if value == SILENCE else str(value + LOW_MIDI - 1)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _onset_balance(onsets: Iterable[np.ndarray]) -> dict[str, Any]:
    """Summarize labeled onset prevalence without introducing padded frames."""
    records = [np.asarray(onset, dtype=np.float32).reshape(-1) for onset in onsets]
    positives = [int((record >= 0.5).sum()) for record in records]
    lengths = [len(record) for record in records]
    total_frames = sum(lengths)
    positive_frames = sum(positives)
    prevalence = positive_frames / total_frames if total_frames else 0.0
    per_record = np.asarray(
        [positive / length if length else 0.0 for positive, length in zip(positives, lengths)],
        dtype=np.float64,
    )
    return {
        "global": {
            "positive_frames": positive_frames,
            "total_frames": total_frames,
            "prevalence": prevalence,
        },
        "per_record_prevalence_quantiles": {
            name: float(np.quantile(per_record, quantile)) if len(per_record) else 0.0
            for name, quantile in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
        },
    }


def _onset_pos_weight(global_balance: dict[str, Any]) -> float:
    """Return BCE's negative-to-positive ratio, safely for degenerate data."""
    positives = int(global_balance["positive_frames"])
    total = int(global_balance["total_frames"])
    return (total - positives) / positives if positives else 1.0


def _prevalence_bce(prevalence: float) -> float:
    if prevalence in {0.0, 1.0}:
        return 0.0
    return float(-(prevalence * np.log(prevalence) + (1 - prevalence) * np.log(1 - prevalence)))


def _probability_quantiles(values: torch.Tensor) -> dict[str, float | None]:
    if not len(values):
        return {"p10": None, "p50": None, "p90": None}
    return {name: float(torch.quantile(values, quantile)) for name, quantile in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))}


def _roc_auc(labels: torch.Tensor, probabilities: torch.Tensor) -> float | None:
    """Tie-aware ROC-AUC implemented locally to keep this diagnostic sklearn-free."""
    expected = labels.to(torch.bool).cpu().numpy()
    scores = probabilities.cpu().numpy()
    positives = int(expected.sum())
    negatives = len(expected) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    cursor = 0
    while cursor < len(scores):
        end = cursor + 1
        while end < len(scores) and scores[order[end]] == scores[order[cursor]]:
            end += 1
        ranks[order[cursor:end]] = (cursor + 1 + end) / 2.0
        cursor = end
    return float((ranks[expected].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _pr_auc(labels: torch.Tensor, probabilities: torch.Tensor) -> float | None:
    """Threshold-grouped average precision, equivalent to PR-AUC for step curves."""
    expected = labels.to(torch.bool).cpu().numpy()
    scores = probabilities.cpu().numpy()
    positives = int(expected.sum())
    if not positives:
        return None
    order = np.argsort(-scores, kind="mergesort")
    true_positive = false_positive = 0
    area = 0.0
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and scores[order[end]] == scores[order[cursor]]:
            end += 1
        group = expected[order[cursor:end]]
        true_positive += int(group.sum())
        false_positive += len(group) - int(group.sum())
        area += true_positive / max(true_positive + false_positive, 1) * (int(group.sum()) / positives)
        cursor = end
    return float(area)


def _diagnostic_metrics(model: MelodyTranscriber, dataset: HumTransDataset, items: Sequence[HumTransItem], artifact_root: Path, *, include_auc: bool) -> dict[str, Any]:
    predictions: list[int] = []
    targets: list[int] = []
    probabilities: list[torch.Tensor] = []
    expected_onsets: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for item in items:
            features = _normalize_recording(_features(item.audio_path))
            target, onset = _target(dataset, item, len(features), artifact_root)
            pitch_logits, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
            predictions.extend(pitch_logits[0].argmax(dim=-1).tolist())
            targets.extend(target.tolist())
            probabilities.append(torch.sigmoid(onset_logits[0]))
            expected_onsets.append(torch.from_numpy(onset) >= 0.5)
    predicted_tensor = torch.tensor(predictions)
    target_tensor = torch.tensor(targets)
    probability_tensor = torch.cat(probabilities)
    expected_tensor = torch.cat(expected_onsets)
    onset = _onset_summary(probability_tensor >= DECODER_ONSET_THRESHOLD, expected_tensor)
    result: dict[str, Any] = {
        "example_count": len(items),
        "pitch_frame_accuracy": float((predicted_tensor == target_tensor).float().mean()),
        "onset": onset,
        "pitch_target_distribution": _distribution(targets),
        "pitch_predicted_distribution": _distribution(predictions),
        "onset_probability_quantiles": {
            "positive_labels": _probability_quantiles(probability_tensor[expected_tensor]),
            "negative_labels": _probability_quantiles(probability_tensor[~expected_tensor]),
        },
    }
    if include_auc:
        result["onset"].update({"roc_auc": _roc_auc(expected_tensor, probability_tensor), "pr_auc": _pr_auc(expected_tensor, probability_tensor)})
    return result


def _selected_example_verification(dataset: HumTransDataset, item: HumTransItem, artifact_root: Path) -> dict[str, Any]:
    features = _normalize_recording(_features(item.audio_path))
    target, onset = _target(dataset, item, len(features), artifact_root)
    notes = _aligned_notes(dataset, item, artifact_root)
    positive_indices = np.flatnonzero(onset >= 0.5).astype(int).tolist()
    return {
        "key": item.key,
        "aligned_reference_notes": [{"pitch": note.pitch, "start": note.start, "end": note.end} for note in notes],
        "aligned_reference_timestamps": [note.start for note in notes],
        "onset_labels": onset.astype(int).tolist(),
        "positive_onset_indices": positive_indices,
        "positive_onset_timestamps": [index * DEFAULT_FRAME_STEP_SECONDS for index in positive_indices],
        "feature_frames": len(features),
        "pitch_target_frames": len(target),
        "onset_target_frames": len(onset),
        "features_match_targets": len(features) == len(target) == len(onset),
        "batch_padding_used": False,
        "no_padding": len(features) == len(target) == len(onset),
    }


def onset_diagnostic(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, checkpoint: Path | None = None, epochs: int = 1) -> dict[str, Any]:
    """Audit onset imbalance and short BCE weighting controls using TRAIN only."""
    if epochs < 1:
        raise ValueError("epochs must be at least one")
    manifest_path = artifact_root / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fit_keys = manifest.get("fit_keys", [])
    dev_keys = manifest.get("train_dev_keys", [])
    if len(fit_keys) != FIT_COUNT or len(dev_keys) != TRAIN_DEV_COUNT or set(fit_keys) & set(dev_keys):
        raise ValueError("persisted manifest must contain disjoint TRAIN fit 512 and TRAIN-dev 128 keys")
    dataset = HumTransDataset(data_root)
    train_by_key = {item.key: item for item in dataset.iter_items("TRAIN")}
    try:
        fit_items = [train_by_key[key] for key in fit_keys]
        dev_items = [train_by_key[key] for key in dev_keys]
    except KeyError as error:
        raise ValueError(f"persisted manifest key is unavailable in TRAIN: {error.args[0]}") from error
    all_items = fit_items + dev_items
    if any(not _alignment_path(artifact_root, item.key).exists() for item in all_items):
        raise ValueError("prepare TRAIN alignment for every manifest fit and TRAIN-dev item")
    fit_balance = _onset_balance(_target(dataset, item, len(_normalize_recording(_features(item.audio_path))), artifact_root)[1] for item in fit_items)
    dev_balance = _onset_balance(_target(dataset, item, len(_normalize_recording(_features(item.audio_path))), artifact_root)[1] for item in dev_items)
    selected_train_balance = _onset_balance(_target(dataset, item, len(_normalize_recording(_features(item.audio_path))), artifact_root)[1] for item in all_items)
    raw_weight = _onset_pos_weight(fit_balance["global"])
    checkpoint = checkpoint or artifact_root / "checkpoints" / "melody-transcriber-1.pt"
    frozen = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if frozen.get("model_version") != MODEL_VERSION or frozen.get("dataset_revision") != HUMTRANS_REVISION:
        raise ValueError("frozen checkpoint identity does not match melody-transcriber/1")
    hidden_size = int(frozen["training_config"]["hidden_size"])
    frozen_model = MelodyTranscriber(hidden_size)
    frozen_model.load_state_dict(frozen["state_dict"])

    controls: dict[str, Any] = {}
    for name, weight in (("unweighted_bce", 1.0), ("raw_prevalence_pos_weight", raw_weight), ("capped_pos_weight", min(raw_weight, 10.0))):
        _seed(int(manifest["seed"]))
        model = MelodyTranscriber(hidden_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(frozen["training_config"].get("learning_rate", 0.001)))
        pos_weight = None if name == "unweighted_bce" else torch.tensor(weight, dtype=torch.float32)
        model.train()
        for _epoch in range(epochs):
            for item in fit_items:
                features = _normalize_recording(_features(item.audio_path))
                target, onset = _target(dataset, item, len(features), artifact_root)
                pitch_logits, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
                loss = F.cross_entropy(pitch_logits[0], torch.from_numpy(target)) + 0.5 * F.binary_cross_entropy_with_logits(onset_logits[0], torch.from_numpy(onset), pos_weight=pos_weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        controls[name] = {"pos_weight": weight, "dev": _diagnostic_metrics(model, dataset, dev_items, artifact_root, include_auc=False)}
    result = {
        "schema_version": "humtrans-onset-diagnostic/1",
        "split_policy": "persisted experiment_manifest TRAIN fit 512 + TRAIN-dev 128 only; VALID and TEST were not opened",
        "manifest_path": str(manifest_path),
        "frozen_checkpoint": str(checkpoint),
        "balance": {"selected_train": selected_train_balance, "fit": fit_balance, "train_dev": dev_balance},
        "trivial_prevalence_bce": {"fit": _prevalence_bce(fit_balance["global"]["prevalence"]), "train_dev": _prevalence_bce(dev_balance["global"]["prevalence"])},
        "pos_weight": {"raw_prevalence": raw_weight, "conservative_cap": 10.0, "capped": min(raw_weight, 10.0)},
        "frozen_model": {"fit": _diagnostic_metrics(frozen_model, dataset, fit_items, artifact_root, include_auc=False), "train_dev": _diagnostic_metrics(frozen_model, dataset, dev_items, artifact_root, include_auc=True)},
        "selected_example_verification": _selected_example_verification(dataset, fit_items[0], artifact_root),
        "controlled_runs": {"epochs": epochs, "train_split": "TRAIN-fit", "evaluation_split": "TRAIN-dev", "variants": controls},
    }
    _write_json(artifact_root / "onset-diagnostic.json", result)
    return result


def _weighted_onset_checkpoint(artifact_root: Path, checkpoint: Path | None) -> Path:
    """Resolve an explicitly supplied or recorded weighted-onset checkpoint."""
    if checkpoint is not None:
        if not checkpoint.is_file():
            raise ValueError(f"weighted-onset checkpoint does not exist: {checkpoint}")
        return checkpoint
    run_name = "melody-transcriber-1-weighted-onset-train-dev"
    conventional = artifact_root / "checkpoints" / weighted_onset_checkpoint_specs(run_name)["joint"]["filename"]
    if conventional.is_file():
        return conventional
    history = artifact_root / f"{run_name}-training-history.json"
    if history.is_file():
        selected = json.loads(history.read_text(encoding="utf-8")).get("selected_checkpoint", {}).get("path")
        if selected and Path(selected).is_file():
            return Path(selected)
    raise ValueError("no frozen weighted-onset checkpoint found; pass --checkpoint")


def _sweep_decoder_metrics(
    *,
    key: str,
    expected: Sequence[NoteEvent],
    onset_target: np.ndarray,
    pitch_logits: torch.Tensor,
    onset_logits: torch.Tensor,
    threshold: float,
) -> dict[str, Any]:
    """Score one TRAIN-dev item at one fixed decoder threshold."""
    probabilities = torch.sigmoid(onset_logits)
    onset = _onset_summary(probabilities >= threshold, torch.from_numpy(onset_target) >= 0.5)
    decoded = _decode(
        pitch_logits,
        onset_logits,
        onset_threshold=threshold,
        onset_refractory_frames=DECODER_REFRACTORY_FRAMES,
        local_peak_radius_frames=DECODER_LOCAL_PEAK_RADIUS_FRAMES,
    )
    tolerance = DECODER_REFRACTORY_FRAMES * DEFAULT_FRAME_STEP_SECONDS
    matched = sum(
        any(note.pitch == target.pitch and abs(note.start - target.start) <= tolerance for note in decoded)
        for target in expected
    )
    repeated = [note for index, note in enumerate(expected) if index and expected[index - 1].pitch == note.pitch]
    repeat_recovered = sum(
        any(note.pitch == target.pitch and abs(note.start - target.start) <= tolerance for note in decoded)
        for target in repeated
    )
    # A same-pitch decoded boundary can only have been created by the onset head.
    false_triggers = sum(
        onset_target[round(right.start / DEFAULT_FRAME_STEP_SECONDS)] < 0.5
        for left, right in zip(decoded, decoded[1:])
        if left.pitch == right.pitch and abs(left.end - right.start) < 1e-9
    )
    return {
        "key": key,
        "onset": onset,
        "decoded_ordered_pitch_f1": float(melody_identity_metrics(expected, decoded).ordered_pitch.f1),
        "event_count": {"target": len(expected), "decoded": len(decoded)},
        "boundaries": {"matched": matched, "extra": max(0, len(decoded) - matched), "missed": len(expected) - matched},
        "false_onset_triggers_inside_sustain": int(false_triggers),
        "repeated_note_boundaries": {"target": len(repeated), "recovered": repeat_recovered, "missed": len(repeated) - repeat_recovered},
    }


def onset_threshold_sweep(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, checkpoint: Path | None = None) -> dict[str, Any]:
    """Sweep fixed onset thresholds on persisted TRAIN-dev only; never retrain."""
    manifest_path = artifact_root / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("onset-threshold-sweep requires the persisted experiment_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_keys = manifest.get("train_dev_keys", [])
    if len(dev_keys) != TRAIN_DEV_COUNT:
        raise ValueError(f"persisted manifest must contain exactly {TRAIN_DEV_COUNT} TRAIN-dev keys")
    resolved_checkpoint = _weighted_onset_checkpoint(artifact_root, checkpoint)
    frozen = torch.load(resolved_checkpoint, map_location="cpu", weights_only=True)
    if frozen.get("model_version") != MODEL_VERSION or frozen.get("dataset_revision") != HUMTRANS_REVISION:
        raise ValueError("frozen checkpoint identity does not match melody-transcriber/1")
    if float(frozen.get("training_config", {}).get("onset_pos_weight", 0.0)) != 10.0:
        raise ValueError("onset-threshold-sweep requires a weighted-onset checkpoint (onset_pos_weight=10)")

    dataset = HumTransDataset(data_root)
    train_by_key = {item.key: item for item in dataset.iter_items("TRAIN")}
    try:
        items = [train_by_key[key] for key in dev_keys]
    except KeyError as error:
        raise ValueError(f"persisted TRAIN-dev manifest key is unavailable in TRAIN: {error.args[0]}") from error
    if any(not _alignment_path(artifact_root, item.key).is_file() for item in items):
        raise ValueError("prepare TRAIN alignment for every persisted TRAIN-dev item")

    model = MelodyTranscriber(int(frozen["training_config"]["hidden_size"]))
    model.load_state_dict(frozen["state_dict"])
    model.eval()
    examples = []
    with torch.inference_mode():
        for item in items:
            # This is deliberately the exact per-record normalization used by training.
            features = _normalize_recording(_features(item.audio_path))
            _pitch_target, onset_target = _target(dataset, item, len(features), artifact_root)
            pitch_logits, onset_logits = model(torch.from_numpy(features).unsqueeze(0))
            examples.append((item.key, _aligned_notes(dataset, item, artifact_root), onset_target, pitch_logits[0], onset_logits[0]))

    results: dict[str, Any] = {}
    for threshold in ONSET_SWEEP_THRESHOLDS:
        per_example = [
            _sweep_decoder_metrics(key=key, expected=expected, onset_target=onset_target, pitch_logits=pitch, onset_logits=onset, threshold=threshold)
            for key, expected, onset_target, pitch, onset in examples
        ]
        onset_expected = torch.cat([torch.from_numpy(onset_target) >= 0.5 for _key, _expected, onset_target, _pitch, _onset in examples])
        onset_probabilities = torch.cat([torch.sigmoid(onset) for _key, _expected, _onset_target, _pitch, onset in examples])
        aggregate_onset = _onset_summary(onset_probabilities >= threshold, onset_expected)
        results[f"{threshold:.2f}"] = {
            "threshold": threshold,
            "onset": aggregate_onset,
            "decoded_ordered_pitch_f1_mean": sum(entry["decoded_ordered_pitch_f1"] for entry in per_example) / len(per_example),
            "event_count": {name: sum(entry["event_count"][name] for entry in per_example) for name in ("target", "decoded")},
            "boundaries": {name: sum(entry["boundaries"][name] for entry in per_example) for name in ("matched", "extra", "missed")},
            "false_onset_triggers_inside_sustain": sum(entry["false_onset_triggers_inside_sustain"] for entry in per_example),
            "repeated_note_boundaries": {name: sum(entry["repeated_note_boundaries"][name] for entry in per_example) for name in ("target", "recovered", "missed")},
            "per_example": per_example,
        }
    result = {
        "schema_version": "humtrans-onset-threshold-sweep/1",
        "split_policy": "persisted experiment_manifest TRAIN-dev only; VALID and TEST were not opened",
        "manifest_path": str(manifest_path),
        "checkpoint": str(resolved_checkpoint),
        "normalization": "per-record scalar mean/std",
        "decoder": {key: value for key, value in _fixed_decoder_config().items() if key != "threshold"},
        "thresholds": list(ONSET_SWEEP_THRESHOLDS),
        "results": results,
    }
    _write_json(artifact_root / "onset-threshold-sweep.json", result)
    return result


def overfit_diagnostic(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, limit: int = 8, epochs: int = 400, pitch_only: bool = False, normalize_per_recording: bool = False) -> dict[str, Any]:
    """Prove target/model/decoder behavior on a tiny fixed TRAIN subset only."""
    _seed(1701)
    dataset = HumTransDataset(data_root)
    items = list(dataset.iter_items("TRAIN"))[:limit]
    examples = []
    for item in items:
        features = _features(item.audio_path)
        if normalize_per_recording:
            features = (features - features.mean()) / max(float(features.std()), 1e-6)
        target, onset = _target(dataset, item, len(features), artifact_root)
        examples.append((item, torch.from_numpy(features), torch.from_numpy(target), torch.from_numpy(onset)))
    model = MelodyTranscriber()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    initial_hash = hashlib.sha256(b"".join(value.detach().numpy().tobytes() for value in model.state_dict().values())).hexdigest()
    history = []
    best_state = None
    best_checkpoint = {"epoch": 0, "selection_metric": -1.0}

    def stage_metrics() -> dict[str, float]:
        conv_outputs = []
        gru_outputs = []
        pitch_logits = []
        with torch.inference_mode():
            for _item, features, _target, _onset in examples:
                stages = model.forward_stages(features.unsqueeze(0))
                conv_outputs.append(stages["conv_output"][0])
                gru_outputs.append(stages["gru_output"][0])
                pitch_logits.append(stages["pitch_logits"][0])
        conv = torch.cat(conv_outputs)
        gru = torch.cat(gru_outputs)
        pitch = torch.cat(pitch_logits)
        return {"conv_min": float(conv.min()), "conv_max": float(conv.max()), "conv_mean": float(conv.mean()), "conv_std": float(conv.std()), "gru_temporal_std": float(torch.stack([value.std(dim=0).mean() for value in gru_outputs]).mean()), "pitch_logit_temporal_std": float(torch.stack([value.std(dim=0).mean() for value in pitch_logits]).mean())}

    def frame_accuracy() -> float:
        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for _item, features, target, _onset in examples:
                logits, _ = model(features.unsqueeze(0))
                correct += int((logits[0].argmax(dim=-1) == target).sum())
                total += len(target)
        model.train()
        return correct / total

    def onset_metrics() -> dict[str, float]:
        true_positive = false_positive = false_negative = 0
        with torch.inference_mode():
            for _item, features, _target, onset in examples:
                _pitch, logits = model(features.unsqueeze(0))
                predicted = torch.sigmoid(logits[0]) >= 0.5
                expected = onset >= 0.5
                true_positive += int((predicted & expected).sum())
                false_positive += int((predicted & ~expected).sum())
                false_negative += int((~predicted & expected).sum())
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12)}

    for epoch in range(1, epochs + 1):
        pitch_losses = []
        onset_losses = []
        gradient_norms = {"pitch_head": [], "gru": [], "conv": []}
        for _item, features, target, onset in examples:
            logits, onset_logits = model(features.unsqueeze(0))
            pitch_loss = F.cross_entropy(logits[0], target)
            onset_loss = F.binary_cross_entropy_with_logits(onset_logits[0], onset)
            optimizer.zero_grad()
            (pitch_loss if pitch_only else pitch_loss + 0.5 * onset_loss).backward()
            gradient_norms["pitch_head"].append(float(model.pitch.weight.grad.norm()))
            gradient_norms["gru"].append(float(model.sequence.weight_ih_l0.grad.norm()))
            gradient_norms["conv"].append(float(model.encoder[0].weight.grad.norm()))
            optimizer.step()
            pitch_losses.append(float(pitch_loss.detach()))
            onset_losses.append(float(onset_loss.detach()))
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            accuracy = frame_accuracy()
            onsets = onset_metrics()
            selection_metric = min(accuracy, onsets["f1"])
            history.append({"epoch": epoch, "pitch_loss": sum(pitch_losses) / len(pitch_losses), "onset_loss": sum(onset_losses) / len(onset_losses), "pitch_frame_accuracy": accuracy, "onset_metrics": onsets, "selection_metric": selection_metric, "gradient_norms": {name: sum(values) / len(values) for name, values in gradient_norms.items()}, "stage_metrics": stage_metrics()})
            if selection_metric > best_checkpoint["selection_metric"]:
                best_checkpoint = {"epoch": epoch, "selection_metric": selection_metric, "pitch_frame_accuracy": accuracy, "onset_f1": onsets["f1"]}
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no diagnostic checkpoint was selected")
    model.load_state_dict(best_state)
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    decoded_scores = []
    per_example = []
    decoder_totals = {"target_note_events": 0, "decoded_note_events": 0, "correct_boundaries": 0, "missed_boundaries": 0, "extra_boundaries": 0, "same_pitch_fragmentation": 0, "repeated_note_boundaries_correct": 0, "repeated_note_boundaries_missed": 0, "false_onset_triggers_inside_sustained_notes": 0}
    decoder_oracles = []
    with torch.inference_mode():
        for item, features, target, onset in examples:
            logits, onset_logits = model(features.unsqueeze(0))
            predicted = logits[0].argmax(dim=-1)
            predictions.extend(predicted.tolist())
            targets.extend(target.tolist())
            reference = dataset.load_reference(item)
            shift = json.loads(_alignment_path(artifact_root, item.key).read_text())["activity_alignment"]["reference_shift_seconds"]
            expected = shift_timeline(tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in reference.notes), float(shift))
            decoded = _decode(logits[0], onset_logits[0])
            decoded_score = melody_identity_metrics(expected, decoded).ordered_pitch.f1
            decoded_scores.append(decoded_score)
            target_transitions = int((target[1:] != target[:-1]).sum())
            predicted_transitions = int((predicted[1:] != predicted[:-1]).sum())
            fragmented = sum(left.pitch == right.pitch and abs(left.end - right.start) < 1e-9 for left, right in zip(decoded, decoded[1:]))
            onset_probabilities = torch.sigmoid(onset_logits[0])
            boundaries = []
            start = 0
            classes = predicted.tolist()
            for index in range(1, len(classes) + 1):
                changed = index == len(classes) or classes[index] != classes[start]
                repeated = index < len(classes) and classes[start] != SILENCE and classes[index] == classes[start] and float(onset_probabilities[index]) >= 0.5 and index - start >= 3
                if not changed and not repeated:
                    continue
                if index < len(classes):
                    cause = "onset_head_trigger" if repeated else "REST_transition" if classes[start] == SILENCE or classes[index] == SILENCE else "pitch_transition"
                    false_onset = repeated and onset[index] < 0.5
                    boundaries.append({"frame": index, "timestamp": index * DEFAULT_FRAME_STEP_SECONDS, "pitch_before": None if classes[start] == SILENCE else classes[start] + LOW_MIDI - 1, "pitch_after": None if classes[index] == SILENCE else classes[index] + LOW_MIDI - 1, "raw_frame_pitch": None if classes[index] == SILENCE else classes[index] + LOW_MIDI - 1, "onset_probability": float(onset_probabilities[index]), "target_onset": bool(onset[index] >= 0.5), "cause": cause, "false_onset_inside_sustain": bool(false_onset)})
                    decoder_totals["false_onset_triggers_inside_sustained_notes"] += int(false_onset)
                start = index
            matched = sum(any(abs(decoded_note.start - expected_note.start) <= 3 * DEFAULT_FRAME_STEP_SECONDS and decoded_note.pitch == expected_note.pitch for decoded_note in decoded) for expected_note in expected)
            repeated_targets = [index for index in range(1, len(expected)) if expected[index - 1].pitch == expected[index].pitch]
            repeated_correct = sum(any(abs(decoded_note.start - expected[index].start) <= 3 * DEFAULT_FRAME_STEP_SECONDS and decoded_note.pitch == expected[index].pitch for decoded_note in decoded) for index in repeated_targets)
            decoder_totals["target_note_events"] += len(expected)
            decoder_totals["decoded_note_events"] += len(decoded)
            decoder_totals["correct_boundaries"] += matched
            decoder_totals["missed_boundaries"] += len(expected) - matched
            decoder_totals["extra_boundaries"] += max(0, len(decoded) - matched)
            decoder_totals["same_pitch_fragmentation"] += fragmented
            decoder_totals["repeated_note_boundaries_correct"] += repeated_correct
            decoder_totals["repeated_note_boundaries_missed"] += len(repeated_targets) - repeated_correct
            perfect_pitch = torch.full_like(logits[0], -20.0)
            perfect_pitch[torch.arange(len(target)), target] = 20.0
            perfect_onset = torch.where(onset >= 0.5, torch.tensor(20.0), torch.tensor(-20.0))
            decoder_oracles.append({"key": item.key, "perfect_pitch_predicted_onset_f1": melody_identity_metrics(expected, _decode(perfect_pitch, onset_logits[0])).ordered_pitch.f1, "predicted_pitch_perfect_onset_f1": melody_identity_metrics(expected, _decode(logits[0], perfect_onset)).ordered_pitch.f1})
            per_example.append({"key": item.key, "pitch_frame_accuracy": float((predicted == target).float().mean()), "decoded_ordered_pitch_f1": decoded_score, "target_frame_transitions": target_transitions, "predicted_frame_transitions": predicted_transitions, "extra_frame_transitions": max(0, predicted_transitions - target_transitions), "fragmented_adjacent_same_pitch_notes": fragmented, "aligned_target_notes": [{"pitch": note.pitch, "start": note.start, "end": note.end} for note in expected], "decoded_notes": [{"pitch": note.pitch, "start": note.start, "end": note.end} for note in decoded], "decoder_boundaries": boundaries})
    final_hash = hashlib.sha256(b"".join(value.detach().numpy().tobytes() for value in model.state_dict().values())).hexdigest()
    checkpoint_path = artifact_root / f"overfit-{'pitch-only' if pitch_only else 'joint'}-{'normalized' if normalize_per_recording else 'raw'}-best.pt"
    torch.save({"model_version": MODEL_VERSION, "selection_metric": "min(pitch_frame_accuracy, onset_f1)", "selected_checkpoint": best_checkpoint, "state_dict": model.state_dict()}, checkpoint_path)
    result = {"schema_version": "humtrans-overfit-diagnostic/1", "model_version": MODEL_VERSION, "pitch_only": pitch_only, "normalization": "per-recording scalar mean/std" if normalize_per_recording else "none", "example_count": len(examples), "epochs": epochs, "feature_target_frame_counts": [{"key": item.key, "features": len(features), "targets": len(target)} for item, features, target, _onset in examples], "history": history, "selected_checkpoint": best_checkpoint, "selected_checkpoint_path": str(checkpoint_path), "pitch_frame_accuracy": sum(left == right for left, right in zip(predictions, targets)) / len(targets), "onset_metrics": {**onset_metrics(), "timing_tolerance_seconds": 3 * DEFAULT_FRAME_STEP_SECONDS}, "per_example": per_example, "target_distribution": _distribution(targets), "predicted_distribution": _distribution(predictions), "target_rest_rate": sum(value == SILENCE for value in targets) / len(targets), "predicted_rest_rate": sum(value == SILENCE for value in predictions) / len(predictions), "decoded_ordered_pitch_f1_mean": sum(decoded_scores) / len(decoded_scores), "decoder_totals": decoder_totals, "decoder_oracles": decoder_oracles, "final_stage_metrics": stage_metrics(), "initial_state_sha256": initial_hash, "final_state_sha256": hashlib.sha256(b"".join(value.detach().numpy().tobytes() for value in model.state_dict().values())).hexdigest(), "checkpoint_changed": initial_hash != final_hash}
    suffix = "pitch-only-normalized" if pitch_only and normalize_per_recording else "pitch-only" if pitch_only else "joint"
    _write_json(artifact_root / f"overfit-{suffix}.json", result)
    return result


def single_example_diagnostic(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, epochs: int = 500) -> dict[str, Any]:
    """Deep pitch-only isolation for the first deterministic TRAIN example."""
    _seed(1701)
    dataset = HumTransDataset(data_root)
    item = next(dataset.iter_items("TRAIN"))
    features = _features(item.audio_path)
    target, _onset = _target(dataset, item, len(features), artifact_root)
    tensor = torch.from_numpy(features)
    target_tensor = torch.from_numpy(target)
    model = MelodyTranscriber()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    initial_hash = hashlib.sha256(b"".join(value.detach().numpy().tobytes() for value in model.state_dict().values())).hexdigest()
    history = []
    gradients: dict[str, float] = {}
    for epoch in range(1, epochs + 1):
        logits, _onset_logits = model(tensor.unsqueeze(0))
        loss = F.cross_entropy(logits[0], target_tensor)
        optimizer.zero_grad()
        loss.backward()
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            gradients = {
                "pitch_head": float(model.pitch.weight.grad.norm()),
                "gru": float(model.sequence.weight_ih_l0.grad.norm()),
                "conv": float(model.encoder[0].weight.grad.norm()),
            }
            with torch.inference_mode():
                accuracy = float((logits[0].argmax(dim=-1) == target_tensor).float().mean())
                distribution = _distribution(logits[0].argmax(dim=-1).tolist())
            history.append({"epoch": epoch, "pitch_loss": float(loss.detach()), "pitch_frame_accuracy": accuracy, "predicted_distribution": distribution, "gradient_norms": gradients})
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits, onset_logits = model(tensor.unsqueeze(0))
        probabilities = torch.softmax(logits[0], dim=-1)
        predicted = logits[0].argmax(dim=-1)
    reference = dataset.load_reference(item)
    shift = float(json.loads(_alignment_path(artifact_root, item.key).read_text())["activity_alignment"]["reference_shift_seconds"])
    expected = shift_timeline(tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in reference.notes), shift)
    candidate_indices = []
    for value in sorted(set(target.tolist())):
        candidate_indices.append(int(np.flatnonzero(target == value)[0]))
    mel_frequencies = librosa.mel_frequencies(n_mels=N_MELS, fmin=0, fmax=SAMPLE_RATE / 2)
    inspections = []
    for index in candidate_indices[:8]:
        values, classes = probabilities[index].topk(5)
        inspections.append({"frame": index, "time_seconds": round(index * DEFAULT_FRAME_STEP_SECONDS, 3), "target": "REST" if target[index] == SILENCE else int(target[index] + LOW_MIDI - 1), "predicted": "REST" if int(predicted[index]) == SILENCE else int(predicted[index] + LOW_MIDI - 1), "dominant_mel_hz": round(float(mel_frequencies[int(features[index].argmax())]), 1), "feature_mean": round(float(features[index].mean()), 3), "feature_std": round(float(features[index].std()), 3), "top5": [{"class": "REST" if int(cls) == SILENCE else int(cls + LOW_MIDI - 1), "probability": round(float(prob), 6)} for prob, cls in zip(values, classes)]})
    transition_indices = np.flatnonzero(target[1:] != target[:-1]) + 1
    mapping_examples = []
    for index in candidate_indices[:4]:
        label = int(target[index])
        mapping_examples.append({"frame": index, "aligned_midi": None if label == SILENCE else label + LOW_MIDI - 1, "cross_entropy_target_index": label, "pitch_head_output_index": label, "decoded_midi": None if label == SILENCE else label + LOW_MIDI - 1})
    result = {"schema_version": "humtrans-single-example-diagnostic/1", "key": item.key, "epochs": epochs, "frame_count": len(features), "aligned_reference_notes": [{"pitch": note.pitch, "start": note.start, "end": note.end} for note in expected], "target_distribution": _distribution(target.tolist()), "target_rest_rate": float(np.mean(target == SILENCE)), "target_midi_min": int(min(value + LOW_MIDI - 1 for value in target if value != SILENCE)), "target_midi_max": int(max(value + LOW_MIDI - 1 for value in target if value != SILENCE)), "note_transition_count": int(len(transition_indices)), "tensor_shapes": {"features": [len(features), N_MELS], "conv_input": [1, N_MELS, len(features)], "conv_output": [1, len(features), 96], "gru_output": [1, len(features), 192], "pitch_head_output": [1, len(features), CLASS_COUNT]}, "per_frame_feature_variance_mean": float(features.var(axis=1).mean()), "feature_change_mean": float(np.abs(np.diff(features, axis=0)).mean()), "feature_change_at_target_transitions": float(np.abs(np.diff(features, axis=0)[transition_indices - 1]).mean()) if len(transition_indices) else 0.0, "class_mapping": {"rest_index": SILENCE, "midi_low": LOW_MIDI, "midi_high": HIGH_MIDI, "class_count": CLASS_COUNT, "mapping": "class = midi - 36 + 1; class 0 is REST"}, "history": history, "final_pitch_frame_accuracy": float((predicted == target_tensor).float().mean()), "final_predicted_distribution": _distribution(predicted.tolist()), "decoded_ordered_pitch_f1": melody_identity_metrics(expected, _decode(logits[0], onset_logits[0])).ordered_pitch.f1, "frame_inspections": inspections, "mapping_examples": mapping_examples, "initial_state_sha256": initial_hash, "final_state_sha256": hashlib.sha256(b"".join(value.detach().numpy().tobytes() for value in model.state_dict().values())).hexdigest()}
    result["checkpoint_changed"] = result["initial_state_sha256"] != result["final_state_sha256"]
    _write_json(artifact_root / "single-example-diagnostic.json", result)
    return result


def representation_diagnostic(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, steps: int = 10) -> dict[str, Any]:
    """Measure exactly where real-audio temporal variation disappears."""
    _seed(1701)
    dataset = HumTransDataset(data_root)
    item = next(dataset.iter_items("TRAIN"))
    features = torch.from_numpy(_features(item.audio_path))
    target, _ = _target(dataset, item, len(features), artifact_root)
    target_tensor = torch.from_numpy(target)
    model = MelodyTranscriber()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    def summary(stages: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
        return {name: {"min": float(value.min()), "max": float(value.max()), "mean": float(value.mean()), "std": float(value.std()), "temporal_std": float(value.squeeze(0).std(dim=0).mean())} for name, value in stages.items() if name != "onset_logits"}

    initial = model.forward_stages(features.unsqueeze(0))
    for _step in range(steps):
        logits, _ = model(features.unsqueeze(0))
        loss = F.cross_entropy(logits[0], target_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    trained = model.forward_stages(features.unsqueeze(0))
    indices = []
    for value in (60, 62, 64, 67, 71):
        label = value - LOW_MIDI + 1
        matching = np.flatnonzero(target == label)
        if len(matching):
            indices.append(int(matching[0]))
    differences = {}
    for name in ("conv_output", "gru_output", "pitch_logits"):
        values = trained[name][0]
        differences[name] = {f"{left}-{right}": float(torch.norm(values[left] - values[right]).detach()) for left, right in zip(indices, indices[1:])}
    result = {"schema_version": "humtrans-representation-diagnostic/1", "key": item.key, "steps": steps, "raw_feature_normalization": "none; librosa.power_to_db(ref=np.max)", "initial": summary(initial), "after_short_training": summary(trained), "target_frames": [{"frame": index, "time_seconds": index * DEFAULT_FRAME_STEP_SECONDS, "midi": int(target[index] + LOW_MIDI - 1)} for index in indices], "pairwise_representation_l2": differences, "gru_batch_first": model.sequence.batch_first, "uses_per_timestep_gru_output": list(trained["gru_output"].shape) == [1, len(features), 192], "pitch_logits_shape": list(trained["pitch_logits"].shape)}
    _write_json(artifact_root / "representation-diagnostic.json", result)
    return result


def controlled_isolation(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT, epochs: int = 100) -> dict[str, Any]:
    """Separate model-pipeline failure from raw feature scaling without promotion."""
    _seed(1701)
    dataset = HumTransDataset(data_root)
    item = next(dataset.iter_items("TRAIN"))
    raw = torch.from_numpy(_features(item.audio_path))
    target, _ = _target(dataset, item, len(raw), artifact_root)
    labels = torch.from_numpy(target)

    def fit_model(features: torch.Tensor) -> dict[str, Any]:
        model = MelodyTranscriber()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        checkpoints = []
        for epoch in range(1, epochs + 1):
            logits, _ = model(features.unsqueeze(0))
            loss = F.cross_entropy(logits[0], labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch in {1, 10, epochs}:
                checkpoints.append({"epoch": epoch, "loss": float(loss.detach()), "accuracy": float((logits[0].argmax(-1) == labels).float().mean())})
        return {"checkpoints": checkpoints, "final_distribution": _distribution(logits[0].argmax(-1).tolist())}

    # Each target class has an explicit, distinct input coordinate. This retains the real sequence length.
    oracle = torch.zeros_like(raw)
    oracle[torch.arange(len(raw)), labels] = 1.0
    normalized = (raw - raw.mean()) / raw.std().clamp_min(1e-6)
    linear = torch.nn.Linear(N_MELS, CLASS_COUNT)
    linear_optimizer = torch.optim.Adam(linear.parameters(), lr=0.01)
    linear_history = []
    for epoch in range(1, 1001):
        logits = linear(raw)
        loss = F.cross_entropy(logits, labels)
        linear_optimizer.zero_grad()
        loss.backward()
        linear_optimizer.step()
        if epoch in {1, 100, 1000}:
            linear_history.append({"epoch": epoch, "loss": float(loss.detach()), "accuracy": float((logits.argmax(-1) == labels).float().mean())})
    result = {"schema_version": "humtrans-controlled-isolation/1", "key": item.key, "epochs": epochs, "oracle_same_model": fit_model(oracle), "normalized_real_features_same_model": fit_model(normalized), "raw_log_mel_per_frame_linear": {"checkpoints": linear_history, "final_distribution": _distribution(logits.argmax(-1).tolist())}, "normalization": "per-recording scalar mean/std for diagnostic only"}
    _write_json(artifact_root / "controlled-isolation.json", result)
    return result


def decoder_candidates(*, data_root: Path, artifact_root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """TRAIN-only decoder policy evaluation over frozen normalized joint logits."""
    checkpoint = artifact_root / "overfit-joint-normalized-best.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = MelodyTranscriber()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    dataset = HumTransDataset(data_root)
    examples = []
    with torch.inference_mode():
        for item in list(dataset.iter_items("TRAIN"))[:8]:
            raw = _features(item.audio_path)
            features = torch.from_numpy((raw - raw.mean()) / max(float(raw.std()), 1e-6))
            target, onset = _target(dataset, item, len(features), artifact_root)
            pitch_logits, onset_logits = model(features.unsqueeze(0))
            reference = dataset.load_reference(item)
            shift = float(json.loads(_alignment_path(artifact_root, item.key).read_text())["activity_alignment"]["reference_shift_seconds"])
            expected = shift_timeline(tuple(NoteEvent(note.pitch, note.onset_seconds, note.offset_seconds) for note in reference.notes), shift)
            examples.append((item.key, target, onset, expected, pitch_logits[0], onset_logits[0]))

    def filtered_logits(logits: torch.Tensor, threshold: float, radius: int) -> torch.Tensor:
        probabilities = torch.sigmoid(logits)
        keep = probabilities >= threshold
        if radius:
            for index in range(len(probabilities)):
                low, high = max(0, index - radius), min(len(probabilities), index + radius + 1)
                keep[index] &= probabilities[index] >= probabilities[low:high].max()
        return torch.where(keep, torch.tensor(20.0), torch.tensor(-20.0))

    def merge_short_fragments(notes: tuple[NoteEvent, ...], onset_logits: torch.Tensor, frames: int, max_frames: int, confidence: float) -> tuple[NoteEvent, ...]:
        merged: list[NoteEvent] = []
        for note in notes:
            if merged and merged[-1].pitch == note.pitch and abs(merged[-1].end - note.start) < 1e-9:
                boundary = round(note.start / DEFAULT_FRAME_STEP_SECONDS)
                duration = round((note.end - note.start) / DEFAULT_FRAME_STEP_SECONDS)
                if duration <= max_frames and boundary < frames and float(torch.sigmoid(onset_logits[boundary])) < confidence:
                    merged[-1] = NoteEvent(note.pitch, merged[-1].start, note.end)
                    continue
            merged.append(note)
        return tuple(merged)

    policies = {
        "baseline": {"threshold": 0.5, "refractory": 3, "radius": 0, "merge_frames": 0, "merge_confidence": 0.0},
        "refractory_20ms": {"threshold": 0.5, "refractory": 2, "radius": 0, "merge_frames": 0, "merge_confidence": 0.0},
        "refractory_40ms": {"threshold": 0.5, "refractory": 4, "radius": 0, "merge_frames": 0, "merge_confidence": 0.0},
        "refractory_50ms": {"threshold": 0.5, "refractory": 5, "radius": 0, "merge_frames": 0, "merge_confidence": 0.0},
        "local_peak_30ms": {"threshold": 0.5, "refractory": 3, "radius": 3, "merge_frames": 0, "merge_confidence": 0.0},
        "short_fragment_merge": {"threshold": 0.5, "refractory": 3, "radius": 0, "merge_frames": 5, "merge_confidence": 0.8},
        "conservative_combined": {"threshold": 0.65, "refractory": 5, "radius": 3, "merge_frames": 5, "merge_confidence": 0.8},
    }
    results = {}
    tolerance = 3 * DEFAULT_FRAME_STEP_SECONDS
    for name, policy in policies.items():
        per_example, scores = [], []
        totals = {"target_note_events": 0, "decoded_note_events": 0, "extra_boundaries": 0, "missed_boundaries": 0, "same_pitch_fragmentation": 0, "false_onset_triggers_inside_sustain": 0, "repeated_note_boundaries_correct": 0, "repeated_note_boundaries_missed": 0}
        for key, target, onset, expected, pitch, onset_logits in examples:
            prepared = filtered_logits(onset_logits, policy["threshold"], policy["radius"])
            decoded = _decode(pitch, prepared, onset_refractory_frames=policy["refractory"])
            if policy["merge_frames"]:
                decoded = merge_short_fragments(decoded, onset_logits, len(target), policy["merge_frames"], policy["merge_confidence"])
            matched = sum(any(abs(note.start - expected_note.start) <= tolerance and note.pitch == expected_note.pitch for note in decoded) for expected_note in expected)
            fragments = sum(left.pitch == right.pitch and abs(left.end - right.start) < 1e-9 for left, right in zip(decoded, decoded[1:]))
            false_onsets = sum(left.pitch == right.pitch and onset[round(right.start / DEFAULT_FRAME_STEP_SECONDS)] < 0.5 for left, right in zip(decoded, decoded[1:]))
            repeated = [note for index, note in enumerate(expected) if index and expected[index - 1].pitch == note.pitch]
            recovered = sum(any(abs(note.start - repeated_note.start) <= tolerance and note.pitch == repeated_note.pitch for note in decoded) for repeated_note in repeated)
            score = melody_identity_metrics(expected, decoded).ordered_pitch.f1
            scores.append(score)
            metrics = {"key": key, "decoded_ordered_pitch_f1": float(score), "decoded_note_count": int(len(decoded)), "extra_boundaries": int(max(0, len(decoded) - matched)), "missed_boundaries": int(len(expected) - matched), "same_pitch_fragmentation": int(fragments), "false_onset_triggers_inside_sustain": int(false_onsets), "repeated_note_boundaries_correct": int(recovered), "repeated_note_boundaries_missed": int(len(repeated) - recovered)}
            per_example.append(metrics)
            totals["target_note_events"] += len(expected)
            totals["decoded_note_events"] += len(decoded)
            for key_name in metrics:
                if key_name in totals:
                    totals[key_name] += metrics[key_name]
        results[name] = {"policy": policy, "decoded_ordered_pitch_f1_mean": sum(scores) / len(scores), **totals, "per_example": per_example}
    result = {"schema_version": "humtrans-decoder-candidates/1", "checkpoint": str(checkpoint), "split": "TRAIN", "frame_step_seconds": DEFAULT_FRAME_STEP_SECONDS, "results": results}
    _write_json(artifact_root / "decoder-candidates.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HumTrans learned melody transcriber")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-train-alignment")
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    prepare.add_argument("--limit", type=int)
    training = commands.add_parser("train")
    training.add_argument("--data-root", type=Path, required=True)
    training.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    training.add_argument("--epochs", type=int, default=8)
    training.add_argument("--onset-pos-weight", type=float, default=1.0)
    training.add_argument("--run-name")
    weighted_training = commands.add_parser("train-weighted-onset")
    weighted_training.add_argument("--data-root", type=Path, required=True)
    weighted_training.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    weighted_training.add_argument("--epochs", type=int, default=8)
    weighted_training.add_argument("--run-name")
    weighted_training.add_argument("--onset-target-kind", choices=("hard_3_frame", "single_frame"), default="hard_3_frame")
    bakeoff = commands.add_parser("onset-objective-bakeoff")
    bakeoff.add_argument("--data-root", type=Path, required=True)
    bakeoff.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    bakeoff.add_argument("--epochs", type=int, default=8)
    final = commands.add_parser("final-evaluate")
    final.add_argument("--data-root", type=Path)
    final.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    final.add_argument("--checkpoint", type=Path, required=True)
    final.add_argument("--phase", choices=("frozen-temporal-onset-v7",))
    final.add_argument("--checkpoint-load-only", action="store_true")
    local = commands.add_parser("local-infer", help="run local-only POC1.21 temporal inference")
    local.add_argument("--audio", type=Path, required=True)
    local.add_argument("--checkpoint", type=Path, required=True)
    local.add_argument("--output", type=Path, required=True)
    overfit = commands.add_parser("overfit-diagnostic")
    overfit.add_argument("--data-root", type=Path, required=True)
    overfit.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    overfit.add_argument("--limit", type=int, default=8)
    overfit.add_argument("--epochs", type=int, default=400)
    overfit.add_argument("--pitch-only", action="store_true")
    overfit.add_argument("--normalize-per-recording", action="store_true")
    single = commands.add_parser("single-example-diagnostic")
    single.add_argument("--data-root", type=Path, required=True)
    single.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    single.add_argument("--epochs", type=int, default=500)
    representation = commands.add_parser("representation-diagnostic")
    representation.add_argument("--data-root", type=Path, required=True)
    representation.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    representation.add_argument("--steps", type=int, default=10)
    controls = commands.add_parser("controlled-isolation")
    controls.add_argument("--data-root", type=Path, required=True)
    controls.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    controls.add_argument("--epochs", type=int, default=100)
    candidates = commands.add_parser("decoder-candidates")
    candidates.add_argument("--data-root", type=Path, required=True)
    candidates.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    onset = commands.add_parser("onset-diagnostic")
    onset.add_argument("--data-root", type=Path, required=True)
    onset.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    onset.add_argument("--checkpoint", type=Path)
    onset.add_argument("--epochs", type=int, default=1)
    sweep = commands.add_parser("onset-threshold-sweep")
    sweep.add_argument("--data-root", type=Path, required=True)
    sweep.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    sweep.add_argument("--checkpoint", type=Path)
    fresh_repro = commands.add_parser("fresh-onset-repro")
    fresh_repro.add_argument("--data-root", type=Path, required=True)
    fresh_repro.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    fresh_repro.add_argument(
        "--phase",
        choices=(
            "baseline-a-v2", "baseline-b-v2", "focal-v2",
            "baseline-a-v3", "baseline-b-v3",
            "baseline-a-v4", "baseline-b-v4", "focal-v4",
            "baseline-v5", "temporal-onset-v5", "baseline-v6", "tolerance-aware-v6", "baseline-v7", "event-window-v7", "frozen-onset-v7", "localized-frozen-onset-v7", "temporal-frozen-onset-v7", "frozen-temporal-onset-v7",
        ),
        required=True,
    )
    fresh_repro.add_argument("--epochs", type=int, default=8)
    compare_fresh = commands.add_parser("compare-fresh-onset-repro")
    compare_fresh.add_argument("--artifact-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    if args.command == "prepare-train-alignment":
        result: Any = prepare_alignment(data_root=args.data_root, artifact_root=args.artifact_root, limit=args.limit)
    elif args.command == "train":
        result = {"checkpoint": str(train(data_root=args.data_root, artifact_root=args.artifact_root, config=TrainingConfig(epochs=args.epochs, onset_pos_weight=args.onset_pos_weight, run_name=args.run_name)))}
    elif args.command == "train-weighted-onset":
        result = {"checkpoint": str(train(data_root=args.data_root, artifact_root=args.artifact_root, config=TrainingConfig(epochs=args.epochs, onset_pos_weight=10.0, onset_target_kind=args.onset_target_kind, run_name=args.run_name or ("single-frame-targets-v2" if args.onset_target_kind == "single_frame" else None)), evaluate_valid=False))}
    elif args.command == "onset-objective-bakeoff":
        result = onset_objective_bakeoff(data_root=args.data_root, artifact_root=args.artifact_root, epochs=args.epochs)
    elif args.command == "final-evaluate":
        result = final_evaluate(
            data_root=args.data_root,
            artifact_root=args.artifact_root,
            checkpoint=args.checkpoint,
            phase=args.phase,
            checkpoint_load_only=args.checkpoint_load_only,
        )
    elif args.command == "local-infer":
        result = local_infer(audio=args.audio, checkpoint=args.checkpoint, output=args.output)
    elif args.command == "overfit-diagnostic":
        result = overfit_diagnostic(data_root=args.data_root, artifact_root=args.artifact_root, limit=args.limit, epochs=args.epochs, pitch_only=args.pitch_only, normalize_per_recording=args.normalize_per_recording)
    elif args.command == "single-example-diagnostic":
        result = single_example_diagnostic(data_root=args.data_root, artifact_root=args.artifact_root, epochs=args.epochs)
    elif args.command == "representation-diagnostic":
        result = representation_diagnostic(data_root=args.data_root, artifact_root=args.artifact_root, steps=args.steps)
    elif args.command == "controlled-isolation":
        result = controlled_isolation(data_root=args.data_root, artifact_root=args.artifact_root, epochs=args.epochs)
    elif args.command == "onset-diagnostic":
        result = onset_diagnostic(data_root=args.data_root, artifact_root=args.artifact_root, checkpoint=args.checkpoint, epochs=args.epochs)
    elif args.command == "onset-threshold-sweep":
        result = onset_threshold_sweep(data_root=args.data_root, artifact_root=args.artifact_root, checkpoint=args.checkpoint)
    elif args.command == "fresh-onset-repro":
        result = fresh_onset_repro(data_root=args.data_root, artifact_root=args.artifact_root, phase=args.phase, epochs=args.epochs)
    elif args.command == "compare-fresh-onset-repro":
        result = compare_fresh_onset_repro(artifact_root=args.artifact_root)
    else:
        result = decoder_candidates(data_root=args.data_root, artifact_root=args.artifact_root)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
