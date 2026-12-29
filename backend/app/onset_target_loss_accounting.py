"""TRAIN-fit-only accounting for onset-target mass and initial weighted BCE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from app.humtrans_dataset import HumTransDataset, HumTransItem
from app.humtrans_metrics import DEFAULT_FRAME_STEP_SECONDS
from app.learned_transcriber import (
    CLASS_COUNT,
    HIGH_MIDI,
    LOW_MIDI,
    MelodyTranscriber,
    _aligned_notes,
    _features,
    _normalize_recording,
    _seed,
    build_onset_target,
)


REPORT_DIRECTORY = "onset-target-loss-accounting-v1"
TARGETS = ("hard_3_frame", "soft_triangular_100ms")
POS_WEIGHT = 10.0


def _target_profile(target_kind: str) -> tuple[tuple[int, float], ...]:
    if target_kind == "hard_3_frame":
        return ((0, 1.0), (1, 1.0), (2, 1.0))
    if target_kind == "soft_triangular_100ms":
        return tuple((offset, 1.0 - abs(offset) * 0.1) for offset in range(-9, 10))
    raise ValueError(f"unsupported target kind: {target_kind}")


def _starts(dataset: HumTransDataset, item: HumTransItem, artifact_root: Path) -> list[int]:
    return [
        max(0, round(note.start / DEFAULT_FRAME_STEP_SECONDS))
        for note in _aligned_notes(dataset, item, artifact_root)
        if LOW_MIDI <= round(note.pitch) <= HIGH_MIDI
    ]


def _raw_target_mass(frames: int, starts: Sequence[int], target_kind: str) -> np.ndarray:
    raw = np.zeros(frames, dtype=np.float64)
    for start in starts:
        for offset, value in _target_profile(target_kind):
            index = start + offset
            if 0 <= index < frames:
                raw[index] += value
    return raw


def _isolated_masses(frames: int, starts: Sequence[int], target_kind: str) -> list[float]:
    profile = _target_profile(target_kind)
    low, high = profile[0][0], profile[-1][0]
    masses = []
    for index, start in enumerate(starts):
        if start + low < 0 or start + high >= frames:
            continue
        if any(other_index != index and start + low <= other + high and other + low <= start + high for other_index, other in enumerate(starts)):
            continue
        masses.append(sum(value for _, value in profile))
    return masses


def _new_stats() -> dict[str, float | int]:
    return {
        "frames": 0,
        "onsets": 0,
        "isolated_onsets": 0,
        "isolated_mass_total": 0.0,
        "target_mass": 0.0,
        "raw_additive_mass": 0.0,
        "nonzero_frames": 0,
        "overlap_frames": 0,
        "positive_bce_sum": 0.0,
        "negative_bce_sum": 0.0,
    }


def _summary(stats: dict[str, float | int]) -> dict[str, float | int]:
    frames = int(stats["frames"])
    raw_mass = float(stats["raw_additive_mass"])
    target_mass = float(stats["target_mass"])
    positive = float(stats["positive_bce_sum"])
    negative = float(stats["negative_bce_sum"])
    return {
        "target_mass_per_isolated_onset": float(stats["isolated_mass_total"]) / max(int(stats["isolated_onsets"]), 1),
        "isolated_onset_count": int(stats["isolated_onsets"]),
        "total_onset_count": int(stats["onsets"]),
        "total_target_mass": target_mass,
        "raw_additive_target_mass": raw_mass,
        "overlap_mass_removed_by_max": raw_mass - target_mass,
        "overlap_frame_count": int(stats["overlap_frames"]),
        "nonzero_target_frame_fraction": int(stats["nonzero_frames"]) / max(frames, 1),
        "effective_positive_mass_pos_weight_10": POS_WEIGHT * target_mass,
        "effective_negative_mass": frames - target_mass,
        "initial_weighted_bce": {
            "positive_sum": positive,
            "negative_sum": negative,
            "positive_fraction": positive / max(positive + negative, 1e-12),
            "positive_per_frame": positive / max(frames, 1),
            "negative_per_frame": negative / max(frames, 1),
        },
    }


def run(*, data_root: Path, artifact_root: Path, output_root: Path) -> dict[str, Any]:
    """Read only TRAIN-fit audio, labels, and the persisted V6 manifest."""
    history_path = artifact_root / "fresh-repro-tolerance-aware-v6-training-history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    fit_keys = history["manifest"]["fit_keys"]
    dataset = HumTransDataset(data_root)
    train_by_key = {item.key: item for item in dataset.iter_items("TRAIN")}
    items: list[HumTransItem] = [train_by_key[key] for key in fit_keys]
    _seed(1701)
    model = MelodyTranscriber(hidden_size=96)
    stats = {target_kind: _new_stats() for target_kind in TARGETS}
    model.eval()
    with torch.inference_mode():
        for item in items:
            features = _normalize_recording(_features(item.audio_path))
            frames = len(features)
            _, logits = model(torch.from_numpy(features).unsqueeze(0))
            starts = _starts(dataset, item, artifact_root)
            for target_kind in TARGETS:
                target = build_onset_target(frames, starts, target_kind=target_kind)
                raw = _raw_target_mass(frames, starts, target_kind)
                isolated = _isolated_masses(frames, starts, target_kind)
                target_tensor = torch.from_numpy(target)
                positive = POS_WEIGHT * target_tensor * F.softplus(-logits[0])
                negative = (1.0 - target_tensor) * F.softplus(logits[0])
                result = stats[target_kind]
                result["frames"] += frames
                result["onsets"] += len(starts)
                result["isolated_onsets"] += len(isolated)
                result["isolated_mass_total"] += sum(isolated)
                result["target_mass"] += float(target.sum())
                result["raw_additive_mass"] += float(raw.sum())
                result["nonzero_frames"] += int((target > 0).sum())
                result["overlap_frames"] += int((raw > target + 1e-12).sum())
                result["positive_bce_sum"] += float(positive.sum())
                result["negative_bce_sum"] += float(negative.sum())
    report = {
        "schema_version": "humtrans-onset-target-loss-accounting/1",
        "split": "TRAIN-fit",
        "fit_count": len(items),
        "no_valid_or_test_accessed": True,
        "seed": 1701,
        "model": {"hidden_size": 96, "onset_head": "linear", "output_classes": CLASS_COUNT},
        "loss": {"kind": "binary_cross_entropy_with_logits", "pos_weight": POS_WEIGHT},
        "target_profiles": {kind: [{"offset_frames": offset, "value": value} for offset, value in _target_profile(kind)] for kind in TARGETS},
        "results": {kind: _summary(stats[kind]) for kind in TARGETS},
    }
    output_path = output_root / REPORT_DIRECTORY / "report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TRAIN-fit onset-target loss accounting")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(data_root=args.data_root, artifact_root=args.artifact_root, output_root=args.output_root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
