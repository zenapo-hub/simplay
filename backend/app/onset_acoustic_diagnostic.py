"""Read-only TRAIN-dev onset separability diagnostic for the frozen V5 baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from app.humtrans_dataset import HumTransDataset, HumTransItem
from app.humtrans_metrics import DEFAULT_FRAME_STEP_SECONDS
from app.learned_transcriber import (
    DEFAULT_ROOT,
    HIGH_MIDI,
    LOW_MIDI,
    MelodyTranscriber,
    _aligned_notes,
    _features,
    _normalize_recording,
    _pr_auc,
    _roc_auc,
    _target,
)


DIAGNOSTIC_FILENAME = "onset-acoustic-separability-v1.json"
BASELINE_NEURAL_PR_AUC = 0.1474638829921344
DEFAULT_DIAGNOSTIC_ROOT = DEFAULT_ROOT.parent / "diagnostics"


def _distribution(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {"count": 0, "min": None, "p10": None, "p50": None, "p90": None, "max": None}
    return {
        "count": int(len(values)),
        "min": float(values.min()),
        "p10": float(np.quantile(values, 0.1)),
        "p50": float(np.quantile(values, 0.5)),
        "p90": float(np.quantile(values, 0.9)),
        "max": float(values.max()),
    }


def score_metrics(scores: np.ndarray, labels: np.ndarray, *, sustain_mask: np.ndarray | None = None) -> dict[str, Any]:
    labels = labels.astype(bool, copy=False)
    scores = scores.astype(np.float32, copy=False)
    positives = scores[labels]
    negatives = scores[~labels]
    result: dict[str, Any] = {
        "pr_auc": _pr_auc(torch.from_numpy(labels), torch.from_numpy(scores)),
        "roc_auc": _roc_auc(torch.from_numpy(labels), torch.from_numpy(scores)),
        "positive_frame_scores": _distribution(positives),
        "negative_frame_scores": _distribution(negatives),
        "median_positive_score": float(np.median(positives)) if len(positives) else None,
        "median_negative_score": float(np.median(negatives)) if len(negatives) else None,
    }
    if sustain_mask is not None:
        result["sustain_frame_scores"] = _distribution(scores[sustain_mask])
    return result


def _onset_type_masks(
    dataset: HumTransDataset,
    item: HumTransItem,
    frames: int,
    artifact_root: Path,
    labels: np.ndarray,
) -> dict[str, np.ndarray]:
    masks = {
        "repeated_note_onsets": np.zeros(frames, dtype=bool),
        "same_pitch_repeated_onsets": np.zeros(frames, dtype=bool),
        "pitch_change_onsets": np.zeros(frames, dtype=bool),
    }
    notes = _aligned_notes(dataset, item, artifact_root)
    for index, note in enumerate(notes):
        if not LOW_MIDI <= round(note.pitch) <= HIGH_MIDI or not index:
            continue
        start = max(0, round(note.start / DEFAULT_FRAME_STEP_SECONDS))
        target_frames = slice(start, min(frames, start + 3))
        if round(note.pitch) == round(notes[index - 1].pitch):
            masks["repeated_note_onsets"][target_frames] = True
            masks["same_pitch_repeated_onsets"][target_frames] = True
        else:
            masks["pitch_change_onsets"][target_frames] = True
    return {name: mask & labels for name, mask in masks.items()}


def _load_baseline_model(artifact_root: Path) -> tuple[MelodyTranscriber, Path]:
    history_path = artifact_root / "fresh-repro-baseline-v5-training-history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    checkpoint_path = Path(history["selected_checkpoints"]["onset_pr_auc"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["training_config"]
    model = MelodyTranscriber(int(config["hidden_size"]), onset_head=str(config["onset_head"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint_path


def run(
    *,
    data_root: Path,
    baseline_artifact_root: Path = DEFAULT_ROOT,
    output_root: Path = DEFAULT_DIAGNOSTIC_ROOT,
) -> dict[str, Any]:
    """Measure fixed acoustic scores on the V5 TRAIN-dev split without fitting."""
    history = json.loads((baseline_artifact_root / "fresh-repro-baseline-v5-training-history.json").read_text(encoding="utf-8"))
    train_dev_keys = history["manifest"]["train_dev_keys"]
    dataset = HumTransDataset(data_root)
    train_items = {item.key: item for item in dataset.iter_items("TRAIN")}
    items = [train_items[key] for key in train_dev_keys]
    model, checkpoint_path = _load_baseline_model(baseline_artifact_root)
    scores = {"positive_spectral_flux": [], "absolute_mel_delta": [], "positive_frame_energy_increase": [], "baseline_v5_neural_onset_probability": []}
    labels, sustain_masks = [], []
    onset_types = {"repeated_note_onsets": [], "same_pitch_repeated_onsets": [], "pitch_change_onsets": []}

    with torch.inference_mode():
        for item in items:
            mel = _features(item.audio_path)
            pitch, onset = _target(dataset, item, len(mel), baseline_artifact_root)
            onset_labels = onset >= 0.5
            delta = np.diff(mel, axis=0, prepend=mel[:1])
            scores["positive_spectral_flux"].append(np.maximum(delta, 0).sum(axis=1))
            scores["absolute_mel_delta"].append(np.abs(delta).mean(axis=1))
            frame_energy = mel.mean(axis=1)
            scores["positive_frame_energy_increase"].append(np.maximum(np.diff(frame_energy, prepend=frame_energy[:1]), 0))
            _, onset_logits = model(torch.from_numpy(_normalize_recording(mel)).unsqueeze(0))
            scores["baseline_v5_neural_onset_probability"].append(torch.sigmoid(onset_logits[0]).cpu().numpy())
            labels.append(onset_labels)
            sustain_masks.append((pitch != 0) & ~onset_labels)
            type_masks = _onset_type_masks(dataset, item, len(mel), baseline_artifact_root, onset_labels)
            for name, mask in type_masks.items():
                onset_types[name].append(mask)

    combined_labels = np.concatenate(labels)
    combined_sustain = np.concatenate(sustain_masks)
    combined_scores = {name: np.concatenate(values) for name, values in scores.items()}
    combined_types = {name: np.concatenate(values) for name, values in onset_types.items()}
    feature_results = {
        name: score_metrics(values, combined_labels, sustain_mask=combined_sustain)
        for name, values in combined_scores.items()
    }
    onset_type_results = {
        name: {
            feature: score_metrics(values[mask | ~combined_labels], combined_labels[mask | ~combined_labels])
            for feature, values in combined_scores.items()
        }
        for name, mask in combined_types.items()
    }
    repeated_pr_auc = onset_type_results["same_pitch_repeated_onsets"]["baseline_v5_neural_onset_probability"]["pr_auc"]
    pitch_change_pr_auc = onset_type_results["pitch_change_onsets"]["baseline_v5_neural_onset_probability"]["pr_auc"]
    result = {
        "schema_version": "humtrans-onset-acoustic-separability/1",
        "purpose": "measurement only; no classifier fitting, threshold selection, decoder change, or pitch-pipeline change",
        "split_policy": "TRAIN-dev manifest membership only; VALID and TEST were not opened",
        "onset_target": "hard_3_frame, identical to V5",
        "frame_grid": {"sample_rate": 16000, "hop_length": 160, "frame_step_seconds": 0.01, "mel_bins": 80},
        "train_dev_example_count": len(items),
        "baseline_checkpoint": str(checkpoint_path),
        "baseline_neural_pr_auc_reference": BASELINE_NEURAL_PR_AUC,
        "features": feature_results,
        "onset_type_evaluation": onset_type_results,
        "same_pitch_vs_pitch_change_neural_pr_auc": {
            "same_pitch_repeated": repeated_pr_auc,
            "pitch_change": pitch_change_pr_auc,
            "difference_same_minus_pitch_change": None if repeated_pr_auc is None or pitch_change_pr_auc is None else repeated_pr_auc - pitch_change_pr_auc,
            "same_pitch_is_harder": repeated_pr_auc is not None and pitch_change_pr_auc is not None and repeated_pr_auc < pitch_change_pr_auc,
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / DIAGNOSTIC_FILENAME).write_text(json.dumps(result, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only V5 TRAIN-dev acoustic onset separability diagnostic")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--baseline-artifact-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_DIAGNOSTIC_ROOT)
    args = parser.parse_args(argv)
    print(json.dumps(run(data_root=args.data_root, baseline_artifact_root=args.baseline_artifact_root, output_root=args.output_root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
