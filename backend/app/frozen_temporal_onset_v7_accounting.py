"""Read-only TRAIN-fit accounting for the frozen temporal-onset POC 1.21 route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from app.humtrans_dataset import HumTransDataset, HumTransItem
from app.learned_transcriber import (
    MelodyTranscriber,
    TrainingConfig,
    _event_window_onset_loss,
    _event_windows,
    _features,
    _normalize_recording,
    _seed,
    _target,
)


REPORT_DIRECTORY = "frozen-temporal-onset-v7-accounting-v1"
BASELINE_CHECKPOINT = "fresh-repro-baseline-v7-best-joint-min-pitch-accuracy-onset-f1.pt"
TEMPORAL_ONSET_PARAMETERS = ["onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"]


def _config(artifact_root: Path) -> TrainingConfig:
    return TrainingConfig(
        onset_loss="event_window",
        onset_pos_weight=1.0,
        onset_head="temporal_conv64",
        initialization_checkpoint=str(artifact_root / "checkpoints" / BASELINE_CHECKPOINT),
        freeze_non_onset_parameters=True,
        run_name="frozen-temporal-onset-v7-accounting",
    )


def _fit_items(data_root: Path, artifact_root: Path) -> tuple[HumTransDataset, list[HumTransItem]]:
    history = json.loads(
        (artifact_root / "fresh-repro-baseline-v7-training-history.json").read_text(encoding="utf-8")
    )
    dataset = HumTransDataset(data_root)
    train_by_key = {item.key: item for item in dataset.iter_items("TRAIN")}
    return dataset, [train_by_key[key] for key in history["manifest"]["fit_keys"]]


def _load_frozen_temporal_model(config: TrainingConfig) -> tuple[MelodyTranscriber, MelodyTranscriber]:
    """Load only shared baseline tensors; retain seed-1701 temporal onset tensors."""
    if config.initialization_checkpoint is None:
        raise ValueError("frozen temporal accounting requires a baseline checkpoint")
    payload = torch.load(config.initialization_checkpoint, map_location="cpu", weights_only=True)
    baseline = MelodyTranscriber(config.hidden_size)
    baseline.load_state_dict(payload["state_dict"])
    _seed(config.seed)
    candidate = MelodyTranscriber(config.hidden_size, onset_head=config.onset_head)
    missing, unexpected = candidate.load_state_dict(payload["state_dict"], strict=False)
    if sorted(missing) != sorted(TEMPORAL_ONSET_PARAMETERS) or sorted(unexpected) != ["onset.bias", "onset.weight"]:
        raise ValueError("baseline checkpoint is incompatible with temporal_conv64 shared loading")
    for name, parameter in candidate.named_parameters():
        parameter.requires_grad = name in TEMPORAL_ONSET_PARAMETERS
    baseline.eval()
    candidate.eval()
    return baseline, candidate


def _gradient_norms(
    model: MelodyTranscriber,
    dataset: HumTransDataset,
    item: HumTransItem,
    artifact_root: Path,
    config: TrainingConfig,
) -> dict[str, dict[str, float]]:
    features = _normalize_recording(_features(item.audio_path))
    _, logits = model(torch.from_numpy(features).unsqueeze(0))
    windows, _ = _event_windows(dataset, item, len(features), artifact_root)
    _, terms = _event_window_onset_loss(logits[0], windows, config)
    components = {
        "presence": terms["positive"],
        "outside_negative": terms["negative"],
        "weighted_excess": config.event_excess_activation_coefficient * terms["excess"],
        "combined": terms["total"],
    }
    result: dict[str, dict[str, float]] = {}
    for label, loss in components.items():
        model.zero_grad()
        loss.backward(retain_graph=True)
        result[label] = {
            name: float(parameter.grad.norm()) if parameter.grad is not None else 0.0
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
    model.zero_grad()
    return result


def run(*, data_root: Path, artifact_root: Path, output_root: Path) -> dict[str, Any]:
    """Produce a diagnostic without optimization, evaluation, or checkpoint creation."""
    dataset, items = _fit_items(data_root, artifact_root)
    config = _config(artifact_root)
    _seed(config.seed)
    baseline, model = _load_frozen_temporal_model(config)
    totals = {
        "canonical_events": 0,
        "windows": 0,
        "excluded": 0,
        "assigned_frames": 0,
        "frames": 0,
        "edge_truncated": 0,
        "neighbor_truncated": 0,
        "presence_sum": 0.0,
        "negative_sum": 0.0,
        "excess_sum": 0.0,
        "pitch_sum": 0.0,
    }
    lengths: list[int] = []
    pitch_identical_logits = True
    pitch_identical_argmax = True
    max_pitch_abs_difference = 0.0
    with torch.inference_mode():
        for item in items:
            features = _normalize_recording(_features(item.audio_path))
            feature_tensor = torch.from_numpy(features).unsqueeze(0)
            baseline_pitch, _ = baseline(feature_tensor)
            pitch_logits, logits = model(feature_tensor)
            windows, metadata = _event_windows(dataset, item, len(features), artifact_root)
            _, terms = _event_window_onset_loss(logits[0], windows, config)
            pitch_target, _ = _target(dataset, item, len(features), artifact_root)
            outside_frames = len(features) - metadata["assigned_frame_count"]
            totals["canonical_events"] += metadata["event_count"]
            totals["windows"] += len(windows)
            totals["excluded"] += metadata["excluded_aligned_onset_outside_audio_count"]
            totals["assigned_frames"] += metadata["assigned_frame_count"]
            totals["frames"] += len(features)
            totals["edge_truncated"] += metadata["edge_truncated_window_count"]
            totals["neighbor_truncated"] += metadata["neighbor_truncated_window_count"]
            totals["presence_sum"] += float(terms["positive"]) * len(windows)
            totals["negative_sum"] += float(terms["negative"]) * outside_frames
            totals["excess_sum"] += float(terms["excess"]) * len(windows)
            totals["pitch_sum"] += float(F.cross_entropy(pitch_logits[0], torch.from_numpy(pitch_target))) * len(features)
            lengths.extend(len(window) for window in windows)
            pitch_identical_logits &= torch.equal(baseline_pitch, pitch_logits)
            pitch_identical_argmax &= torch.equal(baseline_pitch.argmax(dim=-1), pitch_logits.argmax(dim=-1))
            max_pitch_abs_difference = max(max_pitch_abs_difference, float((baseline_pitch - pitch_logits).abs().max()))
    if not items or not lengths:
        raise ValueError("frozen temporal accounting requires at least one TRAIN-fit event window")
    outside_frames = totals["frames"] - totals["assigned_frames"]
    presence = totals["presence_sum"] / totals["canonical_events"]
    negative = totals["negative_sum"] / max(outside_frames, 1)
    excess = totals["excess_sum"] / totals["canonical_events"]
    pitch = totals["pitch_sum"] / totals["frames"]
    onset = presence + negative + config.event_excess_activation_coefficient * excess
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    report: dict[str, Any] = {
        "schema_version": "humtrans-frozen-temporal-onset-v7-accounting/1",
        "split": "TRAIN-fit",
        "no_train_dev_valid_or_test_accessed": True,
        "configuration": {
            "seed": config.seed,
            "onset_loss": config.onset_loss,
            "onset_pos_weight": config.onset_pos_weight,
            "onset_head": config.onset_head,
            "initialization_checkpoint": config.initialization_checkpoint,
            "freeze_non_onset_parameters": config.freeze_non_onset_parameters,
        },
        "structural_counts": {
            "fit_items": len(items),
            "canonical_events": totals["canonical_events"],
            "event_windows": totals["windows"],
            "positive_terms": totals["windows"],
            "excess_terms": totals["windows"],
            "excluded_aligned_onset_outside_audio": totals["excluded"],
            "assigned_window_frames": totals["assigned_frames"],
            "outside_window_frames": outside_frames,
            "edge_truncated_windows": totals["edge_truncated"],
            "neighbor_truncated_windows": totals["neighbor_truncated"],
            "window_lengths": {"min": min(lengths), "max": max(lengths), "average": sum(lengths) / len(lengths)},
        },
        "loss": {
            "presence": presence,
            "outside_negative": negative,
            "excess": excess,
            "weighted_excess": config.event_excess_activation_coefficient * excess,
            "onset_total": onset,
            "pitch": pitch,
            "onset_outer_weight": 0.5,
            "total_objective": pitch + 0.5 * onset,
        },
        "gradient_norms": _gradient_norms(model, dataset, items[0], artifact_root, config),
        "trainable_parameter_names": trainable,
        "frozen_parameter_names": [name for name, parameter in model.named_parameters() if not parameter.requires_grad],
        "pitch_equivalence": {
            "identical_logits": pitch_identical_logits,
            "identical_argmax": pitch_identical_argmax,
            "max_abs_difference": max_pitch_abs_difference,
        },
        "checks": {
            "canonical_events_match_event_windows": totals["canonical_events"] == totals["windows"],
            "one_presence_and_excess_term_per_event": totals["canonical_events"] == totals["windows"],
            "only_temporal_onset_parameters_trainable": trainable == TEMPORAL_ONSET_PARAMETERS,
            "no_optimizer_steps_or_checkpoints": True,
        },
    }
    output_path = output_root / REPORT_DIRECTORY / "report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TRAIN-fit frozen temporal onset accounting")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(data_root=args.data_root, artifact_root=args.artifact_root, output_root=args.output_root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
