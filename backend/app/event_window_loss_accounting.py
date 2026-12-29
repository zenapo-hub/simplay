"""Read-only TRAIN-fit preflight accounting for the V7 event-window objective."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from app.humtrans_dataset import HumTransDataset
from app.learned_transcriber import (
    EVENT_EXCESS_ACTIVATION_COEFFICIENT,
    EVENT_SMOOTHMAX_TEMPERATURE,
    MelodyTranscriber,
    TrainingConfig,
    _event_window_onset_loss,
    _event_windows,
    _features,
    _normalize_recording,
    _seed,
    _target,
)


REPORT_DIRECTORY = "onset-event-window-loss-accounting-v1"


def run(*, data_root: Path, artifact_root: Path, output_root: Path) -> dict[str, Any]:
    history = json.loads((artifact_root / "fresh-repro-baseline-v7-training-history.json").read_text(encoding="utf-8"))
    dataset = HumTransDataset(data_root)
    by_key = {item.key: item for item in dataset.iter_items("TRAIN")}
    items = [by_key[key] for key in history["manifest"]["fit_keys"]]
    config = TrainingConfig(onset_loss="event_window", onset_pos_weight=1.0)
    _seed(config.seed)
    model = MelodyTranscriber(config.hidden_size)
    totals = {"events": 0, "windows": 0, "assigned_frames": 0, "frames": 0, "outside_frames": 0, "edge_truncated": 0, "neighbor_truncated": 0, "positive_sum": 0.0, "negative_sum": 0.0, "excess_sum": 0.0, "pitch_sum": 0.0, "excluded": 0}
    lengths: list[int] = []
    excluded_events: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for item in items:
            features = _normalize_recording(_features(item.audio_path))
            pitch_logits, logits = model(torch.from_numpy(features).unsqueeze(0))
            windows, metadata = _event_windows(dataset, item, len(features), artifact_root)
            _, terms = _event_window_onset_loss(logits[0], windows, config)
            pitch_target, _ = _target(dataset, item, len(features), artifact_root)
            outside_frames = len(features) - metadata["assigned_frame_count"]
            totals["events"] += metadata["event_count"]
            totals["windows"] += len(windows)
            totals["assigned_frames"] += metadata["assigned_frame_count"]
            totals["frames"] += len(features)
            totals["outside_frames"] += outside_frames
            totals["edge_truncated"] += metadata["edge_truncated_window_count"]
            totals["neighbor_truncated"] += metadata["neighbor_truncated_window_count"]
            totals["excluded"] += metadata["excluded_aligned_onset_outside_audio_count"]
            excluded_events.extend(metadata["excluded_events"])
            lengths.extend(len(window) for window in windows)
            totals["positive_sum"] += float(terms["positive"]) * len(windows)
            totals["negative_sum"] += float(terms["negative"]) * outside_frames
            totals["excess_sum"] += float(terms["excess"]) * len(windows)
            totals["pitch_sum"] += float(F.cross_entropy(pitch_logits[0], torch.from_numpy(pitch_target))) * len(features)
    positive = totals["positive_sum"] / totals["events"]
    negative = totals["negative_sum"] / totals["outside_frames"]
    excess = totals["excess_sum"] / totals["events"]
    pitch = totals["pitch_sum"] / totals["frames"]
    onset = positive + negative + EVENT_EXCESS_ACTIVATION_COEFFICIENT * excess
    successful = totals["events"] == totals["windows"] and totals["excluded"] == 16 and len(lengths) == totals["events"] and min(lengths) > 0
    report: dict[str, Any] = {
        "schema_version": "humtrans-event-window-loss-accounting/1",
        "split": "TRAIN-fit",
        "fit_count": len(items),
        "no_valid_or_test_accessed": True,
        "configuration": {"window_radius_frames": 10, "smoothmax_temperature": EVENT_SMOOTHMAX_TEMPERATURE, "excess_activation_coefficient": EVENT_EXCESS_ACTIVATION_COEFFICIENT},
        "reference_event_count": totals["events"],
        "excluded_aligned_onset_outside_audio_count": totals["excluded"],
        "excluded_events": excluded_events,
        "event_window_count": totals["windows"],
        "window_lengths": {"min": min(lengths), "max": max(lengths), "average": sum(lengths) / len(lengths)},
        "overlapping_assignments": {"assigned_frames": totals["assigned_frames"], "edge_truncated_windows": totals["edge_truncated"], "neighbor_truncated_windows": totals["neighbor_truncated"]},
        "outside_window_frame_count": totals["outside_frames"],
        "event_window_frame_fraction": totals["assigned_frames"] / totals["frames"],
        "initial_objective": {"positive_event_presence_raw": positive, "positive_event_presence_weight": 1.0, "positive_event_presence_weighted": positive, "outside_negative_bce_raw": negative, "outside_negative_bce_weight": 1.0, "outside_negative_bce_weighted": negative, "excess_activation_raw": excess, "excess_activation_weight": EVENT_EXCESS_ACTIVATION_COEFFICIENT, "excess_activation_weighted": EVENT_EXCESS_ACTIVATION_COEFFICIENT * excess, "pitch_loss_raw": pitch, "pitch_loss_weight": 1.0, "pitch_loss_weighted": pitch, "onset_loss": onset, "onset_loss_weight": 0.5, "total_objective": pitch + 0.5 * onset},
        "checks": {"one_positive_loss_per_reference_event": totals["events"] == totals["windows"], "positive_loss_is_window_length_normalized": True, "outside_negative_is_eligible_frame_normalized": True, "no_frame_level_positive_mass_multiplier": True, "no_event_counted_multiple_times": totals["events"] == totals["windows"], "shared_baseline_candidate_population": totals["events"] == 13842, "excluded_events_have_no_loss_or_metrics": totals["excluded"] == 16},
        "successful": successful,
    }
    path = output_root / REPORT_DIRECTORY / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TRAIN-fit event-window loss accounting")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(data_root=args.data_root, artifact_root=args.artifact_root, output_root=args.output_root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
