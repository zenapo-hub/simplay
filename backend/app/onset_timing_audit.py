"""Read-only TRAIN-dev timing and acoustic-evidence audit for baseline V5 onset scores."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any, Iterable, Sequence

import librosa
import numpy as np
import soundfile as sf
import torch

from app.humtrans_dataset import HumTransDataset, HumTransItem
from app.humtrans_metrics import DEFAULT_FRAME_STEP_SECONDS
from app.learned_transcriber import (
    DECODER_LOCAL_PEAK_RADIUS_FRAMES,
    DECODER_ONSET_THRESHOLD,
    DECODER_REFRACTORY_FRAMES,
    HIGH_MIDI,
    LOW_MIDI,
    SAMPLE_RATE,
    _aligned_notes,
    _features,
    _normalize_recording,
    _target,
)
from app.onset_acoustic_diagnostic import DEFAULT_DIAGNOSTIC_ROOT, _distribution, _load_baseline_model


TOLERANCES_MS = (20, 30, 50, 75, 100, 150, 200)
PEAK_SEARCH_RADIUS_FRAMES = 25
AUDIT_PER_GROUP = 20
AUDIT_NAME = "onset-timing-audit-v1"


def _reference_events(dataset: HumTransDataset, item: HumTransItem, artifact_root: Path, frames: int) -> list[dict[str, Any]]:
    notes = _aligned_notes(dataset, item, artifact_root)
    events = []
    for index, note in enumerate(notes):
        if not LOW_MIDI <= round(note.pitch) <= HIGH_MIDI:
            continue
        frame = max(0, round(note.start / DEFAULT_FRAME_STEP_SECONDS))
        if frame >= frames:
            continue
        onset_type = "initial" if not index else "same_pitch_repeated" if round(note.pitch) == round(notes[index - 1].pitch) else "pitch_change"
        events.append({
            "id": f"{item.key}:{frame}:{index}",
            "recording_id": item.key,
            "frame": frame,
            "time_seconds": frame * DEFAULT_FRAME_STEP_SECONDS,
            "onset_type": onset_type,
            "note_index": index,
        })
    return events


def _local_peak_frames(probabilities: np.ndarray) -> list[int]:
    radius = DECODER_LOCAL_PEAK_RADIUS_FRAMES
    return [
        index
        for index, value in enumerate(probabilities)
        if value >= probabilities[max(0, index - radius):min(len(probabilities), index + radius + 1)].max()
    ]


def frozen_threshold_peaks(probabilities: np.ndarray) -> list[int]:
    """Apply the frozen 0.5 threshold, local-max radius, and 30 ms refractory."""
    selected = []
    for index in _local_peak_frames(probabilities):
        if probabilities[index] < DECODER_ONSET_THRESHOLD:
            continue
        if selected and index - selected[-1] < DECODER_REFRACTORY_FRAMES:
            continue
        selected.append(index)
    return selected


def _match_events(reference_frames: Sequence[int], predicted_frames: Sequence[int], tolerance_frames: int) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    remaining = set(predicted_frames)
    matches = []
    missed = []
    for reference in reference_frames:
        candidates = [frame for frame in remaining if abs(frame - reference) <= tolerance_frames]
        if not candidates:
            missed.append(reference)
            continue
        predicted = min(candidates, key=lambda frame: (abs(frame - reference), frame))
        remaining.remove(predicted)
        matches.append((reference, predicted))
    return matches, missed, sorted(remaining)


def event_metrics(reference_frames: Sequence[int], predicted_frames: Sequence[int], tolerance_ms: int) -> dict[str, int | float]:
    matches, missed, false_positives = _match_events(reference_frames, predicted_frames, round(tolerance_ms / 10))
    matched = len(matches)
    precision = matched / max(matched + len(false_positives), 1)
    recall = matched / max(matched + len(missed), 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "matched": matched,
        "missed": len(missed),
        "false_positives": len(false_positives),
    }


def _type_event_metrics(events: list[dict[str, Any]], predictions: list[int], onset_type: str, tolerance_ms: int) -> dict[str, int | float]:
    selected = [event["frame"] for event in events if event["onset_type"] == onset_type]
    other = [event["frame"] for event in events if event["onset_type"] != onset_type]
    tolerance_frames = round(tolerance_ms / 10)
    eligible_predictions = [frame for frame in predictions if not any(abs(frame - other_frame) <= tolerance_frames for other_frame in other)]
    return event_metrics(selected, eligible_predictions, tolerance_ms)


def _nearest_peak(reference_frame: int, peaks: Sequence[int], probabilities: np.ndarray) -> dict[str, Any] | None:
    candidates = [frame for frame in peaks if abs(frame - reference_frame) <= PEAK_SEARCH_RADIUS_FRAMES]
    if not candidates:
        return None
    frame = min(candidates, key=lambda candidate: (abs(candidate - reference_frame), -float(probabilities[candidate]), candidate))
    return {"frame": frame, "time_seconds": frame * DEFAULT_FRAME_STEP_SECONDS, "probability": float(probabilities[frame]), "offset_ms": (frame - reference_frame) * 10}


def _offset_summary(offsets_ms: list[float]) -> dict[str, float | int | None]:
    if not offsets_ms:
        return {"count": 0, "median": None, "p10": None, "p25": None, "p75": None, "p90": None, "absolute_error_median": None, "absolute_error_p90": None}
    values = np.asarray(offsets_ms, dtype=np.float64)
    absolute = np.abs(values)
    return {
        "count": int(len(values)),
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.1)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.9)),
        "absolute_error_median": float(np.median(absolute)),
        "absolute_error_p90": float(np.quantile(absolute, 0.9)),
    }


def _evidence(mel: np.ndarray, frame: int) -> dict[str, float]:
    energy = mel.mean(axis=1)
    delta = np.diff(mel, axis=0, prepend=mel[:1])
    flux = np.maximum(delta, 0).sum(axis=1)
    before = energy[max(0, frame - 30):frame]
    after = energy[frame:min(len(energy), frame + 16)]
    baseline = float(np.median(before)) if len(before) else float(energy[frame])
    dip = max(0.0, baseline - float(before.min())) if len(before) else 0.0
    rise = max(0.0, float(after.max()) - float(before.min())) if len(before) and len(after) else 0.0
    return {
        "local_energy_dip_before": dip,
        "positive_energy_rise_after": rise,
        "spectral_flux_peak": float(flux[max(0, frame - 10):min(len(flux), frame + 11)].max()),
    }


def _png_bytes(image: np.ndarray) -> bytes:
    image = np.ascontiguousarray(image, dtype=np.uint8)
    raw = b"".join(b"\0" + row.tobytes() for row in image)
    def chunk(kind: bytes, value: bytes) -> bytes:
        return struct.pack(">I", len(value)) + kind + value + struct.pack(">I", zlib.crc32(kind + value) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", image.shape[1], image.shape[0], 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def _plot(case: dict[str, Any], recording: dict[str, Any], output_path: Path) -> None:
    reference_frame = case["reference_frame"] if case.get("reference_frame") is not None else case["predicted_frame"]
    start = max(0, reference_frame - 50)
    end = min(len(recording["mel"]), reference_frame + 71)
    mel = recording["mel"][start:end].T[::-1]
    low, high = np.quantile(mel, (0.05, 0.95))
    normalized = np.clip((mel - low) / max(high - low, 1e-6), 0, 1)
    resized = normalized[np.linspace(0, len(normalized) - 1, 180).astype(int)][:, np.linspace(0, normalized.shape[1] - 1, 720).astype(int)]
    image = np.stack((resized * 255, np.sqrt(resized) * 255, (1 - resized) * 180), axis=-1)
    data_url = base64.b64encode(_png_bytes(image)).decode("ascii")
    width, mel_top, mel_height, probability_top, probability_height = 760, 30, 180, 235, 80
    def x(frame: int) -> float:
        return 20 + (frame - start) / max(end - start - 1, 1) * 720
    probabilities = recording["probabilities"][start:end]
    probability_points = " ".join(f"{20 + index / max(len(probabilities) - 1, 1) * 720:.1f},{probability_top + probability_height * (1 - value):.1f}" for index, value in enumerate(probabilities))
    pitch = recording["predicted_pitch"][start:end]
    visible = pitch[pitch > 0]
    pitch_low, pitch_high = (int(visible.min()), int(visible.max())) if len(visible) else (LOW_MIDI, HIGH_MIDI)
    pitch_points = " ".join(f"{20 + index / max(len(pitch) - 1, 1) * 720:.1f},{350 - 60 * (value - pitch_low) / max(pitch_high - pitch_low, 1):.1f}" for index, value in enumerate(pitch) if value > 0)
    markers = []
    if case.get("reference_frame") is not None:
        markers.append(f'<line x1="{x(case["reference_frame"]):.1f}" y1="20" x2="{x(case["reference_frame"]):.1f}" y2="365" stroke="#e53935" stroke-width="2"/><text x="{x(case["reference_frame"])+3:.1f}" y="18" fill="#e53935">reference</text>')
    if case.get("nearest_peak_frame") is not None:
        markers.append(f'<line x1="{x(case["nearest_peak_frame"]):.1f}" y1="20" x2="{x(case["nearest_peak_frame"]):.1f}" y2="365" stroke="#1565c0" stroke-width="2"/><text x="{x(case["nearest_peak_frame"])+3:.1f}" y="385" fill="#1565c0">nearest peak</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="405" viewBox="0 0 {width} 405"><rect width="100%" height="100%" fill="white"/><text x="20" y="15" font-family="sans-serif" font-size="12">{case["recording_id"]} · {case["audit_group"]}</text><image x="20" y="{mel_top}" width="720" height="{mel_height}" href="data:image/png;base64,{data_url}"/><polyline points="{probability_points}" fill="none" stroke="#4c6ef5" stroke-width="1.5"/><line x1="20" y1="{probability_top + probability_height / 2}" x2="740" y2="{probability_top + probability_height / 2}" stroke="#999" stroke-dasharray="4 3"/><text x="20" y="225" font-family="sans-serif" font-size="11">onset probability (dashed = 0.5)</text><polyline points="{pitch_points}" fill="none" stroke="#2f9e44" stroke-width="1.5"/><text x="20" y="345" font-family="sans-serif" font-size="11">baseline predicted pitch</text>{''.join(markers)}</svg>'''
    output_path.write_text(svg, encoding="utf-8")


def _audit_rank(case: dict[str, Any]) -> str:
    return hashlib.sha256(f"poc-1.11:{case['recording_id']}:{case.get('reference_frame')}:{case['audit_group']}".encode("utf-8")).hexdigest()


def _nearby_pitch_sequence(notes, frame: int) -> list[int]:
    nearby = [round(note.pitch) for note in notes if abs(round(note.start / DEFAULT_FRAME_STEP_SECONDS) - frame) <= 30]
    return nearby[:12]


def _write_audit_case(case: dict[str, Any], recording: dict[str, Any], output_root: Path) -> dict[str, Any]:
    case_id = hashlib.sha256(f"{case['audit_group']}:{case['recording_id']}:{case.get('reference_frame')}:{case['predicted_frame']}".encode("utf-8")).hexdigest()[:12]
    audio_dir, plot_dir = output_root / "audio", output_root / "plots"
    audio_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    center = case["reference_frame"] if case.get("reference_frame") is not None else case["predicted_frame"]
    audio, _ = librosa.load(recording["audio_path"], sr=SAMPLE_RATE, mono=True)
    left = max(0, round((center * DEFAULT_FRAME_STEP_SECONDS - 0.5) * SAMPLE_RATE))
    right = min(len(audio), round((center * DEFAULT_FRAME_STEP_SECONDS + 0.7) * SAMPLE_RATE))
    audio_path, plot_path = audio_dir / f"{case_id}.wav", plot_dir / f"{case_id}.svg"
    sf.write(audio_path, audio[left:right], SAMPLE_RATE)
    _plot(case, recording, plot_path)
    return {**case, "audio_excerpt": str(audio_path), "diagnostic_plot": str(plot_path)}


def _select_cases(candidates: Iterable[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return sorted(candidates, key=_audit_rank)[:limit]


def run(*, data_root: Path, baseline_artifact_root: Path, output_root: Path = DEFAULT_DIAGNOSTIC_ROOT) -> dict[str, Any]:
    history = json.loads((baseline_artifact_root / "fresh-repro-baseline-v5-training-history.json").read_text(encoding="utf-8"))
    dataset = HumTransDataset(data_root)
    train_items = {item.key: item for item in dataset.iter_items("TRAIN")}
    items = [train_items[key] for key in history["manifest"]["train_dev_keys"]]
    model, checkpoint_path = _load_baseline_model(baseline_artifact_root)
    recordings, all_events, all_predictions = {}, [], []
    timing = {"all_onsets": {tolerance: [] for tolerance in TOLERANCES_MS}, "pitch_change_onsets": {tolerance: [] for tolerance in TOLERANCES_MS}, "same_pitch_repeated_onsets": {tolerance: [] for tolerance in TOLERANCES_MS}}
    offsets = {"all_onsets": [], "pitch_change_onsets": [], "same_pitch_repeated_onsets": []}
    evidence = {"pitch_change_onsets": [], "same_pitch_repeated_onsets": []}

    with torch.inference_mode():
        for item in items:
            mel = _features(item.audio_path)
            _, onset = _target(dataset, item, len(mel), baseline_artifact_root)
            pitch_logits, onset_logits = model(torch.from_numpy(_normalize_recording(mel)).unsqueeze(0))
            probabilities = torch.sigmoid(onset_logits[0]).cpu().numpy()
            predicted_pitch = pitch_logits[0].argmax(dim=-1).cpu().numpy() + LOW_MIDI - 1
            events = _reference_events(dataset, item, baseline_artifact_root, len(mel))
            peaks = _local_peak_frames(probabilities)
            predictions = frozen_threshold_peaks(probabilities)
            notes = _aligned_notes(dataset, item, baseline_artifact_root)
            recording = {"audio_path": item.audio_path, "mel": mel, "probabilities": probabilities, "predicted_pitch": predicted_pitch, "notes": notes, "peaks": peaks, "predictions": predictions, "events": events}
            recordings[item.key] = recording
            all_events.extend(events)
            all_predictions.extend((item.key, frame) for frame in predictions)
            for event in events:
                nearest = _nearest_peak(event["frame"], peaks, probabilities)
                if nearest:
                    offsets["all_onsets"].append(nearest["offset_ms"])
                    onset_bucket = f"{event['onset_type']}_onsets"
                    if onset_bucket in offsets:
                        offsets[onset_bucket].append(nearest["offset_ms"])
                onset_bucket = f"{event['onset_type']}_onsets"
                if onset_bucket in evidence:
                    evidence[onset_bucket].append(_evidence(mel, event["frame"]))

            for tolerance in TOLERANCES_MS:
                timing["all_onsets"][tolerance].append(event_metrics([event["frame"] for event in events], predictions, tolerance))
                for onset_type in ("pitch_change", "same_pitch_repeated"):
                    timing[f"{onset_type}_onsets"][tolerance].append(_type_event_metrics(events, predictions, onset_type, tolerance))

    def aggregate(metrics: list[dict[str, int | float]]) -> dict[str, int | float]:
        matched = sum(int(metric["matched"]) for metric in metrics)
        missed = sum(int(metric["missed"]) for metric in metrics)
        false_positives = sum(int(metric["false_positives"]) for metric in metrics)
        precision = matched / max(matched + false_positives, 1)
        recall = matched / max(matched + missed, 1)
        return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12), "matched": matched, "missed": missed, "false_positives": false_positives}

    timing_report = {name: {f"plus_minus_{tolerance}ms": aggregate(values) for tolerance, values in tolerance_results.items()} for name, tolerance_results in timing.items()}
    offset_report = {}
    for name, values in offsets.items():
        summary = _offset_summary(values)
        summary["peak_within_percent"] = {f"{tolerance}ms": 100 * sum(abs(value) <= tolerance for value in values) / max(len(values), 1) for tolerance in (50, 100, 150, 200)}
        offset_report[name] = summary
    evidence_report = {
        name: {field: _distribution(np.asarray([entry[field] for entry in entries], dtype=np.float32)) for field in ("local_energy_dip_before", "positive_energy_rise_after", "spectral_flux_peak")}
        for name, entries in evidence.items()
    }

    audit_cases = []
    global_matches = {}
    for key, recording in recordings.items():
        matches, missed, false_positives = _match_events([event["frame"] for event in recording["events"]], recording["predictions"], 2)
        global_matches[key] = {"matched": dict(matches), "missed": set(missed), "false_positives": set(false_positives)}
    for onset_type, group in (("same_pitch_repeated", "same_pitch_repeated_onsets"), ("pitch_change", "pitch_change_onsets")):
        candidates = []
        for key, recording in recordings.items():
            for event in recording["events"]:
                if event["onset_type"] != onset_type:
                    continue
                nearest = _nearest_peak(event["frame"], recording["peaks"], recording["probabilities"])
                candidates.append({"audit_group": group, "recording_id": key, "reference_onset_time_seconds": event["time_seconds"], "reference_frame": event["frame"], "onset_type": onset_type, "baseline_onset_probability": float(recording["probabilities"][event["frame"]]), "nearest_peak_time_seconds": nearest["time_seconds"] if nearest else None, "nearest_peak_frame": nearest["frame"] if nearest else None, "offset_ms": nearest["offset_ms"] if nearest else None, "predicted_frame": nearest["frame"] if nearest else event["frame"], "nearby_pitch_sequence": _nearby_pitch_sequence(recording["notes"], event["frame"])})
        audit_cases.extend(_select_cases(candidates, AUDIT_PER_GROUP))
    false_negative_candidates, false_positive_candidates = [], []
    for key, recording in recordings.items():
        matching = global_matches[key]
        for event in recording["events"]:
            if event["frame"] not in matching["missed"]:
                continue
            local_maximum = float(recording["probabilities"][max(0, event["frame"] - 5):min(len(recording["probabilities"]), event["frame"] + 6)].max())
            nearest = _nearest_peak(event["frame"], recording["peaks"], recording["probabilities"])
            false_negative_candidates.append({"audit_group": "high_confidence_false_negative", "recording_id": key, "reference_onset_time_seconds": event["time_seconds"], "reference_frame": event["frame"], "onset_type": event["onset_type"], "baseline_onset_probability": local_maximum, "nearest_peak_time_seconds": nearest["time_seconds"] if nearest else None, "nearest_peak_frame": nearest["frame"] if nearest else None, "offset_ms": nearest["offset_ms"] if nearest else None, "predicted_frame": nearest["frame"] if nearest else event["frame"], "nearby_pitch_sequence": _nearby_pitch_sequence(recording["notes"], event["frame"]), "confidence_rank": local_maximum})
        for frame in matching["false_positives"]:
            false_positive_candidates.append({"audit_group": "high_confidence_false_positive", "recording_id": key, "reference_onset_time_seconds": None, "reference_frame": None, "onset_type": "false_positive", "baseline_onset_probability": float(recording["probabilities"][frame]), "nearest_peak_time_seconds": frame * DEFAULT_FRAME_STEP_SECONDS, "nearest_peak_frame": frame, "offset_ms": None, "predicted_frame": frame, "nearby_pitch_sequence": _nearby_pitch_sequence(recording["notes"], frame), "confidence_rank": -float(recording["probabilities"][frame])})
    audit_cases.extend(sorted(false_negative_candidates, key=lambda case: (case["confidence_rank"], _audit_rank(case)))[:AUDIT_PER_GROUP])
    audit_cases.extend(sorted(false_positive_candidates, key=lambda case: (case["confidence_rank"], _audit_rank(case)))[:AUDIT_PER_GROUP])
    audit_root = output_root / AUDIT_NAME
    written_cases = [_write_audit_case(case, recordings[case["recording_id"]], audit_root) for case in audit_cases]
    result = {
        "schema_version": "humtrans-onset-timing-audit/1",
        "purpose": "measurement only; frozen V5 probabilities with no retraining, threshold sweep, decoder change, or pitch-pipeline change",
        "split_policy": "TRAIN-dev manifest membership only; VALID and TEST were not opened",
        "baseline_checkpoint": str(checkpoint_path),
        "frozen_detector": {"threshold": DECODER_ONSET_THRESHOLD, "local_peak_radius_frames": DECODER_LOCAL_PEAK_RADIUS_FRAMES, "refractory_frames": DECODER_REFRACTORY_FRAMES},
        "timing_tolerance": timing_report,
        "probability_timing_offset": offset_report,
        "repeated_note_acoustic_evidence": {"voiced_unvoiced_transition": "unavailable in the frozen log-mel/onset-probability representation", "comparisons": evidence_report},
        "audit_cases": written_cases,
    }
    audit_root.mkdir(parents=True, exist_ok=True)
    (audit_root / "report.json").write_text(json.dumps(result, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only V5 TRAIN-dev onset timing audit")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--baseline-artifact-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_DIAGNOSTIC_ROOT)
    args = parser.parse_args(argv)
    print(json.dumps(run(data_root=args.data_root, baseline_artifact_root=args.baseline_artifact_root, output_root=args.output_root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
