"""Reproducible HumTrans benchmark runner.

Metric semantics are defined in :mod:`app.humtrans_metrics`.  In particular,
note matching is one-to-one, uses a 50 ms onset tolerance, and uses an offset
tolerance of max(50 ms, 20% of the reference duration).  Inference is completed
before the reference MIDI is loaded; references are used only for evaluation.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from app.config import MelodyConfig
from app.humtrans_dataset import HUMTRANS_REVISION, SPLITS, HumTransDataset, HumTransItem
from app.humtrans_metrics import (
    DEFAULT_FRAME_STEP_SECONDS,
    BehaviorTag,
    NoteEvent,
    PitchFrame as MetricPitchFrame,
    activity_alignment,
    classify_failures,
    evaluate_benchmark,
    melody_identity_metrics,
    shift_timeline,
    slice_by_behavior,
    tag_note_behaviors,
)
from app.learned_transcriber import MODEL_VERSION, transcribe as learned_transcribe
from app.melody import clean_pitch_frames
from app.models import DetectedNote, PitchFrame
from app.pipeline_evaluation import basic_pitch_monophonic_candidate
from app.pitch_extractors import (
    CrepeExtractorConfig,
    PyinPitchExtractor,
    TorchCrepePitchExtractor,
)


SCHEMA_VERSION = "humtrans-benchmark-item/1"
SUMMARY_SCHEMA_VERSION = "humtrans-benchmark-summary/1"
DEFAULT_DATA_ROOT = Path("/app/data/benchmarks/humtrans/source")
DEFAULT_RESULT_ROOT = Path("/app/data/benchmarks/humtrans/results")
PIPELINES = ("pyin", "crepe", "basic_pitch", "learned")
BEHAVIORS: tuple[BehaviorTag, ...] = ("fast_note", "repeated_note", "large_jump")


@dataclass(frozen=True)
class InferenceOutput:
    """Reference-free output from one production-equivalent inference pass."""

    notes: tuple[NoteEvent, ...]
    frames: tuple[PitchFrame, ...]
    audio_duration_seconds: float
    pipeline_version: str
    pipeline_config: Mapping[str, Any]


def _normalised_audio(path: Path, sample_rate: int) -> tuple[np.ndarray, float]:
    """Load mono at the extractor rate and normalize exactly as production."""
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    normalized = librosa.util.normalize(audio)
    return normalized, len(normalized) / sample_rate


def _detected_note_event(
    note: DetectedNote,
    frames: Sequence[PitchFrame] = (),
    *,
    confidence_threshold: float = 0.0,
) -> NoteEvent:
    contour = tuple(
        MetricPitchFrame(
            time=frame.time_seconds,
            pitch=(
                frame.midi
                if frame.voiced
                and frame.midi is not None
                and frame.voiced_probability >= confidence_threshold
                else None
            ),
        )
        for frame in frames
        if note.start_seconds <= frame.time_seconds < note.end_seconds
    )
    return NoteEvent(
        pitch=float(note.pitch),
        start=float(note.start_seconds),
        end=float(note.end_seconds),
        contour=contour,
    )


def _pitch_pipeline(
    item: HumTransItem,
    pipeline: str,
    melody_config: MelodyConfig,
    crepe_config: CrepeExtractorConfig,
) -> InferenceOutput:
    if pipeline == "pyin":
        extractor = PyinPitchExtractor(melody_config)
        cleaner_config = melody_config
    else:
        extractor = TorchCrepePitchExtractor(crepe_config)
        cleaner_config = crepe_config.cleaner_config(melody_config)
    audio, duration = _normalised_audio(item.audio_path, cleaner_config.sample_rate)
    frames = extractor.extract(audio, cleaner_config.sample_rate)
    detected = clean_pitch_frames(frames, cleaner_config)
    notes = tuple(
        _detected_note_event(
            note,
            frames,
            confidence_threshold=cleaner_config.voiced_probability_threshold,
        )
        for note in detected
        if note.end_seconds > note.start_seconds
    )
    return InferenceOutput(
        notes=notes,
        frames=tuple(frames),
        audio_duration_seconds=duration,
        pipeline_version=extractor.version,
        pipeline_config=asdict(cleaner_config),
    )


def _basic_pitch_pipeline(item: HumTransItem, melody_config: MelodyConfig) -> InferenceOutput:
    # Basic Pitch is diagnostic only, but receives the same mono, normalized
    # waveform as the production transcription path.
    audio, duration = _normalised_audio(item.audio_path, melody_config.sample_rate)
    from basic_pitch.inference import predict

    with tempfile.TemporaryDirectory(prefix="humtrans-basic-pitch-") as directory:
        normalized_path = Path(directory) / "normalized.wav"
        sf.write(normalized_path, audio, melody_config.sample_rate, subtype="PCM_16")
        _, _, events = predict(str(normalized_path))
    raw_notes = [
        DetectedNote(
            name=pretty_midi.note_number_to_name(int(pitch)),
            pitch=int(pitch),
            start_seconds=max(0.0, round(float(start), 3)),
            end_seconds=max(0.0, round(float(end), 3)),
            duration_seconds=max(0.0, round(float(end) - float(start), 3)),
            velocity=max(0, min(127, round(float(amplitude) * 127))),
        )
        for start, end, pitch, amplitude, _pitch_bends in sorted(events)
    ]
    candidate = basic_pitch_monophonic_candidate(raw_notes)
    try:
        version = importlib.metadata.version("basic-pitch")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - diagnostic only
        version = "unknown"
    return InferenceOutput(
        notes=tuple(_detected_note_event(note) for note in candidate),
        frames=(),
        audio_duration_seconds=duration,
        pipeline_version=f"basic-pitch/{version}-monophonic-candidate/1",
        pipeline_config={
            "sample_rate": melody_config.sample_rate,
            "mono": True,
            "normalization": "librosa.util.normalize",
        },
    )


def _learned_pipeline(item: HumTransItem) -> InferenceOutput:
    checkpoint_value = os.getenv("LEARNED_TRANSCRIBER_CHECKPOINT")
    if not checkpoint_value:
        raise ValueError("LEARNED_TRANSCRIBER_CHECKPOINT is required for learned inference")
    notes, duration, config = learned_transcribe(item, Path(checkpoint_value))
    return InferenceOutput(
        notes=notes,
        frames=(),
        audio_duration_seconds=duration,
        pipeline_version=MODEL_VERSION,
        pipeline_config=config,
    )


def _infer_item(
    item: HumTransItem,
    pipeline: str,
    *,
    melody_config: MelodyConfig,
    crepe_config: CrepeExtractorConfig,
) -> InferenceOutput:
    """Run inference without accepting or loading any reference information."""
    if pipeline in {"pyin", "crepe"}:
        return _pitch_pipeline(item, pipeline, melody_config, crepe_config)
    if pipeline == "basic_pitch":
        return _basic_pitch_pipeline(item, melody_config)
    if pipeline == "learned":
        return _learned_pipeline(item)
    raise ValueError(f"Unknown benchmark pipeline: {pipeline}")


def _reference_events(reference: Any) -> tuple[NoteEvent, ...]:
    return tuple(
        NoteEvent(
            pitch=float(note.pitch),
            start=float(note.onset_seconds),
            end=float(note.offset_seconds),
        )
        for note in reference.notes
        if note.offset_seconds > note.onset_seconds
    )


def _audio_activity(item: HumTransItem, sample_rate: int) -> tuple[float, ...]:
    """Return waveform energy at the evaluation grid without inspecting MIDI."""
    audio, _ = _normalised_audio(item.audio_path, sample_rate)
    hop_length = max(1, round(sample_rate * DEFAULT_FRAME_STEP_SECONDS))
    frame_length = max(hop_length * 4, 1024)
    return tuple(
        float(value)
        for value in librosa.feature.rms(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length,
            center=False,
        )[0]
    )


def _evaluation_alignment_payload(
    item: HumTransItem,
    reference: Sequence[NoteEvent],
    output: InferenceOutput,
) -> dict[str, Any]:
    """Create evaluation-only calibration data after reference-free inference."""
    sample_rate = int(output.pipeline_config.get("sample_rate", 16000))
    activity_error: str | None = None
    try:
        alignment = activity_alignment(reference, _audio_activity(item, sample_rate))
    except Exception as error:
        # Calibration must not convert a successful reference-free inference into
        # a failed transcription artifact when audio activity is unavailable.
        alignment = activity_alignment(reference, ())
        activity_error = f"{type(error).__name__}: {error}"
    aligned_reference = shift_timeline(reference, alignment.reference_shift_seconds)
    aligned_metrics = evaluate_benchmark(
        aligned_reference,
        output.notes,
        frame_start=0.0,
        frame_end=max(output.audio_duration_seconds, 0.0),
    )
    payload = {
        "label": "evaluation alignment only",
        "activity_alignment": asdict(alignment),
        "aligned_metrics": asdict(aligned_metrics),
        "aligned_behavior_slices": _behavior_metrics(aligned_reference, output.notes),
        "aligned_failure_buckets": sorted(
            bucket.value
            for bucket in classify_failures(aligned_reference, output.notes).buckets
        ),
        "timing_tolerant_metrics": asdict(melody_identity_metrics(reference, output.notes)),
    }
    if activity_error is not None:
        payload["activity_error"] = activity_error
    return payload


def _resource_max_rss_bytes() -> int | None:
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # getrusage is bytes on macOS and KiB on Linux/BSD.
        return value if sys.platform == "darwin" else value * 1024
    except (ImportError, OSError, ValueError):  # pragma: no cover - platform dependent
        return None


def _timing(start_wall: float, start_cpu: float) -> dict[str, float]:
    return {
        "wall_seconds": round(time.perf_counter() - start_wall, 6),
        "cpu_seconds": round(time.process_time() - start_cpu, 6),
    }


def _metric_standard() -> dict[str, Any]:
    return {
        "note_matching": "one-to-one deterministic maximum cardinality",
        "official_comparable_metric": (
            "onset_pitch uses 50 ms onset and exact semitone with no offset rule; "
            "unlike the official scorer, it does not search for a best octave"
        ),
        "onset_tolerance_seconds": 0.05,
        "offset_tolerance": "max(0.05 seconds, 0.20 * reference duration)",
        "pitch": "nearest MIDI semitone; no transposition or octave correction",
        "evaluation_alignment": (
            "evaluation alignment only: one global reference shift from waveform "
            "activity cross-correlation; no extractor receives reference information"
        ),
        "frame_step_seconds": DEFAULT_FRAME_STEP_SECONDS,
        "behavior_slices": {
            "fast_note": "reference duration <= 0.250 seconds",
            "repeated_note": "adjacent equal nearest-semitone reference pitch",
            "large_jump": "reference jump >= 7 semitones from preceding note",
        },
    }


def _behavior_metrics(
    reference: Sequence[NoteEvent], estimated: Sequence[NoteEvent]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for behavior in BEHAVIORS:
        sliced_reference, sliced_estimated = slice_by_behavior(
            reference, estimated, behavior
        )
        result[behavior] = {
            "reference_count": len(sliced_reference),
            "estimated_count": len(sliced_estimated),
            "metrics": asdict(
                evaluate_benchmark(sliced_reference, sliced_estimated)
            ),
        }
    return result


def _base_record(item: HumTransItem, pipeline: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_revision": HUMTRANS_REVISION,
        "split": item.split,
        "key": item.key,
        "pipeline": pipeline,
    }


def _serialized_note(note: NoteEvent) -> dict[str, float]:
    return {"pitch": note.pitch, "start": note.start, "end": note.end}


def _process_item(
    dataset: HumTransDataset,
    item: HumTransItem,
    pipeline: str,
    melody_config: MelodyConfig,
    crepe_config: CrepeExtractorConfig,
) -> dict[str, Any]:
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    record = _base_record(item, pipeline)
    output: InferenceOutput | None = None
    error: Exception | None = None
    try:
        # This call deliberately occurs before load_reference below.
        output = _infer_item(
            item,
            pipeline,
            melody_config=melody_config,
            crepe_config=crepe_config,
        )
    except Exception as caught:  # one bad recording must not abort a batch
        error = caught

    try:
        reference = dataset.load_reference(item)
        reference_events = _reference_events(reference)
    except Exception as caught:  # defensive around custom/filesystem adapters
        reference = None
        reference_events = ()
        error = error or caught

    record["reference_notes"] = (
        [asdict(note) for note in reference.notes] if reference is not None else []
    )
    record["reference_issues"] = (
        [asdict(issue) for issue in reference.issues] if reference is not None else []
    )
    if error is None and output is not None:
        try:
            metrics = evaluate_benchmark(
                reference_events,
                output.notes,
                frame_start=0.0,
                frame_end=max(output.audio_duration_seconds, 0.0),
            )
            calibration = _evaluation_alignment_payload(item, reference_events, output)
            record.update(
                {
                    "status": "succeeded",
                    "versions": {
                        "pipeline": output.pipeline_version,
                        "python": platform.python_version(),
                        "librosa": getattr(librosa, "__version__", "unknown"),
                    },
                    "pipeline_config": dict(output.pipeline_config),
                    "audio_duration_seconds": round(output.audio_duration_seconds, 6),
                    "estimated_notes": [
                        _serialized_note(note) for note in output.notes
                    ],
                    "contour": [
                        {
                            "time": frame.time_seconds,
                            "midi": frame.midi,
                            "confidence": frame.voiced_probability,
                            "voiced": frame.voiced,
                        }
                        for frame in output.frames
                    ],
                    "metric_standard": _metric_standard(),
                    "metrics": asdict(metrics),
                    "evaluation_alignment": calibration,
                    "behavior_slices": _behavior_metrics(
                        reference_events, output.notes
                    ),
                    "failure_buckets": sorted(
                        bucket.value
                        for bucket in classify_failures(
                            reference_events, output.notes
                        ).buckets
                    ),
                }
            )
        except Exception as caught:
            error = caught
    if error is not None:
        record.update(
            {
                "status": "failed",
                "audio_duration_seconds": (
                    round(output.audio_duration_seconds, 6) if output else 0.0
                ),
                "estimated_notes": [],
                "contour": [],
                "failure_buckets": [],
                "error": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
            }
        )
    record["timing"] = _timing(start_wall, start_cpu)
    record["max_rss_bytes"] = _resource_max_rss_bytes()
    return record


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_gzip_json(
    path: Path, payload: Mapping[str, Any], *, overwrite: bool
) -> bool:
    """Publish a complete gzip member; preserve an existing result by default."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
                compressed.write(
                    json.dumps(
                        payload, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                )
            raw.flush()
            os.fsync(raw.fileno())
        if overwrite:
            os.replace(temporary, path)
            return True
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _normalized_choices(
    values: Sequence[str], allowed: Sequence[str], label: str
) -> tuple[str, ...]:
    normalized = tuple(
        dict.fromkeys(
            value.upper() if label == "split" else value.lower()
            for value in values
        )
    )
    unknown = sorted(set(normalized) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {label}(s): {', '.join(unknown)}")
    return normalized


def _guard_test(splits: Sequence[str]) -> None:
    if "TEST" in splits:
        raise PermissionError("HumTrans TEST access is disabled for POC #1.6")


def run_benchmark(
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    result_root: str | Path = DEFAULT_RESULT_ROOT,
    splits: Sequence[str] = ("TRAIN", "VALID"),
    pipelines: Sequence[str] = ("pyin", "crepe"),
    limit: int | None = None,
    offset: int = 0,
    sample_size: int | None = None,
    sample_seed: str = "poc-1.6",
    workers: int = 1,
    overwrite: bool = False,
) -> dict[str, int]:
    """Run selected split/pipeline pairs and return batch write counts."""
    selected_splits = _normalized_choices(splits, SPLITS, "split")
    selected_pipelines = _normalized_choices(pipelines, PIPELINES, "pipeline")
    _guard_test(selected_splits)
    if offset < 0 or limit is not None and limit < 0 or sample_size is not None and sample_size < 0:
        raise ValueError("offset, limit, and sample_size must be non-negative")
    if sample_size is not None and (limit is not None or offset):
        raise ValueError("sample_size cannot be combined with limit or offset")
    if workers < 1:
        raise ValueError("workers must be at least one")

    dataset = HumTransDataset(data_root)
    melody_config = MelodyConfig.from_environment()
    crepe_config = CrepeExtractorConfig()
    jobs: list[tuple[HumTransItem, str, Path]] = []
    result_root = Path(result_root)
    for split in selected_splits:
        items = list(dataset.iter_items(split))
        if sample_size is not None:
            items = sorted(
                items,
                key=lambda item: hashlib.sha256(
                    f"{sample_seed}:{item.key}".encode("utf-8")
                ).digest(),
            )[:sample_size]
            items.sort(key=lambda item: item.key)
        else:
            items = items[offset : None if limit is None else offset + limit]
        for item in items:
            for pipeline in selected_pipelines:
                jobs.append(
                    (
                        item,
                        pipeline,
                        result_root / split / pipeline / f"{item.key}.json.gz",
                    )
                )

    counts = {"attempted": len(jobs), "written": 0, "skipped": 0}

    def execute(job: tuple[HumTransItem, str, Path]) -> bool:
        item, pipeline, path = job
        matches_job = path.exists() and _result_matches_job(path, item, pipeline)
        if matches_job and not overwrite:
            return False
        payload = _process_item(
            dataset, item, pipeline, melody_config, crepe_config
        )
        return _atomic_write_gzip_json(
            path,
            payload,
            overwrite=overwrite or path.exists() and not matches_job,
        )

    if workers == 1:
        outcomes: Iterable[bool] = map(execute, jobs)
        for written in outcomes:
            counts["written" if written else "skipped"] += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for written in executor.map(execute, jobs):
                counts["written" if written else "skipped"] += 1
    return counts


def validate_dataset(*, data_root: str | Path = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    summary = HumTransDataset(data_root).summary()
    return {
        "dataset_revision": HUMTRANS_REVISION,
        "root": str(summary.root),
        "split_counts": dict(summary.split_counts),
        "total_count": summary.total_count,
        "is_complete": summary.is_complete,
        "issues": [asdict(issue) for issue in summary.issues],
    }


def _read_result(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("per-item result must be a JSON object")
    return value


def _result_matches_job(path: Path, item: HumTransItem, pipeline: str) -> bool:
    try:
        record = _read_result(path)
    except (OSError, ValueError, json.JSONDecodeError, EOFError):
        return False
    return (
        record.get("schema_version") == SCHEMA_VERSION
        and record.get("dataset_revision") == HUMTRANS_REVISION
        and record.get("split") == item.split
        and record.get("key") == item.key
        and record.get("pipeline") == pipeline
    )


def _output_from_record(record: Mapping[str, Any]) -> InferenceOutput:
    notes_data = record.get("estimated_notes", [])
    contour_data = record.get("contour", [])
    if not isinstance(notes_data, list) or not isinstance(contour_data, list):
        raise ValueError("per-item result notes or contour are invalid")
    frames = tuple(
        PitchFrame(
            time_seconds=float(frame["time"]),
            frequency_hz=None,
            midi=(float(frame["midi"]) if frame.get("midi") is not None else None),
            voiced_probability=float(frame.get("confidence", 0.0)),
            voiced=bool(frame.get("voiced", False)),
        )
        for frame in contour_data
        if isinstance(frame, Mapping)
    )
    notes = tuple(
        _detected_note_event(
            DetectedNote(
                name=pretty_midi.note_number_to_name(int(round(float(note["pitch"]))),),
                pitch=int(round(float(note["pitch"]))),
                start_seconds=float(note["start"]),
                end_seconds=float(note["end"]),
                duration_seconds=float(note["end"]) - float(note["start"]),
                velocity=0,
            ),
            frames,
        )
        for note in notes_data
        if isinstance(note, Mapping)
    )
    config = record.get("pipeline_config", {})
    return InferenceOutput(
        notes=notes,
        frames=frames,
        audio_duration_seconds=float(record.get("audio_duration_seconds", 0.0)),
        pipeline_version=str(record.get("versions", {}).get("pipeline", "unknown")),
        pipeline_config=config if isinstance(config, Mapping) else {},
    )


def calibrate_results(
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    result_root: str | Path = DEFAULT_RESULT_ROOT,
    splits: Sequence[str] = ("VALID",),
    pipelines: Sequence[str] = PIPELINES,
    sample_size: int | None = None,
    sample_seed: str = "poc-1.6",
) -> dict[str, int]:
    """Add calibration to persisted VALID results without re-running inference."""
    selected_splits = _normalized_choices(splits, SPLITS, "split")
    selected_pipelines = _normalized_choices(pipelines, PIPELINES, "pipeline")
    _guard_test(selected_splits)
    if selected_splits != ("VALID",):
        raise PermissionError("HumTrans calibration is restricted to VALID")
    dataset = HumTransDataset(data_root)
    items = list(dataset.iter_items("VALID"))
    if sample_size is not None:
        if sample_size < 0:
            raise ValueError("sample_size must be non-negative")
        items = sorted(
            items,
            key=lambda item: hashlib.sha256(f"{sample_seed}:{item.key}".encode("utf-8")).digest(),
        )[:sample_size]
    item_by_key = {item.key: item for item in items}
    counts = {"attempted": 0, "written": 0, "skipped": 0, "failed": 0}
    root = Path(result_root)
    for pipeline in selected_pipelines:
        for key, item in sorted(item_by_key.items()):
            path = root / "VALID" / pipeline / f"{key}.json.gz"
            if not path.is_file():
                counts["skipped"] += 1
                continue
            counts["attempted"] += 1
            try:
                record = _read_result(path)
                if not _result_matches_job(path, item, pipeline):
                    raise ValueError("per-item result identity does not match its path")
                if record.get("status") != "succeeded":
                    counts["skipped"] += 1
                    continue
                reference = _reference_events(dataset.load_reference(item))
                record["evaluation_alignment"] = _evaluation_alignment_payload(
                    item, reference, _output_from_record(record)
                )
                record["metric_standard"] = _metric_standard()
                _atomic_write_gzip_json(path, record, overwrite=True)
                counts["written"] += 1
            except Exception:
                counts["failed"] += 1
    return counts


def build_audit_set(
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    result_root: str | Path = DEFAULT_RESULT_ROOT,
    sample_seed: str = "poc-1.6.1-audit",
    size: int = 20,
) -> dict[str, Any]:
    """Create a deterministic VALID-only cross-section for visual/audio review."""
    if size <= 0:
        raise ValueError("audit size must be positive")
    root = Path(result_root)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("splits") != ["VALID"] or "TEST" in summary.get("splits", []):
        raise PermissionError("HumTrans audit is restricted to VALID-only summaries")
    selection = summary.get("selection", {})
    selected_keys: set[str] | None = None
    if selection.get("kind") == "sha256_sample":
        sample_size = selection.get("sample_size_per_split")
        seed = selection.get("seed")
        if not isinstance(sample_size, int) or sample_size < 0 or not isinstance(seed, str):
            raise ValueError("HumTrans summary selection is invalid")
        selected_keys = {
            item.key
            for item in sorted(
                HumTransDataset(data_root).iter_items("VALID"),
                key=lambda item: hashlib.sha256(f"{seed}:{item.key}".encode("utf-8")).digest(),
            )[:sample_size]
        }
    candidates: list[dict[str, Any]] = []
    for path in sorted((root / "VALID" / "pyin").glob("*.json.gz")):
        record = _read_result(path)
        if record.get("status") != "succeeded":
            continue
        if selected_keys is not None and record.get("key") not in selected_keys:
            continue
        reference = tuple(
            NoteEvent(float(note["pitch"]), float(note["onset_seconds"]), float(note["offset_seconds"]))
            for note in record.get("reference_notes", [])
            if isinstance(note, Mapping) and float(note["offset_seconds"]) > float(note["onset_seconds"])
        )
        tags = {tag for item in tag_note_behaviors(reference) for tag in item.tags}
        durations = [note.duration for note in reference]
        categories = set(tags)
        if any(duration >= 0.45 for duration in durations):
            categories.add("slow")
        if any(duration >= 0.75 for duration in durations):
            categories.add("sustained")
        key = str(record["key"])
        candidates.append(
            {
                "key": key,
                "sex": key[0] if key[:1] in {"F", "M"} else "unknown",
                "speaker_group": key.split("_", 1)[0],
                "categories": sorted(categories),
            }
        )
    targets = ("fast_note", "slow", "repeated_note", "large_jump", "sustained")
    selected: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    group_counts: Counter[str] = Counter()
    for index in range(size):
        category = targets[index % len(targets)]
        sex = "F" if (index // len(targets)) % 2 == 0 else "M"
        eligible = [
            item for item in candidates
            if item["key"] not in used_keys
            and category in item["categories"]
            and item["sex"] == sex
        ] or [
            item for item in candidates
            if item["key"] not in used_keys and category in item["categories"]
        ]
        if not eligible:
            eligible = [item for item in candidates if item["key"] not in used_keys]
        if not eligible:
            break
        selected_item = min(
            eligible,
            key=lambda item: (
                group_counts[item["speaker_group"]],
                hashlib.sha256(f"{sample_seed}:{category}:{item['key']}".encode("utf-8")).digest(),
            ),
        )
        selected.append({**selected_item, "audit_focus": category})
        used_keys.add(selected_item["key"])
        group_counts[selected_item["speaker_group"]] += 1
    payload = {
        "schema_version": "humtrans-calibration-audit/1",
        "split": "VALID",
        "seed": sample_seed,
        "selection": "deterministic behavior/sex/speaker-group coverage",
        "manual_review": "pending: compare original humming, reference MIDI, pYIN, and CREPE in the read-only review UI",
        "cases": selected,
        "coverage": {
            "count": len(selected),
            "sex": dict(sorted(Counter(item["sex"] for item in selected).items())),
            "speaker_groups": sorted({item["speaker_group"] for item in selected}),
            "focuses": dict(sorted(Counter(item["audit_focus"] for item in selected).items())),
        },
    }
    _atomic_write_json(root / "audit_set.json", payload)
    return payload


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _macro(values: Sequence[Any]) -> Any:
    """Recursively average numeric leaves shared by available metric records."""
    if not values:
        return None
    if all(isinstance(value, Mapping) for value in values):
        common = set.intersection(*(set(value) for value in values))
        return {key: _macro([value[key] for value in values]) for key in sorted(common)}
    numeric = [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    return sum(numeric) / len(numeric) if len(numeric) == len(values) else None


def _prf_from_counts(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def _micro_note_prf(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return _micro_note_prf_for_metrics([record.get("metrics") for record in records])


def _micro_note_prf_for_metrics(metrics: Sequence[Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("exact", "onset_pitch", "onset_only", "pitch_class"):
        leaves = [
            value.get("notes", {}).get(name)
            for value in metrics
            if isinstance(value, Mapping)
        ]
        leaves = [leaf for leaf in leaves if isinstance(leaf, Mapping)]
        if not leaves:
            continue
        result[name] = _prf_from_counts(
            sum(int(leaf.get("true_positives", 0)) for leaf in leaves),
            sum(int(leaf.get("false_positives", 0)) for leaf in leaves),
            sum(int(leaf.get("false_negatives", 0)) for leaf in leaves),
        )
    return result


def _alignment_distribution(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize audio-reference shifts once per recording, not per pipeline."""
    values_by_key: dict[str, float] = {}
    correlations: list[float] = []
    for record in records:
        alignment = record.get("evaluation_alignment", {}).get("activity_alignment", {})
        shift = alignment.get("reference_shift_seconds") if isinstance(alignment, Mapping) else None
        if isinstance(shift, (int, float)) and isinstance(record.get("key"), str):
            values_by_key.setdefault(record["key"], float(shift))
        correlation = alignment.get("activity_correlation") if isinstance(alignment, Mapping) else None
        if isinstance(correlation, (int, float)):
            correlations.append(float(correlation))
    values = list(values_by_key.values())
    return {
        "recording_count": len(values),
        "median_offset_seconds": _percentile(values, 0.50),
        "p10_offset_seconds": _percentile(values, 0.10),
        "p50_offset_seconds": _percentile(values, 0.50),
        "p90_offset_seconds": _percentile(values, 0.90),
        "min_offset_seconds": min(values, default=None),
        "max_offset_seconds": max(values, default=None),
        "percent_absolute_offset_over_100ms": 100 * sum(abs(value) > 0.1 for value in values) / len(values) if values else None,
        "percent_absolute_offset_over_200ms": 100 * sum(abs(value) > 0.2 for value in values) / len(values) if values else None,
        "percent_absolute_offset_over_300ms": 100 * sum(abs(value) > 0.3 for value in values) / len(values) if values else None,
        "percent_absolute_offset_over_500ms": 100 * sum(abs(value) > 0.5 for value in values) / len(values) if values else None,
        "median_activity_correlation": _percentile(correlations, 0.50),
    }


def _timing_tolerant_summary(metrics: Sequence[Any]) -> dict[str, Any] | None:
    summary = _macro(metrics)
    if not isinstance(summary, dict):
        return summary
    weighted = [
        (float(metric["relative_ioi_mean_absolute_error_seconds"]), int(metric["relative_ioi_pair_count"]))
        for metric in metrics
        if isinstance(metric, Mapping)
        and isinstance(metric.get("relative_ioi_mean_absolute_error_seconds"), (int, float))
        and int(metric.get("relative_ioi_pair_count", 0)) > 0
    ]
    summary["relative_ioi_mean_absolute_error_seconds"] = (
        sum(value * count for value, count in weighted) / sum(count for _, count in weighted)
        if weighted
        else None
    )
    summary["relative_ioi_pair_count"] = sum(count for _, count in weighted)
    return summary


def _aggregate_behaviors(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for behavior in BEHAVIORS:
        slices = [
            record.get("behavior_slices", {}).get(behavior)
            for record in records
        ]
        slices = [
            item
            for item in slices
            if isinstance(item, Mapping)
            and isinstance(item.get("metrics"), Mapping)
        ]
        result[behavior] = {
            "usable_count": len(slices),
            "reference_count": sum(int(item.get("reference_count", 0)) for item in slices),
            "estimated_count": sum(int(item.get("estimated_count", 0)) for item in slices),
            "macro_metrics": _macro([item["metrics"] for item in slices]),
            "micro_note_prf": _micro_note_prf(slices),
        }
    return result


def _aggregate_aligned_behaviors(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    aligned = []
    for record in records:
        calibration = record.get("evaluation_alignment")
        if isinstance(calibration, Mapping) and isinstance(
            calibration.get("aligned_behavior_slices"), Mapping
        ):
            aligned.append({"behavior_slices": calibration["aligned_behavior_slices"]})
    return _aggregate_behaviors(aligned)


def _summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    succeeded = [record for record in records if record.get("status") == "succeeded"]
    usable = [
        record
        for record in succeeded
        if isinstance(record.get("metrics"), Mapping)
    ]
    wall_times = [
        float(record.get("timing", {}).get("wall_seconds", 0.0))
        for record in records
    ]
    cpu_times = [
        float(record.get("timing", {}).get("cpu_seconds", 0.0))
        for record in records
    ]
    rss_values = [
        int(record["max_rss_bytes"])
        for record in records
        if isinstance(record.get("max_rss_bytes"), (int, float))
    ]
    total_audio = sum(
        float(record.get("audio_duration_seconds", 0.0)) for record in succeeded
    )
    total_wall = sum(wall_times)
    failures = Counter(
        bucket
        for record in succeeded
        for bucket in record.get("failure_buckets", [])
    )
    error_types = Counter(
        str(record.get("error", {}).get("type", "UnknownError"))
        for record in records
        if record.get("status") != "succeeded"
    )
    aligned_metrics = [
        record.get("evaluation_alignment", {}).get("aligned_metrics")
        for record in usable
        if isinstance(record.get("evaluation_alignment"), Mapping)
        and isinstance(record["evaluation_alignment"].get("aligned_metrics"), Mapping)
    ]
    aligned_failures = Counter(
        bucket
        for record in usable
        if isinstance(record.get("evaluation_alignment"), Mapping)
        for bucket in record["evaluation_alignment"].get("aligned_failure_buckets", [])
    )
    identity_metrics = [
        record.get("evaluation_alignment", {}).get("timing_tolerant_metrics")
        for record in usable
        if isinstance(record.get("evaluation_alignment"), Mapping)
        and isinstance(record["evaluation_alignment"].get("timing_tolerant_metrics"), Mapping)
    ]
    return {
        "attempted": len(records),
        "succeeded": len(succeeded),
        "failed": len(records) - len(succeeded),
        "usable_count": len(usable),
        "total_audio_seconds": total_audio,
        "total_wall_seconds": total_wall,
        "total_cpu_seconds": sum(cpu_times),
        "real_time_factor": total_wall / total_audio if total_audio else None,
        "runtime": {
            "p50_wall_seconds": _percentile(wall_times, 0.50),
            "p95_wall_seconds": _percentile(wall_times, 0.95),
            "p50_max_rss_bytes": _percentile(rss_values, 0.50),
            "p95_max_rss_bytes": _percentile(rss_values, 0.95),
            "max_rss_bytes": max(rss_values, default=None),
        },
        "macro_metrics": _macro([record["metrics"] for record in usable]),
        "micro_note_prf": _micro_note_prf(usable),
        "failure_buckets": dict(sorted(failures.items())),
        "total_failure_buckets": sum(failures.values()),
        "error_types": dict(sorted(error_types.items())),
        "behavior_slices": _aggregate_behaviors(usable),
        "alignment": {
            "label": "evaluation alignment only",
            "distribution": _alignment_distribution(usable),
            "usable_count": len(aligned_metrics),
            "metrics": {
                "raw": _micro_note_prf(usable),
                "aligned": _micro_note_prf_for_metrics(aligned_metrics),
            },
            "macro_metrics": _macro(aligned_metrics),
            "micro_note_prf": _micro_note_prf_for_metrics(aligned_metrics),
            "failure_buckets": dict(sorted(aligned_failures.items())),
            "timing_tolerant_macro_metrics": _timing_tolerant_summary(identity_metrics),
            "behavior_slices": _aggregate_aligned_behaviors(usable),
        },
    }


def aggregate_results(
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    result_root: str | Path = DEFAULT_RESULT_ROOT,
    splits: Sequence[str] = ("TRAIN", "VALID"),
    pipelines: Sequence[str] = ("pyin", "crepe"),
    sample_size: int | None = None,
    sample_seed: str = "poc-1.6",
) -> dict[str, Any]:
    """Aggregate only explicitly selected directories, never implicit TEST data."""
    selected_splits = _normalized_choices(splits, SPLITS, "split")
    selected_pipelines = _normalized_choices(pipelines, PIPELINES, "pipeline")
    _guard_test(selected_splits)
    root = Path(result_root)
    selected_keys: dict[str, set[str]] = {}
    if sample_size is not None:
        if sample_size < 0:
            raise ValueError("sample_size must be non-negative")
        dataset = HumTransDataset(data_root)
        for split in selected_splits:
            items = sorted(
                dataset.iter_items(split),
                key=lambda item: hashlib.sha256(
                    f"{sample_seed}:{item.key}".encode("utf-8")
                ).digest(),
            )[:sample_size]
            selected_keys[split] = {item.key for item in items}
    records: list[dict[str, Any]] = []
    for split in selected_splits:
        for pipeline in selected_pipelines:
            for path in sorted((root / split / pipeline).glob("*.json.gz")):
                if sample_size is not None and path.name.removesuffix(".json.gz") not in selected_keys[split]:
                    continue
                try:
                    record = _read_result(path)
                    key = path.name.removesuffix(".json.gz")
                    if (
                        record.get("schema_version") != SCHEMA_VERSION
                        or record.get("dataset_revision") != HUMTRANS_REVISION
                        or record.get("split") != split
                        or record.get("pipeline") != pipeline
                        or record.get("key") != key
                    ):
                        raise ValueError("per-item result identity does not match its path")
                    records.append(record)
                except Exception as error:
                    records.append(
                        {
                            "status": "failed",
                            "audio_duration_seconds": 0.0,
                            "timing": {"wall_seconds": 0.0, "cpu_seconds": 0.0},
                            "max_rss_bytes": None,
                            "error": {
                                "type": type(error).__name__,
                                "message": str(error),
                            },
                        }
                    )
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "dataset_revision": HUMTRANS_REVISION,
        "splits": list(selected_splits),
        "pipelines": list(selected_pipelines),
        "selection": {
            "kind": "sha256_sample" if sample_size is not None else "all_available",
            "sample_size_per_split": sample_size,
            "seed": sample_seed if sample_size is not None else None,
        },
        **_summarize_records(records),
        "groups": {
            f"{split}/{pipeline}": _summarize_records(
                [
                    record
                    for record in records
                    if record.get("split") == split
                    and record.get("pipeline") == pipeline
                ]
            )
            for split in selected_splits
            for pipeline in selected_pipelines
        },
        "metric_standard": _metric_standard(),
    }
    _atomic_write_json(root / "summary.json", summary)
    return summary


def _add_roots(parser: argparse.ArgumentParser, *, result: bool = False) -> None:
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    if result:
        parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)


def _add_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", action="append", choices=SPLITS, dest="splits")
    parser.add_argument("--pipeline", action="append", choices=PIPELINES, dest="pipelines")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HumTrans benchmark runner")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate the pinned dataset")
    _add_roots(validate)
    run = commands.add_parser("run", help="run item-level inference and evaluation")
    _add_roots(run, result=True)
    _add_selection(run)
    run.add_argument("--limit", type=int)
    run.add_argument("--offset", type=int, default=0)
    run.add_argument("--sample-size", type=int)
    run.add_argument("--sample-seed", default="poc-1.6")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--overwrite", action="store_true")
    aggregate = commands.add_parser("aggregate", help="aggregate available item results")
    _add_roots(aggregate, result=True)
    _add_selection(aggregate)
    aggregate.add_argument("--sample-size", type=int)
    aggregate.add_argument("--sample-seed", default="poc-1.6")
    calibrate = commands.add_parser(
        "calibrate", help="add evaluation-only alignment to existing VALID results"
    )
    _add_roots(calibrate, result=True)
    _add_selection(calibrate)
    calibrate.add_argument("--sample-size", type=int)
    calibrate.add_argument("--sample-seed", default="poc-1.6")
    audit = commands.add_parser("audit", help="create a deterministic VALID-only review set")
    _add_roots(audit, result=True)
    audit.add_argument("--size", type=int, default=20)
    audit.add_argument("--sample-seed", default="poc-1.6.1-audit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            result = validate_dataset(data_root=args.data_root)
        elif args.command == "run":
            result = run_benchmark(
                data_root=args.data_root,
                result_root=args.result_root,
                splits=args.splits or ("TRAIN", "VALID"),
                pipelines=args.pipelines or ("pyin", "crepe"),
                limit=args.limit,
                offset=args.offset,
                sample_size=args.sample_size,
                sample_seed=args.sample_seed,
                workers=args.workers,
                overwrite=args.overwrite,
            )
        elif args.command == "aggregate":
            result = aggregate_results(
                data_root=args.data_root,
                result_root=args.result_root,
                splits=args.splits or ("TRAIN", "VALID"),
                pipelines=args.pipelines or ("pyin", "crepe"),
                sample_size=args.sample_size,
                sample_seed=args.sample_seed,
            )
        elif args.command == "calibrate":
            result = calibrate_results(
                data_root=args.data_root,
                result_root=args.result_root,
                splits=args.splits or ("VALID",),
                pipelines=args.pipelines or PIPELINES,
                sample_size=args.sample_size,
                sample_seed=args.sample_seed,
            )
        else:
            result = build_audit_set(
                data_root=args.data_root,
                result_root=args.result_root,
                sample_seed=args.sample_seed,
                size=args.size,
            )
    except (PermissionError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via python -m
    raise SystemExit(main())
