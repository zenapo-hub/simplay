import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from app.humtrans_dataset import HumTransItem, MidiReference, ReferenceNote
from app.humtrans_metrics import NoteEvent
from app.models import DetectedNote, PitchFrame
from app import humtrans_benchmark as benchmark


class FakeDataset:
    def __init__(self, root: Path, keys: tuple[str, ...] = ("song",)) -> None:
        self.root = root
        self.keys = keys
        self.reference_loaded = False

    def iter_items(self, split: str):
        if split == "TEST":
            raise AssertionError("the benchmark must enforce its own TEST guard")
        for key in self.keys:
            yield HumTransItem(
                key=key,
                split=split,
                audio_path=self.root / f"{key}.wav",
                midi_path=self.root / f"{key}.mid",
            )

    def load_reference(self, item: HumTransItem) -> MidiReference:
        self.reference_loaded = True
        return MidiReference(
            item.key,
            (ReferenceNote(60, 0.0, 0.5, 100),),
            (),
        )


def inference_output() -> benchmark.InferenceOutput:
    return benchmark.InferenceOutput(
        notes=(NoteEvent(60, 0.0, 0.5),),
        frames=(
            PitchFrame(
                time_seconds=0.0,
                frequency_hz=261.626,
                midi=60.0,
                voiced=True,
                voiced_probability=0.9,
            ),
        ),
        audio_duration_seconds=0.5,
        pipeline_version="fake/1",
        pipeline_config={"sample_rate": 22050},
    )


@pytest.mark.parametrize("operation", ["run", "aggregate", "calibrate"])
def test_test_split_is_permanently_disabled(tmp_path: Path, operation: str) -> None:
    if operation == "run":
        with pytest.raises(PermissionError, match="disabled"):
            benchmark.run_benchmark(
                data_root=tmp_path,
                result_root=tmp_path / "results",
                splits=["TEST"],
                pipelines=["pyin"],
            )
    elif operation == "aggregate":
        with pytest.raises(PermissionError, match="disabled"):
            benchmark.aggregate_results(
                result_root=tmp_path,
                splits=["TEST"],
                pipelines=["pyin"],
            )
    else:
        with pytest.raises(PermissionError, match="disabled"):
            benchmark.calibrate_results(
                data_root=tmp_path,
                result_root=tmp_path / "results",
                splits=["TEST"],
                pipelines=["pyin"],
            )


def test_run_is_atomic_resumable_and_inference_never_receives_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = FakeDataset(tmp_path)
    calls = []

    monkeypatch.setattr(benchmark, "HumTransDataset", lambda _root: dataset)

    def infer(item, pipeline, *, melody_config, crepe_config):
        assert not dataset.reference_loaded
        calls.append((item.key, pipeline))
        return inference_output()

    monkeypatch.setattr(benchmark, "_infer_item", infer)
    options = dict(
        data_root=tmp_path,
        result_root=tmp_path / "results",
        splits=["TRAIN"],
        pipelines=["pyin"],
    )

    first = benchmark.run_benchmark(**options)
    second = benchmark.run_benchmark(**options)

    result_path = tmp_path / "results" / "TRAIN" / "pyin" / "song.json.gz"
    assert first == {"attempted": 1, "written": 1, "skipped": 0}
    assert second == {"attempted": 1, "written": 0, "skipped": 1}
    assert calls == [("song", "pyin")]
    assert not list((tmp_path / "results").rglob("*.tmp"))
    with gzip.open(result_path, "rt", encoding="utf-8") as handle:
        result = json.load(handle)
    assert result["status"] == "succeeded"
    assert result["reference_notes"][0]["pitch"] == 60
    assert result["estimated_notes"][0]["pitch"] == 60
    assert result["contour"][0] == {
        "time": 0.0,
        "midi": 60.0,
        "confidence": 0.9,
        "voiced": True,
    }


def test_run_replaces_stale_artifact_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = FakeDataset(tmp_path)
    monkeypatch.setattr(benchmark, "HumTransDataset", lambda _root: dataset)
    monkeypatch.setattr(benchmark, "_infer_item", lambda *args, **kwargs: inference_output())
    path = tmp_path / "results" / "VALID" / "pyin" / "song.json.gz"
    path.parent.mkdir(parents=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"schema_version": "stale"}, handle)

    result = benchmark.run_benchmark(
        data_root=tmp_path,
        result_root=tmp_path / "results",
        splits=["VALID"],
        pipelines=["pyin"],
    )

    assert result == {"attempted": 1, "written": 1, "skipped": 0}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert json.load(handle)["schema_version"] == benchmark.SCHEMA_VERSION


def test_calibration_is_valid_only_and_does_not_rerun_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = FakeDataset(tmp_path)
    monkeypatch.setattr(benchmark, "HumTransDataset", lambda _root: dataset)
    monkeypatch.setattr(benchmark, "_infer_item", lambda *args, **kwargs: inference_output())
    monkeypatch.setattr(
        benchmark,
        "_evaluation_alignment_payload",
        lambda *args: {"label": "evaluation alignment only"},
    )
    options = {
        "data_root": tmp_path,
        "result_root": tmp_path / "results",
        "splits": ["VALID"],
        "pipelines": ["pyin"],
    }
    benchmark.run_benchmark(**options)

    assert benchmark.calibrate_results(**options) == {
        "attempted": 1,
        "written": 1,
        "skipped": 0,
        "failed": 0,
    }
    with pytest.raises(PermissionError, match="restricted to VALID"):
        benchmark.calibrate_results(**{**options, "splits": ["TRAIN"]})


def test_pitch_pipeline_uses_production_normalization_and_cleaner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = np.array([[-0.25, 0.5], [0.25, -1.0]])
    normalized = np.array([0.25, -1.0])
    frame = PitchFrame(
        time_seconds=0.0,
        frequency_hz=261.626,
        midi=60.0,
        voiced=True,
        voiced_probability=0.9,
    )
    extracted = []

    monkeypatch.setattr(
        benchmark.librosa,
        "load",
        lambda path, sr, mono: (source, sr),
    )

    def normalize(audio):
        assert audio is source
        return normalized

    monkeypatch.setattr(benchmark.librosa.util, "normalize", normalize)

    class Extractor:
        name = "pyin"
        version = "fake/1"

        def __init__(self, config):
            self.config = config

        def extract(self, audio, sample_rate):
            extracted.append((audio, sample_rate))
            return [frame]

    monkeypatch.setattr(benchmark, "PyinPitchExtractor", Extractor)
    monkeypatch.setattr(
        benchmark,
        "clean_pitch_frames",
        lambda frames, config: [
            DetectedNote(
                name="C4",
                pitch=60,
                start_seconds=0.0,
                end_seconds=0.5,
                duration_seconds=0.5,
                velocity=100,
            )
        ],
    )

    output = benchmark._infer_item(
        HumTransItem("song", "TRAIN", tmp_path / "song.wav", tmp_path / "song.mid"),
        "pyin",
        melody_config=benchmark.MelodyConfig(),
        crepe_config=benchmark.CrepeExtractorConfig(),
    )

    assert extracted[0][0] is normalized
    assert extracted[0][1] == 22050
    assert [(note.pitch, note.start, note.end) for note in output.notes] == [
        (60.0, 0.0, 0.5)
    ]
    assert output.notes[0].contour[0].pitch == 60.0


def test_batch_continues_and_records_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = FakeDataset(tmp_path, ("bad", "good"))
    monkeypatch.setattr(benchmark, "HumTransDataset", lambda _root: dataset)

    def infer(item, pipeline, *, melody_config, crepe_config):
        if item.key == "bad":
            raise RuntimeError("extractor exploded")
        return inference_output()

    monkeypatch.setattr(benchmark, "_infer_item", infer)

    result = benchmark.run_benchmark(
        data_root=tmp_path,
        result_root=tmp_path / "results",
        splits=["VALID"],
        pipelines=["pyin"],
    )

    assert result["written"] == 2
    with gzip.open(
        tmp_path / "results" / "VALID" / "pyin" / "bad.json.gz",
        "rt",
        encoding="utf-8",
    ) as handle:
        failed = json.load(handle)
    assert failed["status"] == "failed"
    assert failed["error"]["type"] == "RuntimeError"
    assert "extractor exploded" in failed["error"]["message"]


def test_hash_sample_is_deterministic_and_disallows_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = FakeDataset(tmp_path, ("d", "a", "c", "b"))
    monkeypatch.setattr(benchmark, "HumTransDataset", lambda _root: dataset)
    seen: list[str] = []

    def infer(item, pipeline, *, melody_config, crepe_config):
        seen.append(item.key)
        return inference_output()

    monkeypatch.setattr(benchmark, "_infer_item", infer)
    benchmark.run_benchmark(
        data_root=tmp_path,
        result_root=tmp_path / "results",
        splits=["VALID"],
        pipelines=["pyin"],
        sample_size=2,
        sample_seed="fixed",
    )
    assert len(seen) == 2
    assert seen == sorted(seen)
    with pytest.raises(ValueError, match="cannot be combined"):
        benchmark.run_benchmark(
            data_root=tmp_path,
            result_root=tmp_path / "other",
            sample_size=1,
            offset=1,
        )


def test_aggregate_combines_micro_counts_failures_and_runtime(tmp_path: Path) -> None:
    directory = tmp_path / "TRAIN" / "pyin"
    directory.mkdir(parents=True)
    base_metrics = {
        "notes": {
            "exact": {
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
                "true_positives": 1,
                "false_positives": 1,
                "false_negatives": 1,
            }
        },
        "frames": {"overall_accuracy": 0.75},
    }
    records = [
        {
            "schema_version": benchmark.SCHEMA_VERSION,
            "dataset_revision": benchmark.HUMTRANS_REVISION,
            "split": "TRAIN",
            "pipeline": "pyin",
            "key": "0",
            "status": "succeeded",
            "audio_duration_seconds": 2.0,
            "timing": {"wall_seconds": 1.0, "cpu_seconds": 0.5},
            "max_rss_bytes": 100,
            "metrics": base_metrics,
            "behavior_slices": {"fast_note": {"metrics": base_metrics, "reference_count": 1}},
            "failure_buckets": ["missing"],
        },
        {
            "schema_version": benchmark.SCHEMA_VERSION,
            "dataset_revision": benchmark.HUMTRANS_REVISION,
            "split": "TRAIN",
            "pipeline": "pyin",
            "key": "1",
            "status": "succeeded",
            "audio_duration_seconds": 4.0,
            "timing": {"wall_seconds": 3.0, "cpu_seconds": 1.0},
            "max_rss_bytes": 300,
            "metrics": base_metrics,
            "behavior_slices": {"fast_note": {"metrics": base_metrics, "reference_count": 1}},
            "failure_buckets": ["extra"],
        },
        {
            "schema_version": benchmark.SCHEMA_VERSION,
            "dataset_revision": benchmark.HUMTRANS_REVISION,
            "split": "TRAIN",
            "pipeline": "pyin",
            "key": "2",
            "status": "failed",
            "audio_duration_seconds": 0.0,
            "timing": {"wall_seconds": 2.0, "cpu_seconds": 0.2},
            "max_rss_bytes": 200,
            "error": {"type": "RuntimeError", "message": "boom"},
        },
    ]
    for index, record in enumerate(records):
        with gzip.open(directory / f"{index}.json.gz", "wt", encoding="utf-8") as handle:
            json.dump(record, handle)

    summary = benchmark.aggregate_results(
        result_root=tmp_path,
        splits=["TRAIN"],
        pipelines=["pyin"],
    )

    assert (summary["attempted"], summary["succeeded"], summary["failed"]) == (3, 2, 1)
    assert summary["usable_count"] == 2
    assert summary["total_audio_seconds"] == 6.0
    assert summary["total_wall_seconds"] == 6.0
    assert summary["real_time_factor"] == 1.0
    assert summary["runtime"]["p50_wall_seconds"] == 2.0
    assert summary["runtime"]["p95_wall_seconds"] == pytest.approx(2.9)
    assert summary["micro_note_prf"]["exact"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "true_positives": 2,
        "false_positives": 2,
        "false_negatives": 2,
    }
    assert summary["failure_buckets"] == {"extra": 1, "missing": 1}
    assert summary["behavior_slices"]["fast_note"]["usable_count"] == 2
    assert (tmp_path / "summary.json").is_file()


def test_aggregate_can_restrict_existing_artifacts_to_hash_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = FakeDataset(tmp_path, ("alpha", "beta"))
    monkeypatch.setattr(benchmark, "HumTransDataset", lambda _root: dataset)
    directory = tmp_path / "results" / "VALID" / "pyin"
    directory.mkdir(parents=True)
    for key in dataset.keys:
        with gzip.open(directory / f"{key}.json.gz", "wt", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema_version": benchmark.SCHEMA_VERSION,
                    "dataset_revision": benchmark.HUMTRANS_REVISION,
                    "split": "VALID",
                    "pipeline": "pyin",
                    "key": key,
                    "status": "succeeded",
                    "metrics": {"notes": {}},
                    "timing": {"wall_seconds": 1.0, "cpu_seconds": 1.0},
                },
                handle,
            )

    summary = benchmark.aggregate_results(
        data_root=tmp_path,
        result_root=tmp_path / "results",
        splits=["VALID"],
        pipelines=["pyin"],
        sample_size=1,
        sample_seed="fixed",
    )

    assert summary["attempted"] == 1
    assert summary["selection"] == {
        "kind": "sha256_sample",
        "sample_size_per_split": 1,
        "seed": "fixed",
    }
