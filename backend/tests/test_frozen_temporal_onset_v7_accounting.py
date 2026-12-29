import json
from pathlib import Path

import numpy as np
def test_accounting_route_uses_train_fit_only_and_leaves_only_temporal_onset_trainable(
    tmp_path: Path, monkeypatch
) -> None:
    from app import frozen_temporal_onset_v7_accounting as accounting
    from app.humtrans_dataset import HumTransItem
    from app.learned_transcriber import MelodyTranscriber, _seed

    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / "fresh-repro-baseline-v7-training-history.json").write_text(
        json.dumps({"manifest": {"fit_keys": ["fit-1"]}}), encoding="utf-8"
    )
    output_root = tmp_path / "output"
    item = HumTransItem("fit-1", "TRAIN", tmp_path / "fit.wav", tmp_path / "fit.mid")
    accessed_splits: list[str] = []

    class TrainOnlyDataset:
        def __init__(self, root: Path) -> None:
            self.root = root

        def iter_items(self, split: str):
            accessed_splits.append(split)
            assert split == "TRAIN"
            yield item

    _seed(1701)
    baseline_state = MelodyTranscriber().state_dict()
    checkpoint_paths: list[Path] = []

    def load_baseline(path: str | Path, **kwargs):
        checkpoint_paths.append(Path(path))
        return {"state_dict": baseline_state}

    monkeypatch.setattr(accounting, "HumTransDataset", TrainOnlyDataset)
    monkeypatch.setattr(accounting, "_features", lambda _: np.zeros((4, 80), dtype=np.float32))
    monkeypatch.setattr(accounting, "_normalize_recording", lambda features: features)
    monkeypatch.setattr(
        accounting,
        "_event_windows",
        lambda *_: (((0, 1),), {"event_count": 1, "assigned_frame_count": 2, "edge_truncated_window_count": 0, "neighbor_truncated_window_count": 0, "excluded_aligned_onset_outside_audio_count": 0}),
    )
    monkeypatch.setattr(accounting, "_target", lambda *_: (np.zeros(4, dtype=np.int64), None))
    monkeypatch.setattr(accounting.torch, "load", load_baseline)
    monkeypatch.setattr(
        accounting.torch,
        "save",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("accounting must not write checkpoints")),
    )
    monkeypatch.setattr(
        accounting.torch.optim,
        "Adam",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("accounting must not create an optimizer")),
    )

    assert accounting.main([
        "--data-root", str(tmp_path),
        "--artifact-root", str(artifact_root),
        "--output-root", str(output_root),
    ]) == 0

    report = json.loads((output_root / accounting.REPORT_DIRECTORY / "report.json").read_text(encoding="utf-8"))
    assert accessed_splits == ["TRAIN"]
    assert checkpoint_paths == [artifact_root / "checkpoints" / "fresh-repro-baseline-v7-best-joint-min-pitch-accuracy-onset-f1.pt"]
    assert report["split"] == "TRAIN-fit"
    assert report["no_train_dev_valid_or_test_accessed"] is True
    assert report["structural_counts"]["canonical_events"] == 1
    assert set(report["gradient_norms"]) == {"presence", "outside_negative", "weighted_excess", "combined"}
    assert report["trainable_parameter_names"] == [
        "onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"
    ]
    assert report["pitch_equivalence"]["identical_logits"] is True
    assert not (output_root / "checkpoints").exists()
