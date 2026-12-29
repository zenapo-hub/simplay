import hashlib
import json
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import torch

from app.humtrans_dataset import HUMTRANS_REVISION, HumTransItem
from app.humtrans_metrics import NoteEvent, melody_identity_metrics
from app.learned_transcriber import (
    CLASS_COUNT,
    LOW_MIDI,
    MODEL_VERSION,
    MelodyTranscriber,
    _decode,
    _target,
    _guard_split,
    _onset_balance,
    _onset_pos_weight,
    _onset_bce_loss,
    _focal_onset_loss,
    _frozen_onset_v7_provenance_report,
    _frozen_temporal_onset_v7_provenance_report,
    _fresh_prerequisites,
    _baseline_v5_differences,
    _event_window_onset_loss,
    _bootstrap_event_f1_ci,
    _seed,
    _rng_state_hashes,
    _temporal_onset_v5_provenance_report,
    _tolerance_v6_provenance_report,
    _v6_preflight,
    build_event_windows,
    bakeoff_objective_configs,
    build_onset_target,
    canonical_effective_events,
    compare_weighted_epoch_metrics,
    compare_fresh_repro_artifacts,
    fresh_repro_config,
    tensor_state_hashes,
    weighted_onset_checkpoint_specs,
    TrainingConfig,
    build_experiment_manifest,
    main,
    local_infer,
    transcribe,
)


@pytest.fixture
def frozen_temporal_checkpoint(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "frozen-temporal.pt"
    model = MelodyTranscriber(hidden_size=8, onset_head="temporal_conv64")
    torch.save(
        {
            "model_version": MODEL_VERSION,
            "dataset_revision": HUMTRANS_REVISION,
            "training_config": {"hidden_size": 8},
            "decoder": {"threshold": 0.1},
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    return checkpoint


@pytest.fixture
def historical_linear_checkpoint(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "historical-linear.pt"
    model = MelodyTranscriber(hidden_size=8)
    torch.save(
        {
            "model_version": MODEL_VERSION,
            "dataset_revision": HUMTRANS_REVISION,
            "training_config": {"hidden_size": 8},
            "decoder": {"threshold": 0.1},
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    return checkpoint


def test_local_infer_persists_a_web_request_diagnostic_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original = tmp_path / "upload.webm"
    normalized = tmp_path / "normalized.wav"
    checkpoint = tmp_path / "temporal.pt"
    output = tmp_path / "web-request"
    original.write_bytes(b"browser upload")
    normalized.write_bytes(b"normalized wav")
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(
        "app.learned_transcriber.transcribe_local_audio",
        lambda *_: (
            (NoteEvent(69, 0.0, 0.4),),
            0.4,
            {
                "model_version": MODEL_VERSION,
                "checkpoint_sha256": "checkpoint-hash",
                "architecture": "temporal_conv64",
                "feature_shape": [3, 80],
                "feature_sha256": "feature-hash",
                "decoder": {"threshold": 0.5},
            },
        ),
    )

    result = local_infer(
        audio=normalized,
        checkpoint=checkpoint,
        output=output,
        original_audio=original,
    )

    assert (output / "original.webm").read_bytes() == b"browser upload"
    assert (output / "normalized.wav").read_bytes() == b"normalized wav"
    assert (output / "timeline.json").is_file()
    assert (output / "melody.mid").is_file()
    assert (output / "melody.wav").is_file()
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["feature_shape"] == [3, 80]
    assert metadata["feature_sha256"] == "feature-hash"
    assert metadata["checkpoint_sha256"] == "checkpoint-hash"
    assert metadata["model_version"] == MODEL_VERSION
    assert metadata["decoder"] == {"threshold": 0.5}
    assert result["artifacts"]["normalized_audio"] == str(output / "normalized.wav")


def test_final_evaluate_checkpoint_load_only_routes_frozen_temporal_phase_without_dataset_access(
    frozen_temporal_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "app.learned_transcriber.HumTransDataset",
        lambda *_: (_ for _ in ()).throw(AssertionError("dry run must not construct a dataset")),
    )
    monkeypatch.setattr(
        "app.learned_transcriber._write_json",
        lambda *_: (_ for _ in ()).throw(AssertionError("dry run must not write artifacts")),
    )

    assert main([
        "final-evaluate",
        "--checkpoint", str(frozen_temporal_checkpoint),
        "--phase", "frozen-temporal-onset-v7",
        "--checkpoint-load-only",
    ]) == 0

    result = json.loads(capsys.readouterr().out)
    assert result == {
        "schema_version": "humtrans-checkpoint-load/1",
        "checkpoint": str(frozen_temporal_checkpoint),
        "checkpoint_sha256": hashlib.sha256(frozen_temporal_checkpoint.read_bytes()).hexdigest(),
        "phase": "frozen-temporal-onset-v7",
        "decoder": {
            "version": "onset-protected-stability/3",
            "onset_selection": "strongest_per_above_threshold_region",
            "threshold": 0.5,
            "refractory_frames": 3,
            "local_peak_radius_frames": 3,
            "pitch_stability_frames": 3,
            "pitch_stability_onset_protection": "detected_peak_in_pitch_run",
        },
    }


def test_final_evaluate_checkpoint_load_only_keeps_historical_linear_default(
    historical_linear_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.learned_transcriber.HumTransDataset",
        lambda *_: (_ for _ in ()).throw(AssertionError("dry run must not construct a dataset")),
    )
    monkeypatch.setattr(
        "app.learned_transcriber._write_json",
        lambda *_: (_ for _ in ()).throw(AssertionError("dry run must not write artifacts")),
    )

    assert main([
        "final-evaluate",
        "--checkpoint", str(historical_linear_checkpoint),
        "--checkpoint-load-only",
    ]) == 0


def test_test_is_blocked_before_any_learned_operation() -> None:
    with pytest.raises(PermissionError, match="TEST"):
        _guard_split("TEST")
    with pytest.raises(PermissionError, match="TRAIN"):
        _guard_split("VALID", train_only=True)


def test_temporal_onset_head_preserves_frame_count_and_pitch_path() -> None:
    _seed(1701)
    baseline = MelodyTranscriber(hidden_size=8)
    _seed(1701)
    temporal = MelodyTranscriber(hidden_size=8, onset_head="temporal_conv")
    features = torch.randn(2, 13, 80)
    baseline_pitch, baseline_onset = baseline(features)
    temporal_pitch, temporal_onset = temporal(features)
    assert temporal_onset.shape == baseline_onset.shape == (2, 13)
    assert temporal_pitch.shape == baseline_pitch.shape == (2, 13, CLASS_COUNT)
    assert torch.equal(temporal_pitch, baseline_pitch)


def test_temporal_onset_head_keeps_shared_initialization_and_allows_only_onset_provenance(tmp_path: Path) -> None:
    manifest = {"fit_keys": [], "train_dev_keys": [], "valid_eval_keys": []}
    baseline_config = TrainingConfig(hidden_size=8, onset_pos_weight=10.0)
    temporal_config = TrainingConfig(hidden_size=8, onset_pos_weight=10.0, onset_head="temporal_conv")
    _seed(1701)
    baseline_rng = _rng_state_hashes()
    baseline = MelodyTranscriber(hidden_size=8)
    baseline_provenance = _fresh_prerequisites(
        manifest=manifest,
        config=baseline_config,
        model=baseline,
        optimizer=torch.optim.Adam(baseline.parameters(), lr=0.001),
        initial_rng_state_hashes=baseline_rng,
    )
    _seed(1701)
    temporal_rng = _rng_state_hashes()
    temporal = MelodyTranscriber(hidden_size=8, onset_head="temporal_conv")
    temporal_provenance = _fresh_prerequisites(
        manifest=manifest,
        config=temporal_config,
        model=temporal,
        optimizer=torch.optim.Adam(temporal.parameters(), lr=0.001),
        initial_rng_state_hashes=temporal_rng,
    )
    report = _temporal_onset_v5_provenance_report(baseline_provenance, temporal_provenance)
    assert report["unexpected_differences"] == []
    assert baseline_provenance["onset_head"]["kind"] == "linear"
    assert temporal_provenance["onset_head"]["kind"] == "temporal_conv"


def test_baseline_v5_requires_exact_epoch_trace_and_final_tensor_hashes() -> None:
    baseline = {"epochs": [{"epoch": 1, "learning_rate": 0.001}], "final_state_tensor_hashes": {"pitch.weight": "same"}}
    assert _baseline_v5_differences(baseline, baseline) == []
    candidate = {"epochs": [{"epoch": 1, "learning_rate": 0.002}], "final_state_tensor_hashes": {"pitch.weight": "same"}}
    assert _baseline_v5_differences(baseline, candidate) == ["baseline_v5.epochs[0].learning_rate: expected 0.001, got 0.002"]


def test_tolerance_v6_provenance_allows_only_the_onset_target_kind() -> None:
    baseline = {"config": {"onset_target_kind": "hard_3_frame", "seed": 1701}, "initial_state_sha256": "same"}
    candidate = {"config": {"onset_target_kind": "soft_triangular_100ms", "seed": 1701}, "initial_state_sha256": "same"}

    assert _tolerance_v6_provenance_report(baseline, candidate)["unexpected_differences"] == []
    candidate["config"]["seed"] = 99
    assert _tolerance_v6_provenance_report(baseline, candidate)["unexpected_differences"] == [
        "provenance.config.seed: expected 1701, got 99"
    ]


def test_localized_frozen_onset_provenance_requires_the_fixed_candidate_fields() -> None:
    baseline = {"config": {"seed": 1701}, "source_sha256": {"learned_transcriber.py": "old"}}
    candidate = {"config": {"seed": 1701, "onset_loss": "event_window_localized", "onset_pos_weight": 1.0, "initialization_checkpoint": "baseline.pt", "freeze_non_onset_parameters": True, "event_localization_coefficient": 0.10, "event_localization_temperature": 1.0}, "source_sha256": {"learned_transcriber.py": "new"}}

    assert _frozen_onset_v7_provenance_report(baseline, candidate)["unexpected_differences"] == []
    candidate["config"]["event_localization_coefficient"] = 0.2
    assert "candidate.event_localization_coefficient: expected 0.1, got 0.2" in _frozen_onset_v7_provenance_report(baseline, candidate)["unexpected_differences"]


def test_frozen_temporal_onset_v7_comparator_validates_the_isolated_onset_route(tmp_path: Path) -> None:
    baseline_checkpoint = tmp_path / "baseline-v7.pt"
    _seed(1701)
    baseline = MelodyTranscriber()
    torch.save({"state_dict": baseline.state_dict()}, baseline_checkpoint)

    config = TrainingConfig(
        onset_loss="event_window",
        onset_pos_weight=1.0,
        onset_head="temporal_conv64",
        initialization_checkpoint=str(baseline_checkpoint),
        freeze_non_onset_parameters=True,
    )
    _seed(1701)
    candidate = MelodyTranscriber(onset_head="temporal_conv64")
    optimizer = torch.optim.Adam(candidate.onset.parameters(), lr=config.learning_rate)
    provenance = _fresh_prerequisites(
        manifest={"fit_keys": [], "train_dev_keys": [], "valid_eval_keys": []},
        config=config,
        model=candidate,
        optimizer=optimizer,
        initial_rng_state_hashes=_rng_state_hashes(),
    )
    provenance["optimizer"]["parameter_names"] = [
        "onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"
    ]

    report = _frozen_temporal_onset_v7_provenance_report(
        baseline_checkpoint=baseline_checkpoint,
        candidate_provenance=provenance,
    )

    assert report["unexpected_differences"] == []
    assert report["architecture"] == {
        "layers": ["Conv1d(192, 64, kernel_size=(5,), stride=(1,), padding=(2,))", "GELU(approximate='none')", "Conv1d(64, 1, kernel_size=(1,), stride=(1,))"],
        "parameter_count": 61569,
    }
    assert report["checkpoint_key_delta"] == {
        "missing": ["onset.0.bias", "onset.0.weight", "onset.2.bias", "onset.2.weight"],
        "unexpected": ["onset.bias", "onset.weight"],
    }
    assert report["optimizer_parameter_names"] == ["onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"]
    assert report["parameter_arithmetic"] == {
        "conv_192_to_64_k5": 61504,
        "conv_64_to_1_k1": 65,
        "total": 61569,
    }
    assert report["deterministic_initialization"]["seed"] == 1701
    assert report["deterministic_initialization"]["matches_second_initialization"] is True
    assert set(report["deterministic_initialization"]["temporal_onset_tensor_hashes"]) == {
        "onset.0.weight", "onset.0.bias", "onset.2.weight", "onset.2.bias"
    }
    assert report["pitch_equivalence"] == {"shared_pitch_tensor_hashes_match": True}


def test_frozen_temporal_onset_v7_phase_is_wired_to_the_fresh_repro_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    def fake_fresh_onset_repro(**kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr("app.learned_transcriber.fresh_onset_repro", fake_fresh_onset_repro)

    assert main([
        "fresh-onset-repro",
        "--data-root", str(tmp_path),
        "--phase", "frozen-temporal-onset-v7",
    ]) == 0

    assert captured == {
        "data_root": tmp_path,
        "artifact_root": Path("/app/data/benchmarks/humtrans/learned"),
        "phase": "frozen-temporal-onset-v7",
        "epochs": 8,
    }


def test_event_bootstrap_ci_is_seeded_and_bounded() -> None:
    recordings = [
        {"matched": 2, "missed": 1, "false_positives": 1},
        {"matched": 1, "missed": 2, "false_positives": 2},
    ]

    result = _bootstrap_event_f1_ci(recordings, replicates=20)

    assert result["seed"] == 1701
    assert result["replicates"] == 20
    assert 0.0 <= result["lower_95"] <= result["upper_95"] <= 1.0


def test_event_windows_assign_each_frame_once_and_truncate_neighbours() -> None:
    windows, metadata = build_event_windows(30, [10, 12])

    assert windows == (tuple(range(0, 12)), tuple(range(12, 23)))
    assert metadata["event_count"] == 2
    assert metadata["neighbor_truncated_window_count"] == 2


def test_event_window_loss_has_one_length_normalized_positive_term_per_event() -> None:
    logits = torch.zeros(5)
    config = TrainingConfig(onset_loss="event_window", onset_pos_weight=1.0)

    loss, terms = _event_window_onset_loss(logits, ((0, 1, 2),), config)

    assert float(terms["positive"]) == pytest.approx(float(torch.nn.functional.softplus(torch.tensor(0.0))))
    assert float(terms["negative"]) == pytest.approx(float(torch.nn.functional.softplus(torch.tensor(0.0))))
    assert float(loss) == pytest.approx(float(terms["total"]))


def test_v6_preflight_requires_an_immutable_image_digest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("FRESH_REPRO_IMAGE_DIGEST", raising=False)

    with pytest.raises(ValueError, match="FRESH_REPRO_IMAGE_DIGEST"):
        _v6_preflight(tmp_path, TrainingConfig())


def test_decoder_is_deterministic_monophonic_and_splits_repeated_attacks() -> None:
    pitches = torch.full((8, CLASS_COUNT), -10.0)
    pitches[:4, 60 - LOW_MIDI + 1] = 10.0
    pitches[4:, 64 - LOW_MIDI + 1] = 10.0
    onsets = torch.tensor([-10.0, -10.0, -10.0, 10.0, -10.0, -10.0, -10.0, -10.0])

    notes = _decode(pitches, onsets)

    assert [(note.pitch, note.start, note.end) for note in notes] == [
        (60.0, 0.0, 0.03),
        (60.0, 0.03, 0.04),
        (64.0, 0.04, 0.08),
    ]
    assert all(left.end <= right.start for left, right in zip(notes, notes[1:]))


def test_train_only_manifest_is_seeded_disjoint_and_has_fixed_split_sizes() -> None:
    train_keys = [f"train-{index:03d}" for index in range(700)]
    valid_keys = [f"valid-{index:03d}" for index in range(128)]

    first = build_experiment_manifest(train_keys, valid_keys, seed=17)
    second = build_experiment_manifest(train_keys, valid_keys, seed=17)

    assert first == second
    assert len(first["fit_keys"]) == 512
    assert len(first["train_dev_keys"]) == 128
    assert len(first["valid_eval_keys"]) == 128
    assert not set(first["fit_keys"]) & set(first["train_dev_keys"])
    assert set(first["fit_keys"]) | set(first["train_dev_keys"]) <= set(train_keys)
    assert set(first["valid_eval_keys"]) <= set(valid_keys)
    assert first["selection_split"] == "TRAIN-dev"
    assert first["final_evaluation_split"] == "VALID"


def test_decoder_uses_fixed_local_peak_suppression() -> None:
    pitches = torch.full((8, CLASS_COUNT), -10.0)
    pitches[:, 60 - LOW_MIDI + 1] = 10.0
    # Frame 3 is above threshold but is suppressed by the stronger frame-4 peak.
    onsets = torch.tensor([-10.0, -10.0, -10.0, 0.2, 2.0, -10.0, -10.0, -10.0])

    notes = _decode(pitches, onsets)

    assert [(note.start, note.end) for note in notes] == [(0.0, 0.04), (0.04, 0.08)]


@pytest.mark.parametrize(
    ("attack_logits", "boundaries"),
    [
        # A flat attack plateau is one event, including when it reaches EOF.
        ([2.0] * 12, [0.0, 0.04, 0.16]),
        # Ringing stays above threshold: select its strongest peak only.
        ([2.0, 0.2, 0.2, 0.2, 3.0, 0.2, 0.2, 0.2, 2.0, -10.0, -10.0, -10.0], [0.0, 0.08, 0.16]),
        # Distinct attacks separated by inactive evidence must still split.
        ([2.0, -10.0, -10.0, -10.0, 3.0, -10.0, -10.0, -10.0, 2.0, -10.0, -10.0, -10.0], [0.0, 0.04, 0.08, 0.12, 0.16]),
    ],
)
def test_decoder_emits_one_repeated_note_per_onset_activation(attack_logits, boundaries) -> None:
    pitches = torch.full((16, CLASS_COUNT), -10.0)
    pitches[:, 60 - LOW_MIDI + 1] = 10.0
    onsets = torch.tensor([-10.0] * 4 + attack_logits)

    notes = _decode(pitches, onsets)

    assert [(note.pitch, note.start, note.end) for note in notes] == [
        (60.0, start, end) for start, end in zip(boundaries, boundaries[1:])
    ]


def test_transcribe_uses_checkpoint_and_audio_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "candidate.pt"
    model = MelodyTranscriber(hidden_size=4)
    torch.save(
        {
            "model_version": MODEL_VERSION,
            "dataset_revision": "c3c8504280cbdef0f00bb8119f16f034bea2bd9f",
            "training_config": {"hidden_size": 4},
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    monkeypatch.setattr("app.learned_transcriber._features", lambda _path: np.zeros((4, 80), dtype=np.float32))

    notes, duration, config = transcribe(
        HumTransItem("audio-only", "VALID", tmp_path / "audio.wav", tmp_path / "reference.mid"),
        checkpoint,
    )

    assert duration == 0.04
    assert isinstance(notes, tuple)
    assert config["checkpoint_sha256"]


def test_local_infer_writes_portable_artifacts_without_constructing_humtrans_dataset(
    frozen_temporal_checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    audio = tmp_path / "humming.wav"
    audio.write_bytes(b"local audio fixture")
    monkeypatch.setattr("app.learned_transcriber._features", lambda _path: np.zeros((4, 80), dtype=np.float32))
    monkeypatch.setattr(
        "app.learned_transcriber.HumTransDataset",
        lambda *_: (_ for _ in ()).throw(AssertionError("local inference must not construct HumTransDataset")),
    )

    assert main([
        "local-infer",
        "--audio", str(audio),
        "--checkpoint", str(frozen_temporal_checkpoint),
        "--output", str(tmp_path / "output"),
    ]) == 0
    result = json.loads(capsys.readouterr().out)

    assert result["schema_version"] == "melody-transcriber-local-infer/1"
    assert result["checkpoint_sha256"] == hashlib.sha256(frozen_temporal_checkpoint.read_bytes()).hexdigest()
    metadata = json.loads((tmp_path / "output" / "metadata.json").read_text())
    # The historical fixture says threshold=0.1. Report the decoder actually
    # used for these artifacts, rather than copying old checkpoint metadata.
    assert metadata["decoder"]["threshold"] == 0.5
    assert metadata["decoder"]["version"] == "onset-protected-stability/3"
    assert result["architecture"] == "temporal_conv64"
    assert result["note_count"] >= 0
    for name in ("original_audio", "normalized_audio", "timeline", "midi", "rendered_melody", "metadata"):
        assert Path(result["artifacts"][name]).is_file()
    assert json.loads(Path(result["artifacts"]["timeline"]).read_text(encoding="utf-8"))["notes"] == result["notes"]


def test_local_infer_rejects_a_non_temporal_checkpoint(historical_linear_checkpoint: Path, tmp_path: Path) -> None:
    audio = tmp_path / "humming.wav"
    audio.write_bytes(b"local audio fixture")

    with pytest.raises(ValueError, match="temporal_conv64"):
        main([
            "local-infer",
            "--audio", str(audio),
            "--checkpoint", str(historical_linear_checkpoint),
            "--output", str(tmp_path / "output"),
        ])


def test_ordered_pitch_metric_distinguishes_perfect_and_wrong_sequences() -> None:
    reference = (NoteEvent(60, 0.0, 0.1), NoteEvent(64, 0.1, 0.2))

    assert melody_identity_metrics(reference, reference).ordered_pitch.f1 == 1.0
    assert melody_identity_metrics(reference, (NoteEvent(67, 0.0, 0.2),)).ordered_pitch.f1 == 0.0


def test_forward_stages_preserve_per_timestep_gru_outputs() -> None:
    model = MelodyTranscriber(hidden_size=4)
    features = torch.zeros((1, 3, 80))
    features[0, 1, 10] = 1.0

    stages = model.forward_stages(features)

    assert model.sequence.batch_first is True
    assert stages["conv_input"].shape == (1, 80, 3)
    assert stages["conv_output"].shape == (1, 3, 4)
    assert stages["gru_output"].shape == (1, 3, 8)
    assert stages["pitch_logits"].shape == (1, 3, CLASS_COUNT)
    assert not torch.equal(stages["gru_output"][:, 0], stages["gru_output"][:, 1])


def test_onset_balance_and_pos_weight_use_only_labeled_frames() -> None:
    balance = _onset_balance([
        np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
    ])

    assert balance["global"] == {"positive_frames": 2, "total_frames": 6, "prevalence": pytest.approx(1 / 3)}
    assert balance["per_record_prevalence_quantiles"] == {"p10": pytest.approx(0.05), "p50": pytest.approx(0.25), "p90": pytest.approx(0.45)}
    assert _onset_pos_weight(balance["global"]) == pytest.approx(2.0)
    assert _onset_pos_weight({"positive_frames": 0, "total_frames": 10, "prevalence": 0.0}) == 1.0


def test_weighted_onset_uses_the_requested_positive_class_weight() -> None:
    logits = torch.tensor([-2.0, 0.0, 2.0])
    targets = torch.tensor([0.0, 1.0, 1.0])

    loss = _onset_bce_loss(logits, targets, pos_weight=10.0)

    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=torch.tensor(10.0),
    )
    assert float(loss) == pytest.approx(float(expected))
    assert TrainingConfig().onset_pos_weight == 1.0


def test_bakeoff_objectives_define_only_their_onset_target_or_loss_variant() -> None:
    configs = bakeoff_objective_configs()

    assert configs == {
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


def test_soft_bakeoff_target_is_centered_clipped_and_uses_the_documented_shape() -> None:
    assert build_onset_target(7, [0, 4], target_kind="soft_centered_5_frame").tolist() == pytest.approx(
        [1.0, 0.5, 0.2, 0.5, 1.0, 0.5, 0.2]
    )
    assert build_onset_target(7, [0, 4], target_kind="hard_3_frame").tolist() == [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("kind", ["hard_3_frame", "soft_centered_5_frame", "soft_triangular_100ms"])
def test_onset_targets_do_not_leak_out_of_recording_attacks_into_audio(kind) -> None:
    target = build_onset_target(10, [-4, -1, 10, 12], target_kind=kind)

    assert not target.any()


def test_single_frame_targets_preserve_separate_attacks_without_plateaus() -> None:
    target = build_onset_target(10, [-1, 0, 3, 3, 5, 9, 10], target_kind="single_frame")

    assert target.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def test_training_targets_clip_note_activity_without_inventing_an_attack(tmp_path: Path) -> None:
    from app.humtrans_dataset import HumTransDataset

    (tmp_path / "train_valid_test_keys.json").write_text(json.dumps({"TRAIN": ["clip"], "VALID": [], "TEST": []}))
    midi_path = tmp_path / "midi" / "midi_data" / "clip.mid"
    midi_path.parent.mkdir(parents=True)
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(0)
    # After -0.2 s alignment: entirely before audio; carry-in; then two
    # same-pitch attacks. The last note begins beyond this 0.2 s excerpt.
    for pitch, start, end in [(60, 0.0, 0.1), (62, 0.15, 0.24), (64, 0.26, 0.29), (64, 0.32, 0.36), (65, 0.42, 0.5)]:
        instrument.notes.append(pretty_midi.Note(90, pitch, start, end))
    midi.instruments.append(instrument)
    midi.write(str(midi_path))
    alignment = tmp_path / "train_alignment" / "clip.json"
    alignment.parent.mkdir()
    alignment.write_text(json.dumps({"split": "TRAIN", "key": "clip", "status": "usable", "activity_alignment": {"reference_shift_seconds": -0.2}}))
    dataset = HumTransDataset(tmp_path)
    item = next(dataset.iter_items("TRAIN"))

    pitch, onset = _target(dataset, item, 20, tmp_path)

    assert np.flatnonzero(onset).tolist() == [6, 7, 8, 12, 13, 14]
    assert pitch[:4].tolist() == [62 - LOW_MIDI + 1] * 4
    assert pitch[4:6].tolist() == [0, 0]
    events, excluded = canonical_effective_events(dataset, item, 20, tmp_path)
    assert [event["frame"] for event in events] == [6, 12]
    assert [event["exclusion_reason"] for event in excluded] == [
        "aligned_onset_before_audio", "aligned_onset_before_audio", "aligned_onset_outside_audio_end",
    ]
    # If all notes ended before the clip, even frame zero must remain silence.
    metadata = json.loads(alignment.read_text())
    metadata["activity_alignment"]["reference_shift_seconds"] = -0.6
    alignment.write_text(json.dumps(metadata))
    pitch, onset = _target(dataset, item, 20, tmp_path)
    assert not pitch.any()
    assert not onset.any()


def test_single_frame_recipe_rejects_losses_that_ignore_its_targets(tmp_path: Path) -> None:
    from app.learned_transcriber import train

    with pytest.raises(ValueError, match="ignore frame targets"):
        train(data_root=tmp_path, config=TrainingConfig(onset_target_kind="single_frame", onset_loss="event_window"))


def test_tolerance_aware_target_is_triangular_clipped_and_uses_max_overlap() -> None:
    target = build_onset_target(21, [9, 11], target_kind="soft_triangular_100ms")

    assert target.tolist() == pytest.approx([
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.9,
        1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1,
    ])
    assert float(target.min()) >= 0.0
    assert float(target.max()) <= 1.0


def test_weighted_bce_accepts_tolerance_aware_soft_targets() -> None:
    logits = torch.tensor([-2.0, 0.0, 2.0])
    targets = torch.tensor([0.1, 1.0, 0.9])

    loss = _onset_bce_loss(logits, targets, pos_weight=10.0)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=torch.tensor(10.0))

    assert float(loss) == pytest.approx(float(expected))


def test_focal_bakeoff_loss_uses_documented_alpha_and_gamma() -> None:
    logits = torch.tensor([-1.0, 1.0])
    targets = torch.tensor([0.0, 1.0])

    loss = _focal_onset_loss(logits, targets, alpha=0.25, gamma=2.0)

    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    probability_of_target = targets * probabilities + (1 - targets) * (1 - probabilities)
    alpha_of_target = targets * 0.25 + (1 - targets) * 0.75
    expected = (alpha_of_target * (1 - probability_of_target) ** 2 * bce).mean()
    assert float(loss) == pytest.approx(float(expected))


@pytest.mark.parametrize("target_kind", ["hard_3_frame", "single_frame"])
def test_weighted_onset_command_forces_weight_ten_and_does_not_evaluate_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_kind: str
) -> None:
    captured = {}

    def fake_train(**kwargs):
        captured.update(kwargs)
        return tmp_path / "weighted.pt"

    monkeypatch.setattr("app.learned_transcriber.train", fake_train)

    assert main([
        "train-weighted-onset",
        "--data-root",
        str(tmp_path),
        "--epochs",
        "24",
        "--run-name",
        "fresh-clean",
        "--onset-target-kind",
        target_kind,
    ]) == 0

    assert captured["config"] == TrainingConfig(epochs=24, onset_pos_weight=10.0, run_name="fresh-clean", onset_target_kind=target_kind)
    assert captured["evaluate_valid"] is False


def test_onset_objective_bakeoff_command_uses_train_only_default_epoch_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    def fake_bakeoff(**kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr("app.learned_transcriber.onset_objective_bakeoff", fake_bakeoff)

    assert main(["onset-objective-bakeoff", "--data-root", str(tmp_path)]) == 0

    assert captured == {"data_root": tmp_path, "artifact_root": Path("/app/data/benchmarks/humtrans/learned"), "epochs": 8}


def test_weighted_onset_persists_train_dev_checkpoint_for_each_requested_metric() -> None:
    specs = weighted_onset_checkpoint_specs("melody-transcriber-1-weighted-onset-train-dev")

    assert specs == {
        "onset_pr_auc": {
            "filename": "melody-transcriber-1-weighted-onset-train-dev-best-onset-pr-auc.pt",
            "metric": "TRAIN-dev onset.pr_auc",
        },
        "decoded_f1": {
            "filename": "melody-transcriber-1-weighted-onset-train-dev-best-decoded-f1.pt",
            "metric": "TRAIN-dev decoded_ordered_pitch_f1",
        },
        "joint": {
            "filename": "melody-transcriber-1-weighted-onset-train-dev-best-joint-min-pitch-accuracy-onset-f1.pt",
            "metric": "min(TRAIN-dev pitch_frame_accuracy, TRAIN-dev onset.f1)",
        },
    }


def test_weighted_history_comparison_accepts_matching_epoch_metrics() -> None:
    history = {
        "epochs": [
            {
                "epoch": 1,
                "fit": {"loss": 1.2},
                "train_dev": {"pitch_frame_accuracy": 0.4, "onset": {"f1": 0.3}},
                "selection_metric": 0.3,
                "selection_metrics": {"joint": 0.3},
                "learning_rate": 0.001,
            }
        ]
    }

    assert compare_weighted_epoch_metrics(history, history) == []


def test_weighted_history_comparison_reports_a_changed_numeric_metric() -> None:
    expected = {
        "epochs": [
            {
                "epoch": 1,
                "fit": {"loss": 1.2},
                "train_dev": {"pitch_frame_accuracy": 0.4, "onset": {"f1": 0.3}},
                "selection_metric": 0.3,
                "selection_metrics": {"joint": 0.3},
                "learning_rate": 0.001,
            }
        ]
    }
    actual = {
        "epochs": [
            {
                **expected["epochs"][0],
                "train_dev": {"pitch_frame_accuracy": 0.4, "onset": {"f1": 0.31}},
            }
        ]
    }

    differences = compare_weighted_epoch_metrics(expected, actual)

    assert differences == ["epoch 1 train_dev.onset.f1: expected 0.3, got 0.31"]


def test_fresh_repro_comparison_is_recursive_tolerant_and_ignores_timing() -> None:
    expected = {
        "prerequisites": {"manifest_sha256": "same"},
        "epochs": [{"epoch": 1, "fit": {"loss": 1.0}, "runtime_seconds": 1.0}],
        "final_state_tensor_hashes": {"pitch.weight": "abc"},
    }
    actual = {
        "prerequisites": {"manifest_sha256": "same"},
        "epochs": [{"epoch": 1, "fit": {"loss": 1.0 + 5e-13}, "runtime_seconds": 99.0}],
        "final_state_tensor_hashes": {"pitch.weight": "abc"},
    }

    assert compare_fresh_repro_artifacts(expected, actual) == []

    actual["epochs"][0]["fit"]["loss"] = 1.0 + 2e-12
    actual["final_state_tensor_hashes"]["pitch.weight"] = "changed"

    assert compare_fresh_repro_artifacts(expected, actual) == [
        "epochs[0].fit.loss: expected 1.0, got 1.000000000002",
        "final_state_tensor_hashes.pitch.weight: expected 'abc', got 'changed'",
    ]


def test_fresh_repro_canonicalizes_nested_optimizer_tuples_for_json_baseline_comparison() -> None:
    class TupleOptimizer:
        def state_dict(self):
            return {
                "state": {},
                "param_groups": (
                    {"lr": 0.001, "betas": (0.9, 0.999)},
                ),
            }

    prerequisites = _fresh_prerequisites(
        manifest={"valid_eval_keys": [], "fit_keys": [], "train_dev_keys": []},
        config=TrainingConfig(hidden_size=4),
        model=MelodyTranscriber(hidden_size=4),
        optimizer=TupleOptimizer(),
    )
    json_baseline = json.loads(json.dumps(prerequisites, sort_keys=True))
    raw_runtime = {
        **prerequisites,
        "optimizer": {
            **prerequisites["optimizer"],
            "param_groups": ({"betas": (0.9, 0.999), "lr": 0.001},),
        },
    }

    assert prerequisites["optimizer"]["param_groups"] == [{"betas": [0.9, 0.999], "lr": 0.001}]
    assert compare_fresh_repro_artifacts(
        {"prerequisites": json_baseline, "epochs": [], "final_state_tensor_hashes": {}},
        {"prerequisites": raw_runtime, "epochs": [], "final_state_tensor_hashes": {}},
    ) == []

    raw_runtime["optimizer"]["param_groups"][0]["betas"] = (0.9, 0.998)

    assert compare_fresh_repro_artifacts(
        {"prerequisites": json_baseline, "epochs": [], "final_state_tensor_hashes": {}},
        {"prerequisites": raw_runtime, "epochs": [], "final_state_tensor_hashes": {}},
    ) == ["prerequisites.optimizer.param_groups[0].betas[1]: expected 0.999, got 0.998"]


def test_fresh_repro_focal_is_corrected_and_has_no_positive_weight() -> None:
    config = fresh_repro_config("focal-v2", epochs=8)

    assert config.onset_loss == "focal"
    assert config.focal_alpha == 0.75
    assert config.focal_gamma == 2.0
    assert config.onset_pos_weight == 1.0


def test_fresh_repro_weighted_baseline_v2_uses_pos_weight_ten() -> None:
    config = fresh_repro_config("baseline-a-v2", epochs=8)

    assert config.onset_loss == "weighted_bce"
    assert config.onset_target_kind == "hard_3_frame"
    assert config.onset_pos_weight == 10.0


def test_tensor_state_hashes_are_sorted_and_include_tensor_identity() -> None:
    state = {
        "z": torch.tensor([1], dtype=torch.int64),
        "a": torch.tensor([1.0], dtype=torch.float32),
    }

    hashes = tensor_state_hashes(state)

    assert list(hashes) == ["a", "z"]
    assert hashes["a"] != hashes["z"]


def test_onset_threshold_sweep_command_uses_optional_frozen_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    def fake_sweep(**kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr("app.learned_transcriber.onset_threshold_sweep", fake_sweep, raising=False)

    checkpoint = tmp_path / "weighted.pt"
    assert main([
        "onset-threshold-sweep",
        "--data-root", str(tmp_path),
        "--artifact-root", str(tmp_path / "artifacts"),
        "--checkpoint", str(checkpoint),
    ]) == 0

    assert captured == {
        "data_root": tmp_path,
        "artifact_root": tmp_path / "artifacts",
        "checkpoint": checkpoint,
    }


@pytest.mark.parametrize('short_note_has_attack', [False, True])
def test_pitch_stability_preserves_repeats_silence_and_supported_short_notes(short_note_has_attack):
    midi = [60]*4 + [62] + [60]*7 + [64]*4 + [None] + [60]*2
    pitches = torch.full((len(midi), CLASS_COUNT), -10.)
    for index, pitch in enumerate(midi):
        pitches[index, 0 if pitch is None else pitch-LOW_MIDI+1] = 10.
    onsets = torch.full((len(midi),), -10.)
    onsets[8] = 10.
    if short_note_has_attack:
        onsets[4] = 10.
    notes = _decode(pitches, onsets)
    expected = ([(60.,0.,.04),(62.,.04,.05),(60.,.05,.08)] if short_note_has_attack
                else [(60.,0.,.08)])
    expected += [(60.,.08,.12),(64.,.12,.16),(60.,.17,.19)]
    assert [(n.pitch,n.start,n.end) for n in notes] == expected


@pytest.mark.parametrize(("advantage", "attack", "keeps_change"), [(0.2, False, False), (2.0, False, True), (0.2, True, True)])
def test_pitch_confidence_requires_evidence_but_exempts_onset_supported_changes(advantage, attack, keeps_change):
    pitches = torch.full((12, CLASS_COUNT), -10.)
    old, new = 60-LOW_MIDI+1, 62-LOW_MIDI+1
    pitches[:,old] = 5.
    pitches[4:8,new] = 5.+advantage
    onsets = torch.full((12,), -10.)
    onsets[4 if attack else 10] = 10.
    notes = _decode(pitches, onsets, pitch_change_logit_margin=1.0986122886681098)
    if keeps_change:
        assert [(n.pitch,n.start,n.end) for n in notes][:2] == [(60.,0.,.04),(62.,.04,.08)]
    else:
        assert [(n.pitch,n.start,n.end) for n in notes] == [(60.,0.,.10),(60.,.10,.12)]
