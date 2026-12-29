import json
from pathlib import Path

import pretty_midi
import pytest

from app.humtrans_dataset import (
    HUMTRANS_AUDIO_ARCHIVE_SHA256,
    HUMTRANS_LICENSE,
    HUMTRANS_MIDI_ARCHIVE_SHA256,
    HUMTRANS_REVISION,
    HUMTRANS_SPLIT_SHA256,
    HumTransDataset,
    ReferenceNote,
)


def write_midi(path: Path, notes: list[tuple[int, float, float, int]]) -> None:
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.extend(
        pretty_midi.Note(velocity, pitch, onset, offset)
        for pitch, onset, offset, velocity in notes
    )
    midi.instruments.append(instrument)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def make_root(
    tmp_path: Path,
    splits: dict[str, list[str]] | None = None,
    notes: dict[str, list[tuple[int, float, float, int]]] | None = None,
) -> Path:
    splits = splits or {"TRAIN": ["train_b", "train_a"], "VALID": ["valid"], "TEST": ["test"]}
    (tmp_path / "train_valid_test_keys.json").write_text(json.dumps(splits))

    for key in dict.fromkeys(key for keys in splits.values() for key in keys):
        audio_path = tmp_path / "audio" / "wav_data_sync_with_midi" / f"{key}.wav"
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        audio_path.write_bytes(b"RIFF-fixture")
        write_midi(
            tmp_path / "midi" / "midi_data" / f"{key}.mid",
            (notes or {}).get(key, [(60, 0.0, 0.5, 90)]),
        )
    return tmp_path


def test_metadata_is_pinned_to_the_official_humtrans_release() -> None:
    assert HUMTRANS_REVISION == "c3c8504280cbdef0f00bb8119f16f034bea2bd9f"
    assert HUMTRANS_LICENSE == "CC-BY-NC-4.0"
    assert HUMTRANS_SPLIT_SHA256 == "dc3b3733fd5aeba16b935230036b9356c774d0ccb3fe12aa04ab91aa19855ab5"
    assert HUMTRANS_AUDIO_ARCHIVE_SHA256 == "ee2a9a4f24f8f988c55a17ee7fd55251be59d426d65b75ddd43a7571fcdab965"
    assert HUMTRANS_MIDI_ARCHIVE_SHA256 == "70577e9cca108b315df0348f9195891517434ccdc521a47714aa58dd629f1f43"


def test_official_splits_map_to_deterministic_fixture_paths(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    dataset = HumTransDataset(root)

    items = list(dataset.iter_items("TRAIN"))

    assert [item.key for item in items] == ["train_b", "train_a"]
    assert items[0].split == "TRAIN"
    assert items[0].audio_path == root / "audio/wav_data_sync_with_midi/train_b.wav"
    assert items[0].midi_path == root / "midi/midi_data/train_b.mid"
    assert dataset.summary() == dataset.summary()
    assert dataset.summary().split_counts == {"TRAIN": 2, "VALID": 1, "TEST": 1}
    assert dataset.summary().is_complete


def test_test_split_is_permanently_disabled(tmp_path: Path) -> None:
    dataset = HumTransDataset(make_root(tmp_path))

    with pytest.raises(PermissionError, match="disabled"):
        list(dataset.iter_items("TEST"))


def test_validation_reports_duplicate_missing_and_unlisted_files(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        {"TRAIN": ["shared", "missing"], "VALID": ["shared"], "TEST": []},
    )
    (root / "audio/wav_data_sync_with_midi/missing.wav").unlink()
    (root / "midi/midi_data/extra.mid").write_bytes(b"unlisted")

    summary = HumTransDataset(root).summary()

    assert not summary.is_complete
    assert {issue.kind for issue in summary.issues} == {
        "DUPLICATE_KEY",
        "MISSING_AUDIO",
        "UNLISTED_MIDI",
    }


def test_split_file_requires_exact_official_sections_and_string_keys(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "train_valid_test_keys.json").write_text(
        json.dumps({"TRAIN": ["train_a"], "VALID": [1], "DEV": [], "TEST": ["test"]})
    )

    with pytest.raises(ValueError, match="exactly TRAIN, VALID, and TEST"):
        HumTransDataset(root)


def test_validation_reports_unreadable_midi_without_discarding_the_item(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "midi/midi_data/train_a.mid").write_bytes(b"not midi")
    dataset = HumTransDataset(root)

    summary = dataset.summary()

    assert "UNREADABLE_MIDI" in {issue.kind for issue in summary.issues}
    assert "train_a" in {item.key for item in dataset.iter_items("TRAIN")}


def test_reference_notes_are_seconds_preserve_labels_and_sort_deterministically(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        notes={
            "train_b": [
                (67, 1.0, 1.5, 80),
                (64, 0.0, 0.5, 100),
                (60, 0.0, 0.5, 70),
            ]
        },
    )
    item = next(HumTransDataset(root).iter_items("TRAIN"))

    reference = HumTransDataset(root).load_reference(item)

    assert reference.notes == (
        ReferenceNote(pitch=60, onset_seconds=0.0, offset_seconds=0.5, velocity=70),
        ReferenceNote(pitch=64, onset_seconds=0.0, offset_seconds=0.5, velocity=100),
        ReferenceNote(pitch=67, onset_seconds=1.0, offset_seconds=1.5, velocity=80),
    )
    assert "NONMONOPHONIC" in {issue.kind for issue in reference.issues}


def test_reference_validation_reports_configured_pitch_range_without_rewriting_notes(
    tmp_path: Path,
) -> None:
    root = make_root(tmp_path, notes={"train_b": [(40, 0.0, 0.5, 91)]})
    dataset = HumTransDataset(root, pitch_range=(48, 84))
    item = next(dataset.iter_items("TRAIN"))

    reference = dataset.load_reference(item)

    assert reference.notes[0].pitch == 40
    assert "OUT_OF_RANGE_PITCH" in {issue.kind for issue in reference.issues}
