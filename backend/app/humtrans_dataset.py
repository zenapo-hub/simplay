from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Iterator, Mapping

import pretty_midi


HUMTRANS_REVISION = "c3c8504280cbdef0f00bb8119f16f034bea2bd9f"
HUMTRANS_LICENSE = "CC-BY-NC-4.0"
HUMTRANS_SPLIT_SHA256 = "dc3b3733fd5aeba16b935230036b9356c774d0ccb3fe12aa04ab91aa19855ab5"
HUMTRANS_AUDIO_ARCHIVE_SHA256 = "ee2a9a4f24f8f988c55a17ee7fd55251be59d426d65b75ddd43a7571fcdab965"
HUMTRANS_MIDI_ARCHIVE_SHA256 = "70577e9cca108b315df0348f9195891517434ccdc521a47714aa58dd629f1f43"

SPLITS = ("TRAIN", "VALID", "TEST")


@dataclass(frozen=True)
class HumTransItem:
    key: str
    split: str
    audio_path: Path
    midi_path: Path


@dataclass(frozen=True)
class ReferenceNote:
    pitch: int
    onset_seconds: float
    offset_seconds: float
    velocity: int


@dataclass(frozen=True)
class DatasetIssue:
    kind: str
    key: str | None
    split: str | None
    message: str


@dataclass(frozen=True)
class MidiReference:
    key: str
    notes: tuple[ReferenceNote, ...]
    issues: tuple[DatasetIssue, ...]


@dataclass(frozen=True)
class DatasetSummary:
    root: Path
    split_counts: Mapping[str, int]
    total_count: int
    issues: tuple[DatasetIssue, ...]

    @property
    def is_complete(self) -> bool:
        return not self.issues


class HumTransDataset:
    """Filesystem adapter for one extracted, pinned HumTrans release."""

    def __init__(
        self,
        root: str | Path,
        *,
        pitch_range: tuple[int, int] = (0, 127),
    ) -> None:
        self.root = Path(root)
        self.pitch_range = pitch_range
        if not 0 <= pitch_range[0] <= pitch_range[1] <= 127:
            raise ValueError("pitch_range must be within MIDI pitches 0 through 127")
        self._keys = self._read_splits()

    def iter_items(self, split: str) -> Iterator[HumTransItem]:
        split = split.upper()
        if split not in SPLITS:
            raise ValueError(f"Unknown HumTrans split: {split}")
        if split == "TEST":
            raise PermissionError("TEST iteration is disabled for POC #1.6")
        for key in self._keys[split]:
            yield self._item(key, split)

    def load_reference(self, item: HumTransItem) -> MidiReference:
        try:
            midi = pretty_midi.PrettyMIDI(str(item.midi_path))
        except Exception as error:
            issue = DatasetIssue(
                "UNREADABLE_MIDI",
                item.key,
                item.split,
                f"Could not read {item.midi_path}: {error}",
            )
            return MidiReference(item.key, (), (issue,))

        notes = tuple(
            sorted(
                (
                    ReferenceNote(
                        pitch=int(note.pitch),
                        onset_seconds=float(note.start),
                        offset_seconds=float(note.end),
                        velocity=int(note.velocity),
                    )
                    for instrument in midi.instruments
                    for note in instrument.notes
                ),
                key=lambda note: (
                    note.onset_seconds,
                    note.offset_seconds,
                    note.pitch,
                    note.velocity,
                ),
            )
        )
        return MidiReference(item.key, notes, tuple(self._note_issues(item, notes)))

    def summary(self) -> DatasetSummary:
        issues = self._filesystem_issues()
        # TEST labels remain unopened until a separately authorized final run.
        for split in ("TRAIN", "VALID"):
            for item in self.iter_items(split):
                if item.midi_path.is_file():
                    issues.extend(self.load_reference(item).issues)
        issues.sort(key=lambda issue: (issue.kind, issue.split or "", issue.key or "", issue.message))
        counts = {split: len(self._keys[split]) for split in SPLITS}
        return DatasetSummary(self.root, counts, sum(counts.values()), tuple(issues))

    def _read_splits(self) -> dict[str, tuple[str, ...]]:
        path = self.root / "train_valid_test_keys.json"
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read official HumTrans splits from {path}: {error}") from error
        if not isinstance(raw, dict) or set(raw) != set(SPLITS):
            raise ValueError("HumTrans split file must contain exactly TRAIN, VALID, and TEST")

        result: dict[str, tuple[str, ...]] = {}
        for split in SPLITS:
            keys = raw[split]
            if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
                raise ValueError(f"HumTrans {split} keys must be a list of strings")
            if any(not key or Path(key).name != key for key in keys):
                raise ValueError(f"HumTrans {split} contains an unsafe or empty key")
            result[split] = tuple(keys)
        return result

    def _item(self, key: str, split: str) -> HumTransItem:
        return HumTransItem(
            key=key,
            split=split,
            audio_path=self.root / "audio" / "wav_data_sync_with_midi" / f"{key}.wav",
            midi_path=self.root / "midi" / "midi_data" / f"{key}.mid",
        )

    def _filesystem_issues(self) -> list[DatasetIssue]:
        issues: list[DatasetIssue] = []
        occurrences: dict[str, list[str]] = {}
        for split in SPLITS:
            for key in self._keys[split]:
                occurrences.setdefault(key, []).append(split)
        for key, splits in occurrences.items():
            if len(splits) > 1:
                issues.append(
                    DatasetIssue(
                        "DUPLICATE_KEY",
                        key,
                        None,
                        f"Key occurs {len(splits)} times across: {', '.join(splits)}",
                    )
                )

        for split in SPLITS:
            for key in dict.fromkeys(self._keys[split]):
                item = self._item(key, split)
                if not item.audio_path.is_file():
                    issues.append(DatasetIssue("MISSING_AUDIO", key, split, str(item.audio_path)))
                if not item.midi_path.is_file():
                    issues.append(DatasetIssue("MISSING_MIDI", key, split, str(item.midi_path)))

        expected = set(occurrences)
        audio_dir = self.root / "audio" / "wav_data_sync_with_midi"
        midi_dir = self.root / "midi" / "midi_data"
        actual_audio = {path.stem for path in audio_dir.glob("*.wav")} if audio_dir.is_dir() else set()
        actual_midi = {path.stem for path in midi_dir.glob("*.mid")} if midi_dir.is_dir() else set()
        for key in sorted(actual_audio - expected):
            issues.append(DatasetIssue("UNLISTED_AUDIO", key, None, str(audio_dir / f"{key}.wav")))
        for key in sorted(actual_midi - expected):
            issues.append(DatasetIssue("UNLISTED_MIDI", key, None, str(midi_dir / f"{key}.mid")))
        return issues

    def _note_issues(
        self,
        item: HumTransItem,
        notes: tuple[ReferenceNote, ...],
    ) -> list[DatasetIssue]:
        issues: list[DatasetIssue] = []
        low, high = self.pitch_range
        malformed = any(
            not all(isfinite(value) for value in (note.onset_seconds, note.offset_seconds))
            or note.onset_seconds < 0
            or note.offset_seconds <= note.onset_seconds
            or not 0 <= note.pitch <= 127
            or not 1 <= note.velocity <= 127
            for note in notes
        )
        if malformed:
            issues.append(
                DatasetIssue(
                    "MALFORMED_NOTE",
                    item.key,
                    item.split,
                    "MIDI contains an invalid pitch, velocity, onset, or offset",
                )
            )
        if any(not low <= note.pitch <= high for note in notes):
            issues.append(
                DatasetIssue(
                    "OUT_OF_RANGE_PITCH",
                    item.key,
                    item.split,
                    f"MIDI pitch lies outside configured range {low}..{high}",
                )
            )

        latest_offset = float("-inf")
        nonmonophonic = False
        for note in notes:
            if note.onset_seconds < latest_offset:
                nonmonophonic = True
                break
            latest_offset = max(latest_offset, note.offset_seconds)
        if nonmonophonic:
            issues.append(
                DatasetIssue(
                    "NONMONOPHONIC",
                    item.key,
                    item.split,
                    "Reference MIDI contains overlapping notes",
                )
            )
        return issues
