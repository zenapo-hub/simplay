import base64
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pretty_midi

from app.models import (
    ChordEvent,
    ChordOption,
    DetectedNote,
    HarmonizationRequest,
    HarmonizationResponse,
    KeyCandidate,
    KeyMetadata,
    MidiTranscription,
)

PITCH_CLASS_NAMES = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}


@dataclass(frozen=True)
class Triad:
    degree: int
    roman: str
    root: int
    quality: str
    pitch_classes: tuple[int, int, int]


def _key_candidates(notes: list[DetectedNote]) -> list[KeyCandidate]:
    ordered = sorted(notes, key=lambda note: (note.start_seconds, note.end_seconds, note.pitch))
    evidence = [0.0] * 12
    for note in notes:
        evidence[note.pitch % 12] += max(note.end_seconds - note.start_seconds, 0.001)
    total = sum(evidence)
    first = ordered[0].pitch % 12
    last = ordered[-1].pitch % 12
    candidates = []
    for tonic in range(12):
        for mode in ("major", "minor"):
            scale = {(tonic + interval) % 12 for interval in SCALES[mode]}
            third = (tonic + (4 if mode == "major" else 3)) % 12
            fifth = (tonic + 7) % 12
            diatonic = sum(evidence[pitch_class] for pitch_class in scale) / total
            triad = (evidence[tonic] + evidence[third] + evidence[fifth]) / total
            boundary = 0.10 * (first == tonic) + 0.06 * (last == tonic)
            score = 100 * (0.68 * diatonic + 0.26 * triad + boundary)
            candidates.append(
                KeyCandidate(
                    tonic_pitch_class=tonic,
                    tonic_name=PITCH_CLASS_NAMES[tonic],
                    mode=mode,
                    score=round(min(100, score), 3),
                )
            )
    return sorted(
        candidates,
        key=lambda candidate: (
            -candidate.score,
            candidate.tonic_pitch_class != first,
            candidate.mode != "major",
            (candidate.tonic_pitch_class - first) % 12,
        ),
    )


def _triads(key: KeyCandidate, melody_pitch_classes: set[int]) -> list[Triad]:
    if key.mode == "major":
        qualities = ("major", "minor", "minor", "major", "major", "minor", "diminished")
        romans = ("I", "ii", "iii", "IV", "V", "vi", "vii°")
    else:
        qualities = ("minor", "diminished", "major", "minor", "major", "major", "major")
        romans = ("i", "ii°", "III", "iv", "V", "VI", "VII")
    result = []
    for degree, (interval, quality, roman) in enumerate(
        zip(SCALES[key.mode], qualities, romans, strict=True)
    ):
        root = (key.tonic_pitch_class + interval) % 12
        offsets = (0, 4, 7) if quality == "major" else (0, 3, 7)
        if quality == "diminished":
            offsets = (0, 3, 6)
        result.append(
            Triad(
                degree=degree,
                roman=roman,
                root=root,
                quality=quality,
                pitch_classes=tuple((root + offset) % 12 for offset in offsets),
            )
        )
    scale = {(key.tonic_pitch_class + interval) % 12 for interval in SCALES[key.mode]}
    chromatic_pitch_classes = sorted(
        melody_pitch_classes - scale,
        key=lambda pitch_class: (pitch_class - key.tonic_pitch_class) % 12,
    )
    for pitch_class in chromatic_pitch_classes:
        for quality, offsets in (("major", (0, 4, 7)), ("minor", (0, 3, 7))):
            result.append(
                Triad(
                    degree=len(result),
                    roman="chromatic",
                    root=pitch_class,
                    quality=quality,
                    pitch_classes=tuple((pitch_class + offset) % 12 for offset in offsets),
                )
            )
    return result


def _segments(notes: list[DetectedNote]) -> list[tuple[float, float]]:
    ordered = sorted(notes, key=lambda note: (note.start_seconds, note.end_seconds, note.pitch))
    start = ordered[0].start_seconds
    end = max(note.end_seconds for note in ordered)
    safe_onsets = [
        onset
        for onset in sorted({note.start_seconds for note in ordered if note.start_seconds > start})
        if not any(note.start_seconds < onset < note.end_seconds for note in ordered)
    ]
    # Meter is intentionally unknown in POC #2. Use at most four evenly spaced,
    # note-safe regions rather than following every fast passing note with a chord.
    segment_count = min(4, len(safe_onsets) + 1, max(1, round((end - start) / 0.75)))
    selected_onsets: list[float] = []
    remaining = safe_onsets.copy()
    for index in range(1, segment_count):
        target = start + (end - start) * index / segment_count
        if not remaining:
            break
        onset = min(remaining, key=lambda value: (abs(value - target), value))
        selected_onsets.append(onset)
        remaining = [value for value in remaining if value > onset]
    boundaries = [start, *sorted(set(selected_onsets)), end]
    return [
        (left, right)
        for left, right in zip(boundaries, boundaries[1:])
        if right > left
    ]


def _segment_evidence(
    notes: list[DetectedNote], start: float, end: float
) -> dict[int, float]:
    evidence: dict[int, float] = {}
    for note in notes:
        overlap = max(0.0, min(end, note.end_seconds) - max(start, note.start_seconds))
        if overlap:
            evidence[note.pitch % 12] = evidence.get(note.pitch % 12, 0.0) + overlap
    return evidence


def _local_score(triad: Triad, evidence: dict[int, float], scale: set[int]) -> float:
    total = sum(evidence.values())
    if not total:
        return 35.0
    chord_tones = sum(weight for pitch, weight in evidence.items() if pitch in triad.pitch_classes)
    diatonic = sum(weight for pitch, weight in evidence.items() if pitch in scale)
    clashes = sum(
        weight
        for pitch, weight in evidence.items()
        if pitch not in triad.pitch_classes
        and any((pitch - chord_pitch) % 12 in (1, 11) for chord_pitch in triad.pitch_classes)
    )
    return 70 * chord_tones / total + 25 * diatonic / total - 25 * clashes / total


def _transition_score(previous: Triad | None, current: Triad) -> float:
    if previous is None:
        return 4 if current.degree in (0, 5) else 0
    if previous.degree == 4 and current.degree == 0:
        return 14
    if (previous.degree, current.degree) in {(1, 4), (3, 4), (5, 1)}:
        return 8
    if previous.degree == current.degree:
        return -4
    return 2


def _choose_progressions(
    triads: list[Triad],
    evidence_by_segment: list[dict[int, float]],
    scale: set[int],
) -> list[list[Triad]]:
    selected: list[tuple[Triad, ...]] = []
    style_degrees = (0, 5, 3)
    for option_index, style_degree in enumerate(style_degrees):
        beam: list[tuple[float, tuple[Triad, ...]]] = [(0.0, ())]
        for segment_index, evidence in enumerate(evidence_by_segment):
            expanded = []
            for path_score, path in beam:
                for triad in triads:
                    if (
                        option_index == 0
                        and segment_index == len(evidence_by_segment) - 1
                        and triad.degree != 0
                    ):
                        continue
                    expanded.append(
                        (
                            path_score
                            + _local_score(triad, evidence, scale)
                            + _transition_score(path[-1] if path else None, triad)
                            + (2.5 if triad.degree == style_degree else 0)
                            + (
                                10
                                if segment_index == len(evidence_by_segment) - 1
                                and triad.degree == 0
                                else 0
                            ),
                            (*path, triad),
                        )
                    )
            beam = sorted(
                expanded,
                key=lambda item: (
                    -item[0],
                    tuple(triad.degree for triad in item[1]),
                ),
            )[:128]
        chosen = next(path for _, path in beam if path not in selected)
        selected.append(chosen)
    return [list(path) for path in selected]


def _voiced_pitches(triad: Triad) -> list[int]:
    root = 48 + triad.root
    if root > 55:
        root -= 12
    intervals = (0, 4, 7) if triad.quality == "major" else (0, 3, 7)
    if triad.quality == "diminished":
        intervals = (0, 3, 6)
    return [root + interval for interval in intervals]


def _midi(events: list[ChordEvent], option_id: str) -> MidiTranscription:
    filename = f"harmony-{option_id}.mid"
    notes = [
        DetectedNote(
            name=pretty_midi.note_number_to_name(pitch),
            pitch=pitch,
            start_seconds=event.start_seconds,
            end_seconds=event.end_seconds,
            duration_seconds=event.end_seconds - event.start_seconds,
            velocity=72,
        )
        for event in events
        for pitch in event.pitches
    ]
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    instrument = pretty_midi.Instrument(
        program=pretty_midi.instrument_name_to_program("Electric Piano 1")
    )
    instrument.notes = [
        pretty_midi.Note(
            velocity=note.velocity,
            pitch=note.pitch,
            start=note.start_seconds,
            end=note.end_seconds,
        )
        for note in notes
    ]
    midi.instruments.append(instrument)
    with tempfile.TemporaryDirectory(prefix="myproducer-harmony-") as directory:
        path = Path(directory) / filename
        midi.write(str(path))
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return MidiTranscription(midi_filename=filename, midi_base64=encoded, notes=notes)


def _metrics(
    notes: list[DetectedNote], events: list[ChordEvent], scale: set[int]
) -> tuple[float, float]:
    total = chord_tones = compatibility = 0.0
    for event in events:
        chord_pitch_classes = {pitch % 12 for pitch in event.pitches}
        evidence = _segment_evidence(notes, event.start_seconds, event.end_seconds)
        for pitch_class, weight in evidence.items():
            total += weight
            if pitch_class in chord_pitch_classes:
                chord_tones += weight
                compatibility += weight
            elif pitch_class in scale:
                compatibility += 0.7 * weight
            else:
                compatibility += 0.25 * weight
            if pitch_class not in chord_pitch_classes and any(
                (pitch_class - chord_pitch) % 12 in (1, 11)
                for chord_pitch in chord_pitch_classes
            ):
                compatibility -= 0.2 * weight
    if not total:
        return 0.0, 0.0
    return (
        round(100 * chord_tones / total, 1),
        round(max(0, min(100, 100 * compatibility / total)), 1),
    )


def harmonize(request: HarmonizationRequest) -> HarmonizationResponse:
    source = [note.model_copy(deep=True) for note in request.notes]
    candidates = _key_candidates(source)
    key = candidates[0]
    triads = _triads(key, {note.pitch % 12 for note in source})
    scale = {(key.tonic_pitch_class + interval) % 12 for interval in SCALES[key.mode]}
    segments = _segments(source)
    evidence = [_segment_evidence(source, start, end) for start, end in segments]
    options = []
    names = ("Cadential", "Relative color", "Subdominant color")
    progressions = _choose_progressions(triads, evidence, scale)
    for option_index, (name, progression) in enumerate(zip(names, progressions, strict=True)):
        events = [
            ChordEvent(
                label=f"{PITCH_CLASS_NAMES[triad.root]} {triad.quality}",
                roman_numeral=triad.roman,
                start_seconds=start,
                end_seconds=end,
                root_pitch_class=triad.root,
                quality=triad.quality,
                pitches=_voiced_pitches(triad),
            )
            for (start, end), triad in zip(segments, progression, strict=True)
        ]
        coverage, compatibility = _metrics(source, events, scale)
        transition = sum(
            _transition_score(previous, current)
            for previous, current in zip(progression, progression[1:])
        ) / max(1, len(progression) - 1)
        score = round(max(0, min(100, 0.55 * coverage + 0.4 * compatibility + transition)), 1)
        option_id = f"option-{option_index + 1}"
        options.append(
            ChordOption(
                id=option_id,
                name=name,
                chords=events,
                harmony_midi=_midi(events, option_id),
                score=score,
                chord_tone_coverage=coverage,
                harmonic_compatibility=compatibility,
                explanation=(
                    f"In {key.tonic_name} {key.mode}, this path favors {name.lower()} "
                    "motion while rewarding melody chord tones and avoiding semitone clashes."
                ),
            )
        )
    return HarmonizationResponse(
        source_melody=source,
        key=KeyMetadata(selected=key, candidates=candidates[:5]),
        options=options,
    )
