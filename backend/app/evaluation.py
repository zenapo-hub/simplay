import base64
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mir_eval
import numpy as np
import pretty_midi

from app.models import (
    AlignmentEntry,
    DetectedNote,
    EvaluationMetrics,
    EvaluationWeights,
    MidiTranscription,
    MirEvalMetrics,
    OctaveDiagnostic,
    ReferenceMelody,
    SegmentationIssue,
)
from app.note_timeline import validate_monophonic_notes


@dataclass(frozen=True)
class EvaluationDetails:
    metrics: EvaluationMetrics
    alignment: list[AlignmentEntry]
    segmentation_issues: list[SegmentationIssue]
    octave_diagnostics: list[OctaveDiagnostic]


def evaluation_weights_from_environment() -> EvaluationWeights:
    defaults = EvaluationWeights()
    return EvaluationWeights(
        interval=float(os.getenv("EVAL_WEIGHT_INTERVAL", defaults.interval)),
        normalized_pitch=float(os.getenv("EVAL_WEIGHT_NORMALIZED_PITCH", defaults.normalized_pitch)),
        sequence=float(os.getenv("EVAL_WEIGHT_SEQUENCE", defaults.sequence)),
        segmentation=float(os.getenv("EVAL_WEIGHT_SEGMENTATION", defaults.segmentation)),
        duration=float(os.getenv("EVAL_WEIGHT_DURATION", defaults.duration)),
    )


def _pitch_cost(reference_pitch: int, detected_pitch: int, transposition: int) -> float:
    error = abs((detected_pitch - transposition) - reference_pitch)
    return min(1, error / 3)


def _align(
    reference: list[int], detected: list[int], transposition: int
) -> tuple[float, list[AlignmentEntry]]:
    rows = len(reference) + 1
    columns = len(detected) + 1
    costs = [[0.0] * columns for _ in range(rows)]
    moves = [[""] * columns for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = float(row)
        moves[row][0] = "delete"
    for column in range(1, columns):
        costs[0][column] = float(column)
        moves[0][column] = "insert"

    for row in range(1, rows):
        for column in range(1, columns):
            choices = [
                (
                    costs[row - 1][column - 1]
                    + _pitch_cost(reference[row - 1], detected[column - 1], transposition),
                    0,
                    "diagonal",
                ),
                (costs[row - 1][column] + 1, 1, "delete"),
                (costs[row][column - 1] + 1, 2, "insert"),
            ]
            cost, _, move = min(choices)
            costs[row][column] = cost
            moves[row][column] = move

    alignment: list[AlignmentEntry] = []
    row = len(reference)
    column = len(detected)
    while row or column:
        move = moves[row][column]
        if move == "diagonal":
            reference_index = row - 1
            detected_index = column - 1
            error = (detected[detected_index] - transposition) - reference[reference_index]
            alignment.append(
                AlignmentEntry(
                    operation="MATCH" if abs(error) <= 0.5 else "PITCH_SUBSTITUTION",
                    reference_index=reference_index,
                    reference_pitch=reference[reference_index],
                    detected_index=detected_index,
                    detected_pitch=detected[detected_index],
                    normalized_pitch_error=round(error, 3),
                )
            )
            row -= 1
            column -= 1
        elif move == "delete":
            alignment.append(
                AlignmentEntry(
                    operation="DELETION",
                    reference_index=row - 1,
                    reference_pitch=reference[row - 1],
                )
            )
            row -= 1
        else:
            alignment.append(
                AlignmentEntry(
                    operation="INSERTION",
                    detected_index=column - 1,
                    detected_pitch=detected[column - 1],
                )
            )
            column -= 1

    alignment.reverse()
    return costs[-1][-1], alignment


def align_note_sequences(
    reference: list[int], detected: list[int]
) -> tuple[int, list[AlignmentEntry]]:
    candidates = []
    for transposition in range(-36, 37):
        cost, alignment = _align(reference, detected, transposition)
        candidates.append((cost, abs(transposition), transposition, alignment))
    _, _, transposition, alignment = min(candidates, key=lambda item: (item[0], item[1]))
    return transposition, alignment


def _pitch_score(errors: list[float]) -> float:
    if not errors:
        return 0
    return 100 * sum(max(0, 1 - abs(error) / 6) for error in errors) / len(errors)


def _interval_score(alignment: list[AlignmentEntry], reference_length: int) -> float:
    pairs = [entry for entry in alignment if entry.reference_index is not None and entry.detected_index is not None]
    expected_intervals = max(0, reference_length - 1)
    if expected_intervals == 0:
        return 100 if pairs else 0
    scores = []
    for previous, current in zip(pairs, pairs[1:]):
        if (
            current.reference_index == previous.reference_index + 1
            and current.detected_index == previous.detected_index + 1
        ):
            reference_interval = current.reference_pitch - previous.reference_pitch
            detected_interval = current.detected_pitch - previous.detected_pitch
            scores.append(max(0, 1 - abs(reference_interval - detected_interval) / 6))
    return 100 * sum(scores) / expected_intervals


def _duration_score(
    reference: ReferenceMelody, detected: list[DetectedNote], alignment: list[AlignmentEntry]
) -> float:
    pairs = [entry for entry in alignment if entry.reference_index is not None and entry.detected_index is not None]
    if not pairs:
        return 0
    reference_durations = [reference.durations[entry.reference_index] for entry in pairs]
    detected_durations = [detected[entry.detected_index].duration_seconds for entry in pairs]
    reference_total = sum(reference_durations)
    detected_total = sum(detected_durations)
    if reference_total <= 0 or detected_total <= 0:
        return 0
    difference = sum(
        abs(reference_duration / reference_total - detected_duration / detected_total)
        for reference_duration, detected_duration in zip(reference_durations, detected_durations, strict=True)
    )
    return 100 * max(0, 1 - difference / 2)


def _segmentation_issues(
    reference: ReferenceMelody,
    detected: list[DetectedNote],
    alignment: list[AlignmentEntry],
    transposition: int,
) -> list[SegmentationIssue]:
    issues = []
    for entry in alignment:
        if entry.operation == "DELETION" and entry.reference_index is not None:
            index = entry.reference_index
            pitch = reference.notes[index]
            repeated = (index > 0 and reference.notes[index - 1] == pitch) or (
                index + 1 < len(reference.notes) and reference.notes[index + 1] == pitch
            )
            if repeated:
                issues.append(
                    SegmentationIssue(
                        type="MERGED_REPEATED_NOTES",
                        message=f"Expected repeated {pretty_midi.note_number_to_name(pitch)} was not segmented",
                        reference_index=index,
                    )
                )
        if entry.operation == "INSERTION" and entry.detected_index is not None:
            index = entry.detected_index
            normalized_pitch = detected[index].pitch - transposition
            adjacent_pitches = []
            if index > 0:
                adjacent_pitches.append(detected[index - 1].pitch - transposition)
            if index + 1 < len(detected):
                adjacent_pitches.append(detected[index + 1].pitch - transposition)
            if normalized_pitch in adjacent_pitches:
                issues.append(
                    SegmentationIssue(
                        type="SPLIT_NOTE",
                        message=f"{detected[index].name} may be an unintended split",
                        detected_index=index,
                    )
                )
    return issues


def _octave_diagnostics(alignment: list[AlignmentEntry]) -> list[OctaveDiagnostic]:
    diagnostics = []
    for entry in alignment:
        if (
            entry.reference_index is not None
            and entry.detected_index is not None
            and entry.normalized_pitch_error is not None
            and abs(abs(entry.normalized_pitch_error) - 12) <= 1
        ):
            diagnostics.append(
                OctaveDiagnostic(
                    reference_index=entry.reference_index,
                    detected_index=entry.detected_index,
                    expected_note=pretty_midi.note_number_to_name(entry.reference_pitch),
                    detected_note=pretty_midi.note_number_to_name(entry.detected_pitch),
                    error_semitones=entry.normalized_pitch_error,
                )
            )
    return diagnostics


def _sequential_intervals(durations: list[float], total_duration: float) -> np.ndarray:
    duration_sum = sum(durations)
    scale = total_duration / duration_sum if duration_sum else 0
    starts = np.cumsum([0, *durations[:-1]]) * scale
    ends = np.cumsum(durations) * scale
    return np.column_stack((starts, ends))


def _mir_eval_metrics(
    reference: ReferenceMelody, detected: list[DetectedNote], transposition: int
) -> MirEvalMetrics:
    if not detected:
        return MirEvalMetrics(precision=0, recall=0, f1=0, average_overlap=0)
    reference_seconds = [duration * 60 / reference.bpm for duration in reference.durations]
    detected_seconds = [note.duration_seconds for note in detected]
    total_duration = sum(reference_seconds)
    reference_intervals = _sequential_intervals(reference_seconds, total_duration)
    detected_intervals = _sequential_intervals(detected_seconds, total_duration)
    reference_hz = 440 * 2 ** ((np.asarray(reference.notes) - 69) / 12)
    normalized_detected = np.asarray([note.pitch - transposition for note in detected])
    detected_hz = 440 * 2 ** ((normalized_detected - 69) / 12)
    precision, recall, f1, overlap = mir_eval.transcription.precision_recall_f1_overlap(
        reference_intervals,
        reference_hz,
        detected_intervals,
        detected_hz,
        onset_tolerance=0.05,
        pitch_tolerance=50,
        offset_ratio=None,
    )
    return MirEvalMetrics(
        precision=round(precision * 100, 1),
        recall=round(recall * 100, 1),
        f1=round(f1 * 100, 1),
        average_overlap=round(overlap * 100, 1),
    )


def evaluate_notes(
    reference: ReferenceMelody,
    detected: list[DetectedNote],
    weights: EvaluationWeights | None = None,
) -> EvaluationDetails:
    weights = weights or evaluation_weights_from_environment()
    detected_pitches = [note.pitch for note in detected]
    transposition, alignment = align_note_sequences(reference.notes, detected_pitches)
    paired = [entry for entry in alignment if entry.reference_pitch is not None and entry.detected_pitch is not None]

    absolute_pitch = _pitch_score(
        [entry.detected_pitch - entry.reference_pitch for entry in paired]
    )
    normalized_pitch = _pitch_score(
        [entry.normalized_pitch_error for entry in paired if entry.normalized_pitch_error is not None]
    )
    interval = _interval_score(alignment, len(reference.notes))
    substitutions = sum(entry.operation == "PITCH_SUBSTITUTION" for entry in alignment)
    extra_notes = sum(entry.operation == "INSERTION" for entry in alignment)
    missing_notes = sum(entry.operation == "DELETION" for entry in alignment)
    edit_count = substitutions + extra_notes + missing_notes
    sequence = 100 * max(0, 1 - edit_count / max(len(reference.notes), len(detected), 1))
    segmentation_issues = _segmentation_issues(reference, detected, alignment, transposition)
    segmentation = 100 * max(
        0, 1 - (extra_notes + missing_notes) / max(len(reference.notes), len(detected), 1)
    )
    duration = _duration_score(reference, detected, alignment)
    weight_total = sum(weights.model_dump().values())
    melody_match = (
        interval * weights.interval
        + normalized_pitch * weights.normalized_pitch
        + sequence * weights.sequence
        + segmentation * weights.segmentation
        + duration * weights.duration
    ) / weight_total

    metrics = EvaluationMetrics(
        melody_match=round(melody_match, 1),
        absolute_pitch=round(absolute_pitch, 1),
        normalized_pitch=round(normalized_pitch, 1),
        interval=round(interval, 1),
        sequence=round(sequence, 1),
        segmentation=round(segmentation, 1),
        duration=round(duration, 1),
        extra_notes=extra_notes,
        missing_notes=missing_notes,
        substitutions=substitutions,
        transposition_semitones=transposition,
        mir_eval=_mir_eval_metrics(reference, detected, transposition),
    )
    return EvaluationDetails(
        metrics=metrics,
        alignment=alignment,
        segmentation_issues=segmentation_issues,
        octave_diagnostics=_octave_diagnostics(alignment),
    )


def notes_to_midi_transcription(
    notes: list[DetectedNote], filename: str = "evaluated-clean-melody.mid"
) -> MidiTranscription:
    validate_monophonic_notes(notes)
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    instrument = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Electric Piano 1"))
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
    with tempfile.TemporaryDirectory(prefix="myproducer-eval-") as directory:
        path = Path(directory) / filename
        midi.write(str(path))
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return MidiTranscription(midi_filename=filename, midi_base64=encoded, notes=notes)
