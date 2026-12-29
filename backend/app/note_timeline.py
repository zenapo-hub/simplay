from dataclasses import dataclass
from math import isfinite

from app.models import DetectedNote


MIN_PLAYABLE_DURATION_SECONDS = 0.005
VERY_SHORT_ISOLATED_SECONDS = 0.08
ISOLATION_GAP_SECONDS = 0.05
TIMING_TOLERANCE_SECONDS = 0.001
OVERLAP_EPSILON_SECONDS = 1e-9


@dataclass(frozen=True)
class NoteTimelineIssue:
    kind: str
    note_index: int
    message: str


def inspect_monophonic_notes(notes: list[DetectedNote]) -> list[NoteTimelineIssue]:
    issues: list[NoteTimelineIssue] = []
    indexed_notes = sorted(
        enumerate(notes),
        key=lambda item: (item[1].start_seconds, item[1].end_seconds, item[1].pitch),
    )

    for sorted_index, (original_index, note) in enumerate(indexed_notes):
        span = note.end_seconds - note.start_seconds
        if not all(isfinite(value) for value in (note.start_seconds, note.end_seconds, note.duration_seconds)):
            issues.append(NoteTimelineIssue("NON_FINITE_TIME", original_index, "Note times must be finite"))
            continue
        if span <= MIN_PLAYABLE_DURATION_SECONDS:
            issues.append(
                NoteTimelineIssue(
                    "ZERO_OR_NEAR_ZERO_DURATION",
                    original_index,
                    f"Note duration must exceed {MIN_PLAYABLE_DURATION_SECONDS:.3f} seconds",
                )
            )
        if (
            abs(note.duration_seconds - span)
            > TIMING_TOLERANCE_SECONDS + OVERLAP_EPSILON_SECONDS
        ):
            issues.append(
                NoteTimelineIssue(
                    "INCONSISTENT_DURATION",
                    original_index,
                    "duration_seconds must match end_seconds - start_seconds",
                )
            )

        earlier_notes = indexed_notes[:sorted_index]
        previous = earlier_notes[-1][1] if earlier_notes else None
        following = indexed_notes[sorted_index + 1][1] if sorted_index + 1 < len(indexed_notes) else None
        if any(note.start_seconds < earlier.end_seconds - OVERLAP_EPSILON_SECONDS for _, earlier in earlier_notes):
            issues.append(
                NoteTimelineIssue(
                    "OVERLAPPING_NOTES",
                    original_index,
                    "Clean Melody notes must not overlap",
                )
            )
        if any(
            note.pitch == earlier.pitch
            and abs(note.start_seconds - earlier.start_seconds) <= TIMING_TOLERANCE_SECONDS
            for _, earlier in earlier_notes
        ):
            issues.append(
                NoteTimelineIssue(
                    "DUPLICATE_SIMULTANEOUS_NOTE",
                    original_index,
                    "Duplicate simultaneous notes are not valid monophonic output",
                )
            )

        previous_gap = note.start_seconds - previous.end_seconds if previous is not None else float("inf")
        following_gap = following.start_seconds - note.end_seconds if following is not None else float("inf")
        if (
            0 < span < VERY_SHORT_ISOLATED_SECONDS
            and previous_gap > ISOLATION_GAP_SECONDS
            and following_gap > ISOLATION_GAP_SECONDS
        ):
            issues.append(
                NoteTimelineIssue(
                    "VERY_SHORT_ISOLATED_NOTE",
                    original_index,
                    "Very short isolated note may be a ghost note",
                )
            )

    return issues


def validate_monophonic_notes(notes: list[DetectedNote]) -> None:
    blocking_kinds = {
        "NON_FINITE_TIME",
        "ZERO_OR_NEAR_ZERO_DURATION",
        "INCONSISTENT_DURATION",
        "OVERLAPPING_NOTES",
        "DUPLICATE_SIMULTANEOUS_NOTE",
    }
    blocking = [issue for issue in inspect_monophonic_notes(notes) if issue.kind in blocking_kinds]
    if blocking:
        detail = "; ".join(f"note {issue.note_index}: {issue.message}" for issue in blocking)
        raise ValueError(f"Invalid Clean Melody timeline: {detail}")
