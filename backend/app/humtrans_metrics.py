"""Dependency-free metrics for the HUMTRANS proof-of-concept benchmark.

Definitions are deliberately explicit and do not perform transposition, octave,
timing, or reference-informed correction.  Note matching is one-to-one and
deterministic.  The strict match requires an onset error <= 50 ms, equality of
the nearest MIDI semitone, and an offset error <= max(50 ms, 20% of the
reference duration).  ``onset_only`` uses only the onset rule;
``onset_pitch`` matches pitch and onset without an offset constraint, consistent
with the official HumTrans scorer apart from its reference-informed octave
search. ``pitch_class`` uses the strict timing rules and MIDI pitch modulo 12.

Frame metrics use a left-aligned, half-open grid (start + i * step) with a
documented default step of 10 ms.  Raw pitch accuracy is the fraction of
reference-voiced frames whose estimate is voiced at the same nearest MIDI
semitone.  Overall accuracy additionally counts jointly unvoiced frames.
Contours, when supplied, are sampled by nearest contour frame; otherwise the
note's scalar pitch is used.

Over/under-segmentation are positive note-count surplus/deficit divided by the
reference note count.  Note-count error is signed: estimated minus reference.

Behavior defaults are: fast duration <= 250 ms, repeated nearest-semitone pitch
adjacent to an equal pitch, and a large jump >= 7 semitones from the preceding
note.  Failure labels are non-exclusive: missing/extra come from unmatched
strict notes; substitution and octave compare timing-compatible notes; timing
means an equal-pitch pair outside strict timing tolerances; fragmentation means
two or more equal-pitch estimates collectively span one reference; polyphony
means any estimated overlap; unstable contour means a consecutive jump > 2
semitones.  These diagnostics classify observations only and never edit them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Literal, Sequence


ONSET_TOLERANCE_SECONDS = 0.050
MINIMUM_OFFSET_TOLERANCE_SECONDS = 0.050
OFFSET_TOLERANCE_RATIO = 0.20
DEFAULT_FRAME_STEP_SECONDS = 0.010

BehaviorTag = Literal["fast_note", "repeated_note", "large_jump"]


@dataclass(frozen=True, slots=True)
class PitchFrame:
    time: float
    pitch: float | None

    def __post_init__(self) -> None:
        if not math.isfinite(self.time):
            raise ValueError("frame time must be finite")
        if self.pitch is not None and not math.isfinite(self.pitch):
            raise ValueError("frame pitch must be finite or None")


@dataclass(frozen=True, slots=True)
class NoteEvent:
    pitch: float
    start: float
    end: float
    contour: tuple[PitchFrame, ...] = ()

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.pitch, self.start, self.end)):
            raise ValueError("pitch, start, and end must be finite")
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        if any(
            left.time > right.time
            for left, right in zip(self.contour, self.contour[1:])
        ):
            raise ValueError("contour frames must be ordered by time")

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class PrecisionRecallF1:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True, slots=True)
class NoteMatch:
    reference_index: int
    estimated_index: int
    onset_error_seconds: float
    offset_error_seconds: float


@dataclass(frozen=True, slots=True)
class NoteMetrics:
    exact: PrecisionRecallF1
    onset_pitch: PrecisionRecallF1
    onset_only: PrecisionRecallF1
    pitch_class: PrecisionRecallF1
    matches: tuple[NoteMatch, ...]
    onset_mean_absolute_error_seconds: float | None
    offset_mean_absolute_error_seconds: float | None
    over_segmentation_ratio: float
    under_segmentation_ratio: float
    note_count_error: int


@dataclass(frozen=True, slots=True)
class FrameMetrics:
    frame_step_seconds: float
    frame_count: int
    raw_pitch_accuracy: float
    overall_accuracy: float
    voiced_false_positive_rate: float
    voiced_false_negative_rate: float


@dataclass(frozen=True, slots=True)
class OverlapViolation:
    left_index: int
    right_index: int
    overlap_seconds: float


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    notes: NoteMetrics
    frames: FrameMetrics
    monophony_violations: tuple[OverlapViolation, ...]


@dataclass(frozen=True, slots=True)
class ActivityAlignment:
    """One evaluation-only reference shift inferred from audio activity."""

    reference_first_onset_seconds: float | None
    first_reliable_activity_seconds: float | None
    reference_shift_seconds: float
    activity_correlation: float | None
    method: str


@dataclass(frozen=True, slots=True)
class MelodyIdentityMetrics:
    """Timing-tolerant, order-preserving melody diagnostics."""

    ordered_pitch: PrecisionRecallF1
    ordered_pitch_class: PrecisionRecallF1
    interval_similarity: float
    pitch_recall_ignoring_timing: float
    note_count_error: int
    duration_ratio: float | None
    relative_ioi_mean_absolute_error_seconds: float | None
    relative_ioi_pair_count: int


@dataclass(frozen=True, slots=True)
class TaggedNote:
    index: int
    note: NoteEvent
    tags: frozenset[BehaviorTag]


class FailureBucket(str, Enum):
    MISSING = "missing"
    EXTRA = "extra"
    SUBSTITUTION = "substitution"
    OCTAVE = "octave"
    TIMING = "timing"
    FRAGMENTATION = "fragmentation"
    POLYPHONY = "polyphony"
    UNSTABLE_CONTOUR = "unstable_contour"


@dataclass(frozen=True, slots=True)
class FailureClassification:
    buckets: frozenset[FailureBucket]


def _midi_semitone(pitch: float) -> int:
    return math.floor(pitch + 0.5)


def _offset_tolerance(reference: NoteEvent) -> float:
    return max(
        MINIMUM_OFFSET_TOLERANCE_SECONDS,
        OFFSET_TOLERANCE_RATIO * reference.duration,
    )


def _onset_ok(reference: NoteEvent, estimated: NoteEvent) -> bool:
    return abs(reference.start - estimated.start) <= ONSET_TOLERANCE_SECONDS + 1e-12


def _offset_ok(reference: NoteEvent, estimated: NoteEvent) -> bool:
    return abs(reference.end - estimated.end) <= _offset_tolerance(reference) + 1e-12


def _exact_pitch(reference: NoteEvent, estimated: NoteEvent) -> bool:
    return _midi_semitone(reference.pitch) == _midi_semitone(estimated.pitch)


def _pitch_class(reference: NoteEvent, estimated: NoteEvent) -> bool:
    return _midi_semitone(reference.pitch) % 12 == _midi_semitone(estimated.pitch) % 12


def _one_to_one_matches(
    reference: Sequence[NoteEvent],
    estimated: Sequence[NoteEvent],
    accepts: Callable[[NoteEvent, NoteEvent], bool],
) -> tuple[tuple[int, int], ...]:
    """Return a deterministic maximum-cardinality matching."""
    candidates = {
        ref_index: sorted(
            (
                abs(ref.start - est.start) + abs(ref.end - est.end),
                est_index,
            )
            for est_index, est in enumerate(estimated)
            if accepts(ref, est)
        )
        for ref_index, ref in enumerate(reference)
    }
    reference_for_estimate: dict[int, int] = {}

    def augment(ref_index: int, visited_estimates: set[int]) -> bool:
        for _, est_index in candidates[ref_index]:
            if est_index in visited_estimates:
                continue
            visited_estimates.add(est_index)
            displaced = reference_for_estimate.get(est_index)
            if displaced is None or augment(displaced, visited_estimates):
                reference_for_estimate[est_index] = ref_index
                return True
        return False

    for ref_index in range(len(reference)):
        augment(ref_index, set())
    return tuple(
        sorted(
            (ref_index, est_index)
            for est_index, ref_index in reference_for_estimate.items()
        )
    )


def _prf(match_count: int, reference_count: int, estimated_count: int) -> PrecisionRecallF1:
    precision = match_count / estimated_count if estimated_count else 0.0
    recall = match_count / reference_count if reference_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return PrecisionRecallF1(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=match_count,
        false_positives=estimated_count - match_count,
        false_negatives=reference_count - match_count,
    )


def shift_timeline(notes: Sequence[NoteEvent], seconds: float) -> tuple[NoteEvent, ...]:
    """Copy a timeline with one global shift; never alter note identity or shape."""
    if not math.isfinite(seconds):
        raise ValueError("timeline shift must be finite")
    return tuple(
        NoteEvent(
            pitch=note.pitch,
            start=note.start + seconds,
            end=note.end + seconds,
            contour=tuple(
                PitchFrame(time=frame.time + seconds, pitch=frame.pitch)
                for frame in note.contour
            ),
        )
        for note in notes
    )


def activity_alignment(
    reference: Sequence[NoteEvent],
    activity: Sequence[float],
    *,
    frame_step_seconds: float = DEFAULT_FRAME_STEP_SECONDS,
    max_shift_seconds: float = 0.75,
) -> ActivityAlignment:
    """Align reference activity to audio energy with one bounded global shift.

    ``activity`` is derived from waveform energy, never an extracted melody. The
    returned shift is applied only to an evaluation copy of the reference.
    """
    if frame_step_seconds <= 0 or max_shift_seconds < 0:
        raise ValueError("frame step must be positive and max shift non-negative")
    reference_first = min((note.start for note in reference), default=None)
    if not activity or not reference:
        return ActivityAlignment(reference_first, None, 0.0, None, "unavailable")
    ordered = sorted(float(value) for value in activity)
    low = ordered[int((len(ordered) - 1) * 0.10)]
    high = ordered[int((len(ordered) - 1) * 0.90)]
    threshold = low + 0.20 * (high - low)
    voiced = [value > threshold for value in activity]
    first_activity = next(
        (
            index * frame_step_seconds
            for index in range(max(0, len(voiced) - 2))
            if all(voiced[index : index + 3])
        ),
        None,
    )

    def correlation(shift: float) -> float | None:
        reference_activity = [
            any(note.start + shift <= index * frame_step_seconds < note.end + shift for note in reference)
            for index in range(len(voiced))
        ]
        count = len(voiced)
        mean_ref = sum(reference_activity) / count
        mean_audio = sum(voiced) / count
        numerator = sum(
            (float(ref) - mean_ref) * (float(audio) - mean_audio)
            for ref, audio in zip(reference_activity, voiced)
        )
        ref_sum = sum((float(ref) - mean_ref) ** 2 for ref in reference_activity)
        audio_sum = sum((float(audio) - mean_audio) ** 2 for audio in voiced)
        if ref_sum == 0 or audio_sum == 0:
            return None
        return numerator / math.sqrt(ref_sum * audio_sum)

    shifts = [
        step * frame_step_seconds
        for step in range(
            -round(max_shift_seconds / frame_step_seconds),
            round(max_shift_seconds / frame_step_seconds) + 1,
        )
    ]
    scored = [(correlation(shift), shift) for shift in shifts]
    available = [(score, shift) for score, shift in scored if score is not None]
    if not available:
        return ActivityAlignment(reference_first, first_activity, 0.0, None, "unavailable")
    score, shift = max(available, key=lambda item: (item[0], -abs(item[1]), -item[1]))
    return ActivityAlignment(
        reference_first,
        first_activity,
        round(shift, 6),
        score,
        "audio_activity_cross_correlation/1",
    )


def _lcs_pairs(left: Sequence[int], right: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Return deterministic LCS indices, preserving both note orders."""
    table = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for left_index in range(len(left) - 1, -1, -1):
        for right_index in range(len(right) - 1, -1, -1):
            table[left_index][right_index] = (
                table[left_index + 1][right_index + 1] + 1
                if left[left_index] == right[right_index]
                else max(table[left_index + 1][right_index], table[left_index][right_index + 1])
            )
    pairs: list[tuple[int, int]] = []
    left_index = right_index = 0
    while left_index < len(left) and right_index < len(right):
        if left[left_index] == right[right_index]:
            pairs.append((left_index, right_index))
            left_index += 1
            right_index += 1
        elif table[left_index + 1][right_index] >= table[left_index][right_index + 1]:
            left_index += 1
        else:
            right_index += 1
    return tuple(pairs)


def melody_identity_metrics(
    reference: Sequence[NoteEvent], estimated: Sequence[NoteEvent]
) -> MelodyIdentityMetrics:
    """Measure ordered melody identity without requiring absolute onset agreement."""
    reference_pitches = [_midi_semitone(note.pitch) for note in reference]
    estimated_pitches = [_midi_semitone(note.pitch) for note in estimated]
    exact_pairs = _lcs_pairs(reference_pitches, estimated_pitches)
    class_pairs = _lcs_pairs(
        [pitch % 12 for pitch in reference_pitches],
        [pitch % 12 for pitch in estimated_pitches],
    )
    reference_intervals = [right - left for left, right in zip(reference_pitches, reference_pitches[1:])]
    estimated_intervals = [right - left for left, right in zip(estimated_pitches, estimated_pitches[1:])]
    interval_pairs = _lcs_pairs(reference_intervals, estimated_intervals)
    ioi_errors = [
        abs(
            (reference[next_ref].start - reference[ref].start)
            - (estimated[next_est].start - estimated[est].start)
        )
        for (ref, est), (next_ref, next_est) in zip(exact_pairs, exact_pairs[1:])
    ]
    reference_duration = sum(note.duration for note in reference)
    estimated_duration = sum(note.duration for note in estimated)
    return MelodyIdentityMetrics(
        ordered_pitch=_prf(len(exact_pairs), len(reference), len(estimated)),
        ordered_pitch_class=_prf(len(class_pairs), len(reference), len(estimated)),
        interval_similarity=(
            len(interval_pairs) / max(len(reference_intervals), len(estimated_intervals), 1)
        ),
        pitch_recall_ignoring_timing=(len(exact_pairs) / len(reference) if reference else 0.0),
        note_count_error=len(estimated) - len(reference),
        duration_ratio=(estimated_duration / reference_duration if reference_duration else None),
        relative_ioi_mean_absolute_error_seconds=(
            sum(ioi_errors) / len(ioi_errors) if ioi_errors else None
        ),
        relative_ioi_pair_count=len(ioi_errors),
    )


def note_metrics(
    reference: Sequence[NoteEvent], estimated: Sequence[NoteEvent]
) -> NoteMetrics:
    exact_pairs = _one_to_one_matches(
        reference,
        estimated,
        lambda ref, est: _onset_ok(ref, est)
        and _exact_pitch(ref, est)
        and _offset_ok(ref, est),
    )
    onset_pairs = _one_to_one_matches(reference, estimated, _onset_ok)
    onset_pitch_pairs = _one_to_one_matches(
        reference,
        estimated,
        lambda ref, est: _onset_ok(ref, est) and _exact_pitch(ref, est),
    )
    pitch_class_pairs = _one_to_one_matches(
        reference,
        estimated,
        lambda ref, est: _onset_ok(ref, est)
        and _pitch_class(ref, est)
        and _offset_ok(ref, est),
    )
    matches = tuple(
        NoteMatch(
            reference_index=ref_index,
            estimated_index=est_index,
            onset_error_seconds=abs(
                reference[ref_index].start - estimated[est_index].start
            ),
            offset_error_seconds=abs(
                reference[ref_index].end - estimated[est_index].end
            ),
        )
        for ref_index, est_index in exact_pairs
    )
    reference_count = len(reference)
    count_error = len(estimated) - reference_count
    denominator = max(reference_count, 1)
    return NoteMetrics(
        exact=_prf(len(exact_pairs), reference_count, len(estimated)),
        onset_pitch=_prf(len(onset_pitch_pairs), reference_count, len(estimated)),
        onset_only=_prf(len(onset_pairs), reference_count, len(estimated)),
        pitch_class=_prf(len(pitch_class_pairs), reference_count, len(estimated)),
        matches=matches,
        onset_mean_absolute_error_seconds=(
            sum(match.onset_error_seconds for match in matches) / len(matches)
            if matches
            else None
        ),
        offset_mean_absolute_error_seconds=(
            sum(match.offset_error_seconds for match in matches) / len(matches)
            if matches
            else None
        ),
        over_segmentation_ratio=max(count_error, 0) / denominator,
        under_segmentation_ratio=max(-count_error, 0) / denominator,
        note_count_error=count_error,
    )


def _active_note(notes: Sequence[NoteEvent], time: float) -> NoteEvent | None:
    active = [
        (index, item)
        for index, item in enumerate(notes)
        if item.start <= time + 1e-12 and time < item.end - 1e-12
    ]
    if not active:
        return None
    # Overlap is reported separately; this makes frame scoring deterministic.
    return max(active, key=lambda pair: (pair[1].start, pair[0]))[1]


def _pitch_at(note: NoteEvent | None, time: float) -> float | None:
    if note is None:
        return None
    if not note.contour:
        return note.pitch
    return min(note.contour, key=lambda frame: (abs(frame.time - time), frame.time)).pitch


def frame_metrics(
    reference: Sequence[NoteEvent],
    estimated: Sequence[NoteEvent],
    *,
    frame_step_seconds: float = DEFAULT_FRAME_STEP_SECONDS,
    frame_start: float | None = None,
    frame_end: float | None = None,
) -> FrameMetrics:
    if not math.isfinite(frame_step_seconds) or frame_step_seconds <= 0:
        raise ValueError("frame_step_seconds must be finite and greater than zero")
    all_notes = (*reference, *estimated)
    start = frame_start if frame_start is not None else min(
        (item.start for item in all_notes), default=0.0
    )
    end = frame_end if frame_end is not None else max(
        (item.end for item in all_notes), default=start
    )
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise ValueError("frame bounds must be finite and frame_end >= frame_start")
    frame_count = max(0, math.ceil((end - start) / frame_step_seconds - 1e-12))
    reference_voiced = 0
    reference_unvoiced = 0
    pitch_correct = 0
    both_unvoiced = 0
    voiced_false_positive = 0
    voiced_false_negative = 0
    for index in range(frame_count):
        time = start + index * frame_step_seconds
        ref_pitch = _pitch_at(_active_note(reference, time), time)
        est_pitch = _pitch_at(_active_note(estimated, time), time)
        if ref_pitch is None:
            reference_unvoiced += 1
            if est_pitch is None:
                both_unvoiced += 1
            else:
                voiced_false_positive += 1
        else:
            reference_voiced += 1
            if est_pitch is None:
                voiced_false_negative += 1
            elif _midi_semitone(ref_pitch) == _midi_semitone(est_pitch):
                pitch_correct += 1
    return FrameMetrics(
        frame_step_seconds=frame_step_seconds,
        frame_count=frame_count,
        raw_pitch_accuracy=(pitch_correct / reference_voiced if reference_voiced else 0.0),
        overall_accuracy=(
            (pitch_correct + both_unvoiced) / frame_count if frame_count else 0.0
        ),
        voiced_false_positive_rate=(
            voiced_false_positive / reference_unvoiced if reference_unvoiced else 0.0
        ),
        voiced_false_negative_rate=(
            voiced_false_negative / reference_voiced if reference_voiced else 0.0
        ),
    )


def monophony_overlap_violations(
    notes: Sequence[NoteEvent],
) -> tuple[OverlapViolation, ...]:
    return tuple(
        OverlapViolation(
            left_index=left_index,
            right_index=right_index,
            overlap_seconds=min(left.end, right.end) - max(left.start, right.start),
        )
        for left_index, left in enumerate(notes)
        for right_index, right in enumerate(notes[left_index + 1 :], left_index + 1)
        if min(left.end, right.end) > max(left.start, right.start) + 1e-12
    )


def evaluate_benchmark(
    reference: Sequence[NoteEvent],
    estimated: Sequence[NoteEvent],
    *,
    frame_step_seconds: float = DEFAULT_FRAME_STEP_SECONDS,
    frame_start: float | None = None,
    frame_end: float | None = None,
) -> BenchmarkMetrics:
    return BenchmarkMetrics(
        notes=note_metrics(reference, estimated),
        frames=frame_metrics(
            reference,
            estimated,
            frame_step_seconds=frame_step_seconds,
            frame_start=frame_start,
            frame_end=frame_end,
        ),
        monophony_violations=monophony_overlap_violations(estimated),
    )


def tag_note_behaviors(
    notes: Sequence[NoteEvent],
    *,
    fast_note_max_seconds: float = 0.250,
    large_jump_min_semitones: int = 7,
) -> tuple[TaggedNote, ...]:
    if fast_note_max_seconds <= 0 or large_jump_min_semitones <= 0:
        raise ValueError("behavior thresholds must be greater than zero")
    tagged: list[TaggedNote] = []
    for index, item in enumerate(notes):
        tags: set[BehaviorTag] = set()
        if item.duration <= fast_note_max_seconds + 1e-12:
            tags.add("fast_note")
        if (
            (index > 0 and _exact_pitch(notes[index - 1], item))
            or (index + 1 < len(notes) and _exact_pitch(item, notes[index + 1]))
        ):
            tags.add("repeated_note")
        if index > 0 and abs(
            _midi_semitone(item.pitch) - _midi_semitone(notes[index - 1].pitch)
        ) >= large_jump_min_semitones:
            tags.add("large_jump")
        tagged.append(TaggedNote(index=index, note=item, tags=frozenset(tags)))
    return tuple(tagged)


def slice_notes(
    notes: Sequence[NoteEvent], start: float, end: float
) -> tuple[NoteEvent, ...]:
    """Return notes whose intervals overlap the half-open slice ``[start, end)``."""
    if end <= start:
        raise ValueError("slice end must be greater than start")
    return tuple(item for item in notes if item.end > start and item.start < end)


def slice_by_behavior(
    reference: Sequence[NoteEvent],
    estimated: Sequence[NoteEvent],
    behavior: BehaviorTag,
    *,
    fast_note_max_seconds: float = 0.250,
    large_jump_min_semitones: int = 7,
) -> tuple[tuple[NoteEvent, ...], tuple[NoteEvent, ...]]:
    """Slice references by tag and estimates whose midpoint falls in those spans."""
    selected_reference = tuple(
        tagged.note
        for tagged in tag_note_behaviors(
            reference,
            fast_note_max_seconds=fast_note_max_seconds,
            large_jump_min_semitones=large_jump_min_semitones,
        )
        if behavior in tagged.tags
    )
    selected_estimated = tuple(
        item
        for item in estimated
        if any(
            span.start <= (item.start + item.end) / 2 < span.end
            for span in selected_reference
        )
    )
    return selected_reference, selected_estimated


def _timing_compatible(reference: NoteEvent, estimated: NoteEvent) -> bool:
    return _onset_ok(reference, estimated) and _offset_ok(reference, estimated)


def _fragmented(reference: NoteEvent, estimated: Sequence[NoteEvent]) -> bool:
    fragments = [
        item
        for item in estimated
        if _exact_pitch(reference, item)
        and item.start < reference.end
        and item.end > reference.start
    ]
    if len(fragments) < 2:
        return False
    covered_start = min(item.start for item in fragments)
    covered_end = max(item.end for item in fragments)
    return covered_start <= reference.start + ONSET_TOLERANCE_SECONDS and covered_end >= (
        reference.end - _offset_tolerance(reference)
    )


def _unstable_contour(note: NoteEvent, jump_semitones: float = 2.0) -> bool:
    pitches = [frame.pitch for frame in note.contour if frame.pitch is not None]
    return any(
        abs(right - left) > jump_semitones
        for left, right in zip(pitches, pitches[1:])
    )


def classify_failures(
    reference: Sequence[NoteEvent], estimated: Sequence[NoteEvent]
) -> FailureClassification:
    """Assign non-exclusive diagnostic buckets without altering either input."""
    buckets: set[FailureBucket] = set()
    exact_pairs = _one_to_one_matches(
        reference,
        estimated,
        lambda ref, est: _timing_compatible(ref, est) and _exact_pitch(ref, est),
    )
    matched_reference = {pair[0] for pair in exact_pairs}
    matched_estimated = {pair[1] for pair in exact_pairs}
    if len(matched_reference) < len(reference):
        buckets.add(FailureBucket.MISSING)
    if len(matched_estimated) < len(estimated):
        buckets.add(FailureBucket.EXTRA)

    for ref in reference:
        for est in estimated:
            pitch_difference = _midi_semitone(est.pitch) - _midi_semitone(ref.pitch)
            if _timing_compatible(ref, est) and pitch_difference:
                if pitch_difference % 12 == 0:
                    buckets.add(FailureBucket.OCTAVE)
                else:
                    buckets.add(FailureBucket.SUBSTITUTION)
            if _exact_pitch(ref, est) and not _timing_compatible(ref, est):
                buckets.add(FailureBucket.TIMING)
        if _fragmented(ref, estimated):
            buckets.add(FailureBucket.FRAGMENTATION)
    if monophony_overlap_violations(estimated):
        buckets.add(FailureBucket.POLYPHONY)
    if any(_unstable_contour(item) for item in estimated):
        buckets.add(FailureBucket.UNSTABLE_CONTOUR)
    return FailureClassification(buckets=frozenset(buckets))


__all__ = [
    "ActivityAlignment",
    "BenchmarkMetrics",
    "DEFAULT_FRAME_STEP_SECONDS",
    "FailureBucket",
    "FailureClassification",
    "FrameMetrics",
    "NoteEvent",
    "MelodyIdentityMetrics",
    "NoteMatch",
    "NoteMetrics",
    "MINIMUM_OFFSET_TOLERANCE_SECONDS",
    "OFFSET_TOLERANCE_RATIO",
    "ONSET_TOLERANCE_SECONDS",
    "OverlapViolation",
    "PitchFrame",
    "PrecisionRecallF1",
    "TaggedNote",
    "activity_alignment",
    "classify_failures",
    "evaluate_benchmark",
    "frame_metrics",
    "melody_identity_metrics",
    "monophony_overlap_violations",
    "note_metrics",
    "slice_by_behavior",
    "slice_notes",
    "shift_timeline",
    "tag_note_behaviors",
]
