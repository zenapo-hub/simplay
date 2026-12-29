import pytest

from app.humtrans_metrics import (
    DEFAULT_FRAME_STEP_SECONDS,
    FailureBucket,
    NoteEvent,
    PitchFrame,
    classify_failures,
    evaluate_benchmark,
    activity_alignment,
    melody_identity_metrics,
    shift_timeline,
    slice_by_behavior,
    slice_notes,
    tag_note_behaviors,
)


def note(
    pitch: int,
    start: float,
    end: float,
    contour: tuple[PitchFrame, ...] = (),
) -> NoteEvent:
    return NoteEvent(pitch=pitch, start=start, end=end, contour=contour)


def test_note_metrics_apply_explicit_onset_pitch_and_offset_rules() -> None:
    reference = [note(60, 0.0, 1.0), note(62, 2.0, 2.2)]
    estimated = [note(60, 0.04, 1.21), note(74, 2.04, 2.23)]

    metrics = evaluate_benchmark(reference, estimated, frame_end=2.3).notes

    assert (
        metrics.exact.precision,
        metrics.exact.recall,
        metrics.exact.f1,
    ) == pytest.approx((0.0, 0.0, 0.0))
    assert (
        metrics.onset_pitch.precision,
        metrics.onset_pitch.recall,
        metrics.onset_pitch.f1,
    ) == pytest.approx((0.5, 0.5, 0.5))
    assert (
        metrics.onset_only.precision,
        metrics.onset_only.recall,
        metrics.onset_only.f1,
    ) == pytest.approx((1.0, 1.0, 1.0))
    assert (
        metrics.pitch_class.precision,
        metrics.pitch_class.recall,
        metrics.pitch_class.f1,
    ) == pytest.approx((0.5, 0.5, 0.5))


def test_matching_is_one_to_one_and_does_not_correct_global_transposition() -> None:
    reference = [note(60, 0.0, 0.5)]
    duplicate_transposed_estimates = [
        note(62, 0.0, 0.5),
        note(62, 0.01, 0.5),
    ]

    metrics = evaluate_benchmark(
        reference, duplicate_transposed_estimates, frame_end=0.5
    ).notes

    assert metrics.exact.true_positives == 0
    assert metrics.exact.false_positives == 2
    assert metrics.exact.false_negatives == 1


def test_matching_maximizes_valid_one_to_one_pairs_before_tie_breaking() -> None:
    metrics = evaluate_benchmark(
        [note(60, 0.0, 1.0), note(60, 0.04, 1.04)],
        [note(60, 0.01, 1.01), note(60, -0.04, 0.96)],
        frame_start=-0.04,
        frame_end=1.04,
    ).notes

    assert metrics.exact.true_positives == 2
    assert [(match.reference_index, match.estimated_index) for match in metrics.matches] == [
        (0, 1),
        (1, 0),
    ]


def test_matched_note_timing_errors_are_absolute_means() -> None:
    result = evaluate_benchmark(
        [note(60, 0.0, 1.0), note(62, 1.0, 1.5)],
        [note(60, 0.02, 1.10), note(62, 0.99, 1.45)],
        frame_end=1.5,
    )

    assert result.notes.onset_mean_absolute_error_seconds == pytest.approx(0.015)
    assert result.notes.offset_mean_absolute_error_seconds == pytest.approx(0.075)
    assert [(match.reference_index, match.estimated_index) for match in result.notes.matches] == [
        (0, 0),
        (1, 1),
    ]


def test_segmentation_ratios_and_signed_note_count_error_are_reference_normalized() -> None:
    over = evaluate_benchmark(
        [note(60, 0.0, 1.0)],
        [note(60, 0.0, 0.5), note(60, 0.5, 1.0)],
        frame_end=1.0,
    ).notes
    under = evaluate_benchmark(
        [note(60, 0.0, 0.5), note(62, 0.5, 1.0)],
        [note(60, 0.0, 1.0)],
        frame_end=1.0,
    ).notes

    assert (over.over_segmentation_ratio, over.under_segmentation_ratio) == (1.0, 0.0)
    assert over.note_count_error == 1
    assert (under.over_segmentation_ratio, under.under_segmentation_ratio) == (0.0, 0.5)
    assert under.note_count_error == -1


def test_frame_metrics_use_a_fixed_left_aligned_grid() -> None:
    result = evaluate_benchmark(
        [note(60, 0.02, 0.08)],
        [note(60, 0.03, 0.09)],
        frame_start=0.0,
        frame_end=0.1,
        frame_step_seconds=0.01,
    ).frames

    assert result.frame_step_seconds == 0.01
    assert result.frame_count == 10
    assert result.raw_pitch_accuracy == pytest.approx(5 / 6)
    assert result.overall_accuracy == pytest.approx(8 / 10)
    assert result.voiced_false_positive_rate == pytest.approx(1 / 4)
    assert result.voiced_false_negative_rate == pytest.approx(1 / 6)


def test_frame_metrics_use_optional_contours_without_reference_informed_correction() -> None:
    reference = [
        note(
            60,
            0.0,
            0.03,
            (PitchFrame(0.0, 60.0), PitchFrame(0.01, 61.0), PitchFrame(0.02, None)),
        )
    ]
    estimated = [note(60, 0.0, 0.03)]

    frames = evaluate_benchmark(
        reference,
        estimated,
        frame_start=0.0,
        frame_end=0.03,
        frame_step_seconds=0.01,
    ).frames

    assert frames.raw_pitch_accuracy == pytest.approx(1 / 2)
    assert frames.voiced_false_positive_rate == pytest.approx(1.0)
    assert frames.voiced_false_negative_rate == pytest.approx(0.0)


def test_monophony_overlap_violations_report_each_overlapping_pair() -> None:
    result = evaluate_benchmark(
        [],
        [note(60, 0.0, 0.5), note(64, 0.25, 0.75), note(67, 0.4, 0.6)],
        frame_end=0.75,
    )

    assert [(item.left_index, item.right_index) for item in result.monophony_violations] == [
        (0, 1),
        (0, 2),
        (1, 2),
    ]


def test_behavior_tags_and_slices_cover_fast_repeated_and_large_jump_notes() -> None:
    reference = [
        note(60, 0.0, 0.2),
        note(60, 0.2, 0.6),
        note(72, 0.6, 1.0),
    ]
    estimated = [note(60, 0.05, 0.25), note(72, 0.55, 0.9), note(50, 1.1, 1.2)]

    tags = tag_note_behaviors(reference)
    repeated_reference, repeated_estimated = slice_by_behavior(
        reference, estimated, "repeated_note"
    )

    assert tags[0].tags == frozenset({"fast_note", "repeated_note"})
    assert tags[1].tags == frozenset({"repeated_note"})
    assert tags[2].tags == frozenset({"large_jump"})
    assert repeated_reference == tuple(reference[:2])
    assert repeated_estimated == (estimated[0],)
    assert slice_notes(estimated, 0.5, 1.0) == (estimated[1],)


@pytest.mark.parametrize(
    "reference,estimated,expected",
    [
        ([note(60, 0.0, 1.0)], [], FailureBucket.MISSING),
        ([], [note(60, 0.0, 1.0)], FailureBucket.EXTRA),
        ([note(60, 0.0, 1.0)], [note(61, 0.0, 1.0)], FailureBucket.SUBSTITUTION),
        ([note(60, 0.0, 1.0)], [note(72, 0.0, 1.0)], FailureBucket.OCTAVE),
        ([note(60, 0.0, 1.0)], [note(60, 0.2, 1.2)], FailureBucket.TIMING),
        (
            [note(60, 0.0, 1.0)],
            [note(60, 0.0, 0.45), note(60, 0.46, 1.0)],
            FailureBucket.FRAGMENTATION,
        ),
        (
            [],
            [note(60, 0.0, 0.6), note(64, 0.3, 0.8)],
            FailureBucket.POLYPHONY,
        ),
        (
            [note(60, 0.0, 0.3)],
            [
                note(
                    60,
                    0.0,
                    0.3,
                    (PitchFrame(0.0, 60.0), PitchFrame(0.1, 63.0)),
                )
            ],
            FailureBucket.UNSTABLE_CONTOUR,
        ),
    ],
)
def test_failure_classifier_exposes_required_buckets(
    reference: list[NoteEvent],
    estimated: list[NoteEvent],
    expected: FailureBucket,
) -> None:
    assert expected in classify_failures(reference, estimated).buckets


def test_input_validation_and_documented_default_frame_step() -> None:
    assert DEFAULT_FRAME_STEP_SECONDS == 0.01
    with pytest.raises(ValueError, match="end must be greater"):
        note(60, 1.0, 1.0)
    with pytest.raises(ValueError, match="frame_step_seconds"):
        evaluate_benchmark([], [], frame_end=1.0, frame_step_seconds=0.0)


def test_activity_alignment_applies_one_global_reference_only_shift() -> None:
    reference = [note(60, 0.0, 0.2), note(62, 0.4, 0.6)]
    activity = [0.0] * 10 + [1.0] * 20 + [0.0] * 10 + [1.0] * 20

    alignment = activity_alignment(reference, activity, frame_step_seconds=0.01)
    shifted = shift_timeline(reference, alignment.reference_shift_seconds)

    assert alignment.reference_first_onset_seconds == 0.0
    assert alignment.first_reliable_activity_seconds == pytest.approx(0.1)
    assert alignment.reference_shift_seconds == pytest.approx(0.09)
    assert [item.pitch for item in shifted] == [60, 62]
    assert [item.start for item in shifted] == pytest.approx([0.09, 0.49])


def test_timing_tolerant_identity_metrics_preserve_note_order_without_onset_matching() -> None:
    reference = [note(60, 0.0, 0.2), note(62, 0.3, 0.5), note(64, 0.6, 0.8)]
    estimated = [note(60, 0.4, 0.6), note(62, 0.7, 0.9), note(64, 1.0, 1.2)]

    metrics = melody_identity_metrics(reference, estimated)

    assert metrics.ordered_pitch.f1 == 1.0
    assert metrics.pitch_recall_ignoring_timing == 1.0
    assert metrics.interval_similarity == 1.0
    assert metrics.note_count_error == 0
    assert metrics.relative_ioi_mean_absolute_error_seconds == pytest.approx(0.0)
