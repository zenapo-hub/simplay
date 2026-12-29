import numpy as np

from app.onset_timing_audit import event_metrics, frozen_threshold_peaks


def test_frozen_threshold_peaks_applies_the_existing_threshold_and_refractory() -> None:
    peaks = frozen_threshold_peaks(np.array([0.1, 0.7, 0.6, 0.8, 0.1, 0.9, 0.1]))

    assert peaks == [5]


def test_event_metrics_matches_one_prediction_to_one_reference() -> None:
    result = event_metrics([10, 30], [9, 11, 32, 50], 20)

    assert result == {"precision": 0.5, "recall": 1.0, "f1": 2 / 3, "matched": 2, "missed": 0, "false_positives": 2}
