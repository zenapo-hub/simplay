import numpy as np
import pytest

from app.onset_acoustic_diagnostic import score_metrics


def test_score_metrics_reports_separate_positive_negative_and_sustain_distributions() -> None:
    result = score_metrics(
        np.array([0.0, 0.1, 0.9, 1.0]),
        np.array([False, False, True, True]),
        sustain_mask=np.array([False, True, False, False]),
    )

    assert result["pr_auc"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["positive_frame_scores"]["p50"] == pytest.approx(0.95)
    assert result["negative_frame_scores"]["p50"] == pytest.approx(0.05)
    assert result["sustain_frame_scores"]["p50"] == pytest.approx(0.1)
