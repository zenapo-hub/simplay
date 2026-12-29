import json
from pathlib import Path

import numpy as np

from app.config import MelodyConfig
from app.models import PitchFrame
from app.pyin_contour_stabilization_diagnostic import run


def test_run_reports_generic_short_contour_excursions_and_writes_comparable_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    audio_a = tmp_path / "request-a" / "normalized.wav"
    audio_b = tmp_path / "request-b" / "normalized.wav"
    for audio in (audio_a, audio_b):
        audio.parent.mkdir()
        audio.write_bytes(b"normalized wav")

    frames = [
        PitchFrame(time_seconds=index * 0.01, frequency_hz=220.0, midi=midi, voiced=True, voiced_probability=0.99)
        for index, midi in enumerate([57.0] * 9 + [60.0] * 2 + [57.0] * 9)
    ]
    monkeypatch.setattr(
        "app.pyin_contour_stabilization_diagnostic.librosa.load",
        lambda _audio, sr, mono: (np.ones(180, dtype=np.float32), sr),
    )
    monkeypatch.setattr("app.pyin_contour_stabilization_diagnostic.track_pitch", lambda _samples, _config: frames)

    result = run(
        audio_paths=[audio_a, audio_b],
        output_root=tmp_path / "diagnostics",
        config=MelodyConfig(sample_rate=100, hop_length=1, stable_pitch_duration_seconds=0.08),
    )

    assert [recording["sequence"] for recording in result["recordings"]] == [
        {"current": [57, 60, 57], "stabilized": [57]},
        {"current": [57, 60, 57], "stabilized": [57]},
    ]
    assert result["recordings"][0]["excursions"] == [
        {"pitch": 60, "start": 0.09, "end": 0.11, "duration_seconds": 0.02, "returns_to_pitch": 57}
    ]
    assert result["recordings"][0]["transitions"] == {
        "current": [
            {"from_pitch": 57, "to_pitch": 60, "time_seconds": 0.09},
            {"from_pitch": 60, "to_pitch": 57, "time_seconds": 0.11},
        ],
        "stabilized": [],
    }
    for recording in result["recordings"]:
        assert Path(recording["artifacts"]["current_timeline"]).is_file()
        assert Path(recording["artifacts"]["stabilized_timeline"]).is_file()
        assert Path(recording["artifacts"]["current_wav"]).is_file()
        assert Path(recording["artifacts"]["stabilized_wav"]).is_file()
    assert json.loads((tmp_path / "diagnostics" / "report.json").read_text()) == result
