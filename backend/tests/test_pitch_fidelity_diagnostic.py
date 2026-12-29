import json
from pathlib import Path

import pytest

from app.humtrans_metrics import NoteEvent
from app.models import PitchFrame
from app.pitch_fidelity_diagnostic import run


def test_run_writes_an_empty_local_only_report_when_no_recordings_are_present(
    tmp_path: Path,
) -> None:
    result = run(
        input_root=tmp_path / "pitch-fidelity",
        output_root=tmp_path / "diagnostics",
        checkpoint=tmp_path / "temporal.pt",
    )

    assert result == {
        "schema_version": "poc-pitch-fidelity-diagnostic/1",
        "recording_count": 0,
        "recordings": [],
    }
    assert json.loads((tmp_path / "diagnostics" / "report.json").read_text()) == result


def test_run_writes_temporal_and_pitch_artifacts_with_separate_heuristic_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_root = tmp_path / "pitch-fidelity"
    audio = input_root / "take.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"local recording")
    checkpoint = tmp_path / "temporal.pt"
    checkpoint.write_bytes(b"frozen checkpoint")

    def fake_local_infer(*, audio: Path, checkpoint: Path, output: Path) -> dict:
        output.mkdir(parents=True)
        (output / "timeline.json").write_text("{}")
        (output / "melody.wav").write_bytes(b"render")
        return {
            "notes": [
                {"pitch": 60.0, "start": 0.0, "end": 0.2},
                {"pitch": 60.0, "start": 0.2, "end": 0.4},
                {"pitch": 67.0, "start": 0.4, "end": 0.6},
            ],
            "artifacts": {
                "timeline": str(output / "timeline.json"),
                "rendered_melody": str(output / "melody.wav"),
            },
        }

    monkeypatch.setattr("app.pitch_fidelity_diagnostic.local_infer", fake_local_infer)
    monkeypatch.setattr(
        "app.pitch_fidelity_diagnostic._pyin_diagnostic",
        lambda _: {
            "frames": [PitchFrame(time_seconds=0, frequency_hz=261.6, midi=60, voiced=True, voiced_probability=0.9)],
            "notes": [NoteEvent(60, 0.0, 0.2), NoteEvent(64, 0.2, 0.4)],
        },
    )
    monkeypatch.setattr(
        "app.pitch_fidelity_diagnostic._basic_pitch_diagnostic",
        lambda _: {"notes": [{"pitch": 60.0, "start": 0.0, "end": 0.2}]},
    )

    result = run(input_root=input_root, output_root=tmp_path / "diagnostics", checkpoint=checkpoint)

    recording = result["recordings"][0]
    assert recording["relative_intervals"] == {
        "temporal": [0.0, 7.0],
        "pyin": [4.0],
        "basic_pitch": [],
    }
    assert recording["pitch_flags"] == ["temporal_pyin_interval_mismatch"]
    assert recording["segmentation_flags"] == [
        "temporal_repeated_pitch_boundary",
        "temporal_pyin_note_count_disagreement",
        "temporal_basic_pitch_note_count_disagreement",
    ]
    assert (tmp_path / "diagnostics" / "take" / "temporal" / "timeline.json").is_file()
    assert (tmp_path / "diagnostics" / "take" / "temporal" / "melody.wav").is_file()
    contours = json.loads((tmp_path / "diagnostics" / "take" / "pitch-contours.json").read_text())
    assert contours["pyin_frames"][0]["midi"] == 60.0
