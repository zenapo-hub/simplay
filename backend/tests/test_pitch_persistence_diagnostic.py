import hashlib
from pathlib import Path

import pytest

from app import pitch_persistence_diagnostic as diagnostic
from app.pitch_persistence_diagnostic import backdated_pitch_events, sha256_file


def test_backdated_pitch_events_confirms_a_stable_pitch_at_its_first_frame() -> None:
    events = backdated_pitch_events(
        [0, 60, 60, 60, 62, 62, 0],
        minimum_persistence_frames=3,
        frame_step_seconds=0.01,
    )

    assert events == [
        {
            "pitch": 60,
            "candidate_start_frame": 1,
            "confirmed_frame": 3,
            "start": 0.01,
            "end": 0.04,
        }
    ]


@pytest.mark.parametrize(
    ("pitches", "minimum_persistence_frames", "expected"),
    [
        ([], 3, []),
        ([0, 0, 0], 3, []),
        ([60, 60], 3, []),
        (
            [60, 60, 60],
            3,
            [
                {
                    "pitch": 60,
                    "candidate_start_frame": 0,
                    "confirmed_frame": 2,
                    "start": 0.0,
                    "end": 0.03,
                }
            ],
        ),
        (
            [60, 60, 60, 62, 62, 62],
            3,
            [
                {
                    "pitch": 60,
                    "candidate_start_frame": 0,
                    "confirmed_frame": 2,
                    "start": 0.0,
                    "end": 0.03,
                },
                {
                    "pitch": 62,
                    "candidate_start_frame": 3,
                    "confirmed_frame": 5,
                    "start": 0.03,
                    "end": 0.06,
                },
            ],
        ),
        (
            [60, 60, 60, 0, 62, 62],
            3,
            [
                {
                    "pitch": 60,
                    "candidate_start_frame": 0,
                    "confirmed_frame": 2,
                    "start": 0.0,
                    "end": 0.03,
                }
            ],
        ),
        (
            [60, 62],
            1,
            [
                {
                    "pitch": 60,
                    "candidate_start_frame": 0,
                    "confirmed_frame": 0,
                    "start": 0.0,
                    "end": 0.01,
                },
                {
                    "pitch": 62,
                    "candidate_start_frame": 1,
                    "confirmed_frame": 1,
                    "start": 0.01,
                    "end": 0.02,
                },
            ],
        ),
    ],
)
def test_backdated_pitch_events_covers_user_pitch_sequences(
    pitches: list[int], minimum_persistence_frames: int, expected: list[dict[str, int | float]]
) -> None:
    assert backdated_pitch_events(
        pitches,
        minimum_persistence_frames=minimum_persistence_frames,
        frame_step_seconds=0.01,
    ) == expected


@pytest.mark.parametrize(
    ("minimum_persistence_frames", "frame_step_seconds"),
    [(0, 0.01), (1, 0.0)],
)
def test_backdated_pitch_events_rejects_invalid_configuration(
    minimum_persistence_frames: int, frame_step_seconds: float
) -> None:
    with pytest.raises(ValueError):
        backdated_pitch_events(
            [60],
            minimum_persistence_frames=minimum_persistence_frames,
            frame_step_seconds=frame_step_seconds,
        )


def test_main_uses_the_exact_cli_options_and_rounds_persistence_up_to_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    observed: dict[str, object] = {}

    def fake_run(**kwargs: object) -> dict[str, str]:
        observed.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(diagnostic, "run", fake_run)

    assert diagnostic.main(
        [
            "--audio",
            str(tmp_path / "input.wav"),
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--output",
            str(tmp_path / "output"),
            "--persistence-ms",
            "21",
        ]
    ) == 0

    assert observed == {
        "audio": tmp_path / "input.wav",
        "checkpoint": tmp_path / "checkpoint.pt",
        "output_root": tmp_path / "output",
        "minimum_persistence_frames": 3,
    }
    assert capsys.readouterr().out == '{"status": "ok"}\n'


@pytest.mark.parametrize(
    "argv",
    [
        ["--checkpoint", "checkpoint.pt", "--output", "out", "--persistence-ms", "30"],
        ["--audio", "input.wav", "--output", "out", "--persistence-ms", "30"],
        ["--audio", "input.wav", "--checkpoint", "checkpoint.pt", "--persistence-ms", "30"],
        ["--audio", "input.wav", "--checkpoint", "checkpoint.pt", "--output", "out"],
        ["--audio", "input.wav", "--checkpoint", "checkpoint.pt", "--output-root", "out", "--persistence-ms", "30"],
        ["--audio", "input.wav", "--checkpoint", "checkpoint.pt", "--output", "out", "--persistence-ms", "0"],
    ],
)
def test_main_rejects_missing_legacy_and_nonpositive_cli_options(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        diagnostic.main(argv)


def test_sha256_file_hashes_the_exact_artifact_bytes(tmp_path: Path) -> None:
    artifact = tmp_path / "checkpoint.pt"
    artifact.write_bytes(b"frozen temporal checkpoint\x00")

    assert sha256_file(artifact) == hashlib.sha256(artifact.read_bytes()).hexdigest()
