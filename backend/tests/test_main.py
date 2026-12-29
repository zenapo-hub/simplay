from fastapi.testclient import TestClient
from pathlib import Path
import json
import subprocess

import numpy as np

from app.chord_analysis import _key_diagnostics
from app.main import _display_title, app
from app.config import MelodyConfig
from app.models import DetectedNote, MidiTranscription, PitchFrame, TranscriptionResponse

client = TestClient(app)


def chord_key_payload(key: str = "A minor") -> dict[str, object]:
    root_pitch_class = 9 if key == "A minor" else 2
    mode = "minor" if key.endswith("minor") else "major"
    candidate = {"key": key, "root_pitch_class": root_pitch_class, "mode": mode, "raw_chroma_score": 12.0}
    return {
        "detected_key": key,
        "key_display_label": f"Likely key: {key}",
        "key_detection": {
            "best_key": candidate,
            "second_best_key": candidate,
            "score_margin": 0.0,
            "relative_major_minor": None,
            "is_relative_major_minor_ambiguous": False,
        },
    }


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chord_file_endpoint_validates_format_and_returns_a_real_analysis_contract(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.analyze_uploaded_audio",
        lambda content, suffix: {
            "title": "Uploaded audio",
            "duration_seconds": 8.0,
            "segments": [{"start_seconds": 0.0, "end_seconds": 8.0, "chord": "Am"}],
        } | chord_key_payload(),
    )
    response = client.post("/chords/analyze-file", files={"audio": ("song.wav", b"audio", "audio/wav")})
    assert response.status_code == 200
    assert response.json()["filename"] == "song.wav"
    assert response.json()["title"] == "song"
    assert response.json()["analysis_window_seconds"] == 4.0
    assert response.json()["detected_key"] == "A minor"
    assert response.json()["segments"] == [{
        "start_seconds": 0.0,
        "end_seconds": 8.0,
        "duration_seconds": 8.0,
        "chord": "Am",
        "is_short_terminal_segment": False,
    }]

    rejected = client.post("/chords/analyze-file", files={"audio": ("song.txt", b"text", "text/plain")})
    assert rejected.status_code == 415
    assert rejected.json()["detail"]["code"] == "unsupported_audio_format"


def test_chord_file_endpoint_normalizes_an_mp4_audio_stream(tmp_path: Path) -> None:
    source = tmp_path / "audio.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac", "-y", str(source)],
        check=True,
    )
    response = client.post("/chords/analyze-file", files={"audio": (source.name, source.read_bytes(), "video/mp4")})
    assert response.status_code == 200
    assert response.json()["segments"]


def test_chord_file_endpoint_flags_a_short_terminal_segment(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.analyze_uploaded_audio",
        lambda content, suffix: {
            "duration_seconds": 10.0,
            "analysis_window_seconds": 4.0,
            "segments": [
                {"start_seconds": 0.0, "end_seconds": 8.0, "chord": "D"},
                {"start_seconds": 8.0, "end_seconds": 10.0, "chord": "Bm"},
            ],
        } | chord_key_payload("D major"),
    )

    response = client.post("/chords/analyze-file", files={"audio": ("song.wav", b"audio", "audio/wav")})

    assert response.status_code == 200
    assert response.json()["segments"][-1] == {
        "start_seconds": 8.0,
        "end_seconds": 10.0,
        "duration_seconds": 2.0,
        "chord": "Bm",
        "is_short_terminal_segment": True,
    }


def test_key_diagnostics_reports_relative_major_minor_ambiguity() -> None:
    chroma = np.zeros(12)
    chroma[[2, 4, 6, 7, 9, 11]] = 1.0  # Notes shared by D major and B minor.

    diagnostics = _key_diagnostics(chroma)

    assert diagnostics["detected_key"] == "D major"
    assert diagnostics["key_display_label"] == "D major / B minor"
    assert diagnostics["key_detection"]["is_relative_major_minor_ambiguous"] is True
    assert diagnostics["key_detection"]["relative_major_minor"]["major_key"]["key"] == "D major"
    assert diagnostics["key_detection"]["relative_major_minor"]["minor_key"]["key"] == "B minor"


def test_display_title_removes_empty_filename_suffixes() -> None:
    assert _display_title("Y2Mate.is - -.mp4") == "Y2Mate.is"


def test_cors_allows_put_requests_from_the_configured_frontend() -> None:
    response = client.options(
        "/evaluation/humtrans/audit/alpha/judgments",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "PUT",
        },
    )

    assert response.status_code == 200
    assert "PUT" in response.headers["access-control-allow-methods"]


def test_harmonize_endpoint_preserves_source_and_returns_three_options() -> None:
    notes = [
        DetectedNote(
            name=name,
            pitch=pitch,
            start_seconds=index * 0.5,
            end_seconds=(index + 1) * 0.5,
            duration_seconds=0.5,
            velocity=97,
            boundary_reason="pitch",
        ).model_dump()
        for index, (name, pitch) in enumerate([("C4", 60), ("E4", 64), ("G4", 67)])
    ]

    response = client.post("/harmonize", json={"notes": notes})

    assert response.status_code == 200
    assert response.json()["source_melody"] == notes
    assert len(response.json()["options"]) == 3


def test_harmonize_endpoint_rejects_fewer_than_two_notes() -> None:
    note = DetectedNote(
        name="C4",
        pitch=60,
        start_seconds=0,
        end_seconds=1,
        duration_seconds=1,
        velocity=100,
    )

    response = client.post("/harmonize", json={"notes": [note.model_dump()]})

    assert response.status_code == 422


def test_transcribe_returns_midi_and_notes(monkeypatch) -> None:
    expected = TranscriptionResponse(
        basic_pitch=MidiTranscription(
            midi_filename="basic-pitch.mid",
            midi_base64="TVRoZA==",
            notes=[
                DetectedNote(
                    name="A4",
                    pitch=69,
                    start_seconds=0.1,
                    end_seconds=0.6,
                    duration_seconds=0.5,
                    velocity=100,
                )
            ],
        ),
        pyin_frames=[
            PitchFrame(
                time_seconds=0.1,
                frequency_hz=440,
                midi=69,
                voiced=True,
                voiced_probability=0.99,
            )
        ],
        clean_melody=MidiTranscription(
            midi_filename="clean-melody.mid",
            midi_base64="TVRoZA==",
            notes=[],
        ),
        settings=MelodyConfig().response_model(),
    )

    def fake_transcribe(audio: bytes, suffix: str) -> TranscriptionResponse:
        assert audio == b"recording"
        assert suffix == ".webm"
        return expected

    monkeypatch.setattr("app.main.transcribe_audio", fake_transcribe)

    response = client.post(
        "/transcribe",
        files={"audio": ("recording.webm", b"recording", "audio/webm")},
    )

    assert response.status_code == 200
    assert response.json() == expected.model_dump()


def test_transcribe_rejects_empty_recording() -> None:
    response = client.post(
        "/transcribe",
        files={"audio": ("recording.webm", b"", "audio/webm")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "The recording is empty"}


def test_hum_song_transcribe_keeps_the_sung_pitch_and_persists_the_request(
    monkeypatch, tmp_path: Path
) -> None:
    diagnostic_root = tmp_path / "data" / "local-tests" / "web"
    monkeypatch.setenv("HUM_SONG_WEB_DIAGNOSTIC_ROOT", str(diagnostic_root))
    fixture = tmp_path / "fixture.webm"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "libopus", "-y", str(fixture)],
        check=True,
    )

    response = client.post(
        "/hum-song/transcribe",
        files={"audio": (fixture.name, fixture.read_bytes(), "audio/webm")},
    )

    assert response.status_code == 200
    payload = response.json()
    request_id = payload["request_id"]
    assert payload["model_version"] == "hum-melody-crepe/27"
    assert {note["pitch"] for note in payload["clean_melody"]["notes"]} == {69}
    assert payload["clean_melody"]["midi_filename"] == "hum-song.mid"
    assert payload["clean_melody"]["midi_base64"]
    assert payload["clean_melody"]["notes"]
    bundle = diagnostic_root / request_id
    metadata = json.loads((bundle / "metadata.json").read_text())
    timeline = json.loads((bundle / "timeline.json").read_text())
    assert metadata["pitch_source"] == "crepe"
    assert metadata["learned"] is True
    assert timeline["notes"] and all(note["pitch"] == 69 for note in timeline["notes"])
    assert {path.name for path in bundle.iterdir()} == {
        "original.webm", "normalized.wav", "timeline.json", "melody.mid", "melody.wav", "metadata.json", "pitch-frames.json"
    }
    # A cached extraction still creates a complete, independently owned request.
    replay = client.post('/hum-song/transcribe', files={'audio': ('replay.webm', fixture.read_bytes(), 'audio/webm')})
    assert replay.status_code == 200
    again = replay.json()
    assert again['request_id'] != request_id
    assert again['clean_melody'] == payload['clean_melody']
    second_bundle = diagnostic_root / again['request_id']
    assert {p.name for p in second_bundle.iterdir()} == {p.name for p in bundle.iterdir()}
    assert (second_bundle/'original.webm').read_bytes() == fixture.read_bytes()
    assert json.loads((second_bundle/'metadata.json').read_text()) == metadata

    for options, status, expected in [({'written_notes': 'C↓'}, 'matched', [48]),
                                      ({'written_notes': 'C C'}, 'count_mismatch', [69]),
                                      ({'major_tonic': '0'}, 'key_only', [69])]:
        guided = client.post('/hum-song/transcribe', data=options,
                             files={'audio': ('guided.webm', fixture.read_bytes(), 'audio/webm')})
        assert guided.status_code == 200
        take = guided.json()
        assert take['score_status'] == status
        assert [n['pitch'] for n in take['clean_melody']['notes']] == expected
        assert bool(take['pitch_contour']) == (status == 'count_mismatch')
        saved = client.get(f"/hum-song/recordings/{take['request_id']}/result")
        assert saved.status_code == 200
        restored = saved.json()
        assert restored['score_status'] == take['score_status']
        assert restored['request_id'] == take['request_id']
        assert restored['clean_melody']['midi_base64'] == take['clean_melody']['midi_base64']
        for original, reopened in zip(take['clean_melody']['notes'], restored['clean_melody']['notes'], strict=True):
            assert {k:v for k,v in original.items() if k != 'boundary_reason'} == {k:v for k,v in reopened.items() if k != 'boundary_reason'}



def test_reference_dataset_is_available() -> None:
    response = client.get("/evaluation/references")

    assert response.status_code == 200
    assert len(response.json()) == 18
    assert response.json()[0]["id"] == "step_up"


def test_batch_endpoints_report_empty_dataset_and_missing_experiment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVALUATION_DATA_ROOT", str(tmp_path))

    dataset = client.get("/evaluation/batch/dataset")
    create = client.post("/evaluation/batch/experiments", json={})
    missing = client.get("/evaluation/batch/experiments/00000000-0000-0000-0000-000000000001")

    assert dataset.status_code == 200
    assert dataset.json()["recording_count"] == 0
    assert dataset.json()["current_defaults"] == MelodyConfig.from_environment().response_model().model_dump()
    assert create.status_code == 400
    assert create.json() == {"detail": "No valid persisted recordings match the selected dataset"}
    assert missing.status_code == 404


def test_hybrid_endpoints_report_empty_dataset_and_missing_records(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVALUATION_DATA_ROOT", str(tmp_path))

    dataset = client.get("/evaluation/hybrid")
    missing = client.get("/evaluation/hybrid/missing-recording")
    judgment = client.post(
        "/evaluation/hybrid/judgments",
        json={
            "recording_id": "missing-recording",
            "evaluation_id": "missing-evaluation",
            "choice": "C_BETTER",
        },
    )

    assert dataset.status_code == 200
    assert dataset.json()["recording_count"] == 0
    assert missing.status_code == 404
    assert judgment.status_code == 404


def test_extractor_endpoints_report_empty_dataset_and_missing_records(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVALUATION_DATA_ROOT", str(tmp_path))

    dataset = client.get("/evaluation/extractors")
    missing = client.get("/evaluation/extractors/missing-recording")
    judgment = client.post(
        "/evaluation/extractors/judgments",
        json={
            "recording_id": "missing-recording",
            "evaluation_id": "missing-evaluation",
            "choice": "D_BETTER",
        },
    )

    assert dataset.status_code == 200
    assert dataset.json()["recording_count"] == 0
    assert dataset.json()["extracted_recording_count"] == 0
    assert dataset.json()["settings"] is None
    assert missing.status_code == 404
    assert judgment.status_code == 404


def test_crepe_run_accepts_extractor_specific_settings(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVALUATION_DATA_ROOT", str(tmp_path))
    captured = {}

    def fake_run(repository, config, *, force):
        captured["config"] = config
        captured["force"] = force
        return 7

    monkeypatch.setattr("app.main.run_crepe_extraction", fake_run)

    response = client.post(
        "/evaluation/extractors/crepe/run",
        params={
            "model": "tiny",
            "decoder": "weighted_argmax",
            "hop_length": 80,
            "force": True,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"processed_recordings": 7}
    assert captured["config"].model == "tiny"
    assert captured["config"].decoder == "weighted_argmax"
    assert captured["config"].hop_length == 80
    assert captured["force"] is True


def test_crepe_recovery_endpoints_report_empty_dataset_and_missing_record(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("EVALUATION_DATA_ROOT", str(tmp_path))

    dataset = client.get("/evaluation/crepe-recovery")
    missing = client.get("/evaluation/crepe-recovery/missing-recording")
    judgment = client.post(
        "/evaluation/crepe-recovery/judgments",
        json={
            "recording_id": "missing-recording",
            "evaluation_id": "missing-evaluation",
            "candidate_version": "crepe-missing-pitch-recovery/1",
            "choice": "E_BETTER",
        },
    )

    assert dataset.status_code == 200
    assert dataset.json()["recording_count"] == 0
    assert dataset.json()["listening_gate_open"] is False
    assert missing.status_code == 404
    assert judgment.status_code == 404


def test_evaluate_recleans_existing_pitch_frames() -> None:
    settings = MelodyConfig(
        sample_rate=100,
        frame_length=20,
        hop_length=10,
        median_filter_frames=1,
        stable_pitch_duration_seconds=0.1,
        minimum_note_duration_seconds=0.1,
    ).response_model()
    pitch_frames = []
    for index, pitch in enumerate([60, 60, 64, 64, 67, 67, 72, 72, 72, 72]):
        pitch_frames.append(
            PitchFrame(
                time_seconds=index * 0.1,
                frequency_hz=440,
                midi=pitch,
                voiced=True,
                voiced_probability=0.95,
            ).model_dump()
        )

    response = client.post(
        "/evaluation/evaluate",
        json={
            "reference_id": "triad_leap",
            "pyin_frames": pitch_frames,
            "settings": settings.model_dump(),
        },
    )

    assert response.status_code == 200
    assert [note["name"] for note in response.json()["clean_melody"]["notes"]] == [
        "C4",
        "E4",
        "G4",
        "C5",
    ]
    assert [
        note["name"]
        for note in response.json()["timing_improved_clean_melody"]["notes"]
    ] == ["C4", "E4", "G4", "C5"]
    assert response.json()["metrics"]["melody_match"] == 100


def test_evaluate_exposes_timing_candidate_without_replacing_clean_melody() -> None:
    settings = MelodyConfig(
        sample_rate=100,
        frame_length=20,
        hop_length=10,
        median_filter_frames=1,
        stable_pitch_duration_seconds=0.2,
        minimum_note_duration_seconds=0.15,
        repeated_note_onset_threshold=0.5,
        repeated_note_rms_dip_ratio=0.75,
        repeated_note_energy_lookback_seconds=0.2,
    ).response_model()
    pitch_frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=440 if pitch is not None else None,
            midi=pitch,
            voiced=pitch is not None,
            voiced_probability=probability,
            onset_strength=0.9 if index == 1 else 0,
            rms=[0.05, 0.5, 0.4, 0.3][index],
        ).model_dump()
        for index, (pitch, probability) in enumerate(
            [(None, 0), (72, 0.4), (72, 0.95), (72, 0.95)]
        )
    ]

    response = client.post(
        "/evaluation/evaluate",
        json={
            "reference_id": "triad_leap",
            "pyin_frames": pitch_frames,
            "settings": settings.model_dump(),
        },
    )

    assert response.status_code == 200
    assert response.json()["clean_melody"]["notes"][0]["start_seconds"] == 0.2
    assert (
        response.json()["timing_improved_clean_melody"]["notes"][0]["start_seconds"]
        == 0.1
    )
    assert (
        response.json()["fast_phrase_candidate_clean_melody"]["notes"]
        == response.json()["clean_melody"]["notes"]
    )


def test_persisted_evaluation_can_be_recleaned_and_retranscribed(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVALUATION_DATA_ROOT", str(tmp_path))
    settings = MelodyConfig(
        sample_rate=100,
        frame_length=20,
        hop_length=10,
        median_filter_frames=1,
        stable_pitch_duration_seconds=0.1,
        minimum_note_duration_seconds=0.1,
    ).response_model()
    pitch_frames = [
        PitchFrame(
            time_seconds=index * 0.1,
            frequency_hz=440,
            midi=pitch,
            voiced=True,
            voiced_probability=0.95,
        )
        for index, pitch in enumerate([60, 60, 64, 64, 67, 67, 72, 72, 72, 72])
    ]
    transcription = TranscriptionResponse(
        basic_pitch=MidiTranscription(
            midi_filename="basic-pitch.mid",
            midi_base64="TVRoZA==",
            notes=[],
        ),
        pyin_frames=pitch_frames,
        clean_melody=MidiTranscription(
            midi_filename="clean-melody.mid",
            midi_base64="TVRoZA==",
            notes=[],
        ),
        settings=settings,
    )
    transcription_calls = []

    def fake_transcribe(audio, suffix, config=None, normalized_output_path=None):
        transcription_calls.append((audio, suffix, config))
        assert normalized_output_path is not None
        normalized_output_path.write_bytes(b"normalized wav")
        return transcription

    monkeypatch.setattr("app.main.transcribe_audio", fake_transcribe)

    created = client.post(
        "/evaluation/recordings",
        data={"reference_id": "triad_leap"},
        files={"audio": ("recording.webm", b"recording", "audio/webm")},
    )

    assert created.status_code == 200
    detail = created.json()
    recording_id = detail["recording"]["id"]
    evaluation_id = detail["evaluation"]["id"]
    assert len(transcription_calls) == 1
    assert "clean_melody" not in detail["analysis"]
    assert (tmp_path / recording_id / "original.webm").read_bytes() == b"recording"
    assert (tmp_path / recording_id / "analyses" / detail["analysis"]["id"] / "normalized.wav").is_file()

    history = client.get("/evaluation/runs")
    loaded = client.get(f"/evaluation/runs/{evaluation_id}")
    audio = client.get(f"/evaluation/recordings/{recording_id}/audio")

    assert history.status_code == 200
    assert len(history.json()) == 1
    assert loaded.json()["evaluation"]["id"] == evaluation_id
    assert audio.content == b"recording"

    rerun_request = {"reference_id": "triad_leap", "settings": settings.model_dump()}
    recleaned = client.post(f"/evaluation/runs/{evaluation_id}/reclean", json=rerun_request)

    assert recleaned.status_code == 200
    assert recleaned.json()["analysis"]["id"] == detail["analysis"]["id"]
    assert recleaned.json()["evaluation"]["id"] != evaluation_id
    assert len(transcription_calls) == 1

    retranscribed = client.post(
        f"/evaluation/recordings/{recording_id}/retranscribe", json=rerun_request
    )

    assert retranscribed.status_code == 200
    assert retranscribed.json()["analysis"]["id"] != detail["analysis"]["id"]
    assert len(transcription_calls) == 2
    assert len(list((tmp_path / recording_id / "analyses").iterdir())) == 2
    assert len(client.get("/evaluation/runs").json()) == 3

    single_run_ids = [run["id"] for run in client.get("/evaluation/runs").json()]
    dataset = client.get("/evaluation/batch/dataset")
    batch = client.post("/evaluation/batch/experiments", json={})

    assert dataset.status_code == 200
    assert dataset.json()["recording_count"] == 1
    assert batch.status_code == 200
    assert batch.json()["configurations"][0]["name"] == "Current Defaults"
    assert len(transcription_calls) == 2
    assert [run["id"] for run in client.get("/evaluation/runs").json()] == single_run_ids


def test_saved_hum_can_be_reopened_without_recording_again(monkeypatch, tmp_path):
    root = tmp_path / "recordings"
    key = "9d9a11f2-a076-4887-ad59-7dde1896b959"
    saved = root / key
    saved.mkdir(parents=True)
    (saved / "metadata.json").write_text("{}")
    (saved / "original.webm").write_bytes(b"saved audio")
    monkeypatch.setenv("HUM_SONG_WEB_DIAGNOSTIC_ROOT", str(root))
    latest = client.get("/hum-song/latest")
    assert latest.status_code == 200
    assert latest.json()["recording_id"] == key
    assert client.get(latest.json()["audio_path"]).content == b"saved audio"
    assert client.get("/hum-song/recordings/not-a-uuid/audio").status_code == 404
