import json

from fastapi.testclient import TestClient

from app.main import app


def test_timing_audit_serves_prioritised_cases_and_persists_decisions(tmp_path, monkeypatch) -> None:
    root = tmp_path / "onset-timing-audit-v1"
    (root / "audio").mkdir(parents=True)
    (root / "plots").mkdir()
    cases = [
        {"audio_excerpt": "/app/data/benchmarks/humtrans/diagnostics/onset-timing-audit-v1/audio/repeat.wav", "diagnostic_plot": "/app/data/benchmarks/humtrans/diagnostics/onset-timing-audit-v1/plots/repeat.svg", "audit_group": "same_pitch_repeated_onsets", "recording_id": "train-a", "onset_type": "same_pitch_repeated", "offset_ms": 80},
        {"audio_excerpt": "/app/data/benchmarks/humtrans/diagnostics/onset-timing-audit-v1/audio/change.wav", "diagnostic_plot": "/app/data/benchmarks/humtrans/diagnostics/onset-timing-audit-v1/plots/change.svg", "audit_group": "pitch_change_onsets", "recording_id": "train-b", "onset_type": "pitch_change", "offset_ms": 20},
    ]
    (root / "report.json").write_text(json.dumps({"audit_cases": cases}), encoding="utf-8")
    (root / "audio" / "repeat.wav").write_bytes(b"audio")
    (root / "plots" / "repeat.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setenv("HUMTRANS_DIAGNOSTIC_ROOT", str(tmp_path))
    client = TestClient(app)

    listing = client.get("/evaluation/onset-timing-audit/cases")
    assert listing.status_code == 200
    assert [case["id"] for case in listing.json()["cases"]] == ["repeat", "change"]

    saved = client.put("/evaluation/onset-timing-audit/cases/repeat/decision", json={"comparison": "BOTH ACCEPTABLE", "audible_rearticulation": "YES"})
    assert saved.status_code == 200
    assert saved.json()["summary"]["overall"]["reviewed"] == 1
    assert saved.json()["summary"]["by_onset_type"]["same_pitch_repeated"]["audible_rearticulation_yes_percent"] == 100
    assert json.loads((root / "review-decisions.json").read_text(encoding="utf-8"))["decisions"]["repeat"]["comparison"] == "BOTH ACCEPTABLE"
