import gzip
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_review_is_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENABLE_HUMTRANS_REVIEW", raising=False)
    assert client.get("/evaluation/humtrans/summary").status_code == 404


def _write_result(
    root: Path,
    *,
    key: str,
    pipeline: str,
    f1: float,
    failure_buckets: list[str],
) -> None:
    path = root / "VALID" / pipeline / f"{key}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": "humtrans-benchmark-item/1",
        "split": "VALID",
        "key": key,
        "pipeline": pipeline,
        "status": "succeeded",
        "reference_notes": [
            {"pitch": 60, "onset_seconds": 0.0, "offset_seconds": 0.5, "velocity": 100}
        ],
        "reference_issues": [],
        "estimated_notes": [{"pitch": 60.0, "start": 0.01, "end": 0.49}],
        "contour": [{"time": 0.0, "midi": 60.0, "confidence": 0.9, "voiced": True}],
        "metrics": {"notes": {"exact": {"f1": f1}}},
        "failure_buckets": failure_buckets,
        "timing": {"wall_seconds": 0.25, "cpu_seconds": 0.2},
        "audio_duration_seconds": 0.5,
    }
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(record, handle)


@pytest.fixture
def humtrans_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    data_root = tmp_path / "source"
    result_root = tmp_path / "results"
    audio_root = data_root / "audio" / "wav_data_sync_with_midi"
    audio_root.mkdir(parents=True)
    (audio_root / "alpha.wav").write_bytes(b"RIFFfixture-wave")
    (audio_root / "secret.wav").write_bytes(b"RIFFtest-wave")
    (data_root / "train_valid_test_keys.json").write_text(
        json.dumps({"TRAIN": [], "VALID": ["alpha", "beta"], "TEST": ["secret"]}),
        encoding="utf-8",
    )
    summary = {"schema_version": "humtrans-benchmark-summary/1", "attempted": 3}
    result_root.mkdir(parents=True)
    (result_root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (result_root / "audit_set.json").write_text(
        json.dumps({"split": "VALID", "cases": [{"key": "alpha"}]}), encoding="utf-8"
    )
    _write_result(
        result_root,
        key="alpha",
        pipeline="pyin",
        f1=0.9,
        failure_buckets=["timing"],
    )
    _write_result(
        result_root,
        key="alpha",
        pipeline="crepe",
        f1=0.8,
        failure_buckets=[],
    )
    _write_result(
        result_root,
        key="beta",
        pipeline="pyin",
        f1=0.4,
        failure_buckets=["missing"],
    )
    _write_result(
        result_root,
        key="secret",
        pipeline="pyin",
        f1=1.0,
        failure_buckets=[],
    )
    monkeypatch.setenv("HUMTRANS_DATA_ROOT", str(data_root))
    monkeypatch.setenv("HUMTRANS_RESULT_ROOT", str(result_root))
    monkeypatch.setenv("ENABLE_HUMTRANS_REVIEW", "1")
    return data_root, result_root


def test_summary_returns_persisted_summary_without_modifying_it(humtrans_artifacts) -> None:
    _data_root, result_root = humtrans_artifacts
    path = result_root / "summary.json"
    before = path.read_bytes()

    response = client.get("/evaluation/humtrans/summary")

    assert response.status_code == 200
    assert response.json() == {
        "schema_version": "humtrans-benchmark-summary/1",
        "attempted": 3,
    }
    assert path.read_bytes() == before


def test_audit_returns_only_the_persisted_validation_manifest(humtrans_artifacts) -> None:
    response = client.get("/evaluation/humtrans/audit")

    assert response.status_code == 200
    assert response.json()["split"] == "VALID"
    assert response.json()["total"] == 1
    assert response.json()["cases"] == [
        {"key": "alpha", "audit_priority": [], "judgments": None}
    ]


def test_audit_persists_independent_judgments_and_reports_incomplete_correlation(
    humtrans_artifacts,
) -> None:
    saved = client.put(
        "/evaluation/humtrans/audit/alpha/judgments",
        json={
            "alignment": "ALIGNMENT GOOD",
            "melodies": {"pyin": "GOOD", "crepe": "RECOGNIZABLE BUT WRONG"},
            "notes": "Reference attack matches the hum.",
        },
    )

    assert saved.status_code == 200
    assert saved.json()["judgments"]["alignment"] == "ALIGNMENT GOOD"
    manifest = client.get("/evaluation/humtrans/audit")
    assert manifest.json()["cases"][0]["judgments"]["melodies"] == {
        "pyin": "GOOD",
        "crepe": "RECOGNIZABLE BUT WRONG",
    }
    correlation = client.get("/evaluation/humtrans/audit/correlation")
    assert correlation.status_code == 200
    assert correlation.json()["status"] == "complete"
    assert correlation.json()["alignment_judgments"]["ALIGNMENT GOOD"] == 1


def test_audit_rejects_non_audit_and_test_keys(humtrans_artifacts) -> None:
    payload = {"alignment": "UNSURE", "melodies": {"pyin": "BAD", "crepe": "BAD"}}

    assert client.put("/evaluation/humtrans/audit/beta/judgments", json=payload).status_code == 404
    assert client.put("/evaluation/humtrans/audit/secret/judgments", json=payload).status_code == 404


def test_cases_are_filtered_sorted_paginated_and_compact(humtrans_artifacts) -> None:
    response = client.get(
        "/evaluation/humtrans/cases",
        params={
            "pipeline": "pyin",
            "sort_metric": "notes.exact.f1",
            "sort_direction": "asc",
            "limit": 1,
            "offset": 0,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 2
    assert payload["limit"] == 1
    assert payload["offset"] == 0
    assert payload["items"][0]["key"] == "beta"
    assert payload["items"][0]["metrics"]["notes"]["exact"]["f1"] == 0.4
    assert "contour" not in payload["items"][0]
    assert "estimated_notes" not in payload["items"][0]
    assert "reference_notes" not in payload["items"][0]

    filtered = client.get(
        "/evaluation/humtrans/cases",
        params={"pipeline": "pyin", "failure_bucket": "missing"},
    )
    assert filtered.status_code == 200
    assert [item["key"] for item in filtered.json()["items"]] == ["beta"]

    runtime_sorted = client.get(
        "/evaluation/humtrans/cases",
        params={"pipeline": "pyin", "sort_metric": "timing.wall_seconds"},
    )
    assert runtime_sorted.status_code == 200


def test_case_detail_combines_available_pipeline_records(humtrans_artifacts) -> None:
    response = client.get("/evaluation/humtrans/cases/VALID/alpha")

    assert response.status_code == 200
    payload = response.json()
    assert payload["key"] == "alpha"
    assert payload["reference"]["notes"][0]["pitch"] == 60
    assert set(payload["estimates"]) == {"pyin", "crepe"}
    assert payload["estimates"]["pyin"]["notes"][0]["pitch"] == 60.0
    assert payload["estimates"]["pyin"]["contour"][0]["midi"] == 60.0
    assert payload["estimates"]["pyin"]["failure_buckets"] == ["timing"]
    assert payload["estimates"]["pyin"]["timing"]["wall_seconds"] == 0.25


def test_case_audio_streams_existing_wav(humtrans_artifacts) -> None:
    response = client.get("/evaluation/humtrans/cases/VALID/alpha/audio")

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == b"RIFFfixture-wave"


@pytest.mark.parametrize(
    "url",
    [
        "/evaluation/humtrans/cases?split=TEST",
        "/evaluation/humtrans/cases/TEST/secret",
        "/evaluation/humtrans/cases/TEST/secret/audio",
    ],
)
def test_test_split_is_always_forbidden(humtrans_artifacts, url: str) -> None:
    response = client.get(url)

    assert response.status_code == 403


def test_test_key_cannot_be_inspected_through_a_reviewable_split(
    humtrans_artifacts,
) -> None:
    detail = client.get("/evaluation/humtrans/cases/VALID/secret")
    audio = client.get("/evaluation/humtrans/cases/VALID/secret/audio")

    assert detail.status_code == 404
    assert audio.status_code == 404


@pytest.mark.parametrize(
    "url",
    [
        "/evaluation/humtrans/cases/INVALID/alpha",
        "/evaluation/humtrans/cases/VALID/bad.key",
        "/evaluation/humtrans/cases/VALID/%2E%2E",
        "/evaluation/humtrans/cases/VALID/%2E%2E/audio",
    ],
)
def test_case_paths_reject_invalid_components(humtrans_artifacts, url: str) -> None:
    response = client.get(url, follow_redirects=False)

    assert response.status_code in {400, 404}
