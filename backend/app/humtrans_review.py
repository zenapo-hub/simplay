from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal, Mapping

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


DEFAULT_DATA_ROOT = Path("/app/data/benchmarks/humtrans/source")
DEFAULT_RESULT_ROOT = Path("/app/data/benchmarks/humtrans/results")
REVIEWABLE_SPLITS = ("VALID",)
PIPELINES = ("pyin", "crepe", "basic_pitch")
SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
AUDIT_JUDGMENTS_FILENAME = "human_audit_judgments.json"
ALIGNMENT_JUDGMENTS = {
    "ALIGNMENT GOOD",
    "ALIGNMENT TOO EARLY",
    "ALIGNMENT TOO LATE",
    "ALIGNMENT CLEARLY WRONG",
    "UNSURE",
}
MELODY_JUDGMENTS = {"GOOD", "RECOGNIZABLE BUT WRONG", "BAD"}


class AuditMelodyJudgments(BaseModel):
    pyin: Literal["GOOD", "RECOGNIZABLE BUT WRONG", "BAD"]
    crepe: Literal["GOOD", "RECOGNIZABLE BUT WRONG", "BAD"]


class AuditJudgmentPayload(BaseModel):
    alignment: Literal[
        "ALIGNMENT GOOD",
        "ALIGNMENT TOO EARLY",
        "ALIGNMENT TOO LATE",
        "ALIGNMENT CLEARLY WRONG",
        "UNSURE",
    ]
    melodies: AuditMelodyJudgments
    notes: str | None = Field(default=None, max_length=4000)

def _review_enabled() -> None:
    if os.getenv("ENABLE_HUMTRANS_REVIEW") != "1":
        raise HTTPException(status_code=404, detail="HumTrans review is disabled")


router = APIRouter(
    prefix="/evaluation/humtrans",
    tags=["humtrans-review"],
    dependencies=[Depends(_review_enabled)],
)


def _data_root() -> Path:
    return Path(os.getenv("HUMTRANS_DATA_ROOT", str(DEFAULT_DATA_ROOT)))


def _result_root() -> Path:
    return Path(os.getenv("HUMTRANS_RESULT_ROOT", str(DEFAULT_RESULT_ROOT)))


def _audit_manifest() -> dict[str, Any]:
    audit = _read_json(_result_root() / "audit_set.json")
    cases = audit.get("cases")
    if audit.get("split") != "VALID" or not isinstance(cases, list):
        raise HTTPException(status_code=403, detail="HumTrans TEST review is forbidden")
    keys = [item.get("key") for item in cases if isinstance(item, Mapping)]
    if len(keys) != len(cases) or any(
        not isinstance(key, str) or not SAFE_COMPONENT.fullmatch(key) for key in keys
    ):
        raise HTTPException(status_code=500, detail="HumTrans audit manifest is invalid")
    if not set(keys).issubset(_review_keys("VALID")):
        raise HTTPException(status_code=500, detail="HumTrans audit exceeds the VALID selection")
    return audit


def _audit_judgments() -> dict[str, dict[str, Any]]:
    path = _result_root() / AUDIT_JUDGMENTS_FILENAME
    if not path.exists():
        return {}
    payload = _read_json(path)
    judgments = payload.get("judgments")
    if not isinstance(judgments, Mapping):
        raise HTTPException(status_code=500, detail="HumTrans audit judgments are invalid")
    return {str(key): dict(value) for key, value in judgments.items() if isinstance(value, Mapping)}


def _write_audit_judgments(judgments: Mapping[str, Mapping[str, Any]]) -> None:
    path = _result_root() / AUDIT_JUDGMENTS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                {"schema_version": "humtrans-human-audit/1", "judgments": judgments},
                handle,
                sort_keys=True,
                separators=(",", ":"),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _split(value: str) -> str:
    split = value.upper()
    if split == "TEST":
        raise HTTPException(status_code=403, detail="HumTrans TEST review is forbidden")
    if split not in REVIEWABLE_SPLITS:
        raise HTTPException(status_code=400, detail="Invalid HumTrans split")
    return split


def _component(value: str, label: str) -> str:
    if not SAFE_COMPONENT.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return value


def _pipeline(value: str | None) -> str | None:
    if value is None:
        return None
    if value not in PIPELINES:
        raise HTTPException(status_code=400, detail="Invalid HumTrans pipeline")
    return value


def _read_json(path: Path, *, compressed: bool = False) -> dict[str, Any]:
    if not path.is_file():
        raise HTTPException(status_code=404, detail="HumTrans artifact not found")
    try:
        if compressed:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="HumTrans artifact is unreadable") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=500, detail="HumTrans artifact has an invalid shape")
    return payload


def _split_keys(split: str) -> set[str]:
    manifest = _read_json(_data_root() / "train_valid_test_keys.json")
    keys = manifest.get(split)
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        raise HTTPException(status_code=500, detail="HumTrans split manifest is invalid")
    return set(keys)


def _review_keys(split: str) -> set[str]:
    summary = _read_json(_result_root() / "summary.json")
    if "TEST" in summary.get("splits", []):
        raise HTTPException(status_code=403, detail="HumTrans TEST review is forbidden")
    selection = summary.get("selection", {})
    if selection.get("kind") != "sha256_sample":
        return _split_keys(split)
    size = selection.get("sample_size_per_split")
    seed = selection.get("seed")
    if not isinstance(size, int) or size < 0 or not isinstance(seed, str):
        raise HTTPException(status_code=500, detail="HumTrans summary selection is invalid")
    return set(
        sorted(
            _split_keys(split),
            key=lambda key: hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest(),
        )[:size]
    )


def _compact_record(
    record: Mapping[str, Any], split: str, pipeline: str, key: str
) -> dict[str, Any]:
    return {
        "split": split,
        "key": key,
        "pipeline": pipeline,
        "status": record.get("status"),
        "audio_duration_seconds": record.get("audio_duration_seconds"),
        "metrics": record.get("metrics", {}),
        "alignment": _review_alignment(record),
        "failure_buckets": record.get("failure_buckets", []),
        "timing": record.get("timing", {}),
        "error": record.get("error"),
    }


def _review_alignment(record: Mapping[str, Any]) -> dict[str, Any] | None:
    calibration = record.get("evaluation_alignment")
    if not isinstance(calibration, Mapping):
        return None
    activity = calibration.get("activity_alignment", {})
    aligned = calibration.get("aligned_metrics", {})
    if not isinstance(activity, Mapping) or not isinstance(aligned, Mapping):
        return None
    raw = record.get("metrics", {})
    return {
        "reference_shift_seconds": activity.get("reference_shift_seconds"),
        "audio_activity_onset_seconds": activity.get("first_reliable_activity_seconds"),
        "metrics": {
            "raw": raw.get("notes", {}) if isinstance(raw, Mapping) else {},
            "aligned": aligned.get("notes", {}),
        },
    }


def _audit_metrics(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    aligned: dict[str, Any] = {}
    timing_free: dict[str, Any] = {}
    for pipeline, record in records.items():
        raw[pipeline] = record.get("metrics", {})
        calibration = record.get("evaluation_alignment", {})
        if not isinstance(calibration, Mapping):
            continue
        aligned[pipeline] = calibration.get("aligned_metrics", {})
        identity = calibration.get("timing_tolerant_metrics", {})
        if isinstance(identity, Mapping):
            timing_free[pipeline] = {
                **identity,
                "f1": identity.get("ordered_pitch", {}).get("f1")
                if isinstance(identity.get("ordered_pitch"), Mapping)
                else None,
            }
    return {"raw": raw, "aligned": aligned, "timing_free": timing_free}


def _audit_priority(records: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Expose review priorities; never change selection, scores, or judgments."""
    first = next(iter(records.values()))
    alignment = _review_alignment(first) or {}
    shift = alignment.get("reference_shift_seconds")
    reasons: list[str] = []
    if isinstance(shift, (int, float)) and abs(shift) >= 0.70:
        reasons.append("alignment near 750 ms search boundary")
    elif isinstance(shift, (int, float)) and abs(shift) > 0.50:
        reasons.append("alignment offset exceeds 500 ms")
    for pipeline, record in records.items():
        calibration = record.get("evaluation_alignment", {})
        if not isinstance(calibration, Mapping):
            continue
        raw = record.get("metrics", {}).get("notes", {}).get("onset_pitch", {})
        aligned = calibration.get("aligned_metrics", {}).get("notes", {}).get("onset_pitch", {})
        identity = calibration.get("timing_tolerant_metrics", {}).get("ordered_pitch", {})
        raw_f1 = raw.get("f1") if isinstance(raw, Mapping) else None
        aligned_f1 = aligned.get("f1") if isinstance(aligned, Mapping) else None
        identity_f1 = identity.get("f1") if isinstance(identity, Mapping) else None
        if isinstance(raw_f1, (int, float)) and isinstance(aligned_f1, (int, float)) and aligned_f1 - raw_f1 >= 0.10:
            reasons.append(f"{pipeline} raw-to-aligned F1 improves by at least 10 points")
        if isinstance(aligned_f1, (int, float)) and aligned_f1 <= 0.05:
            reasons.append(f"{pipeline} aligned onset-plus-pitch F1 remains low")
        if isinstance(identity_f1, (int, float)) and isinstance(aligned_f1, (int, float)) and identity_f1 >= 0.50 and aligned_f1 <= 0.10:
            reasons.append(f"{pipeline} timing-free identity exceeds onset score")
    return reasons


def _audit_case_detail(key: str) -> dict[str, Any]:
    manifest = _audit_manifest()
    audit_keys = {item["key"] for item in manifest["cases"]}
    if key not in audit_keys:
        raise HTTPException(status_code=404, detail="HumTrans audit case not found")
    records = _case_records("VALID", key)
    first = next(iter(records.values()))
    return {
        "split": "VALID",
        "key": key,
        "reference": {
            "notes": first.get("reference_notes", []),
            "issues": first.get("reference_issues", []),
        },
        "alignment": _review_alignment(first),
        "estimates": {
            pipeline: {
                "status": record.get("status"),
                "notes": record.get("estimated_notes", []),
                "contour": record.get("contour", []),
                "metrics": record.get("metrics", {}),
                "alignment": _review_alignment(record),
                "failure_buckets": record.get("failure_buckets", []),
                "timing": record.get("timing", {}),
                "error": record.get("error"),
            }
            for pipeline, record in records.items()
        },
        "audit_metrics": _audit_metrics(records),
        "audit_priority": _audit_priority(records),
        "judgments": _audit_judgments().get(key),
    }


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        rank = (position + 1 + end) / 2
        for index in order[position:end]:
            result[index] = rank
        position = end
    return result


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    ranked_left, ranked_right = _rank(left), _rank(right)
    left_mean = sum(ranked_left) / len(left)
    right_mean = sum(ranked_right) / len(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(ranked_left, ranked_right))
    left_scale = sum((x - left_mean) ** 2 for x in ranked_left)
    right_scale = sum((y - right_mean) ** 2 for y in ranked_right)
    if left_scale == 0 or right_scale == 0:
        return None
    return numerator / (left_scale * right_scale) ** 0.5


def _audit_correlation() -> dict[str, Any]:
    manifest = _audit_manifest()
    judgments = _audit_judgments()
    alignment_counts = {label: 0 for label in sorted(ALIGNMENT_JUDGMENTS)}
    boundary_cases: list[dict[str, Any]] = []
    pipeline_rows: dict[str, list[dict[str, float]]] = {"pyin": [], "crepe": []}
    melody_scores = {"GOOD": 2.0, "RECOGNIZABLE BUT WRONG": 1.0, "BAD": 0.0}
    for case in manifest["cases"]:
        key = case["key"]
        judgment = judgments.get(key, {})
        alignment = judgment.get("alignment")
        if alignment in alignment_counts:
            alignment_counts[alignment] += 1
        records = _case_records("VALID", key)
        first = next(iter(records.values()))
        shift = _review_alignment(first)
        shift_value = shift.get("reference_shift_seconds") if isinstance(shift, Mapping) else None
        if isinstance(shift_value, (int, float)) and abs(shift_value) >= 0.70:
            boundary_cases.append({"key": key, "shift_seconds": shift_value, "judgment": alignment})
        melodies = judgment.get("melodies", {})
        for pipeline in pipeline_rows:
            human = melodies.get(pipeline) if isinstance(melodies, Mapping) else None
            record = records.get(pipeline)
            if human not in melody_scores or not isinstance(record, Mapping):
                continue
            calibration = record.get("evaluation_alignment", {})
            aligned = calibration.get("aligned_metrics", {}) if isinstance(calibration, Mapping) else {}
            identity = calibration.get("timing_tolerant_metrics", {}) if isinstance(calibration, Mapping) else {}
            onset_pitch = aligned.get("notes", {}).get("onset_pitch", {}) if isinstance(aligned, Mapping) else {}
            ordered = identity.get("ordered_pitch", {}) if isinstance(identity, Mapping) else {}
            pipeline_rows[pipeline].append(
                {
                    "human": melody_scores[human],
                    "aligned_onset_pitch_f1": float(onset_pitch.get("f1", 0.0)),
                    "ordered_pitch_f1": float(ordered.get("f1", 0.0)),
                    "interval_similarity": float(identity.get("interval_similarity", 0.0)) if isinstance(identity, Mapping) else 0.0,
                    "pitch_recall_ignoring_timing": float(identity.get("pitch_recall_ignoring_timing", 0.0)) if isinstance(identity, Mapping) else 0.0,
                    "missing_notes": float(onset_pitch.get("false_negatives", 0.0)),
                    "extra_notes": float(onset_pitch.get("false_positives", 0.0)),
                }
            )
    correlations: dict[str, Any] = {}
    for pipeline, rows in pipeline_rows.items():
        correlations[pipeline] = {
            "judged_count": len(rows),
            "spearman_against_human_melody": {
                name: _spearman([row["human"] for row in rows], [row[name] for row in rows])
                for name in (
                    "aligned_onset_pitch_f1",
                    "ordered_pitch_f1",
                    "interval_similarity",
                    "pitch_recall_ignoring_timing",
                    "missing_notes",
                    "extra_notes",
                )
            },
        }
    return {
        "audit_case_count": len(manifest["cases"]),
        "completed_alignment_count": sum(alignment_counts.values()),
        "alignment_judgments": alignment_counts,
        "boundary_cases": boundary_cases,
        "pipelines": correlations,
        "status": "complete" if all(len(rows) == len(manifest["cases"]) for rows in pipeline_rows.values()) else "incomplete",
    }


def _metric_value(row: Mapping[str, Any], path: str) -> float | None:
    components = path.split(".")
    value: Any = row if components[0] == "timing" else row.get("metrics", {})
    for component in components:
        if not SAFE_COMPONENT.fullmatch(component) or not isinstance(value, Mapping):
            raise HTTPException(status_code=400, detail="Invalid sort metric")
        value = value.get(component)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise HTTPException(status_code=400, detail="Sort metric must be numeric")
    return float(value)


@router.get("/summary")
def humtrans_summary() -> dict[str, Any]:
    summary = _read_json(_result_root() / "summary.json")
    if "TEST" in summary.get("splits", []):
        raise HTTPException(status_code=403, detail="HumTrans TEST review is forbidden")
    return summary


@router.get("/audit")
def humtrans_audit() -> dict[str, Any]:
    audit = _audit_manifest()
    judgments = _audit_judgments()
    return {
        **audit,
        "total": len(audit["cases"]),
        "cases": [
            {
                **case,
                "audit_priority": _audit_priority(_case_records("VALID", case["key"])),
                "judgments": judgments.get(case["key"]),
            }
            for case in audit["cases"]
        ],
    }


@router.get("/audit/correlation")
def humtrans_audit_correlation() -> dict[str, Any]:
    return _audit_correlation()


@router.get("/audit/{key}")
def humtrans_audit_case(key: str) -> dict[str, Any]:
    return _audit_case_detail(_component(key, "HumTrans key"))


@router.put("/audit/{key}/judgments")
def save_humtrans_audit_judgments(
    key: str, payload: AuditJudgmentPayload
) -> dict[str, Any]:
    selected_key = _component(key, "HumTrans key")
    _audit_case_detail(selected_key)
    judgments = _audit_judgments()
    judgments[selected_key] = payload.model_dump(exclude_none=True)
    _write_audit_judgments(judgments)
    return _audit_case_detail(selected_key)


@router.get("/cases")
def humtrans_cases(
    split: str = "VALID",
    pipeline: str | None = None,
    failure_bucket: str | None = None,
    sort_metric: str | None = None,
    sort_direction: Literal["asc", "desc"] = "desc",
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    selected_split = _split(split)
    selected_pipeline = _pipeline(pipeline)
    allowed_keys = _review_keys(selected_split)
    pipelines = (selected_pipeline,) if selected_pipeline else PIPELINES
    rows: list[dict[str, Any]] = []
    for pipeline_name in pipelines:
        directory = _result_root() / selected_split / pipeline_name
        for path in sorted(directory.glob("*.json.gz")):
            key = path.name.removesuffix(".json.gz")
            if not SAFE_COMPONENT.fullmatch(key) or key not in allowed_keys:
                continue
            record = _read_json(path, compressed=True)
            if failure_bucket is not None and failure_bucket not in record.get(
                "failure_buckets", []
            ):
                continue
            rows.append(_compact_record(record, selected_split, pipeline_name, key))

    if sort_metric:
        metric_values = {id(row): _metric_value(row, sort_metric) for row in rows}
        present = [row for row in rows if metric_values[id(row)] is not None]
        missing = [row for row in rows if metric_values[id(row)] is None]
        present.sort(
            key=lambda row: metric_values[id(row)],
            reverse=sort_direction == "desc",
        )
        rows = present + missing
    else:
        rows.sort(key=lambda row: (row["key"], row["pipeline"]))

    return {
        "items": rows[offset : offset + limit],
        "total": len(rows),
        "limit": limit,
        "offset": offset,
    }


def _case_records(split: str, key: str) -> dict[str, dict[str, Any]]:
    records = {}
    for pipeline in PIPELINES:
        path = _result_root() / split / pipeline / f"{key}.json.gz"
        if path.is_file():
            records[pipeline] = _read_json(path, compressed=True)
    if not records:
        raise HTTPException(status_code=404, detail="HumTrans case not found")
    return records


@router.get("/cases/{split}/{key}")
def humtrans_case(split: str, key: str) -> dict[str, Any]:
    selected_split = _split(split)
    selected_key = _component(key, "HumTrans key")
    if selected_key not in _review_keys(selected_split):
        raise HTTPException(status_code=404, detail="HumTrans case not found")
    records = _case_records(selected_split, selected_key)
    first = next(iter(records.values()))
    return {
        "split": selected_split,
        "key": selected_key,
        "reference": {
            "notes": first.get("reference_notes", []),
            "issues": first.get("reference_issues", []),
        },
        "alignment": _review_alignment(first),
        "estimates": {
            pipeline: {
                "status": record.get("status"),
                "notes": record.get("estimated_notes", []),
                "contour": record.get("contour", []),
                "metrics": record.get("metrics", {}),
                "alignment": _review_alignment(record),
                "failure_buckets": record.get("failure_buckets", []),
                "timing": record.get("timing", {}),
                "error": record.get("error"),
            }
            for pipeline, record in records.items()
        },
    }


@router.get("/cases/{split}/{key}/audio")
def humtrans_case_audio(split: str, key: str) -> FileResponse:
    selected_split = _split(split)
    selected_key = _component(key, "HumTrans key")
    if selected_key not in _review_keys(selected_split):
        raise HTTPException(status_code=404, detail="HumTrans case not found")
    _case_records(selected_split, selected_key)
    path = _data_root() / "audio" / "wav_data_sync_with_midi" / f"{selected_key}.wav"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="HumTrans audio not found")
    return FileResponse(path, media_type="audio/wav", filename=path.name)
