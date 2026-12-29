"""Local human-review API for existing TRAIN-dev onset timing audit artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel


DEFAULT_DIAGNOSTIC_ROOT = Path("/app/data/benchmarks/humtrans/diagnostics")
AUDIT_DIRECTORY = "onset-timing-audit-v1"
DECISIONS_FILENAME = "review-decisions.json"
COMPARISONS = {"REFERENCE BETTER", "MODEL PEAK BETTER", "BOTH ACCEPTABLE", "NEITHER / UNCLEAR"}
REARTICULATIONS = {"YES", "NO", "UNCLEAR"}


class TimingReviewPayload(BaseModel):
    comparison: Literal["REFERENCE BETTER", "MODEL PEAK BETTER", "BOTH ACCEPTABLE", "NEITHER / UNCLEAR"]
    audible_rearticulation: Literal["YES", "NO", "UNCLEAR"]


router = APIRouter(prefix="/evaluation/onset-timing-audit", tags=["onset-timing-audit"])


def _root() -> Path:
    return Path(os.getenv("HUMTRANS_DIAGNOSTIC_ROOT", str(DEFAULT_DIAGNOSTIC_ROOT))) / AUDIT_DIRECTORY


def _report() -> dict[str, Any]:
    path = _root() / "report.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Onset timing audit has not been generated") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail="Onset timing audit report is invalid") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("audit_cases"), list):
        raise HTTPException(status_code=500, detail="Onset timing audit report has an invalid shape")
    return payload


def _case_id(case: dict[str, Any]) -> str:
    audio = case.get("audio_excerpt")
    if not isinstance(audio, str):
        raise HTTPException(status_code=500, detail="Onset timing audit case has no audio excerpt")
    return Path(audio).stem


def _cases() -> dict[str, dict[str, Any]]:
    result = {}
    for case in _report()["audit_cases"]:
        if not isinstance(case, dict):
            raise HTTPException(status_code=500, detail="Onset timing audit case is invalid")
        result[_case_id(case)] = case
    return result


def _decisions() -> dict[str, dict[str, str]]:
    path = _root() / DECISIONS_FILENAME
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail="Onset timing review decisions are invalid") from exc
    decisions = payload.get("decisions") if isinstance(payload, dict) else None
    if not isinstance(decisions, dict):
        raise HTTPException(status_code=500, detail="Onset timing review decisions have an invalid shape")
    return {
        str(case_id): {"comparison": str(value.get("comparison")), "audible_rearticulation": str(value.get("audible_rearticulation"))}
        for case_id, value in decisions.items()
        if isinstance(value, dict) and value.get("comparison") in COMPARISONS and value.get("audible_rearticulation") in REARTICULATIONS
    }


def _write_decisions(decisions: dict[str, dict[str, str]]) -> None:
    path = _root() / DECISIONS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({"schema_version": "humtrans-onset-timing-review/1", "decisions": decisions}, handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _priority(case: dict[str, Any]) -> int:
    offset = abs(float(case["offset_ms"])) if isinstance(case.get("offset_ms"), (int, float)) else None
    if case.get("onset_type") == "same_pitch_repeated" and offset is not None and offset >= 50:
        return 1
    if case.get("onset_type") == "pitch_change" and offset is not None and offset >= 75:
        return 2
    if case.get("audit_group") == "high_confidence_false_negative":
        return 3
    if case.get("audit_group") == "high_confidence_false_positive":
        return 4
    return 5


def _serialise_case(case_id: str, case: dict[str, Any], decision: dict[str, str] | None) -> dict[str, Any]:
    return {
        "id": case_id,
        "priority": _priority(case),
        "audit_group": case.get("audit_group"),
        "recording_id": case.get("recording_id"),
        "onset_type": case.get("onset_type"),
        "reference_onset_time_seconds": case.get("reference_onset_time_seconds"),
        "nearest_peak_time_seconds": case.get("nearest_peak_time_seconds"),
        "offset_ms": case.get("offset_ms"),
        "baseline_onset_probability": case.get("baseline_onset_probability"),
        "nearby_pitch_sequence": case.get("nearby_pitch_sequence", []),
        "audio_url": f"/evaluation/onset-timing-audit/cases/{case_id}/audio",
        "plot_url": f"/evaluation/onset-timing-audit/cases/{case_id}/plot",
        "decision": decision,
    }


def _offset_bucket(case: dict[str, Any]) -> str:
    offset = case.get("offset_ms")
    if not isinstance(offset, (int, float)):
        return "unavailable"
    absolute = abs(offset)
    if absolute < 50:
        return "0-50 ms"
    if absolute < 100:
        return "50-100 ms"
    if absolute < 150:
        return "100-150 ms"
    if absolute < 200:
        return "150-200 ms"
    return "200+ ms"


def _summary(cases: dict[str, dict[str, Any]], decisions: dict[str, dict[str, str]]) -> dict[str, Any]:
    def counts(case_ids: list[str]) -> dict[str, Any]:
        reviewed = [decisions[case_id] for case_id in case_ids if case_id in decisions]
        total = len(reviewed)
        comparison = {choice: 100 * sum(item["comparison"] == choice for item in reviewed) / total if total else None for choice in sorted(COMPARISONS)}
        rearticulation = {choice: 100 * sum(item["audible_rearticulation"] == choice for item in reviewed) / total if total else None for choice in sorted(REARTICULATIONS)}
        return {"reviewed": total, "comparison_percent": comparison, "audible_rearticulation_percent": rearticulation, "audible_rearticulation_yes_percent": rearticulation["YES"]}
    by_onset_type = {
        name: counts([case_id for case_id, case in cases.items() if case.get("onset_type") == name])
        for name in ("pitch_change", "same_pitch_repeated")
    }
    by_offset = {bucket: counts([case_id for case_id, case in cases.items() if _offset_bucket(case) == bucket]) for bucket in ("0-50 ms", "50-100 ms", "100-150 ms", "150-200 ms")}
    return {"total_cases": len(cases), "overall": counts(list(cases)), "by_onset_type": by_onset_type, "by_offset_bucket": by_offset}


@router.get("/cases")
def list_cases() -> dict[str, Any]:
    cases, decisions = _cases(), _decisions()
    serialised = [_serialise_case(case_id, case, decisions.get(case_id)) for case_id, case in cases.items()]
    return {"cases": sorted(serialised, key=lambda case: (case["priority"], case["id"])), "summary": _summary(cases, decisions)}


@router.put("/cases/{case_id}/decision")
def save_decision(case_id: str, payload: TimingReviewPayload) -> dict[str, Any]:
    cases = _cases()
    if case_id not in cases:
        raise HTTPException(status_code=404, detail="Onset timing audit case not found")
    decisions = _decisions()
    decisions[case_id] = payload.model_dump()
    _write_decisions(decisions)
    return {"case": _serialise_case(case_id, cases[case_id], decisions[case_id]), "summary": _summary(cases, decisions)}


@router.get("/cases/{case_id}/{artifact}")
def artifact(case_id: str, artifact: Literal["audio", "plot"]) -> FileResponse:
    case = _cases().get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Onset timing audit case not found")
    relative = Path("audio" if artifact == "audio" else "plots") / f"{case_id}.{ 'wav' if artifact == 'audio' else 'svg'}"
    path = _root() / relative
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Onset timing audit artifact not found")
    return FileResponse(path, media_type="audio/wav" if artifact == "audio" else "image/svg+xml")
