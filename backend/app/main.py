import os
import json
from base64 import b64encode
import logging
import re
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import librosa
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from fastapi.encoders import jsonable_encoder

from app import private_recordings
from app.config import MelodyConfig
from app.chord_analysis import ANALYSIS_WINDOW_SECONDS, ChordAnalysisError, analyze_uploaded_audio
from app.crepe_recovery import (
    get_crepe_recovery_detail,
    load_crepe_recovery_dataset,
)
from app.batch import BatchValidationError, load_dataset, run_experiment
from app.evaluation import evaluate_notes, evaluation_weights_from_environment, notes_to_midi_transcription
from app.extractor_evaluation import (
    get_extractor_detail,
    load_extractor_dataset,
    run_crepe_extraction,
)
from app.harmonization import harmonize
from app.hybrid import build_hybrid_detail, load_hybrid_dataset
from app.humtrans_review import router as humtrans_review_router
from app.onset_timing_review import router as onset_timing_review_router
from app.melody import clean_pitch_frames
from app.pitch_extractors import CrepeExtractorConfig
from app.models import (
    DetectedNote,
    EvaluationRequest,
    EvaluationResponse,
    EvaluationRunDetail,
    EvaluationRunSummary,
    CrepeRecoveryComparisonDetail,
    CrepeRecoveryDatasetResponse,
    CrepeRecoveryListeningJudgment,
    CrepeRecoveryListeningJudgmentRequest,
    ExtractorComparisonDetail,
    ExtractorDatasetResponse,
    ExtractorListeningJudgment,
    ExtractorListeningJudgmentRequest,
    HarmonizationRequest,
    HarmonizationResponse,
    HybridComparisonDetail,
    HybridDatasetResponse,
    HybridListeningJudgment,
    HybridListeningJudgmentRequest,
    BatchDatasetResponse,
    BatchExperiment,
    BatchExperimentRequest,
    BatchExperimentSummary,
    ChordAnalysisRequest,
    ChordAnalysisResponse,
    PipelineComparisonDetail,
    PipelineDatasetResponse,
    PipelineListeningJudgment,
    PipelineListeningJudgmentRequest,
    ReferenceMelody,
    StoredEvaluationRequest,
    TranscriptionResponse,
    ValidationRecordingResponse,
    ValidationSession,
)
from app.references import get_reference_melodies, get_reference_melody
from app.pipeline_evaluation import build_pipeline_detail, load_pipeline_dataset
from app.storage import EvaluationRepository, StoredRunNotFoundError
from app.timing import repair_rapid_phrase_boundaries
from app.transcription import TranscriptionError, transcribe_audio
from app.hum_score import parse_written_notes
from app.hum_melody import transcribe as transcribe_hum_melody
from app.validation import (
    check_recording_quality,
    create_or_resume_session,
    finalize_session,
    rerun_completed_session,
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
CHORD_MAX_UPLOAD_BYTES = 300 * 1024 * 1024
ALLOWED_SUFFIXES = {".webm", ".mp4", ".m4a", ".ogg", ".wav"}
CHORD_AUDIO_SUFFIXES = ALLOWED_SUFFIXES | {".mp3"}
HUM_SONG_ALLOWED_SUFFIXES = {".webm", ".m4a", ".wav"}
DEFAULT_HUM_SONG_WEB_DIAGNOSTIC_ROOT = Path("data/local-tests/web")
logger = logging.getLogger(__name__)

app = FastAPI(title="MyProducer POC", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["*"],
)
app.middleware("http")(private_recordings.authorize)
app.include_router(humtrans_review_router)
app.include_router(onset_timing_review_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/harmonize", response_model=HarmonizationResponse)
def create_harmonization(request: HarmonizationRequest) -> HarmonizationResponse:
    return harmonize(request)


@app.post("/chords/analyze", status_code=501)
def analyze_chords(request: ChordAnalysisRequest) -> None:
    """Reserve the public URL-to-chords contract without inventing analysis output."""
    del request
    raise HTTPException(
        status_code=501,
        detail="Full-song chord analysis is not available yet. Please try again when song links are supported.",
    )


@app.post("/chords/analyze-file", response_model=ChordAnalysisResponse)
async def analyze_chord_file(
    audio: Annotated[UploadFile, File(description="Local audio for full-song chord analysis")],
    detailed: bool = False,
    reduce_hum: bool = False,
) -> ChordAnalysisResponse:
    content, suffix = await _read_chord_upload(audio)
    try:
        options = {"detailed": True} if detailed else {}
        if detailed and reduce_hum:
            options["reduce_hum"] = True
        result = await run_in_threadpool(analyze_uploaded_audio, content, suffix, **options)
        filename = Path(audio.filename or "Uploaded audio").name
        result["filename"] = filename
        result["title"] = _display_title(filename)
        window_seconds = float(result.get("analysis_window_seconds", ANALYSIS_WINDOW_SECONDS))
        result["analysis_window_seconds"] = window_seconds
        result["segments"] = [
            {
                **segment,
                "duration_seconds": float(segment["end_seconds"]) - float(segment["start_seconds"]),
                "is_short_terminal_segment": index == len(result["segments"]) - 1
                and float(segment["end_seconds"]) - float(segment["start_seconds"]) < window_seconds,
            }
            for index, segment in enumerate(result["segments"])
        ]
        result["chord_context"] = _chord_context(result["segments"], window_seconds, result["key_detection"])
        logger.info("chord_analysis_stage=response_returned segment_count=%s", len(result["segments"]))
        return ChordAnalysisResponse.model_validate(result)
    except ChordAnalysisError as exc:
        logger.info("chord_analysis_stage=failed code=%s", exc.code)
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": str(exc)}) from exc


def _chord_context(segments, window_seconds: float, key_detection) -> dict[str, object]:
    stable_segments = [segment for segment in segments if segment["duration_seconds"] >= window_seconds]
    non_terminal_segments = [segment for segment in segments if not segment["is_short_terminal_segment"]]
    last_stable = next(
        (segment for segment in reversed(non_terminal_segments) if segment["duration_seconds"] >= window_seconds),
        None,
    )
    total_duration = sum(float(segment["duration_seconds"]) for segment in segments)
    prevalence: dict[str, float] = {}
    for segment in segments:
        prevalence[segment["chord"]] = prevalence.get(segment["chord"], 0) + float(segment["duration_seconds"]) / total_duration

    candidates = [key_detection["best_key"], key_detection["second_best_key"]]
    relative = key_detection.get("relative_major_minor")
    if relative:
        candidates.extend([relative["major_key"], relative["minor_key"]])
    unique_candidates = {candidate["key"]: candidate for candidate in candidates}
    tonic_prevalence = {
        key: prevalence.get(_tonic_chord(candidate), 0.0)
        for key, candidate in unique_candidates.items()
    }
    cadence_evidence = _cadence_evidence(non_terminal_segments, unique_candidates.values())
    return {
        "first_stable_chord": stable_segments[0]["chord"] if stable_segments else None,
        "last_stable_non_terminal_chord": last_stable["chord"] if last_stable else None,
        "duration_weighted_chord_prevalence": prevalence,
        "tonic_candidate_prevalence": tonic_prevalence,
        "cadence_evidence": cadence_evidence,
    }


def _tonic_chord(candidate) -> str:
    return candidate["key"].split()[0] + ("m" if candidate["mode"] == "minor" else "")


def _cadence_evidence(segments, candidates) -> list[str]:
    evidence = []
    for candidate in candidates:
        tonic = _tonic_chord(candidate)
        dominant = f"{('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')[(int(candidate['root_pitch_class']) + 7) % 12]}"
        if any(left["chord"] == dominant and right["chord"] == tonic for left, right in zip(segments, segments[1:])):
            evidence.append(f"{dominant} -> {tonic} supports {candidate['key']}")
    return evidence


def _display_title(filename: str) -> str:
    title = Path(filename).stem
    title = re.sub(r"(?:\s*[-_]\s*)+$", "", title)
    title = re.sub(r"([-_])\1+", r"\1", title)
    title = re.sub(r"\s+", " ", title).strip(" ._-")
    return title or "Uploaded audio"


@app.get("/evaluation/references", response_model=list[ReferenceMelody])
def evaluation_references() -> tuple[ReferenceMelody, ...]:
    return get_reference_melodies()


@app.post("/evaluation/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    return _evaluate_transcription(
        request.reference_id,
        request.pyin_frames,
        request.settings,
        request.basic_pitch_notes,
    )


def _evaluate_transcription(reference_id, pyin_frames, settings, basic_pitch_notes) -> EvaluationResponse:
    reference = get_reference_melody(reference_id)
    if reference is None:
        raise HTTPException(status_code=404, detail="Reference melody not found")
    config = MelodyConfig.from_settings(settings)
    notes = clean_pitch_frames(pyin_frames, config)
    timing_improved_notes = clean_pitch_frames(
        pyin_frames, config, backtrack_attacks=True
    )
    fast_phrase_candidate_notes = repair_rapid_phrase_boundaries(
        pyin_frames, notes, config
    )
    clean_melody = notes_to_midi_transcription(notes)
    weights = evaluation_weights_from_environment()
    details = evaluate_notes(reference, notes, weights)
    basic_pitch_metrics = (
        evaluate_notes(reference, basic_pitch_notes, weights).metrics
        if basic_pitch_notes
        else None
    )
    return EvaluationResponse(
        reference=reference,
        clean_melody=clean_melody,
        timing_improved_clean_melody=notes_to_midi_transcription(
            timing_improved_notes
        ),
        fast_phrase_candidate_clean_melody=notes_to_midi_transcription(
            fast_phrase_candidate_notes
        ),
        metrics=details.metrics,
        alignment=details.alignment,
        segmentation_issues=details.segmentation_issues,
        octave_diagnostics=details.octave_diagnostics,
        weights=weights,
        basic_pitch_metrics=basic_pitch_metrics,
    )


def _repository() -> EvaluationRepository:
    return EvaluationRepository()


def _stored_detail(recording_id: str, analysis, request) -> EvaluationRunDetail:
    repository = _repository()
    result = _evaluate_transcription(
        request.reference_id,
        analysis.pyin_frames,
        request.settings,
        analysis.basic_pitch.notes,
    )
    evaluation = repository.save_evaluation(recording_id, analysis.id, request.settings, result)
    return repository.detail(evaluation)


@app.get("/evaluation/runs", response_model=list[EvaluationRunSummary])
def evaluation_runs() -> list[EvaluationRunSummary]:
    return _repository().list_runs()


@app.get("/evaluation/batch/dataset", response_model=BatchDatasetResponse)
def batch_dataset() -> BatchDatasetResponse:
    return load_dataset(_repository())


@app.get("/evaluation/pipelines", response_model=PipelineDatasetResponse)
def pipeline_dataset() -> PipelineDatasetResponse:
    return load_pipeline_dataset(_repository())


@app.get(
    "/evaluation/pipelines/{recording_id}", response_model=PipelineComparisonDetail
)
def pipeline_recording(recording_id: str) -> PipelineComparisonDetail:
    repository = _repository()
    try:
        run = next(
            item for item in repository.list_runs() if item.recording_id == recording_id
        )
        judgment = next(
            (
                item
                for item in repository.list_pipeline_judgments()
                if item.recording_id == recording_id
            ),
            None,
        )
        return build_pipeline_detail(
            repository.detail(repository.get_evaluation(run.id)), judgment
        )
    except (StopIteration, StoredRunNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Pipeline recording not found") from exc


@app.post(
    "/evaluation/pipelines/judgments", response_model=PipelineListeningJudgment
)
def save_pipeline_judgment(
    request: PipelineListeningJudgmentRequest,
) -> PipelineListeningJudgment:
    repository = _repository()
    try:
        evaluation = repository.get_evaluation(request.evaluation_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Evaluation run not found") from exc
    if evaluation.recording_id != request.recording_id:
        raise HTTPException(status_code=400, detail="Evaluation does not belong to recording")
    return repository.save_pipeline_judgment(request)


@app.get("/evaluation/hybrid", response_model=HybridDatasetResponse)
def hybrid_dataset() -> HybridDatasetResponse:
    return load_hybrid_dataset(_repository())


@app.get("/evaluation/hybrid/{recording_id}", response_model=HybridComparisonDetail)
def hybrid_recording(recording_id: str) -> HybridComparisonDetail:
    repository = _repository()
    try:
        run = next(
            item for item in repository.list_runs() if item.recording_id == recording_id
        )
        judgment = next(
            (
                item
                for item in repository.list_hybrid_judgments()
                if item.recording_id == recording_id
            ),
            None,
        )
        return build_hybrid_detail(
            repository.detail(repository.get_evaluation(run.id)), judgment
        )
    except (StopIteration, StoredRunNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Hybrid recording not found") from exc


@app.post(
    "/evaluation/hybrid/judgments", response_model=HybridListeningJudgment
)
def save_hybrid_judgment(
    request: HybridListeningJudgmentRequest,
) -> HybridListeningJudgment:
    repository = _repository()
    try:
        evaluation = repository.get_evaluation(request.evaluation_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Evaluation run not found") from exc
    if evaluation.recording_id != request.recording_id:
        raise HTTPException(status_code=400, detail="Evaluation does not belong to recording")
    return repository.save_hybrid_judgment(request)


@app.get("/evaluation/extractors", response_model=ExtractorDatasetResponse)
def extractor_dataset(
    periodicity_threshold: float = Query(default=0.21, ge=0, le=1),
) -> ExtractorDatasetResponse:
    return load_extractor_dataset(_repository(), periodicity_threshold)


@app.post("/evaluation/extractors/crepe/run")
async def run_crepe_bakeoff(
    force: bool = False,
    model: Literal["tiny", "full"] = "full",
    decoder: Literal["argmax", "viterbi", "weighted_argmax"] = "viterbi",
    hop_length: int = Query(default=160, ge=80, le=320),
) -> dict[str, int]:
    config = CrepeExtractorConfig(
        model=model,
        decoder=decoder,
        hop_length=hop_length,
    )
    processed = await run_in_threadpool(
        run_crepe_extraction,
        _repository(),
        config,
        force=force,
    )
    return {"processed_recordings": processed}


@app.post(
    "/evaluation/extractors/judgments", response_model=ExtractorListeningJudgment
)
def save_extractor_judgment(
    request: ExtractorListeningJudgmentRequest,
) -> ExtractorListeningJudgment:
    repository = _repository()
    try:
        evaluation = repository.get_evaluation(request.evaluation_id)
        repository.get_extractor_analysis(request.recording_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Extractor evaluation not found") from exc
    if evaluation.recording_id != request.recording_id:
        raise HTTPException(status_code=400, detail="Evaluation does not belong to recording")
    return repository.save_extractor_judgment(request)


@app.get(
    "/evaluation/extractors/{recording_id}", response_model=ExtractorComparisonDetail
)
def extractor_recording(
    recording_id: str,
    periodicity_threshold: float = Query(default=0.21, ge=0, le=1),
) -> ExtractorComparisonDetail:
    try:
        return get_extractor_detail(
            _repository(), recording_id, periodicity_threshold
        )
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Extractor recording not found") from exc


@app.get(
    "/evaluation/crepe-recovery",
    response_model=CrepeRecoveryDatasetResponse,
)
def crepe_recovery_dataset() -> CrepeRecoveryDatasetResponse:
    return load_crepe_recovery_dataset(_repository())


@app.post(
    "/evaluation/crepe-recovery/judgments",
    response_model=CrepeRecoveryListeningJudgment,
)
def save_crepe_recovery_judgment(
    request: CrepeRecoveryListeningJudgmentRequest,
) -> CrepeRecoveryListeningJudgment:
    repository = _repository()
    try:
        evaluation = repository.get_evaluation(request.evaluation_id)
        analysis = repository.get_extractor_analysis(request.recording_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="CREPE recovery evaluation not found") from exc
    if evaluation.recording_id != request.recording_id:
        raise HTTPException(status_code=400, detail="Evaluation does not belong to recording")
    detail = get_crepe_recovery_detail(repository, request.recording_id)
    if analysis.analysis_id != evaluation.analysis_id:
        raise HTTPException(status_code=409, detail="CREPE analysis is stale")
    if request.candidate_version != detail.summary.settings.version:
        raise HTTPException(status_code=409, detail="Recovery candidate version is stale")
    dataset = load_crepe_recovery_dataset(repository)
    if not dataset.listening_gate_open:
        raise HTTPException(status_code=409, detail="Recovery candidate has not passed the listening gate")
    return repository.save_crepe_recovery_judgment(request)


@app.get(
    "/evaluation/crepe-recovery/{recording_id}",
    response_model=CrepeRecoveryComparisonDetail,
)
def crepe_recovery_recording(recording_id: str) -> CrepeRecoveryComparisonDetail:
    try:
        return get_crepe_recovery_detail(_repository(), recording_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="CREPE recovery recording not found") from exc


@app.get("/evaluation/batch/experiments", response_model=list[BatchExperimentSummary])
def batch_experiments() -> list[BatchExperimentSummary]:
    return _repository().list_batch_experiments()


@app.get("/evaluation/batch/experiments/{experiment_id}", response_model=BatchExperiment)
def batch_experiment(experiment_id: str) -> BatchExperiment:
    try:
        return _repository().get_batch_experiment(experiment_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch experiment not found") from exc


@app.post("/evaluation/batch/experiments", response_model=BatchExperiment)
def create_batch_experiment(request: BatchExperimentRequest) -> BatchExperiment:
    try:
        return run_experiment(_repository(), request)
    except BatchValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/evaluation/validation/sessions", response_model=ValidationSession)
def start_validation_session() -> ValidationSession:
    repository = _repository()
    session = create_or_resume_session(repository)
    if session.status == "active" and session.current_index >= len(session.plan):
        return finalize_session(repository, session)
    return session


@app.get("/evaluation/validation/sessions/{session_id}", response_model=ValidationSession)
def get_validation_session(session_id: str) -> ValidationSession:
    try:
        return _repository().get_validation_session(session_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Validation session not found") from exc


@app.post(
    "/evaluation/validation/sessions/{session_id}/rerun",
    response_model=ValidationSession,
)
def rerun_validation_session(session_id: str) -> ValidationSession:
    repository = _repository()
    try:
        session = repository.get_validation_session(session_id)
        return rerun_completed_session(repository, session)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Validation session not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post(
    "/evaluation/validation/sessions/{session_id}/recordings",
    response_model=ValidationRecordingResponse,
)
async def submit_validation_recording(
    session_id: str,
    audio: Annotated[UploadFile, File(description="The current guided validation recording")],
) -> ValidationRecordingResponse:
    repository = _repository()
    try:
        session = repository.get_validation_session(session_id)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Validation session not found") from exc
    if session.status != "active" or session.current_index >= len(session.plan):
        raise HTTPException(status_code=409, detail="Validation session is already complete")

    task = session.plan[session.current_index]
    reference = get_reference_melody(task.reference_id)
    if reference is None:
        raise HTTPException(status_code=409, detail="Validation reference is unavailable")
    content, suffix = await _read_upload(audio)
    recording = repository.create_recording(
        content,
        audio.filename or f"validation{suffix}",
        audio.content_type or "application/octet-stream",
        suffix,
    )
    try:
        analysis_id, normalized_path = repository.new_analysis_paths(recording.id)
        transcription = await run_in_threadpool(
            transcribe_audio, content, suffix, None, normalized_path
        )
        quality = check_recording_quality(transcription, reference)
        if not quality.accepted:
            repository.delete_recording(recording.id)
            session.rejected_attempts += 1
            session.updated_at = datetime.now(UTC)
            repository.save_validation_session(session)
            return ValidationRecordingResponse(
                accepted=False,
                quality=quality,
                session=session,
            )

        analysis = repository.save_analysis(recording.id, analysis_id, transcription)
        detail = _stored_detail(
            recording.id,
            analysis,
            StoredEvaluationRequest(
                reference_id=reference.id,
                settings=transcription.settings,
            ),
        )
        task.status = "accepted"
        task.recording_id = recording.id
        task.evaluation_id = detail.evaluation.id
        session.current_index += 1
        session.updated_at = datetime.now(UTC)
        repository.save_validation_session(session)
        if session.current_index == len(session.plan):
            session = finalize_session(repository, session)
        return ValidationRecordingResponse(
            accepted=True,
            quality=quality,
            session=session,
            evaluation=detail,
        )
    except TranscriptionError as exc:
        repository.delete_recording(recording.id)
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/evaluation/runs/{evaluation_id}", response_model=EvaluationRunDetail)
def evaluation_run(evaluation_id: str) -> EvaluationRunDetail:
    try:
        repository = _repository()
        return repository.detail(repository.get_evaluation(evaluation_id))
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Evaluation run not found") from exc


@app.get("/evaluation/recordings/{recording_id}/audio")
def evaluation_audio(recording_id: str) -> FileResponse:
    try:
        repository = _repository()
        recording = repository.get_recording(recording_id)
        return FileResponse(
            repository.original_audio_path(recording_id),
            media_type=recording.original_content_type,
            filename=recording.original_filename,
        )
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Recording not found") from exc


@app.post("/evaluation/recordings", response_model=EvaluationRunDetail)
async def create_evaluation_recording(
    audio: Annotated[UploadFile, File(description="A browser microphone recording")],
    reference_id: Annotated[str, Form()],
) -> EvaluationRunDetail:
    content, suffix = await _read_upload(audio)
    repository = _repository()
    recording = repository.create_recording(
        content,
        audio.filename or f"recording{suffix}",
        audio.content_type or "application/octet-stream",
        suffix,
    )
    try:
        analysis_id, normalized_path = repository.new_analysis_paths(recording.id)
        transcription = await run_in_threadpool(
            transcribe_audio, content, suffix, None, normalized_path
        )
        analysis = repository.save_analysis(recording.id, analysis_id, transcription)
        request = StoredEvaluationRequest(
            reference_id=reference_id,
            settings=transcription.settings,
        )
        return _stored_detail(recording.id, analysis, request)
    except TranscriptionError as exc:
        repository.delete_recording(recording.id)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        repository.delete_recording(recording.id)
        raise


@app.post("/evaluation/runs/{evaluation_id}/reclean", response_model=EvaluationRunDetail)
def reclean_recording(evaluation_id: str, request: StoredEvaluationRequest) -> EvaluationRunDetail:
    try:
        repository = _repository()
        previous = repository.get_evaluation(evaluation_id)
        analysis = repository.get_analysis(previous.recording_id, previous.analysis_id)
        return _stored_detail(previous.recording_id, analysis, request)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Evaluation run not found") from exc


@app.post("/evaluation/recordings/{recording_id}/retranscribe", response_model=EvaluationRunDetail)
async def retranscribe_recording(
    recording_id: str, request: StoredEvaluationRequest
) -> EvaluationRunDetail:
    try:
        repository = _repository()
        recording = repository.get_recording(recording_id)
        audio = repository.original_audio_path(recording_id).read_bytes()
        analysis_id, normalized_path = repository.new_analysis_paths(recording_id)
        config = MelodyConfig.from_settings(request.settings)
        transcription = await run_in_threadpool(
            transcribe_audio, audio, recording.original_suffix, config, normalized_path
        )
        analysis = repository.save_analysis(recording_id, analysis_id, transcription)
        effective_request = StoredEvaluationRequest(
            reference_id=request.reference_id,
            settings=transcription.settings,
        )
        return _stored_detail(recording_id, analysis, effective_request)
    except StoredRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Recording not found") from exc
    except TranscriptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe(
    audio: Annotated[UploadFile, File(description="A browser microphone recording")],
) -> TranscriptionResponse:
    content, suffix = await _read_upload(audio)

    try:
        return await run_in_threadpool(transcribe_audio, content, suffix)
    except TranscriptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _hum_recording_audio(recording_id: str) -> Path:
    try:
        normalized_id = str(uuid.UUID(recording_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Saved recording not found") from exc
    root = Path(os.getenv("HUM_SONG_WEB_DIAGNOSTIC_ROOT", str(DEFAULT_HUM_SONG_WEB_DIAGNOSTIC_ROOT)))
    directory = root / normalized_id
    for suffix in (".webm", ".wav", ".m4a", ".mp4", ".mp3", ".ogg", ".audio"):
        candidate = directory / f"original{suffix}"
        if candidate.is_file():
            return candidate
    raise HTTPException(status_code=404, detail="Saved recording not found")


@app.get("/hum-song/latest")
def latest_hum_recording(request: Request) -> dict[str, str]:
    if private_recordings.enabled():
        return private_recordings.latest(request.state.owner)
    root = Path(os.getenv("HUM_SONG_WEB_DIAGNOSTIC_ROOT", str(DEFAULT_HUM_SONG_WEB_DIAGNOSTIC_ROOT)))
    for metadata in sorted(root.glob("*/metadata.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            audio = _hum_recording_audio(metadata.parent.name)
        except HTTPException:
            continue
        return {"recording_id":metadata.parent.name, "filename":audio.name,
                "audio_path":f"/hum-song/recordings/{metadata.parent.name}/audio"}
    raise HTTPException(status_code=404, detail="No saved recording yet. Record or upload a melody.")


@app.get("/hum-song/recordings/{recording_id}/audio")
def saved_hum_recording_audio(recording_id: str, request: Request) -> Response:
    if private_recordings.enabled():
        return private_recordings.read(request.state.owner, recording_id, "audio")
    return FileResponse(_hum_recording_audio(recording_id))


@app.get("/hum-song/recordings/{recording_id}/result")
def saved_hum_result(recording_id: uuid.UUID, request: Request) -> Response:
    if private_recordings.enabled():
        return private_recordings.read(request.state.owner, recording_id, "result")
    folder = _hum_recording_audio(str(recording_id)).parent
    try:
        metadata = json.loads((folder / "metadata.json").read_text())
        frames = json.loads((folder / "pitch-frames.json").read_text())
        midi = (folder / "melody.mid").read_bytes()
        notes = [DetectedNote(name=librosa.midi_to_note(n["pitch"], unicode=False),
                             pitch=n["pitch"], start_seconds=n["start"], end_seconds=n["end"],
                             duration_seconds=round(n["end"]-n["start"],4), velocity=100)
                 for n in metadata["notes"]]
        status = metadata.get("score_status", "automatic")
        contour = [] if status in ("matched", "key_only", "auto_tuned", "tuning_adjusted") else [
            [f["time_seconds"], f["midi"] if f["voiced"] and f["voiced_probability"] >= .75 else None]
            for f in frames]
        return JSONResponse(jsonable_encoder({
            "clean_melody": {"midi_filename": "hum-song.mid", "midi_base64": b64encode(midi).decode("ascii"),
                             "notes": notes},
            "pitch_contour": contour, "score_status": status,
            "piano_arrangement": metadata.get("piano_arrangement"),
            "model_version": metadata["model_version"], "request_id": str(recording_id),
        }))
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(404, detail="Saved piano result could not be loaded") from exc


@app.delete("/hum-song/recordings/{recording_id}", status_code=204)
def delete_saved_hum(recording_id: uuid.UUID, request: Request) -> Response:
    if not private_recordings.enabled():
        raise HTTPException(404)
    private_recordings.delete(request.state.owner, recording_id)
    return Response(status_code=204)


@app.post("/hum-song/transcribe")
async def transcribe_hum_song(
    request: Request,
    audio: Annotated[UploadFile, File(description="A WebM, M4A, or WAV hum recording")],
    written_notes: Annotated[str, Form(max_length=4096)] = "",
    major_tonic: Annotated[int | None, Form(ge=0, le=11)] = None,
    as_hummed: Annotated[bool, Form()] = False,
) -> dict[str, object]:
    """Convert a short hum into a piano-ready monophonic note sequence."""
    try:
        written = parse_written_notes(written_notes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    content, suffix = await _read_hum_song_upload(audio)
    request_id = str(uuid.uuid4())
    diagnostic_root = Path(os.getenv("HUM_SONG_WEB_DIAGNOSTIC_ROOT", str(DEFAULT_HUM_SONG_WEB_DIAGNOSTIC_ROOT)))
    private = private_recordings.enabled()
    try:
        with tempfile.TemporaryDirectory(prefix="hum-song-") as directory:
            output = (Path(directory) if private else diagnostic_root) / request_id
            source = Path(directory) / f"upload{suffix}"
            feature_audio = Path(directory) / "normalized.wav"
            source.write_bytes(content)
            samples, _ = librosa.load(source, sr=16000, mono=True)
            if not samples.size:
                raise ValueError("The recording contains no audio samples")
            if len(samples) > 60 * 16000:
                raise HTTPException(status_code=422, detail="Please use a recording of 60 seconds or less.")
            sf.write(feature_audio, samples, 16000, subtype="PCM_16")
            inference = await run_in_threadpool(
                transcribe_hum_melody,
                written_notes=written,
                major_tonic=major_tonic,
                as_hummed=as_hummed,
                audio=feature_audio,
                output=output,
                original_audio=source,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail="The recording could not be decoded or transcribed") from exc

    result = {
        "clean_melody": inference["clean_melody"],
        "pitch_contour": inference.get("pitch_contour", []),
        "score_status": inference["score_status"],
        "piano_arrangement": inference["piano_arrangement"],
        "model_version": inference["model_version"],
        "decoding_diagnostics": inference.get("decoding_diagnostics", {}),
        "request_id": request_id,
    }
    if private:
        await run_in_threadpool(private_recordings.save, request.state.owner, request_id,
                                Path(audio.filename or f"original{suffix}").name, suffix, content, jsonable_encoder(result))
    return result


async def _read_upload(audio: UploadFile) -> tuple[bytes, str]:
    content = await audio.read(MAX_UPLOAD_BYTES + 1)
    await audio.close()
    if not content:
        raise HTTPException(status_code=400, detail="The recording is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The recording exceeds 20 MB")
    suffix = Path(audio.filename or "").suffix.lower()
    return content, suffix if suffix in ALLOWED_SUFFIXES else ".audio"


async def _read_hum_song_upload(audio: UploadFile) -> tuple[bytes, str]:
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in HUM_SONG_ALLOWED_SUFFIXES:
        await audio.close()
        raise HTTPException(status_code=415, detail="Upload WebM, M4A, or WAV audio.")
    content = await audio.read(MAX_UPLOAD_BYTES + 1)
    await audio.close()
    if not content:
        raise HTTPException(status_code=400, detail="The recording is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The recording exceeds 20 MB")
    return content, suffix


async def _read_chord_upload(audio: UploadFile) -> tuple[bytes, str]:
    filename = audio.filename or ""
    suffix = Path(filename).suffix.lower()
    logger.info("chord_analysis_stage=upload_received filename=%s content_type=%s", filename, audio.content_type)
    if suffix not in CHORD_AUDIO_SUFFIXES:
        await audio.close()
        raise HTTPException(status_code=415, detail={"code": "unsupported_audio_format", "message": "Upload MP3, WAV, M4A, MP4, OGG, or WebM audio."})
    content = await audio.read(CHORD_MAX_UPLOAD_BYTES + 1)
    await audio.close()
    if not content:
        raise HTTPException(status_code=400, detail={"code": "invalid_audio_file", "message": "The audio file is empty."})
    if len(content) > CHORD_MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "invalid_audio_file", "message": "The audio file exceeds 300 MB."})
    logger.info("chord_analysis_stage=file_type_validated suffix=%s bytes=%s", suffix, len(content))
    return content, suffix
