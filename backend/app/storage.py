import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from app.models import (
    AnalysisVersion,
    BatchExperiment,
    BatchExperimentSummary,
    CrepeRecoveryListeningJudgment,
    CrepeRecoveryListeningJudgmentRequest,
    EvaluationRunDetail,
    EvaluationRunSummary,
    EvaluationVersion,
    ExtractorAnalysis,
    ExtractorListeningJudgment,
    ExtractorListeningJudgmentRequest,
    ExtractorSettings,
    HybridListeningJudgment,
    HybridListeningJudgmentRequest,
    PipelineListeningJudgment,
    PipelineListeningJudgmentRequest,
    PitchFrame,
    RecordingMetadata,
    TranscriptionResponse,
    ValidationSession,
)

EXTRACTOR_VERSION = "basic-pitch+librosa-pyin/1"
CLEANER_VERSION = "melody-cleaner/2"


class StoredRunNotFoundError(FileNotFoundError):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


def _validated_id(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError as exc:
        raise StoredRunNotFoundError(value) from exc


class EvaluationRepository:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(os.getenv("EVALUATION_DATA_ROOT", "data/evaluation-runs"))
        self.root.mkdir(parents=True, exist_ok=True)

    def _recording_dir(self, recording_id: str) -> Path:
        return self.root / _validated_id(recording_id)

    @staticmethod
    def _write_json(path: Path, model) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        temporary.write_text(model.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _read_json(path: Path, model_type):
        if not path.is_file():
            raise StoredRunNotFoundError(str(path))
        return model_type.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def create_recording(
        self, audio: bytes, filename: str, content_type: str, suffix: str
    ) -> RecordingMetadata:
        recording_id = str(uuid4())
        directory = self.root / recording_id
        directory.mkdir(parents=True)
        metadata = RecordingMetadata(
            id=recording_id,
            created_at=_now(),
            original_filename=filename,
            original_content_type=content_type,
            original_suffix=suffix,
        )
        (directory / f"original{suffix}").write_bytes(audio)
        self._write_json(directory / "recording.json", metadata)
        return metadata

    def delete_recording(self, recording_id: str) -> None:
        shutil.rmtree(self._recording_dir(recording_id), ignore_errors=True)

    def get_recording(self, recording_id: str) -> RecordingMetadata:
        directory = self._recording_dir(recording_id)
        return self._read_json(directory / "recording.json", RecordingMetadata)

    def original_audio_path(self, recording_id: str) -> Path:
        recording = self.get_recording(recording_id)
        path = self._recording_dir(recording_id) / f"original{recording.original_suffix}"
        if not path.is_file():
            raise StoredRunNotFoundError(str(path))
        return path

    def normalized_audio_path(self, recording_id: str, analysis_id: str) -> Path:
        path = (
            self._recording_dir(recording_id)
            / "analyses"
            / _validated_id(analysis_id)
            / "normalized.wav"
        )
        if not path.is_file():
            raise StoredRunNotFoundError(str(path))
        return path

    def new_analysis_paths(self, recording_id: str) -> tuple[str, Path]:
        self.get_recording(recording_id)
        analysis_id = str(uuid4())
        directory = self._recording_dir(recording_id) / "analyses" / analysis_id
        directory.mkdir(parents=True)
        return analysis_id, directory / "normalized.wav"

    def save_analysis(
        self, recording_id: str, analysis_id: str, transcription: TranscriptionResponse
    ) -> AnalysisVersion:
        analysis = AnalysisVersion(
            id=_validated_id(analysis_id),
            recording_id=_validated_id(recording_id),
            created_at=_now(),
            extractor_version=EXTRACTOR_VERSION,
            basic_pitch=transcription.basic_pitch,
            pyin_frames=transcription.pyin_frames,
            settings=transcription.settings,
        )
        path = self._recording_dir(recording_id) / "analyses" / analysis.id / "analysis.json"
        self._write_json(path, analysis)
        return analysis

    def get_analysis(self, recording_id: str, analysis_id: str) -> AnalysisVersion:
        path = self._recording_dir(recording_id) / "analyses" / _validated_id(analysis_id) / "analysis.json"
        return self._read_json(path, AnalysisVersion)

    def save_evaluation(
        self, recording_id: str, analysis_id: str, settings, result
    ) -> EvaluationVersion:
        evaluation = EvaluationVersion(
            id=str(uuid4()),
            recording_id=_validated_id(recording_id),
            analysis_id=_validated_id(analysis_id),
            created_at=_now(),
            cleaner_version=CLEANER_VERSION,
            settings=settings,
            result=result,
        )
        path = self._recording_dir(recording_id) / "evaluations" / f"{evaluation.id}.json"
        self._write_json(path, evaluation)
        return evaluation

    def get_evaluation(self, evaluation_id: str) -> EvaluationVersion:
        canonical_id = _validated_id(evaluation_id)
        for path in self.root.glob(f"*/evaluations/{canonical_id}.json"):
            return self._read_json(path, EvaluationVersion)
        raise StoredRunNotFoundError(evaluation_id)

    def detail(self, evaluation: EvaluationVersion) -> EvaluationRunDetail:
        return EvaluationRunDetail(
            recording=self.get_recording(evaluation.recording_id),
            analysis=self.get_analysis(evaluation.recording_id, evaluation.analysis_id),
            evaluation=evaluation,
            audio_url=f"/evaluation/recordings/{evaluation.recording_id}/audio",
        )

    def list_runs(self) -> list[EvaluationRunSummary]:
        evaluations = [
            self._read_json(path, EvaluationVersion)
            for path in self.root.glob("*/evaluations/*.json")
        ]
        evaluations.sort(key=lambda item: item.created_at, reverse=True)
        return [
            EvaluationRunSummary(
                id=item.id,
                recording_id=item.recording_id,
                analysis_id=item.analysis_id,
                created_at=item.created_at,
                reference_id=item.result.reference.id,
                reference_name=item.result.reference.name,
                settings=item.settings,
                metrics=item.result.metrics,
            )
            for item in evaluations
        ]

    def save_pipeline_judgment(
        self, request: PipelineListeningJudgmentRequest
    ) -> PipelineListeningJudgment:
        judgment = PipelineListeningJudgment(
            id=str(uuid4()),
            created_at=_now(),
            **request.model_dump(),
        )
        self._write_json(
            self.root / "pipeline-listening" / f"{judgment.id}.json", judgment
        )
        return judgment

    def list_pipeline_judgments(self) -> list[PipelineListeningJudgment]:
        judgments = [
            self._read_json(path, PipelineListeningJudgment)
            for path in (self.root / "pipeline-listening").glob("*.json")
        ]
        judgments.sort(key=lambda item: item.created_at)
        latest = {item.recording_id: item for item in judgments}
        return list(latest.values())

    def save_hybrid_judgment(
        self, request: HybridListeningJudgmentRequest
    ) -> HybridListeningJudgment:
        judgment = HybridListeningJudgment(
            id=str(uuid4()),
            created_at=_now(),
            **request.model_dump(),
        )
        self._write_json(
            self.root / "hybrid-listening" / f"{judgment.id}.json", judgment
        )
        return judgment

    def list_hybrid_judgments(self) -> list[HybridListeningJudgment]:
        judgments = [
            self._read_json(path, HybridListeningJudgment)
            for path in (self.root / "hybrid-listening").glob("*.json")
        ]
        judgments.sort(key=lambda item: item.created_at)
        latest = {item.recording_id: item for item in judgments}
        return list(latest.values())

    def save_extractor_analysis(
        self,
        recording_id: str,
        analysis_id: str,
        settings: ExtractorSettings,
        frames: list[PitchFrame],
    ) -> ExtractorAnalysis:
        analysis = ExtractorAnalysis(
            recording_id=_validated_id(recording_id),
            analysis_id=_validated_id(analysis_id),
            created_at=_now(),
            settings=settings,
            frames=frames,
        )
        self._write_json(
            self.root / "extractor-bakeoff" / "crepe" / f"{analysis.recording_id}.json",
            analysis,
        )
        return analysis

    def get_extractor_analysis(self, recording_id: str) -> ExtractorAnalysis:
        path = (
            self.root
            / "extractor-bakeoff"
            / "crepe"
            / f"{_validated_id(recording_id)}.json"
        )
        return self._read_json(path, ExtractorAnalysis)

    def list_extractor_analyses(self) -> list[ExtractorAnalysis]:
        return [
            self._read_json(path, ExtractorAnalysis)
            for path in (self.root / "extractor-bakeoff" / "crepe").glob("*.json")
        ]

    def save_extractor_judgment(
        self, request: ExtractorListeningJudgmentRequest
    ) -> ExtractorListeningJudgment:
        judgment = ExtractorListeningJudgment(
            id=str(uuid4()), created_at=_now(), **request.model_dump()
        )
        self._write_json(
            self.root / "extractor-listening" / f"{judgment.id}.json", judgment
        )
        return judgment

    def list_extractor_judgments(self) -> list[ExtractorListeningJudgment]:
        judgments = [
            self._read_json(path, ExtractorListeningJudgment)
            for path in (self.root / "extractor-listening").glob("*.json")
        ]
        judgments.sort(key=lambda item: item.created_at)
        latest = {item.recording_id: item for item in judgments}
        return list(latest.values())

    def save_crepe_recovery_judgment(
        self, request: CrepeRecoveryListeningJudgmentRequest
    ) -> CrepeRecoveryListeningJudgment:
        judgment = CrepeRecoveryListeningJudgment(
            id=str(uuid4()), created_at=_now(), **request.model_dump()
        )
        self._write_json(
            self.root / "crepe-recovery-listening" / f"{judgment.id}.json",
            judgment,
        )
        return judgment

    def list_crepe_recovery_judgments(
        self,
    ) -> list[CrepeRecoveryListeningJudgment]:
        judgments = [
            self._read_json(path, CrepeRecoveryListeningJudgment)
            for path in (self.root / "crepe-recovery-listening").glob("*.json")
        ]
        judgments.sort(key=lambda item: item.created_at)
        latest = {item.recording_id: item for item in judgments}
        return list(latest.values())

    def save_batch_experiment(self, experiment: BatchExperiment) -> None:
        self._write_json(self.root / "batch-experiments" / f"{experiment.id}.json", experiment)

    def get_batch_experiment(self, experiment_id: str) -> BatchExperiment:
        path = self.root / "batch-experiments" / f"{_validated_id(experiment_id)}.json"
        return self._read_json(path, BatchExperiment)

    def list_batch_experiments(self) -> list[BatchExperimentSummary]:
        experiments = [
            self._read_json(path, BatchExperiment)
            for path in (self.root / "batch-experiments").glob("*.json")
        ]
        experiments.sort(key=lambda item: item.created_at, reverse=True)
        summaries = []
        for experiment in experiments:
            top = max(
                experiment.configurations,
                key=lambda item: item.aggregate.average_melody_match,
            )
            summaries.append(
                BatchExperimentSummary(
                    id=experiment.id,
                    created_at=experiment.created_at,
                    recording_count=len(experiment.dataset),
                    configuration_count=len(experiment.configurations),
                    top_configuration_name=top.name,
                    top_average_melody_match=top.aggregate.average_melody_match,
                )
            )
        return summaries

    def save_validation_session(self, session: ValidationSession) -> None:
        self._write_json(self.root / "validation-sessions" / f"{session.id}.json", session)

    def get_validation_session(self, session_id: str) -> ValidationSession:
        path = self.root / "validation-sessions" / f"{_validated_id(session_id)}.json"
        return self._read_json(path, ValidationSession)

    def latest_validation_session(self) -> ValidationSession | None:
        sessions = [
            self._read_json(path, ValidationSession)
            for path in (self.root / "validation-sessions").glob("*.json")
        ]
        return max(sessions, key=lambda session: session.updated_at) if sessions else None
