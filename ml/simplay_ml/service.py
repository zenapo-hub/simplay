"""Independent inference HTTP service. Model acceptance is enforced by the registry."""
import os
from pathlib import Path
import tempfile
from functools import lru_cache

from fastapi import FastAPI,File,HTTPException,UploadFile
import librosa
from .model import Predictor
from .train import resolve_registry

app=FastAPI(title='Simplay standalone audio ML')


def checkpoint_path():
    # Explicit candidate mode is for offline research, not automatic release.
    candidate=os.getenv('SIMPLAY_ML_CANDIDATE')
    return Path(candidate) if candidate else resolve_registry(Path(os.getenv('SIMPLAY_ML_REGISTRY','/work/registry')))


@lru_cache(maxsize=2)
def load_predictor(path):return Predictor(path)


@app.get('/health')
def health():
    try:
        path=checkpoint_path();predictor=load_predictor(str(path))
        return {'status':'ok','engine':'simplay-audio-model/1','checkpoint_sha256':predictor.sha256,'candidate_mode':bool(os.getenv('SIMPLAY_ML_CANDIDATE'))}
    except (OSError,ValueError) as exc:raise HTTPException(503,str(exc)) from exc


@app.post('/transcribe')
async def transcribe(audio:UploadFile=File(...)):
    try:predictor=load_predictor(str(checkpoint_path()))
    except (OSError,ValueError) as exc:raise HTTPException(503,str(exc)) from exc
    content=await audio.read(20*1024*1024+1)
    if not content or len(content)>20*1024*1024:raise HTTPException(413,'Use a nonempty recording smaller than 20 MiB')
    suffix=Path(audio.filename or 'audio.wav').suffix.lower()
    if suffix not in ('.wav','.webm','.mp3','.m4a'):raise HTTPException(415,'Use WAV, WebM, MP3 or M4A')
    try:
        from starlette.concurrency import run_in_threadpool
        def infer():
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/('audio'+suffix);path.write_bytes(content)
                samples,sr=librosa.load(path,sr=predictor.config.sample_rate,mono=True)
                return predictor.transcribe(samples,sr)
        return await run_in_threadpool(infer)
    except (ValueError,OSError) as exc:raise HTTPException(422,'Could not decode this recording') from exc
