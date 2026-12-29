"""Firebase identity and owner-scoped recording persistence for Cloud Run."""
import json
import os
import re
from functools import lru_cache
from uuid import UUID

from fastapi import HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

PRIVATE_HEADERS = {"Cache-Control": "private, no-store"}
AUDIO_TYPES = {".webm": "audio/webm", ".wav": "audio/wav", ".m4a": "audio/mp4"}
_PRODUCT_ROUTES = {
    ("GET", "/hum-song/latest"), ("POST", "/hum-song/transcribe"),
    ("POST", "/chords/analyze-file"), ("POST", "/harmonize"),
}
_RECORDING_ROUTE = re.compile(r"/hum-song/recordings/[a-f0-9-]{36}(/audio|/result)?")


def enabled():
    return bool(os.getenv("K_SERVICE") or os.getenv("SIMPLAY_PRIVATE_RECORDINGS") == "1"
                or os.getenv("SIMPLAY_RECORDINGS_BUCKET"))


@lru_cache(maxsize=1)
def firebase_app():
    import firebase_admin
    # Named initialization also supports concurrent cold requests.
    try:
        return firebase_admin.get_app("recordings")
    except ValueError:
        try:
            return firebase_admin.initialize_app(options={
                "projectId": os.environ["GOOGLE_CLOUD_PROJECT"],
                "storageBucket": os.environ["SIMPLAY_RECORDINGS_BUCKET"],
            }, name="recordings")
        except ValueError:
            return firebase_admin.get_app("recordings")


def verified_owner(token):
    from firebase_admin import auth
    try:
        claims = auth.verify_id_token(token, app=firebase_app())
    except (auth.InvalidIdTokenError, ValueError) as exc:
        raise HTTPException(401, "Sign in with Google to access your recordings.") from exc
    uid = claims["uid"]
    if not uid or "/" in uid or uid in (".", ".."):
        raise HTTPException(401, "Invalid account identifier.")
    return uid


async def authorize(request: Request, call_next):
    if not enabled() or (request.method == "GET" and request.url.path == "/health"):
        return await call_next(request)
    route = _RECORDING_ROUTE.fullmatch(request.url.path)
    recording_method = ("GET" if route and route.group(1) else "DELETE")
    if ((request.method, request.url.path) not in _PRODUCT_ROUTES
            and not (route and request.method == recording_method)):
        return JSONResponse({"detail": "Not found"}, status_code=404, headers=PRIVATE_HEADERS)
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    try:
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "Sign in with Google to access your recordings.")
        request.state.owner = await run_in_threadpool(verified_owner, token)
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=PRIVATE_HEADERS)
    response = await call_next(request)
    response.headers.update(PRIVATE_HEADERS)
    return response


def collection(uid):
    from firebase_admin import firestore
    return firestore.client(app=firebase_app()).collection("users").document(uid).collection("recordings")


def blob(document, name):
    from firebase_admin import storage
    return storage.bucket(app=firebase_app()).blob(f"{document.path}/{name}")


def save(uid, recording_id, filename, suffix, audio, result):
    from google.cloud import firestore
    document = collection(uid).document(recording_id)
    # Only completed recordings have a created_at field and appear in latest queries.
    document.create({"filename": filename, "suffix": suffix, "model_version": result["model_version"]})
    try:
        blob(document, "original").upload_from_string(audio, content_type=AUDIO_TYPES[suffix])
        blob(document, "result.json").upload_from_string(json.dumps(result), content_type="application/json")
    except Exception:
        remove_artifacts(document)
        raise
    document.update({"created_at": firestore.SERVER_TIMESTAMP})


def latest(uid):
    snapshots = collection(uid).order_by("created_at", direction="DESCENDING").limit(1).get()
    if not snapshots:
        raise HTTPException(404, "No saved recording yet. Record or upload a melody.")
    row = snapshots[0]
    return {"recording_id": row.id, "filename": row.get("filename"),
            "audio_path": f"/hum-song/recordings/{row.id}/audio"}


def lookup(uid, recording_id: UUID):
    document = collection(uid).document(str(recording_id))
    snapshot = document.get()
    if not snapshot.exists:
        raise HTTPException(404, "Saved recording not found")
    return document, snapshot.to_dict()


def read(uid, recording_id, artifact):
    from google.api_core.exceptions import NotFound
    document, info = lookup(uid, recording_id)
    if "created_at" not in info:
        raise HTTPException(404, "Saved recording not found")
    name, media_type = ("original", AUDIO_TYPES[info["suffix"]]) if artifact == "audio" else ("result.json", "application/json")
    try:
        return Response(blob(document, name).download_as_bytes(), media_type=media_type)
    except NotFound as exc:
        raise HTTPException(404, "Saved recording not found") from exc


def remove_artifacts(document):
    from google.api_core.exceptions import NotFound
    for name in ("original", "result.json"):
        try:
            blob(document, name).delete()
        except NotFound:
            pass
    document.delete()


def delete(uid, recording_id):
    from google.cloud import firestore
    from google.api_core.exceptions import NotFound
    document, _ = lookup(uid, recording_id)
    try:
        document.update({"created_at": firestore.DELETE_FIELD})
    except NotFound:
        return
    remove_artifacts(document)
