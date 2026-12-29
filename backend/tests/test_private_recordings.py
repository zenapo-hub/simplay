"""Exercise the recording API against local Auth, Firestore, and Storage emulators."""
import io
import math
import os
import wave
from array import array
from urllib.parse import urlsplit

import pytest
import requests
from fastapi.testclient import TestClient


def test_two_accounts_can_reopen_and_delete_only_their_recordings(monkeypatch, tmp_path):
    if os.getenv("GOOGLE_CLOUD_PROJECT") != "demo-simplay":
        pytest.skip("requires the demo-simplay Firebase emulators")
    hosts = [os.environ[key] for key in ("FIREBASE_AUTH_EMULATOR_HOST", "FIRESTORE_EMULATOR_HOST",
                                         "STORAGE_EMULATOR_HOST", "FIREBASE_STORAGE_EMULATOR_HOST")]
    for host in hosts:
        assert urlsplit(host if "://" in host else f"http://{host}").hostname in {
            "localhost", "127.0.0.1", "host.docker.internal"}
    assert os.environ["SIMPLAY_RECORDINGS_BUCKET"] == "demo-simplay.appspot.com"
    from google.oauth2.credentials import Credentials
    from app.main import app
    from app import private_recordings

    # Emulator-only admin credential. No access to a Google Cloud project is needed.
    monkeypatch.setattr("google.auth.default", lambda **kwargs: (Credentials("owner"), "demo-simplay"))
    monkeypatch.setenv("HUM_SONG_WEB_DIAGNOSTIC_ROOT", str(tmp_path / "shared"))
    client = TestClient(app)

    def account():
        response = requests.post(f"http://{hosts[0]}/identitytoolkit.googleapis.com/v1/accounts:signUp",
                                 params={"key": "demo-key"}, json={"returnSecureToken": True}, timeout=10)
        response.raise_for_status()
        body = response.json()
        return body["localId"], {"Authorization": f"Bearer {body['idToken']}"}

    def record(headers, pitch):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(array("h", (int(8000 * math.sin(2 * math.pi * pitch * i / 16000))
                                        for i in range(16000))).tobytes())
        audio = buffer.getvalue()
        response = client.post("/hum-song/transcribe", headers=headers,
                               files={"audio": ("hum.wav", audio, "audio/wav")})
        assert response.status_code == 200, response.text
        assert response.json()["clean_melody"]["notes"]
        return response.json(), audio

    assert client.get("/hum-song/latest").status_code == 401
    assert client.post("/hum-song/transcribe").status_code == 401
    assert client.get("/openapi.json").status_code == 404
    owner_uid, owner = account()
    _, other = account()
    melody, original = record(owner, 440)
    assert client.get("/hum-song/latest", headers=other).status_code == 404
    second, _ = record(other, 330)
    assert second["clean_melody"]["notes"] != melody["clean_melody"]["notes"]
    path = f"/hum-song/recordings/{melody['request_id']}"
    for headers, expected in [(other, second), (owner, melody)]:
        assert client.get("/hum-song/latest", headers=headers).json()["recording_id"] == expected["request_id"]

    assert client.get(path + "/audio", headers=owner).content == original
    saved = client.get(path + "/result", headers=owner)
    assert saved.json() == melody
    assert "no-store" in saved.headers["cache-control"]
    for suffix in ("/audio", "/result"):
        assert client.get(path + suffix, headers=other).status_code == 404
    assert client.delete(path, headers=other).status_code == 404
    assert client.delete(path, headers=owner).status_code == 204
    assert client.get(path + "/result", headers=owner).status_code == 404
    assert client.get("/hum-song/latest", headers=owner).status_code == 404
    assert client.get(f"/hum-song/recordings/{second['request_id']}/result", headers=other).json() == second
    document = private_recordings.collection(owner_uid).document(melody["request_id"])
    assert not document.get().exists
    assert not list(private_recordings.blob(document, "original").bucket.list_blobs(prefix=document.path + "/"))
    assert not (tmp_path / "shared").exists()
