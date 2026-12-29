# Simplay production accounts

The staging build uses Google sign-in for Hum Song and Get Chords. The local development build
keeps recordings on disk. It runs without a Firebase account.

## Production design

The staging configuration runs Next.js and FastAPI in one Cloud Run service. The browser sends
its Firebase ID token to the same origin. The backend verifies the token and restricts the API
to recording and music operations. See the
[account component](../frontend/app/recording-account.tsx)
and the [backend access checks](../backend/app/private_recordings.py#L54).

Firestore stores metadata under `users/{uid}/recordings/{recordingId}`. The private bucket stores
the original audio and the transcription result under the same path. The result includes the MIDI
file, piano notes, and timing. The backend gets the UID from the verified token.

## Staging configuration

- Use project `simplay-staging`, its default Firestore database, and bucket
  `simplay-staging-recordings` in `me-west1`.
- Assign `simplay-runtime@simplay-staging.iam.gserviceaccount.com` as the service identity.
  Give it Cloud Datastore User on the project and Storage Object User on the recordings bucket.
  The backend uses the runtime credential.
- Supply `SIMPLAY_FIREBASE_WEB_API_KEY` from the registered web app when building the
  [staging containers](../compose.cloudrun.yaml). Next.js embeds the public web configuration
  during the frontend build.
- Keep the recordings bucket private. In Firestore Rules, deny direct client reads and writes
  to recording metadata. The service uses the Admin SDK and IAM for access.
  [Firestore security rules](https://firebase.google.com/docs/firestore/security/get-started)
- After deployment, open Authentication → Settings → Authorized domains.
  Add the staging hostname.
  [Google sign-in](https://firebase.google.com/docs/auth/web/google-signin)

## Changes to the recorder

**Use my last recording** opens the signed-in account's latest completed take. It loads the
original audio and saved piano result together. Reopening a take preserves its recording ID.

**Delete** removes the take from the account and deletes its stored objects. The bucket's soft
delete policy can retain recoverable copies. Signing out clears the visible recorder and stops
playback. See the [recorder](../frontend/app/hum-song/page.tsx).

## Validation

The [two-account API test](../backend/tests/test_private_recordings.py) uses local Firebase Auth,
Firestore, and Storage emulators with the project ID `demo-simplay`. It uploads two distinct audio
fixtures and checks the saved piano results, original audio, ownership checks, and deletion.

For staging acceptance, sign in with two Google accounts in separate browsers. Record one hum
from each account. Reopen each take and play the piano result. Delete one take and check that
the other account still has its recording. Switch accounts in the same tab and check the player.
