# Product demo and bounded training comparison

## Product change

Hum Song now accepts an existing audio upload as well as microphone recording. Users can play or save the original recording, play the transcribed notes, request the existing three harmony options, and play the original hum together with a selected chord backing.

The voice remains on its original timeline. Browser playback decodes the original recording to a buffer and schedules it and the chord oscillators against the same AudioContext clock. Chords are clipped to recording duration; switching playback/options stops previous playback. Original audio remains available if transcription fails. Session guards prevent stale transcription/harmony responses from replacing a newer recording.

This is an initial musical demo, not the proposed fully contour-based architecture: chord selection still uses notes from the current pYIN path. It avoids replacing the user's voice with potentially fragmented synthesized melody, but does not eliminate transcription errors from harmony selection. It uses the existing harmonizer without changing backend behavior. No claim of listener-validated quality is made.

Relevant files: `frontend/app/hum-song/page.tsx`, `frontend/app/hum-song/api.ts`, `frontend/app/audio/hum-accompaniment.ts`.

## Fixed training trial

Ran one five-epoch comparison on 171 previously screen-passed TRAIN-fit recordings and the fixed 128 TRAIN-dev recordings. Both arms started from the same original temporal onset head, used the same order/optimizer/budget, and froze pitch representations and decoding. The cache SHA256, runner SHA256, hyperparameters, and acceptance rule were fixed in `data/local-tests/timing-tolerant-trial-v1/frozen-plan.json`.

Control: existing single-frame positive targets. Candidate: each target can occupy the maximum-logit frame in a +/-30 ms window. Adjacent onset midpoints partition windows so close repeated attacks retain separate positive targets. All other frames remain negative. These are transient loss targets, not annotation edits. Positive count is preserved for distinct existing target frames; same-frame annotation collisions remain the original representation's limitation.

| All 128 development recordings | Original head | Single-frame control | Timing-tolerant candidate |
|---|---:|---:|---:|
| Ordered-pitch F1 | 61.84% | 68.10% | 62.80% |
| Repeated boundaries matched within 30 ms | 128 | 70 | 117 |
| Unmatched estimated boundaries | 4,577 | 3,212 | 4,254 |
| Emitted notes | 5,461 | 3,886 | 5,106 |

On the 37 screen-passed development recordings, strict repeated matches were 45 / 32 / 44, respectively. The candidate's higher training fit did not satisfy the product protections: it lost repeated attacks against the original and had more unmatched boundaries and lower melody F1 than the control.

**Decision: failed the preset gate; no model promotion. Close this trial without more epochs, threshold changes, or target-width sweeps.** The original checkpoint remains unchanged. These inspected development recordings are not a fresh final test; no new VALID/TEST evaluation was justified after failure. Recorded fingerprints show no exact-audio overlap between the screened fit and development groups; this does not establish singer/song independence.

## Verification and limitations

- 14 frontend audio/API tests passed, including original-timeline chord clipping and harmony request timing/name compatibility.
- TypeScript checking and focused ESLint passed after fixing a render-time ref access.
- All 8 existing backend harmonization tests passed.
- The updated `/hum-song` route compiled and returned HTTP 200 from the local development server.
- Browser automation host was unavailable. Live interaction, microphone capture, and audible synchronization were not verified in-browser.
- Training contract checks preserve close distinct attacks and zero-positive examples. Both arms completed five epochs, with finite losses and unchanged hashes for cache, decoder/training source, and metrics source.

Next.js generated its standard `frontend/AGENTS.md` and `frontend/CLAUDE.md` when the local development server started.

## Reviewable audio demo

`data/local-tests/hum-accompaniment-demo-v1/render.py` runs an already available real recording through the production pYIN transcription and existing harmonizer, then renders the original voice with each backing to WAV. It saves `original.wav`, `hum-with-chords-1.wav` through `hum-with-chords-3.wav`, harmony JSON, transcription artifacts, and source provenance. It does not alter the source recording. These simple sine-chord previews demonstrate the flow, not polished instrumentation or measured perceptual quality.

Use `/hum-song` after starting/rebuilding the existing app. Upload a saved hum, choose **Create chord backing**, select an option, and choose **Play hum + chords**. Original audio and MIDI downloads remain separate; combined audio export is currently provided by the diagnostic demo renderer, not the web UI.
