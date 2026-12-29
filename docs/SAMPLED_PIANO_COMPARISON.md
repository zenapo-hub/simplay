# Original hum versus sampled piano

Hum Song now compares the original recording with a sampled grand piano rendering of the detected notes. Chord backing is removed from this page's flow; existing harmony utilities and routes remain available elsewhere. No transcription algorithm, model weights, labels, or detected event timestamps were changed.

## Latest saved recording

The most recent workspace recording was older than the latest request stored inside the stopped backend container. Copied request `9d9a11f2-a076-4887-ad59-7dde1896b959` from that container into `data/local-tests/piano-comparison-v1/latest-request` without changing the source. It contains a 5.28-second original hum and eight saved pYIN notes. MIDI velocities were preserved.

The comparison directory contains:

- `index.html`: original-versus-piano players with mutually exclusive playback and downloads.
- `original.wav`: decoded original audio, stereo 44.1 kHz.
- `piano.wav`: sampled piano using the existing pitches, starts, ends, and MIDI velocities.
- `melody.mid`, `notes.json`, and `piano-plan.json`: saved MIDI and the actual frontend-generated playback plan.
- `comparison.json`: source hashes, sample hashes, and timeline diagnostics.
- `prepare_notes.py` and `render.py`: reproducible artifact preparation/rendering scripts.

Both recordings preserve leading silence and use the same timeline. The Python artifact renderer consumes the frontend piano plan rather than inventing a separate note sequence. It approximates Web Audio resampling through linear interpolation; exact browser PCM is not asserted. Source hashes and note-event identity were checked.

## Instrument and playback

Downloaded 25 unchanged MP3 samples from the Tone.js distribution of Alexander Holm's Salamander Grand Piano, covering C1–C7 in minor thirds. They are stored locally under `frontend/public/audio/piano/`, with attribution and SHA256 manifest. The distribution identifies the recordings as Yamaha C5, licensed CC BY 3.0:

- https://github.com/Tonejs/audio/tree/master/salamander
- https://github.com/Tonejs/audio/blob/master/salamander/README
- https://creativecommons.org/licenses/by/3.0/

The player repitches the closest recorded sample, uses velocity-based gain, and gives every note its own buffer source. It does not quantize, transpose, smooth, or merge events. Release tails are limited to 120 ms and cut at the next note's onset to protect repeated attacks and pauses. This is one sampled layer with gain scaling, not a full multi-velocity piano engine. Very long notes can outlast a sample's natural decay; no artificial sustain looping is added.

Samples are loaded before scheduling and fetched only from the local app, with an explicit loading/error state. Canceling playback or resetting the recording prevents a late sample load from starting the old melody. Failed sample fetches can be retried. There is no oscillator fallback masquerading as piano.

## What the transcription diagnostics show

The eight note spans total 1.511 seconds (28.6% of the full recording). This fraction includes leading silence and rests in the denominator, so it is not a missed-note rate. One adjacent same-pitch repeated event is preserved. Five notes are shorter than 165 ms (81–116 ms). The latter are plausible fragmentation candidates, not confirmed errors.

There are no verified intended notes for this recording. Wrong pitches, missing repeats, and extra notes cannot be certified from the saved transcription alone. The comparison deliberately exposes those differences rather than changing notes to make the new instrument sound better. No claim of perceptual fidelity or listener approval is made.

## Verification

- 16 frontend audio/API tests passed, including sampled pitch conversion, exact note/rest preservation, independent repeated-note scheduling, and failure before partial playback when a sample is missing.
- TypeScript and focused ESLint checks passed.
- The original and piano renders are finite, nonempty stereo audio; the piano peak before scaling is approximately 0.207, with no peak attenuation needed.
- The existing local frontend and backend containers were started, preserving their saved recordings.
- HTTP checks cover `/hum-song`, a sample asset, and attribution; the served sample is hash-identical to the local asset.
- Browser automation was attempted but its host was unavailable. Live UI interaction and audible browser playback remain unverified.

Refresh `http://localhost:3000/hum-song` for the new player. The standalone comparison uses your already saved recording and requires no new microphone permission or recording.
