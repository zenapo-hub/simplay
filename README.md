# MyProducer POC

A local proof of concept for turning a hummed melody into instrument playback. The Hum Song page uses pretrained CREPE pitch tracking with stable note decoding and sampled piano playback. Older comparison and harmony tools remain available.

## Scope

This POC supports microphone recording, comparative melody transcription, raw pitch inspection, detected-note display, three explainable harmony options, synthesized melody-plus-chord playback, and MIDI download. It intentionally has no accompaniment parts, arrangement, drums, bass, producer chat, AI agents, authentication or a database.

For Google sign-in and private recordings, see the [staging configuration](docs/PRODUCTION_ACCOUNTS.md).

## Run locally

Requirements: Docker Desktop and a Chromium, Firefox, or Safari browser with microphone access.

```bash
docker compose up --build
```

For humming, open [Hum Song](http://localhost:3000/hum-song), record or upload a single melody (up to 60 seconds), then compare the original with piano playback. **Use my last recording** reprocesses the latest saved recording without recording again. Audio stays in `data/local-tests/web`, persisted across container recreation. See [release validation](docs/HUM_MELODY_RELEASE.md) for evidence and limitations.

For the older comparison workflow, open [http://localhost:3000](http://localhost:3000), click **Record**, hum a short melody, then click **Stop**. Compare the original recording, Basic Pitch output, raw pYIN trace, and cleaned monophonic melody, then audition three chord progressions generated without changing the Clean Melody. The first backend build can take several minutes because Basic Pitch installs its model runtime and scientific Python dependencies.

Use [http://localhost:3000/evaluation](http://localhost:3000/evaluation) to measure a recording against one of 16 deterministic reference melodies.

## Evaluation architecture

```text
Audio -> pYIN -> Raw pitch/onset/RMS frames -> Configurable cleaner -> Detected notes
                                                                     |
Reference melody ------------------------------------------------> Evaluator
                                                                     |
                                      Alignment + metrics + diagnostics
```

The evaluator only receives reference and detected notes. It does not import or depend on pYIN, so another extractor or cleaner can be measured by the same code later.

Evaluation Mode uses the backend filesystem as its history source of truth. Docker bind-mounts `./data/evaluation-runs` into the backend, and the directory is ignored by Git. Data remains on the local machine and is not uploaded to external storage.

```text
data/evaluation-runs/<recording-id>/
├── recording.json
├── original.<browser-format>
├── analyses/<analysis-id>/
│   ├── analysis.json
│   └── normalized.wav
└── evaluations/<evaluation-id>.json
```

`recording.json` identifies the immutable browser recording. Each analysis stores its extractor version, Basic Pitch notes, raw pYIN/F0/voicing/onset/RMS frames, extraction settings, and normalized WAV. Each evaluation stores its cleaner version and settings, reference, cleaned notes, metrics, diagnostics, and analysis link. FFmpeg scratch files and MIDI serialization remain temporary.

### Metrics

| Metric | Meaning |
| --- | --- |
| Melody Match | Experimental weighted score; excludes absolute pitch so global key changes are not punished |
| Absolute pitch | Aligned detected notes compared at their sung octave and key |
| Normalized pitch | Aligned pitches after removing the best global semitone transposition |
| Interval | Similarity of consecutive aligned melodic intervals; invariant to global transposition and octave |
| Sequence | Normalized edit similarity using substitutions, insertions, and deletions |
| Segmentation | Penalty for likely merged repeated notes or one note split into repeated detections |
| Relative duration | Compares each aligned note's share of total duration, ignoring overall tempo |
| mir_eval diagnostic | Standard note precision/recall/F1 after sequential timing is normalized to reference duration |

The primary Melody Match weights are configurable with `EVAL_WEIGHT_*`. Defaults are interval 30%, normalized pitch 25%, sequence 20%, segmentation 15%, and relative duration 10%. These are experimental, not scientifically final. Absolute pitch and `mir_eval` remain visible diagnostics but are not included in Melody Match.

### Sequence alignment

The evaluator uses dynamic programming similar to edit-distance alignment. A diagonal step aligns two notes, while horizontal and vertical steps represent an extra or missing note. It evaluates global transpositions from -36 to +36 semitones and selects the lowest-cost alignment, preferring the smallest shift when tied. Aligned pitch differences within half a semitone are matches; other paired notes are substitutions. This prevents one insertion or deletion from shifting every later comparison.

## Tune melody cleaning

Copy `.env.example` to `.env`, change values, and restart the backend with `docker compose up -d --build backend`. The UI displays the effective settings returned by the backend.

| Variable | Purpose |
| --- | --- |
| `PYIN_VOICED_PROBABILITY` | Reject frames below this confidence |
| `PYIN_MEDIAN_FILTER_FRAMES` | Smooth short pitch fluctuations |
| `PYIN_PITCH_TOLERANCE` | Keep vibrato within the current note, in semitones |
| `PYIN_STABLE_PITCH_SECONDS` | Require a candidate pitch to persist before switching notes |
| `PYIN_MAX_UNVOICED_GAP_SECONDS` | Continue a note through very short voicing gaps |
| `PYIN_MIN_NOTE_SECONDS` | Remove notes shorter than this duration |
| `PYIN_MERGE_GAP_SECONDS` | Merge identical notes separated by short gaps |
| `PYIN_REPEATED_ONSET_THRESHOLD` | Minimum normalized onset strength for a repeated-note boundary |
| `PYIN_REPEATED_MIN_INTERVAL_SECONDS` | Minimum spacing between repeated attacks |
| `PYIN_REPEATED_RMS_DIP_RATIO` | Required energy dip before a repeated attack |
| `PYIN_REPEATED_ENERGY_LOOKBACK_SECONDS` | Energy history inspected for a pre-attack dip |

The remaining `PYIN_*` variables control sample rate, frame size, hop size, and the tracked frequency range.

The current canonical cleaner defaults include `PYIN_VOICED_PROBABILITY=0.60` and `PYIN_MIN_NOTE_SECONDS=0.165`. These were promoted after deterministic full-dataset batch evaluation over 17 persisted recordings: average Melody Match improved from 69.69% to 72.75%, median improved from 82.2% to 84.0%, and extra notes fell from 8 to 4 without increasing missing notes. Other cleaner and extraction defaults were unchanged.

Evaluation Mode exposes cleaning values as editable inputs. **Re-clean Saved Analysis** reads persisted raw pYIN/onset/RMS frames and appends an evaluation without decoding audio or rerunning pYIN. **Re-transcribe Original** reads persisted original audio and reruns decoding, normalization, Basic Pitch, pYIN, cleaning, and evaluation, appending a new analysis and evaluation. Prior versions are never overwritten.

## Manual evaluation procedure

1. Open `/evaluation` and choose a reference test.
2. Play the reference once or twice.
3. Record a single-voice hum, then stop.
4. Compare the original audio, cleaned playback, overlaid pitch chart, aligned notes, and metrics.
5. Open the cleaner configuration, change one value only, and re-evaluate the same recording.
6. Compare the new row with the previous row in Local Evaluation History. Select any row to reopen its audio, raw analysis, settings, and result.
7. Repeat the same reference several times before drawing conclusions from a threshold change.

Evaluation recordings and versioned results are stored under `./data/evaluation-runs`. To delete local history, stop the stack and manually remove the desired recording UUID directory, or remove the entire `data/evaluation-runs` directory. This deliberately has no remote deletion or upload behavior.

## Batch evaluation

Open [http://localhost:3000/evaluation/batch](http://localhost:3000/evaluation/batch) to compare cleaner settings across persisted Evaluation Mode recordings. A dataset contains one entry per valid recording, using the analysis and reference linked by that recording's latest single-run evaluation. Batch evaluation reads `analysis.json` and runs only `clean_pitch_frames` plus the existing evaluator; it does not read audio, run FFmpeg, Basic Pitch, or pYIN.

**Manual comparison:**

1. Record and evaluate representative examples in Evaluation Mode.
2. Open Batch Evaluation and optionally filter by reference, category, or recording IDs.
3. Keep **Manual Candidates** selected and edit Candidate A, B, and C using the existing cleaner fields.
4. Run the batch. **Current Defaults** is always loaded by the backend from `MelodyConfig.from_environment()` and included as the baseline.
5. Review the ranking, category scores, variability, note-count totals, improvements, regressions, and per-recording details.

**Small parameter sweep:**

1. Select **Parameter Sweep**.
2. Choose one or two cleaner fields and enter comma-separated values, such as `0.08, 0.10, 0.12, 0.14` for minimum note duration and `0.25, 0.35, 0.45` for repeated onset threshold.
3. Confirm the displayed Cartesian combination count and run. The backend rejects more than two varied parameters or more than 50 candidates.

The ranking sorts by average Melody Match and uses fewer regressions as the tie-breaker. The leading-candidate callout additionally requires a score above Current Defaults and at least as many improved recordings as regressions. It is not an automatic production recommendation. Inspect category results and the largest regressions before deciding. Per-recording rows include audio playback, absolute versus normalized pitch, detected global shift, detected notes, segmentation diagnostics, and octave diagnostics to help distinguish cleaner behavior from likely human-performance differences.

Batch experiments never add or replace single-run evaluations. They are stored append-only at:

```text
data/evaluation-runs/batch-experiments/<experiment-id>.json
```

Each artifact stores the experiment timestamp, recording/reference/analysis snapshot, baseline and candidate settings, evaluator weights, cleaner version, optional `GIT_COMMIT`, aggregate and category metrics, per-recording results, and regression comparisons. Previous experiments can be reopened from the Batch Evaluation history.

To manually promote a candidate later, copy its displayed values into the matching `PYIN_*` entries in a local `.env`, rebuild/restart the backend, and run another batch with the new Current Defaults baseline. Batch Evaluation itself never changes `.env`, `compose.yaml`, `MelodyConfig`, or Normal Mode defaults.

## Guided validation

Open [http://localhost:3000/evaluation/validation](http://localhost:3000/evaluation/validation) for the final POC #1 microphone run. The backend inspects the existing dataset and creates only the takes needed to reach three recordings in each important category: stepwise, repeated, jumps, sustained, fast, duration, direction, and returning. The current 17-recording dataset produces a 15-take plan for the five missing categories.

For each take, play the fixed reference, record the hum, and stop after the final note. A deliberately conservative quality guard rejects only clearly unusable input, such as a very short recording, almost no voiced signal, excessive silence, or a very weak microphone level. Rejected attempts are deleted and the same task remains active. Accepted attempts use the normal immutable recording, analysis, and evaluation pipeline, and the next task loads automatically. The session is stored under `data/evaluation-runs/validation-sessions` and resumes after a reload.

After the final accepted take, the backend persists a Current Defaults batch experiment and produces both full-dataset and conservative reports. Low scores are labeled as clean, likely human-performance mismatch, likely transcription/cleaner failure, or ambiguous. A recording is excluded from the conservative report only when input-quality evidence or a substantial but clearly different sung contour supports the human-performance label; ambiguous cases remain included.

The final result passes only when all eight categories have at least three recordings, the conservative average is at least 75%, the conservative median is at least 80%, every represented category averages at least 70%, at least 75% of conservative recordings score 70% or better, and likely cleaner failures do not exceed 20%. A failure report preserves the evidence needed for a focused follow-up batch experiment; it never changes cleaner defaults automatically.

Cleaner version 2 keeps the global `0.165`-second minimum note duration but applies a lower, stability-derived minimum when a short note has support at both musical boundaries: onset-to-onset, onset-to-voicing-gap, or high-confidence voicing-gap-to-voicing-gap. Supported short notes must also participate in a temporally coherent short-note phrase, which prevents isolated onset or pitch spikes from becoming notes. Continuous no-onset semitone excursions that return to the original pitch, plus short semitone drift tails after a long note, are consolidated as sustained intonation drift. Global pitch tolerance and all Normal Mode environment defaults remain unchanged.

## Evaluation limitations

- Reference timing is represented as relative beat durations; there is no beat or expressive timing model yet.
- Repeated-note boundaries use normalized spectral onset strength plus an RMS dip. Soft re-articulations without an energy dip may still merge.
- Octave errors are flagged after global transposition normalization but are not silently corrected.
- The global transposition search can make very short or highly ambiguous sequences appear more similar than human judgment would.
- Browser playback is a simple sine synthesizer and ignores pitch bends.
- `mir_eval` timing is tempo-normalized and explicitly diagnostic; it is not the product score.

The API is available at [http://localhost:8000](http://localhost:8000), with interactive docs at [http://localhost:8000/docs](http://localhost:8000/docs).

## Development

Run the frontend outside Docker:

```bash
cd frontend
npm install
npm run dev
```

The backend is best run in Docker on Apple Silicon because Basic Pitch's native macOS runtimes have narrower Python compatibility.

Run backend tests in the container:

```bash
docker compose run --rm backend python -m pytest
```

Run frontend checks:

```bash
cd frontend
npm run lint
npm run build
```

## API

`POST /transcribe` accepts one multipart field named `audio`, up to 20 MB. It remains non-persistent for Normal Mode and returns the Basic Pitch MIDI and notes, raw pYIN frames, cleaned monophonic MIDI and notes, and effective settings.

`POST /harmonize` accepts the locked Clean Melody note list as JSON and returns the unchanged source notes, inferred key evidence, and three deterministic harmony sidecars with chord events, fit metrics, explanations, and MIDI.

Evaluation persistence APIs:

| Endpoint | Purpose |
| --- | --- |
| `POST /evaluation/recordings` | Persist an uploaded recording, analysis, and initial evaluation |
| `GET /evaluation/runs` | List all local evaluation versions, newest first |
| `GET /evaluation/runs/{id}` | Load one evaluation with its linked analysis and recording |
| `GET /evaluation/recordings/{id}/audio` | Stream persisted original audio |
| `POST /evaluation/runs/{id}/reclean` | Append an evaluation using that run's persisted raw frames |
| `POST /evaluation/recordings/{id}/retranscribe` | Append a fresh analysis and evaluation from original audio |
| `GET /evaluation/batch/dataset` | List valid persisted recordings and active Normal Mode defaults |
| `POST /evaluation/batch/experiments` | Run and persist a manual comparison or parameter sweep |
| `GET /evaluation/batch/experiments` | List saved batch experiments |
| `GET /evaluation/batch/experiments/{id}` | Reopen a complete batch experiment |
| `POST /evaluation/validation/sessions` | Start or resume the durable guided validation session |
| `GET /evaluation/validation/sessions/{id}` | Reopen a specific guided validation session and final report |
| `POST /evaluation/validation/sessions/{id}/recordings` | Quality-check and, when usable, persist the current guided take |
| `POST /evaluation/validation/sessions/{id}/rerun` | Persist a new final report over the same recordings with current cleaner logic |

Browser audio is converted to mono WAV with FFmpeg and peak-normalized before both extraction pipelines. Persistent Evaluation Mode artifacts use the bind mount; temporary conversion and MIDI files are deleted after each request.
