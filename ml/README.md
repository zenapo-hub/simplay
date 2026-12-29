# Standalone audio machine learning

This package trains its own acoustic model and transcribes audio into note JSON and MIDI. Inference uses only the recording and a self-contained checkpoint. It does not import the web app, CREPE, pYIN, a song lookup, or a reference melody. The existing piano renderer can consume the resulting MIDI after a model qualifies for app integration.

The network uses log-mel audio features, two convolution layers, a bidirectional GRU, and separate frame-pitch and attack heads. It is an offline, monophonic model, limited to 60-second clips and MIDI 36–84. It cannot infer an intended note that was not sung reliably, and does not transcribe polyphonic chords.

## Run

From the repository root, with Docker Desktop running:

```sh
docker build -t simplay-standalone-ml:local ml
sh scripts/standalone_ml.sh cycle --config /ml/configs/bootstrap.json --work /work --project-data /project-data
```

This automatically generates 256 exactly timed hum-like examples, audits the data, trains, selects the checkpoint and onset threshold on development data, evaluates on a separate test split, and writes an acceptance report. The existing six paired user recordings and the 52-note recording are imported as **diagnostics only**. Their labels are assisted or untimed, so they cannot establish independent real-singer performance. No new user recording or manual labeling is needed to run this bootstrap.

Generated data has 192 training, 32 development and 32 test clips, with disjoint generated voices and melodies. Two takes share a melody within one split. Voices vary in formants, harmonic strength, vibrato, detuning, noise and reflections. These are signal models, **not additional human singers**.

## Unattended worker

```sh
docker compose -f ml/compose.yaml up -d trainer
docker compose -f ml/compose.yaml logs --tail 20 trainer
# Pause automation:
docker compose -f ml/compose.yaml stop trainer
```

The worker checks every 60 seconds. It trains only when the manifest, training settings or source fingerprint changes. Completed rejected experiments are also remembered. It rechecks actual file hashes before skipping. Interrupted runs resume from an atomic epoch checkpoint, including optimizer and random-generator states. One registry lock prevents overlapping workers. A checkpoint is saved every epoch, so at most the interrupted epoch must run again. Restart with a new work directory for generation-setting changes to preserve frozen evaluation. The running worker reloads training settings; changes start a new experiment.

`data/standalone-ml/worker-status.json` contains current/completed status. `registry/runs/<fingerprint>/` contains the audit, configuration, source snapshot, learning history, candidate model, latest resume state and full report. Reports use container paths under `/work`, corresponding to local `data/standalone-ml`.

## Acceptance and real data

A synthetic-only model cannot become the accepted model, even if it scores perfectly. Gates include absolute MIDI-note accuracy (including octaves), pitch-class sequence accuracy, voiced-frame accuracy, attack F1, repeated attacks, sustained-note and chromatic controls, and regressions against the current app on personal diagnostics. Promotion also requires independently verified **test** recordings from at least two real singers and four melodies. Neither assisted labels nor intended-note lists satisfy that requirement. Accepted replacements must also avoid regression against the previous standalone model on the same frozen tests.

The defaults require 85% sequence/frame/attack scores and 90% repeated-attack recall. These are minimum experiment gates, not a claim of production readiness. Passing the standalone registry never changes the live web app or deploys to Cloud Run. That integration is a separate release step after real-hum validation.

For a licensed paired corpus, supply `--manifest /work/real-dataset/manifest.json` to `cycle` or `watch`. The manifest is reread each cycle. Each row must have `id`, `split` (`train`, `dev`, `test`, `diagnostic`), `singer`, `melody`, `audio`, `labels`, `audio_sha256`, `labels_sha256`, `rights`, `source`, and `reference_quality`. File paths are relative to the manifest. Labels are JSON `[{"pitch":60,"start":0.15,"end":0.5}]` with nonoverlapping times in seconds; audio is mono 16 kHz WAV. `ignored_regions` masks uncertain time ranges instead of teaching silence there. Example schema: the generated `dataset/manifest.json`.

Singer identity, melody family, audio hash and transposition-normalized note/timing signatures cannot cross training/development/test splits. Rights allowed for those splits are `generated`, `user-authorized`, `CC0`, `CC-BY-4.0` and `public-domain`; references must be `verified` or `known-generation`. Existing HumTrans data is not used for deployable training. Unlabeled uploaded hums do not automatically become verified training examples. The remaining data task is sourcing suitable real paired data; this bootstrap does not solve the synthetic-to-human domain gap.

## Inference and service

Use the accepted registry in normal operation:

```sh
sh scripts/standalone_ml.sh infer --registry /work/registry --audio /work/example.wav --output /work/prediction
```

Until a model passes all gates, use the exact candidate path printed by the cycle **for research only**:

```sh
sh scripts/standalone_ml.sh infer --checkpoint /work/registry/runs/FINGERPRINT/candidate.pt --audio /work/example.wav --output /work/candidate-prediction
```

Output contains `result.json` and `melody.mid`, with checkpoint SHA-256 provenance. No intended melody is an inference input.

The independent HTTP service is available with `python -m simplay_ml serve`. `GET /health` and `POST /transcribe` use `SIMPLAY_ML_REGISTRY` (default `/work/registry`); both return 503 when no model has qualified. `SIMPLAY_ML_CANDIDATE` explicitly enables offline candidate testing. The service binds to localhost by default. App authentication and piano rendering remain app responsibilities.

Tests run in the existing development image, which supplies pytest:

```sh
docker run --rm --network none -e PYTHONPATH=/ml -e OMP_NUM_THREADS=2 -v "$PWD/ml:/ml:ro" myproducer-poc-backend pytest -q -p no:cacheprovider /ml/tests
```

## Real-humming research experiment

`simplay_ml.real_data` imports the pinned HumTrans release already downloaded under `data/benchmarks/humtrans/source`. It samples only official TRAIN: six singers for learning, two different singers for development, two further singers for testing. Whole-song hash partitions prevent melody leakage, including segments and repeated takes. The initial experiment selects 96/16/16 recordings, capped at six seconds, resampled to 16 kHz. It retains at least three nonoverlapping notes per clip, checks the model pitch range and coarse annotated-activity support, and preserves the supplied note timing/pitch. This screen is not proof of annotation alignment. Original source hashes, rejected pairs and the frozen manifest are saved.

HumTrans is CC-BY-NC-4.0 and its labels originate from a guide score. Its importer explicitly marks the manifest `research_only` and annotations `dataset-annotated`. Default deployable audits still reject that license and annotation quality. Research candidates are blocked from champion promotion, and a deployable run cannot initialize from a research checkpoint. No corrected recording or app deployment is part of this experiment.

```sh
# Import (independent image, with mounted package/data as in standalone_ml.sh):
# python -m simplay_ml.real_data --source /project-data/benchmarks/humtrans/source --output /work/real-hum/dataset --project-data /project-data
sh scripts/standalone_ml.sh cycle --config /ml/configs/real-hum.json --work /work/real-hum --manifest /work/real-hum/dataset/manifest.json
# Keep the real-data research cycle monitored/resumable:
docker compose -f ml/compose.yaml -f ml/compose.real.yaml up -d trainer
```

The research configuration fine-tunes the first synthetic checkpoint with its exact SHA-256 recorded. This checkpoint must exist at the configured path; a changed or missing parent fails rather than silently training a different experiment. Development alone selects the candidate checkpoint/attack threshold. Internal held-out recordings and personal diagnostic hums are evaluated after selection. Guide-score metrics must not be presented as independently verified acoustic accuracy. HumTrans source/attribution: https://huggingface.co/datasets/dadinghh2/HumTrans ; paper: https://arxiv.org/abs/2309.09623 . The data is resampled/cropped; annotations are clipped at the crop end, with no timing-shift correction. Weights remain for non-commercial research evaluation and require separate rights review before any production use.

The `compose.real.yaml` overlay also starts a one-shot comparison service. It waits for the candidate report, evaluates the frozen synthetic parent on the same held-out recordings and personal hums, and writes `data/standalone-ml/real-hum/comparison.json` and `RESULTS.md`. It does not tune the model or deploy anything. Recreate the comparison service for a later experiment. Progress: `docker compose -f ml/compose.yaml -f ml/compose.real.yaml logs --tail 10 trainer`; pause both services with the same command prefix followed by `stop`.
