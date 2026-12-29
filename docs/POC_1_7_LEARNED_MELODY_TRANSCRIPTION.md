# POC #1.7: Learned Hum-to-Melody Transcription

## Status

**LEARNED TRANSCRIBER: PROMISING — CONTINUE TRAINING**

`melody-transcriber/1` is an isolated benchmark candidate. Its end-to-end TRAIN label preparation, deterministic checkpointing, reference-independent inference, and VALID artifact evaluation are working. This is not a promotion decision: the completed run is a 32-TRAIN / 8-VALID smoke experiment, not the required full TRAIN training and frozen VALID comparison.

Production remains `pYIN + Cleaner v2`. CREPE and Basic Pitch remain frozen baselines. No production path, Cleaner setting, extractor, TEST access, or POC #3 scope changed.

## Architecture

The candidate is a compact log-mel frame model implemented only with pinned PyTorch `2.9.1`:

1. 16 kHz mono audio becomes 80-bin log-mel frames at 10 ms hops.
2. Two temporal `Conv1d` layers learn local vocal spectral patterns.
3. A single bidirectional `GRU` models phrase context.
4. One frame head predicts silence or MIDI 36-96; a second head predicts attacks.
5. A fixed deterministic decoder emits sorted, non-overlapping notes and splits repeated pitches only at predicted attacks.

This is the smallest maintained architecture that directly produces pitch, onset, and duration while retaining local spectral and phrase context. PyTorch’s documented `nn.GRU`, `torch.use_deterministic_algorithms`, `torch.inference_mode`, and `state_dict` checkpoint pattern are used. Alternatives considered were a pYIN/CREPE threshold variant, Basic Pitch output cleaning, and a larger transformer/conformer. The first two are frozen baseline approaches that the audit rejected as perceptually inadequate; the latter adds capacity and training cost before proving that a small supervised model can learn the mapping.

## Dataset And Label Preparation

- Dataset revision: `c3c8504280cbdef0f00bb8119f16f034bea2bd9f`
- TRAIN: 13,080 recordings, permitted only for target alignment, weights, augmentation, and hyperparameters.
- VALID: 765 recordings, permitted only for checkpoint selection and evaluation.
- TEST: 769 recordings, rejected by every learned-transcriber split entry point and by the existing benchmark guard.

`prepare-train-alignment` writes `humtrans-train-alignment/1` metadata under `data/benchmarks/humtrans/learned/train_alignment/`. It derives one bounded global reference shift from waveform RMS activity and copies the full MIDI timeline with that shift. It never moves individual notes, changes identity, corrects pitches from audio, stretches time, or consults pYIN/CREPE output. VALID targets are never pre-aligned for training.

Training uses safe waveform-only augmentation: gain within +/-3 dB and low-amplitude additive noise. No pitch or time transform is currently used because their target transformations have not yet been independently validated.

## Reproducibility

- Model version: `melody-transcriber/1`
- Seed: 1701
- Checkpoint: `data/benchmarks/humtrans/learned/checkpoints/melody-transcriber-1.pt`
- Checkpoint metadata: model version, dataset revision, code revision environment value, project state, training configuration, validation ordered-pitch F1, and `state_dict`
- VALID artifacts: `data/benchmarks/humtrans/results/VALID/learned/*.json.gz`
- Checkpoint and alignment files are intentionally ignored because they are derived from CC BY-NC HumTrans assets.

## First Execution

The smoke run completed:

```text
TRAIN alignment: 32 attempted, 32 written
Training: 32 TRAIN items, 8 VALID items, 1 epoch
VALID benchmark inference: 8 attempted, 8 written
```

The checkpoint selection score is VALID ordered-pitch F1, computed only after reference-independent inference. Per-item VALID artifacts retain the existing raw and evaluation-aligned note metrics, timing-tolerant identity metrics, failure buckets, and fast/repeated/jump slices.

No aggregate quality, baseline comparison, dense/sparse/short/long slice result, runtime conclusion, or human listening result is claimed from this smoke run. Those require a frozen full-TRAIN candidate and a predeclared VALID evaluation before the learned model is eligible for the requested `Original / Reference / A / L` review.

## Full TRAIN Alignment Review

The complete TRAIN-only alignment preprocessing completed without access to VALID labels or TEST assets. A deterministic rerun attempted all 13,080 items, wrote zero files, and skipped all 13,080 existing complete artifacts.

| Status | Recordings | Rate |
| --- | ---: | ---: |
| Usable | 13,080 | 100.0% |
| Ambiguous | 0 | 0.0% |
| Failed | 0 | 0.0% |

| Offset statistic | Value |
| --- | ---: |
| P10 | -310 ms |
| P50 | +170 ms |
| P90 | +750 ms |
| Absolute offset >500 ms | 3,913 (29.9%) |
| At +/-750 ms search boundary | 2,278 (17.4%) |

There are 1,867 positive and 411 negative boundary hits. The full-TRAIN P50 and P90 are consistent with the previously audited VALID distribution (+190 ms median and +750 ms P90); the >500 ms rate is also comparable (29.9% TRAIN versus 27.3% VALID). This is expected HumTrans score-to-audio timing behavior, not a failed preprocessing pass.

Boundary shifts are not uniformly distributed by speaker. F02 contributes 674/1,464 boundary cases (46.0%; median +720 ms), and M02 contributes 1,165/1,737 (67.1%; median +750 ms). Together they account for 80.7% of all boundary cases. The distribution does not otherwise indicate a sex-only, duration, fast-note, slow-note, or density failure cluster: fast phrases have 1,191/6,986 boundary cases (17.1%) versus 1,087/6,094 (17.8%) without fast notes, and median reference duration is similar for boundary and non-boundary items (12.955 s versus 12.770 s). The all-slow group is only 91 items and is too small for a separate conclusion.

No recording is excluded from training. Boundary metadata remains persisted and must remain represented in training-data and future evaluation reports. It is not a quality label and must not be used at inference. The human audit found the sampled +700/+750 ms references perceptually aligned, including F02 and M02 examples; nevertheless, the saturation cluster remains a mandatory slice for later learned-model validation.

## Required Next Run

1. Prepare alignment for all TRAIN recordings.
2. Train a fixed-seed candidate on all TRAIN recordings with VALID-only checkpoint selection.
3. Evaluate that frozen checkpoint across VALID beside the unchanged pYIN, CREPE, and Basic Pitch artifacts.
4. Report ordered pitch F1, interval similarity, sequence similarity, aligned onset-plus-pitch, structural errors, requested behavior/sparsity/duration slices, and runtime.
5. Create the deterministic human comparison only if the frozen candidate materially exceeds the baselines without sustained/repeated regressions.

Do not use TEST or modify production during these steps.
