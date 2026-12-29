# Repeated-onset diagnosis and controlled experiment

Date: 2026-12-01. Result: reject the loss-balancing candidate; do not scale it or promote its weights. Public transcription behavior is unchanged.

## Scope and controls

Used the same first 16 TRAIN-fit and 8 TRAIN-dev recordings from the persisted checkpoint manifest as the target-fix smoke experiment. No official VALID or TEST data was used. This small, previously inspected development sample is not an independent final quality estimate. No user recordings or ratings were required.

Both runs used corrected `single_frame` targets (`onset-targets/2`), the same frozen encoder, GRU and pitch logits, identical initial temporal-convolution onset heads, seed 1701, Adam learning rate 0.001, positive weight 10, outer onset-loss weight 0.5, gradient clipping 1, and five fixed epochs. Decoder `onset-regions/2` remained at threshold 0.5 with three-frame local-peak radius and refractory period. No epoch or threshold tuning was performed. The baseline head reproduced the diagnostic head exactly.

## Why repeated boundaries were missed

Of 24 same-pitch repeated boundaries in TRAIN-dev:

| Diagnostic category | Boundaries |
| --- | ---: |
| Matched within 30 ms at the correct pitch | 3 |
| Weak onset probability near the annotation | 15 |
| Matched only with the wider 100 ms tolerance | 2 |
| Still missed with oracle onset attacks and frozen pitch/decoder | 4 |

The categories use a defined precedence: exact match, oracle limitation, wider-tolerance match, weak probability, then peak-selection/segmentation. They locate failures; they are not definitive causal labels. Oracle attacks recovered 20/24 boundaries, indicating room to improve the onset head while also exposing pitch/decoder limitations. Oracle reference attacks are diagnostic only and never supplied to deployed inference.

Pitch-changing boundaries were scored separately: 48/214 matched within 30 ms and 108/214 within 100 ms. These results show that timing and pitch errors extend beyond repeated notes.

A positive log-mel-change peak was within 30 ms of 14/24 repeated annotations and within 100 ms of 20/24. This acoustic proxy uses the analysis-window center offset and is not verified ground truth. It neither establishes annotation correctness nor justifies automatically relabeling the other cases. Existing alignment uncertainty remains.

## One focused change: balance attack types

The experimental loss gives repeated attacks and other attacks equal total positive weight within each training recording, while preserving total positive weight and background penalties. If either group is absent, it reduces to ordinary weighted binary cross-entropy. The repeated mask comes only from training annotations. The helper is isolated in `backend/app/repeated_onset_training.py`; it is not wired into production or the main trainer.

The acceptance gate required more repeated matches within 30 ms, no increase in unmatched estimated boundaries, and no reduction in ordered-pitch F1, with identical pitch logits.

| TRAIN-dev metric | Baseline | Balanced candidate |
| --- | ---: | ---: |
| Reference notes | 246 | 246 |
| Decoded notes | 322 | 335 |
| Same-pitch repeated matches, 30 ms | 3/24 | 3/24 |
| Same-pitch repeated matches, 100 ms | 5/24 | 10/24 |
| Unmatched estimated boundaries, 30 ms and exact pitch | 269 | 279 |
| Mean ordered-pitch F1 | 69.02% | 68.45% |

Unmatched boundaries include timing and pitch errors as well as excess splits; they are not a pure splitting count. The candidate improves only the relaxed repeated-onset metric and fails all three quality requirements. Pitch logits are identical by construction, but the changed segmentation still reduces ordered-pitch F1. No larger training run was launched.

## Evidence and reproduction

Artifacts are in `data/local-tests/repeated-onsets-v1/`: per-event baseline diagnostics, full comparison, cached frozen features, both experimental heads, source scripts, and SHA-256 provenance. Checkpoint SHA-256: `8570a4e2c76bd8329a7ff4e64930fa54e9e7988c1ea4df3aa21bca397c8e8c54`.

To reproduce from the saved cache, run `diagnose.py` followed by `compare.py` inside the existing `myproducer-poc:hum-song-pyin` Docker image. Mount `backend` read-only at `/app`, the artifact directory writable at `/audit`, set `PYTHONPATH=/app`, and use `--network none`. Scripts use absolute `/audit` paths. `cache.py` regenerates the cache when the local dataset is additionally mounted read-only at `/app/data`. Reproduction overwrites experimental outputs in `/audit`; use a copy to preserve the original evidence.

Validation: 77 tests passed across `test_repeated_onset_training.py`, `test_learned_transcriber.py`, and `test_humtrans_metrics.py`. New loss checks cover positive-mass redistribution, unchanged negative gradients, ordinary-BCE fallback, and invalid annotation masks/targets.

The next experiment should test whether direct acoustic articulation features help the onset head locate repeated attacks, using the same fixed comparison gate. This remains a proposed experiment; the current evidence does not establish that it will work.
