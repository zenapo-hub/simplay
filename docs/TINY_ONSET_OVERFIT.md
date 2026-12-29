# Tiny training-subset overfitting diagnostic

2026-12-01: the existing onset head can learn repeated attacks on a tiny training subset. This is evidence of training capacity, not generalization or production readiness.

Selected the first three recordings in the cached TRAIN-fit order that each contain at least two in-range repeated attacks: nine repeated attacks total. Selection used annotation counts, not model performance. No development, official validation, or test recordings were evaluated.

Trained the original temporal-convolution onset head from the same checkpoint initialization, with frozen encoder/GRU representations and frozen pitch outputs. Used corrected single-frame targets, ordinary weighted BCE (positive weight 10), seed 1701, Adam learning rate 0.001, loss multiplier 0.5, gradient clipping 1, and a fixed 200 epochs (600 recording updates). No new acoustic channels, loss balancing, decoder changes, or threshold tuning. The predefined capacity criterion was at least 90% repeated-onset recall within 30 ms at epoch 200.

| Training-subset metric | Initial | Epoch 100 | Epoch 200 |
| --- | ---: | ---: | ---: |
| Repeated attacks matched by onset peaks, 30 ms | 4/9 | 8/9 | 9/9 |
| Repeated notes matched with exact pitch, 30 ms | 3/9 | 5/9 | 5/9 |
| Matched onset peaks / 72 noninitial reference attacks | 19/72 | 62/72 | 72/72 |
| Unmatched onset peaks | 42 | 0 | 0 |
| Mean weighted BCE | 0.6840 | 0.1590 | 0.0924 |

Onset-only evaluation uses constant pitch through the existing decoder to isolate attack selection. It excludes the synthetic initial note. Full decoding retains the real frozen pitch logits. Even oracle onset inputs produce only 5/9 exact-pitch repeated-note matches on this subset, matching the trained head's final full-decoder result. Thus four remaining repeated-note failures involve pitch/decoding, despite successful onset learning.

The result rules out an inability of this head and frozen representation to memorize these nine attacks under this training budget. It does not establish acoustic label accuracy, sufficient model capacity for all recordings, or generalization. The earlier five-epoch experiments cannot alone establish that the representation is inadequate; a longer controlled training run with development evaluation is now justified. That follow-up should track onset-only and exact-pitch metrics separately while retaining the protections against extra boundaries and reduced melody F1.

Artifacts: `data/local-tests/tiny-overfit-v1/` contains the runnable script, metric implementation, selected recording keys, per-event results at epochs 0/5/25/50/100/200, experimental weights, and SHA-256 provenance. Verification checked finite losses throughout, successful execution, source syntax, and consistency of the final counts. Application code and production weights were unchanged.

Reproduce with the existing `myproducer-poc:hum-song-pyin` Docker image: mount `backend` read-only at `/app`, `data/local-tests/repeated-onsets-v1` read-only at `/previous`, and a copy of the new artifact directory writable at `/audit`; set `PYTHONPATH=/app`, disable networking, and run `python /audit/run.py`. Use a copy to preserve the recorded outputs. No manual recordings or ratings are required.
