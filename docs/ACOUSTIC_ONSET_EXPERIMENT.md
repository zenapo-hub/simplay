# Direct acoustic onset features

2026-12-01: completed the next controlled experiment. The candidate failed the repeated-onset improvement requirement and was not promoted or scaled.

The onset head received three additional audio-derived channels: mean positive log-mel change, mean negative log-mel change, and mean log-mel level. Normalization statistics came only from TRAIN-fit recordings. Additional convolution weights started at zero, preserving the initial baseline predictions. These channels use the existing encoder frame grid; there is no annotation-derived input, acoustic relabeling, or timestamp shift.

The experiment reused the previous cached 16 TRAIN-fit and 8 TRAIN-dev recordings, frozen encoder/GRU/pitch outputs, corrected single-frame targets, seed 1701, five fixed epochs, Adam learning rate 0.001, positive weight 10, onset loss multiplier 0.5, and gradient clipping 1. Decoder settings and the acceptance criteria were unchanged. Unlike the rejected loss-balancing candidate, this candidate uses ordinary weighted BCE. No official VALID/TEST data, user recordings, or ratings were used.

| TRAIN-dev metric | Baseline | Acoustic candidate |
| --- | ---: | ---: |
| Accurate repeated boundaries, 30 ms | 3/24 | 3/24 |
| Repeated boundaries, 100 ms | 5/24 | 4/24 |
| Decoded notes (246 reference notes) | 322 | 316 |
| Unmatched estimated boundaries, 30 ms and exact pitch | 269 | 264 |
| Mean ordered-pitch F1 | 69.02% | 69.47% |

The candidate met the requirements for protecting unmatched-boundary count and ordered-pitch F1, but failed to improve repeated-onset detection. Unmatched estimated boundaries include timing and pitch errors, so the reduction is not proof of fewer splits alone. This small, previously inspected development sample cannot establish generalization. The result only evaluates this three-channel design and fixed training budget; it does not rule out richer acoustic features.

Verification: the experiment completed successfully, initial candidate outputs matched the baseline within numerical tolerance, frozen pitch logits were identical, and the baseline final weights exactly reproduced the previous experiment. Both scripts passed Python syntax parsing. No application code or production model was changed.

Artifacts: `data/local-tests/acoustic-onsets-v1/` contains the runnable comparison, metric implementation, per-event results, both experimental heads with normalization statistics, and SHA-256 provenance. To reproduce in the existing `myproducer-poc:hum-song-pyin` Docker image, mount `backend` read-only at `/app`, `data/local-tests/repeated-onsets-v1` read-only at `/previous`, and a copy of the new artifact directory writable at `/audit`; set `PYTHONPATH=/app`, disable networking, and run `python /audit/compare.py`. Using a copy preserves the original results.

Before another model change, the next useful diagnostic is to measure whether the onset head can overfit a small TRAIN-fit subset containing repeated attacks. That would help distinguish a learning/representation limitation from development-set generalization or annotation timing problems. This diagnostic has not yet been run.
