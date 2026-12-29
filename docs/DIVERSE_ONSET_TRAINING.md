# Expanded training-recording experiment

2026-12-01: increasing the training set from 16 to 64 recordings did not improve precise repeated-attack detection at a matched number of optimizer updates. The final candidate failed the quality requirements against both the equal-update baseline and the original short-run baseline. No production weights or application code were changed.

## Design

Used the first 64 TRAIN-fit recordings from the persisted checkpoint manifest, including the original 16. This expands recording variety without performance-based selection. Speaker-key prefixes increased from nine to ten; the main increase is recording variety, not a substantially broader speaker population. Repeated reference boundaries increased from 46 to 215.

The eight development recordings, their frozen representations and pitch outputs, and initial onset-head weights were checked against the prior cache. Fit/development recording keys were disjoint. No official VALID or TEST recordings were used. These development recordings have been inspected repeatedly, so this is exploratory development evidence, not an untouched test result or speaker-disjoint evaluation.

Trained the original temporal onset head for 50 epochs on 64 recordings, versus 200 epochs on 16 recordings: 3,200 recording updates in each case. Total frame presentations were 4,738,300 versus 4,909,800 (about 3.5% fewer for the expanded set), so compute exposure is approximate rather than exactly matched. Frozen encoder/GRU/pitch, corrected single-frame targets, ordinary weighted BCE with positive weight 10, Adam learning rate 0.001, loss multiplier 0.5, clipping 1, seed 1701, and decoder settings were unchanged.

Final epoch 50 was selected in advance. Intermediate epochs 0, 5, 10, and 25 were diagnostic only. No threshold tuning or best-development checkpoint selection occurred.

## Development results

| Metric | 16 recordings, 5 epochs | 16 recordings, 200 epochs | 64 recordings, 50 epochs |
| --- | ---: | ---: | ---: |
| Exact-pitch repeated boundaries within 30 ms | 3/24 | 3/24 | 2/24 |
| Exact-pitch repeated boundaries within 100 ms | 5/24 | 5/24 | 13/24 |
| Unmatched estimated note boundaries | 269 | 272 | 317 |
| Ordered-pitch F1 | 69.02% | 67.82% | 64.38% |
| Mean weighted onset BCE | 0.4631 | 2.0981 | 0.6463 |

Onset-only repeated matches also fell to 2/24, so the strict repeated-attack failure is not explained solely by pitch errors. The expanded set improves relaxed timing recall and development loss relative to the long small-set run, but worsens precise matches, unmatched boundaries, and melody F1. Unmatched note boundaries include pitch/timing errors as well as extra splits.

At the final checkpoint, 11 repeated boundaries were classified as matched only at the wider tolerance, seven had weak nearby onset probability, four remained limited with oracle onset inputs, and two matched precisely. These are diagnostic categories, not proof that labels are wrong. The 100 ms gain suggests investigating signed onset timing offsets and annotation alignment before another training-scale change. No automatic relabeling is justified by this result alone.

This experiment tests one larger persisted subset under fixed optimizer settings and a fixed update count. It does not establish that all forms of increased data diversity would fail. Earlier checkpoints did not improve strict repeated matches either (2/24 at each measured intermediate epoch).

## Evidence and reproduction

`data/local-tests/diverse-onset-v1/` contains extraction and training scripts, cached features, selected keys, per-event results, five diagnostic checkpoints, and SHA-256 provenance. Validation checked successful completion, finite training losses, identical initialization, unchanged development tensors, disjoint split keys, and Python syntax.

Use Docker image `myproducer-poc:hum-song-pyin` with networking disabled, `PYTHONPATH=/app`, `backend` read-only at `/app`, the previous `repeated-onsets-v1` directory read-only at `/previous`, `longer-onset-v1` read-only at `/baseline`, and a copy of this experiment directory writable at `/audit`. Run `python /audit/run.py` using the saved cache. To regenerate the cache first, additionally mount project `data` read-only at `/app/data` and run `python /audit/cache.py`. Use a copy to preserve original outputs. No manual recordings or ratings are needed.
