# Screened versus unfiltered onset training

2026-12-01: screening improved repeated-note recall slightly, but increased unmatched boundaries and reduced melody quality. The candidate failed the predefined acceptance criteria and was not promoted. No labels or production model weights were changed.

## Controlled design

Compared all 171 TRAIN-fit recordings that passed alignment screening with the first 171 recordings from the persisted unfiltered TRAIN-fit order. The arms share 61 recordings. No selection used model performance. Both used the same initial temporal-convolution onset head, frozen encoder/GRU/pitch outputs, corrected single-frame targets, seed 1701, Adam learning rate 0.001, positive weight 10, loss multiplier 0.5, gradient clipping 1, fixed decoder, and 20 fixed epochs (3,420 recording updates each). Epoch-five results were diagnostic; the final checkpoint was selected in advance.

All 128 TRAIN-dev recordings were retained with unchanged annotations: 37 passed screening and 91 were flagged. These are development results, not an untouched final test or a speaker-disjoint evaluation. No official VALID/TEST data was accessed.

The acceptance gate required more accurate repeated matches overall without increasing unmatched boundaries or reducing ordered-pitch F1. The screen-passed development group also had to avoid regressions in those three metrics.

## Final development results

| Group and metric | Unfiltered training | Screened training |
| --- | ---: | ---: |
| All 128: exact-pitch repeated matches within 30 ms | 57/454 | 66/454 |
| All 128: onset-only repeated matches within 30 ms | 52/454 | 62/454 |
| All 128: exact-pitch repeated matches within 100 ms | 115/454 | 145/454 |
| All 128: unmatched estimated boundaries | 3,377 | 3,548 |
| All 128: mean ordered-pitch F1 | 67.32% | 66.51% |
| Screen-passed 37: exact-pitch repeated matches within 30 ms | 29/93 | 30/93 |
| Screen-passed 37: unmatched estimated boundaries | 949 | 980 |
| Screen-passed 37: mean ordered-pitch F1 | 75.37% | 74.30% |
| Flagged 91: exact-pitch repeated matches within 30 ms | 28/361 | 36/361 |
| Flagged 91: unmatched estimated boundaries | 2,428 | 2,568 |
| Flagged 91: mean ordered-pitch F1 | 64.04% | 63.34% |

There are 457 raw repeated boundaries in development, of which 454 fall inside the evaluated frame ranges. The denominator was identical for both arms. Unmatched boundaries include timing and pitch errors as well as excess splits; they are not a pure split count. The screened model emitted 4,241 notes versus 4,023 for the control, against 3,342 references.

The strict repeated-match gain is nine boundaries overall and only one on the screen-passed development group. Both groups violate the protections for unmatched boundaries and melody F1. The experiment therefore does not justify deploying or scaling this screened-training candidate.

## Limits of the comparison

Equal recording counts and updates do not equal identical audio exposure: screened training processed 232,361 frames per epoch versus 248,408 for the control (about 6.5% fewer), with 601 versus 633 raw repeated training boundaries. Screening changes speaker composition substantially; for example M02 contributes three screened recordings versus 26 control recordings. This tests the screening policy as a whole, not the isolated causal effect of annotation quality. A single seed and repeatedly inspected development data do not establish statistical significance or generalization.

The result shows a precision/recall tradeoff rather than a successful repair. It does not establish that the screening flags are incorrect or that all approaches to training-data cleaning fail. No additional threshold tuning or automatic relabeling was performed.

## Training gate adjustment

`require_alignment_confidence` now distinguishes fit items from `evaluation_items`. Fit items must pass screening; evaluation items may retain flags but still require a current report and matching audio/MIDI/alignment fingerprints. Fit/evaluation overlap is rejected. The main trainer passes these groups separately.

The unfiltered arm is an explicitly requested diagnostic control implemented in the isolated experiment runner. Its input evidence was verified for freshness, but flagged control recordings were deliberately allowed for this comparison. The main trainer's strict fit gate was not disabled. Development recordings were not removed or relabeled.

## Evidence and reproduction

Artifacts are in `data/local-tests/cleaner-onsets-v1/`: predeclared plan, exact selections and confidence groups, frozen feature cache for 409 distinct recordings, runnable scripts, per-event fit/development results, checkpoints for epochs 5 and 20 of both arms, and provenance hashes.

For cached reproduction, mount `backend` read-only at `/app` and a copy of this artifact directory writable at `/audit` in `myproducer-poc:hum-song-pyin`, set `PYTHONPATH=/app`, disable networking, and run `python /audit/run.py`. Cache regeneration additionally needs project data read-only at `/app/data` and the previous `diverse-onset-v1` directory read-only at `/previous`; run `python /audit/cache.py` first. Use copies to preserve recorded results.

Validation: 77 focused tests passed, including admission of flagged evaluation evidence with continued rejection of stale evaluation inputs and flagged training inputs. Both experiment arms completed with finite training losses. Initial weights and reused cache initialization were checked, fit/development recording keys were disjoint, and aggregate counts were verified against the two development groups. Inference behavior remains unchanged.
