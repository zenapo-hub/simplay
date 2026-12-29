# Pitch-confidence requirement experiment

2026-12-01: rejected. Stronger pitch-change evidence reduced segmentation but removed previously correct repeated attacks and pitch transitions. The existing 30 ms stable decoder remains the default; the confidence margin is disabled by default.

## Fixed candidate

For each voiced pitch run without a detected onset, require a mean logit advantage of at least `log(3)` over the previously accepted pitch. This corresponds to a geometric-mean probability ratio of at least 3:1 between those two classes. If the criterion fails, retain the previous pitch for that run. This is an offline run-level check, not a calibrated probability that the new note is correct.

Onset-supported runs are exempt. Silence boundaries and the existing three-frame persistence rule are unchanged. The margin was fixed before evaluation; no sweep or development-driven tuning occurred. The candidate is exposed only as the optional `pitch_change_logit_margin` decoder argument, with default `0.0` preserving existing behavior.

Both arms used identical cached source-audio features, original frozen temporal checkpoint weights, and unchanged references for all 128 TRAIN-dev recordings. The 37 screen-passed and 91 flagged recordings were also evaluated separately. No training, relabeling, or official VALID/TEST access occurred.

Acceptance required fewer unmatched estimates without lower melody F1 or loss of any previously correct strict repeated-attack or pitch-change event, both overall and on screen-passed development recordings.

## Results

| All 128 development recordings | Current stable decoder | Confidence candidate |
| --- | ---: | ---: |
| Emitted notes (3,342 references) | 5,461 | 4,655 |
| Unmatched estimated boundaries | 4,577 | 3,814 |
| Mean ordered-pitch F1 | 61.84% | 62.28% |
| Exact-pitch repeated matches within 30 ms | 128/454 | 123/454 |
| Exact-pitch repeated matches within 100 ms | 269/454 | 263/454 |
| All exact-pitch boundary matches within 30 ms | 884 | 841 |
| Unmatched reference boundaries | 2,458 | 2,501 |

Individual-event checks found five lost previously correct repeated matches and no newly recovered repeated matches. There were 39 lost previously correct pitch-change events and two newly recovered ones. These are identity-level comparisons, not merely net counts.

On the 37 screen-passed recordings, repeated matches fell from 45/93 to 44/93, with seven previously correct pitch transitions lost and one gained. Melody F1 improved from 69.38% to 71.23% and unmatched estimates fell from 1,131 to 967, but the preservation requirements still failed. On flagged recordings, melody F1 fell slightly from 58.77% to 58.65%.

The isolated onset-only peak count for repeated references stayed at 145/454. Keeping onset peak selection unchanged does not guarantee preserving final note matches: the surrounding accepted pitch history, note boundaries, and refractory logic still affect the output. The evidence establishes a regression, not the precise mechanism for every lost event.

Unmatched boundaries include timing and pitch errors as well as excess splits. Emitting fewer notes alone is not success. The development set has been examined repeatedly; this is an exploratory comparison rather than an untouched generalization test.

## Decision and verification

Do not enable the margin in the default decoder or promote this candidate. The result suggests that a blanket run-level confidence requirement is too aggressive despite onset exemptions. Any future alternative must explicitly protect the lost event identities; this turn did not tune another threshold or implement another candidate.

82 focused tests passed across learned transcription, metrics, and alignment confidence. Added behavior checks cover suppressing a weak unsupported pitch change, accepting a strongly supported change, exempting an onset-supported weak change, and retaining a separate same-pitch repeated attack. The baseline's complete development summaries reproduce the preceding stability experiment exactly.

Artifacts in `data/local-tests/confident-pitch-v1/` contain the script, metric implementation, per-event outputs, lost-event identities, gate results, and provenance. Reproduce offline with the `myproducer-poc:hum-song-pyin` image, `PYTHONPATH=/app`, `backend` read-only at `/app`, `cleaner-onsets-v1` read-only at `/cache`, and a copy of this experiment directory writable at `/audit`; run `python /audit/run.py`. Both arms explicitly set the margin, so the rejected candidate remains reproducible without changing the default.
